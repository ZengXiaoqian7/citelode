# 确定性评测入口

更新：2026-11-25。入口为 [`eval/run_deterministic.py`](../eval/run_deterministic.py)，输入／观察归档支撑为 [deterministic_support.py](../eval/deterministic_support.py)，指标为 [deterministic_metrics.py](../eval/deterministic_metrics.py)。只执行本地算法与预计算查询向量检索，没有模型驱动 Agent、提示词推理或联网取数。

实现验收使用构造语料和手工二维向量，没有报告真实 Recall／MRR 收益。[LitSearch 数据准备](litsearch_preparation.md)已导出符合入口 schema 的全量查询／标签池，但缺少正式图元数据、冻结题集和模型向量，尚未执行真实确定性评测。Live 补验仍暂停。模型编码是后续单独步骤，Agent／LLM 实验必须事先报告配置并取得批准。

## 入口与依赖

先按 [BenchBackend](bench_backend.md) 准备数据包和查询向量，再准备下面的查询文件与评测侧标签。以下是供后续使用的命令形式，不是本轮已执行的正式实验：

```powershell
python -m eval.run_deterministic --dataset litsearch --data-dir data --queries data/evaluation/dev_queries.jsonl --judgments data/evaluation/dev_judgments.jsonl --suites expansion --split dev
```

- `--suites expansion`：只依赖 A 的 BenchBackend／CouplingExpander，当前 A 分支即可使用。
- `--suites section`：LitSearch inline 文档重排，需要 B 的实际 section_locator；同时运行扩图可写 `--suites expansion section`。
- `--dataset doris --suites diversity`：DORIS 组织效果，需要 B 的实际 search_cluster。
- B 模块缺失或其依赖导入失败时记录该组失败，返回非零；不调用服务器 fallback 或复制另一套定位／分簇实现。
- `--ks` 默认 10、20；初检每短语 `--retrieval-limit=50`，种子 `--seed-count=3`，最终排名 `--candidate-limit=200`。
- `--bridge-reference-limit=15`、`--citing-limit=100` 显式构造 CouplingOptions；其他 PPR 默认值也全部写入清单。`--alpha=0.5`、`--louvain-seed=42`、`--split=dev|test` 同样记录。
- 返回码 0 表示所有尝试 complete；运行失败／部分完成为 1；配置或输入校验失败为 2。不存在“只有成功项才进入完成率分母”的行为。

共享设置通过 load_settings／load_evaluation 读取，CLI 覆盖环境。运行模式仅允许 bench／litsearch／doris，拒绝 live／fixture；不修改共享 TOML schema。扩图与章节变体的实际选择来自 evaluation.toml 的 deterministic 部分。

默认构造的后端必须报告 frozen_query_vectors；注入运行期编码器的后端会被拒绝，以免评测入口隐式执行模型。所有 search_queries 字符串都应已用同一获准配置编码，缓存不存在则该题失败并保留记录。

## 查询和标签文件分离

查询文件每行包含 query_id、query；可选 search_queries、conditions、query_type。未给列表时均使用 query 原文；query_type 为 inline／author／unspecified／synthetic，章节组必须明确为 inline。

```json
{"query_id":"query-001","query":"training-free KV cache methods","search_queries":["training-free KV cache methods"],"conditions":["training-free"],"query_type":"inline"}
```

查询文件拒绝 relevant_ids、答案和未知字段。列表项必须非空且不带首尾空白，以便精确匹配冻结向量。不会自动调用模型拆分题目、改写搜索词或判定条件支持。

标签文件仅由评测侧读取，每行有 query_id、relevant_ids、label_source；DORIS 另外必须有完整 judged_ids、doc_aspects、required_aspects。以下只是字段示例，ID 与标签需要来自实际选定的官方版本，不能直接作为正式真值：

```json
{"query_id":"0","relevant_ids":["doris:abstract-1"],"judged_ids":["doris:abstract-1","doris:abstract-2"],"doc_aspects":{"doris:abstract-1":["aspect-A"],"doris:abstract-2":[]},"required_aspects":["aspect-A"],"label_source":{"kind":"official_unspecified","reference":"actual-official-source","revision":"actual-frozen-version","binarization":"actual-predeclared-score-threshold"}}
```

label_source 的 kind 必须区分 human／llm／mixed／official_unspecified／synthetic，reference、revision、binarization 均不可省略。这里不从源分数擅自决定阈值；准备阶段先冻结等级映射和未知标签规则。

LitSearch 使用官方相关文献 ID 解释 Recall，不能当作开放世界全部相关论文集合。DORIS query_id 对应官方 Query 列表位置；judged_ids 与当前官方候选池必须完全相同，每篇都要有明确方面列表。未判定值不能填成空列表冒充不相关：当前实现要求先解决或明确剔除整题并登记样本范围。

算法先完成并保存 predictions.json，再由评测侧读取对应 Judgments 计分。标签不进入 FrozenObservations、检索词、种子、候选选择或工具返回；计分后的结果保存在评测目录内，不作为 MCP 工具数据。

相关文献在固定语料中缺失时，该题失败；不删去相关 ID 来缩小 Recall 分母。DORIS 的池外预测明确报错，不过滤后继续计算；若分簇合并了不同池成员，不能悄悄合并它们的标签，也会失败。

## 扩图组：取数与排序分开控制

每题、每个 suite 使用新后端实例及默认独立的身份状态。每条检索短语使用相同预算，按跨短语 RRF k=60 合成初检排名，前 seed_count 个唯一 canonical ID 为所有扩图变体的共同种子。

最终排名政策在实验前固定为：共同种子优先 → 该变体的扩图推荐 → 初检剩余项补齐，按 canonical ID 去重，统一截到 candidate_limit；不是把每种工具返回的所有内容都当作 Top-K。

1. no_expansion：没有额外推荐，保留初检顺序。
2. one_hop：取得种子的直接参考文献与联合施引者，候选按真实全局被引数降序、ID 升序排列。这是本项目预声明的一跳对照，不声称复现 LitSearch 的 GPT 重排流水线。
3. coupling_no_degree_penalty_ppr_sum：关闭度惩罚，各种子 PPR 求和。
4. coupling_degree_penalty_ppr_sum：仅打开度惩罚。
5. coupling_degree_penalty_sqrt_sum_squared：在上一组基础上仅更换聚合。

三个耦合变体使用相同 CouplingOptions 取数预算；首个耦合组取得的返回值由 FrozenObservations 保留，后续组只能重放相同请求／副本，连错误也重放，不能通过重试获得额外资料。记录并比较图节点／角色／度数及不含权重的边拓扑 SHA，防止单变量比较时变更候选图。每个变体使用新 CouplingExpander，避免共用某一组的排名缓存。

结果保留结构化候选、分数、共享参考文献、完整 trace 节点／边、排名快照、剩余条数和截断／度数来源说明。这里的图是本地语料／官方池观察范围，不等于全球完整引用图。

## 章节与组织组

章节组的 `enable_section_weights` 为兼容名称，现只开关完整路径展示与跨顶层章节 Top-2 取样，BM25 Top-1 不变。两组文档分数按设计相同；该输出仅作管线诊断，不能用于证明章节结构改善重排。证据质量需按 E2 对固定候选片段盲审。段落观察在两组之间复用；同分沿用初检顺序。

全文／摘要中已搜索但没有词项匹配的分数可为 0；完全无文本的分数为 null、排在末尾，保持原序，并将尝试记为 partial。错误、无文本、摘要范围保留在 B 的结构化输出中，不伪装成“不满足条件”。这测的是文档重排，不是条件支持准确率。

DORIS 组织组对照原始跨查询 RRF 和 B 的实际双通道输出，固定 K。组织选择先用 direct_hits，再按 cluster_id 轮流取锚点／目录，去重后用初检补齐；新造或引入初检之外的身份不默许参与固定候选比较。标签来自官方方面，不能用分簇结果自己充当方面真值。

导电率由实际观察 trace 的权重重新计算；全图、空集合或任一侧体积为零时记 null，不把这些情况记为高质量的 0。

## 指标与统计口径

- Recall@K：唯一 Top-K 与全部给定相关 ID 的交集占比。
- 每题 reciprocal_rank：最终排名中首个相关项的倒数；最多观察 candidate_limit 个输出，因此完整组的均值是 **MRR@candidate_limit**，默认 MRR@200，不冒充无限深度 MRR。
- Aspect Coverage@K：Top-K 覆盖的官方必需方面比例。
- alpha_ndcg_greedy@K：二值方面的 novelty discount 为 `(1-alpha)^此前命中次数`，按 `log2(rank+1)` 折扣；分母使用按边际增益、再按 paper_id 排序的贪心理想序列。贪心不保证全局最优，导出实际／理想 DCG 和理想序列，**不将比值硬截到 1**。
- 无相关文献时 Recall／RR 记 null；无需求方面或理想增益为零时对应多样性值记 null。它们是未定义，不强填满分或零分。

每组均值只使用 complete 且指标已定义的尝试，同时报告全部尝试数、complete／partial／failed、有效指标分母和未定义／不完整数。度惩罚、聚合、章节、组织还输出同题完整配对的差值及被排除题目与原因；不能只比较各自不同成功子集的均值来宣称收益。

定义参考：[Stanford IR 教材的评测章节](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-in-information-retrieval-1.html)、[NIST 的新颖性／多样性指标论文](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=907308)。实际实现口径、分母及贪心理想方法以本节和代码为准，和 B Agent 运行器中已有的指标函数分别核验，不反向导入运行器私有逻辑。

## 运行产物与耗时

每次调用创建独立 det_<UTC>_<uuid> 目录，不覆盖已有结果：

```text
outputs/deterministic/<run_id>/
  manifest.json
  attempts.json
  summary.json
  checksums.json
  tasks/<序号_题号哈希>/<suite>/
    query.json
    initial_retrieval.json
    predictions.json
    observations.json
    context.json
    results.json
```

manifest 保存实际设置、实验协议、输入位置／SHA、源码 SHA、Git 状态、Python／平台、所有预算与指标定义。context 保存后端数据／向量／来源清单，observations 保存算法实际取得的返回值及重放标记；factory、算法、计分和 close 失败均有尝试记录，后续题目继续执行。输入／配置在执行前就无法校验的情况以参数错误退出。

prediction_elapsed_ms 是各变体的增量预测工作；context_elapsed_ms 包含该题该 suite 的构造、初检、预测、计分、关闭与部分归档工作。后续耦合组复用观察缓存，不能把这一固定执行顺序的耗时当作公平速度消融。真正性能试验还需冻结缓存条件、安排平衡顺序并单列数据准备／编码成本。

## 测试覆盖与互补评测入口

`tests/test_deterministic_metrics.py` 与 `tests/test_deterministic_eval.py` 覆盖手算指标、固定种子／候选图、CLI、标签隔离、失败与无正例、DORIS 范围、尝试哈希、缓存副本与错误重放，并直接挂载真实 `search_and_cluster`、`expand_by_coupling` 与 `locate_evidence` 模块（无测试跳过）。

针对真实 OpenAlex + arXiv HTML 语料的防时间穿越参考文献补全消融（E1）、原话定位盲审（E2）与宿主 CLI 三臂端到端评测（E3）由 `eval.run_refcompletion`、`eval.run_evidence_audit` 与 `eval.run_agentic` 执行，结果汇总见 [`experimental_results.md`](experimental_results.md)。
