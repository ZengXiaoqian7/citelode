# 设计决策记录（ADR）

依据：[`architecture.md`](architecture.md)、[`src/contracts.py`](../src/contracts.py) 与 [`src/trace_logger.py`](../src/trace_logger.py)。

## D01：三个无状态工具与宿主协同
采用 `search_and_cluster`、`expand_by_coupling`、`locate_evidence` 三个无状态 MCP 工具。宿主大模型自主维护探索上下文并决定何时通过 `paper_url` 深读单篇全文；服务端不要求宿主传递会话 `graph_id`，仅在后端透明维护 SQLite 缓存与同源别名连续性。

## D02：同步六方法契约与正文规范化下沉
以 `CorpusBackend` 六个同步方法为唯一数据底座契约（`LiveBackend`、`SnapshotBackend`、`FixtureBackend` 共用）。后端统一负责元数据解析、HTML 正文规范化（`citelode-html-v2`）与摘要回退；算法层只消费标准 `PaperNode` 与 `SectionPassage`，不耦合具体数据源或 MCP 传输层。

## D03：结构指标用于透明分组与防丢弃，语义裁决交还宿主
Louvain 社区导电率 $\phi(C)$（`compute_conductance`，连通分量全图返回 `0.0`、空簇或零体积返回 `1.0`）一方面作为簇内聚度诊断指标随轨迹输出，另一方面在 `curr_phi > 0.50` 时仅将极弱连接边界节点（簇内边占比 `< 0.20` 且移除后 $\Delta\phi > 0.05$）剥离至 `Unclustered but relevant`，**绝不静默丢弃任何高相关论文**；同样，`locate_evidence` 移除硬编码章节乘数与规则式支持/否定裁决，保留完整 HTML 层级路径标签，把语义裁决交还宿主智能体（曾保留的跨顶层大节多样性取样经 E2 v3 双裁判盲评裁定无效后删除，见 D11）。

## D04：工作身份（Work Identity）与文档修订版分离
去重优先依赖精确外部标识（DOI、arXiv ID、OpenAlex/S2 ID）与版本号/罗马数字后缀核验，MinHash-LSH 同桶候选绝不未经复核直接合并，防止误合 `Part I / Part II` 等独立工作。指定 `arXiv vN` 时仅采纳版本匹配的 native HTML，不用单版本未核验的 `ar5iv` 冒充特定修订。

## D05：受控多臂对照与消融隔离
`B0`（原始搜索/引文/全文）、`B1`（原始搜索/引文 + 扁平纯 BM25）、`Ours-NoSecWeight` 与 `Ours-Full` 共享完全相同的后端实例与数据切片。E3 宿主端到端评测启用 `--neutral-system-prompt`，保证各臂系统提示词逐字一致，仅以工具集本身作为自变量。

## D06：上游取数截断与进程内排名快照分页分离
上游数据源截断通过 `PagedResult.truncated` 与 `source_note` 如实披露；`expand_by_coupling` 内部维护绑定后端实例与参数的进程内 TTL/LRU 排名快照，`offset` 续页直接切分不可变快照副本而不重复发起网络请求。

## D07：文献耦合度惩罚、Salton 归一化与多源聚合
每个合格低度基石独立拉取施引者以防万引综述挤占采样窗口。传播图对共享引文施加 $1/\ln(e+d)$ 度惩罚，对局部超高频共引枢纽（默认 `>150`）剪枝，并对直接引用边与文献耦合边统一施加 Salton 余弦归一化（除以 $\sqrt{|R(u)|\cdot|R(v)|}$），消除长参考文献综述吸走随机游走概率质量的偏差；逐种子 PPR（$c=0.75$）经 $(\sum_s \sqrt{\pi_s})^2$ 聚合突出多源共识，显式标注 `coupling_only` 非直连盲区候选。

## D07b：并发采集波次与确定性合并
官方速率限制约束请求发起速率而非在途数量，因此限速器仅在锁内盖章起点时戳、网络往返跨线程重叠。`expand_by_coupling` 的基石施引与度数补全查询以有界并发波次执行（`acquisition_workers`，默认 6），`locate_evidence` 的多篇段落抓取同理（至多 4 并发）；仅在声明 `thread_safe_acquisition` 的后端（LiveBackend）启用，其余后端退化为逐字串行语义。所有采集结果按提交计划序在主线程合并，输出在任何 worker 数下逐字节一致；预算检查与错误中断发生在每次新提交之前，语义与串行版逐条对齐。

## D08：双口径 Token 诚实记账与防泄漏快照
严格区分工具返回文本净荷（`tiktoken:cl100k_base`）与宿主 CLI 真实模型账单（`provider_api_usage`）。离线评测使用 `SnapshotBackend`（SQLite `mode=ro` + `query_only=ON`），物理移除目标论文及其预印本别名分身并严格执行 `pub_date < cutoff_date` 过滤。

## D09：共享配置优先级与密钥零落盘
[`configs/default.toml`](../configs/default.toml) 与 [`configs/evaluation.toml`](../configs/evaluation.toml) 由 [`src/config.py`](../src/config.py) 统一校验（默认值 < TOML < 环境变量 < 显式 CLI）。不自动加载 `.env`，`OPENALEX_API_KEY` 仅从进程环境读取，绝不写入缓存库、日志或实验 `manifest.json`。

## D10：公开基准清洗与离线向量底座独立分支归档
前期面向 LitSearch（64,183 篇）与 DORIS-MAE 构建的跨源元数据审计管线（`eval/litsearch_prep/`）及 `BenchBackend` 严格坚守「未决全局被引数保留 `null`（11,007 篇 `papers.incomplete.jsonl`）、绝不补零伪造」原则。为保持主干仓库零冗余依赖与高信噪比，该支线完整冻结于永久归档分支 [`archive/litsearch-bench-v1`](https://github.com/ZengXiaoqian7/citelode/tree/archive/litsearch-bench-v1)（提交 `c95f722`），主线聚焦 `LiveBackend` + `SnapshotBackend` + `FixtureBackend` 三底座闭环。

## D11：证据定位结构开关解绑与机制归因测量
原 `enable_section_weights` 布尔量把两个独立机制捆绑在同一消融变量中——(a) 引用是否附带完整章节路径标签，(b) 第二条引用是否启用跨顶层大节多样性择优——导致 E2 v2 的收益无法归因。现将接口解绑为 `section_labels` 与 `section_diversity` 两个独立开关（`ours_full` 服务配置语义不变），并以三臂（`flat` / `labels` / `labels_diversity`）在同一冻结样本上重测归因。E2 v3 双独立裁判一致裁定：误归因防护收益几乎全部来自章节路径标签（主裁判 Trap Rate −14.47%，$p=0.007$）；多样性择优虽真实改变 13.2% 单元的输出，但对 Hit@2 与 Trap Rate 均无可见收益（$p \geq 0.375$）。依据该裁决，多样性择优机制已删除：`locate_evidence` 收敛为扁平 BM25 纯分数序 Top-2（保留 ≥40% 分数门槛与 4-shingle 去重的资格过滤）加章节路径标签，`ours_full` 服务语义随之等于"仅标签"；服务层与配置层的 `enable_section_weights` / `section_weighting` 为臂连续性保留的遗留命名，实际仅控制标签显隐。E2 v3 测量证据存档于 `outputs/e2_v3/`；重新生成该三臂盲审包需检出删除前提交 `4bee15f`（两臂 `flat`/`labels` 在当前代码下仍可逐字节复现）。

### D12 — 把 E1–E3 降级为探索性 pilot，并以 E4 naturalistic track 重新冻结确认性协议（2026-11-29）

独立复核认定：E3 的 8 道人工三条件题无预冻结真值且被反复用于开发循环；pooled recall 分母来自推荐并集而非完整候选宇宙；空输出计 0 的全会话 precision 与完成率强混杂；`b0` 更像成本压力参照而非现代公平 baseline；轮数统计、LLM 裁判人工校准与快照 oracle 取样风险尚未闭合。因此，E1–E3 的数字保留为历史测量与 pilot 证据，不再作为“端到端效果已确证”的依据。

作为纠正路径，已冻结 `eval/e4_naturalistic_tasks.jsonl`（16 道 LitSearch naturalistic lookup 任务，四个上游分层各 4 题，逐字保留用户 prompt）与 `eval/e4_system_prompt.txt`，并新增 `eval/freeze_e4_tasks.py` 校验 provenance、E3 overlap、schema 与 deterministic manifest。E4 的完整预注册见 `docs/e4_preregistration.md`；在隔离 live-cache/任务盲快照、轮数口径、人工裁判校准与 exact sign-flip 统计实施完成前，只能运行 pilot，不得宣称 confirmatory E4。

### D13 — E4 采用单一 unbounded-budget regime，而非固定预算/自由预算双轨（2026-11-29）

在 E4 任何宿主会话开始前，预算协议修正为：不设置宿主 turn cap、token cap 或 harness wall-clock timeout（`--max-turns 0 --timeout-sec 0`），只运行自由预算环境。时间与 token 消耗作为结果变量测量，而不是实验约束。这样可以把 E3 中“25 轮内能否完成”与推荐纯度的混杂从主终点中移除；自然终止后仍无合法结构化输出才计为端到端失败。为控制风险，协议同时禁止根据耗时/成本中途选择性地中止某臂；基础设施事故导致的 censoring 必须显式记录。`eval.run_agentic` 已支持 `max_turns=0` 省略宿主 turn cap、`timeout_sec=0` 禁用 wall-clock timeout，并在 summary 中记录 `budget_policy`。

### D14 — E4 改为 bare_agent vs ours_full 两臂产品级对照（2026-11-29）

E4 最终拍板不再运行 `b0`、`b1`、`ours_no_sec_weight` 内部阶梯；这些单变量/机制消融只作为 E2/E3 的历史 pilot 证据。E4 只比较：`bare_agent`（无 CiteLode MCP/Skill，保留宿主原生 WebSearch/WebFetch）与 `ours_full`（完整三工具插件 + 随产品分发的 CiteLode Skill + 同样的原生联网能力），回答“安装插件 vs 不安装插件”的产品级收益。两臂共享同一 unbounded 预算、system prompt、空临时目录与输出契约；`ours_full` 使用 per-session live cache，原生全文缓存不入库。该决策不代表工具效果的单变量因果归因，原生 Web 使用也不得上报为插件机制收益。
