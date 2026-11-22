# 系统具体架构设计与双人并行开发方案（执行版）

> **核心设计准则**：
> 1. **不设人为 Token 预算上限**：工具输出规模由相关性下限、同簇冗余过滤与边际收益阈值决定（支持分页/按需展开参数防极端刷屏）；评测时同时统计**质量、完成率、耗时、工具返回净荷 Token 与全对话累计 Token**，并保留失败案例分析。
> 2. **无状态极简接口与宿主协同**：仅提供 3 个无状态 MCP 工具（不引入跨轮 `graph_id` 参数，会话生长轨迹由底层日志透明记录）；职责严格止步于“候选筛选与横向条件核验”，单篇论文深度精读通过标准 `paper_url` 交还宿主原生工具。
> 3. **双模同源底座与严谨评测边界**：底层统一 `CorpusBackend`（显式透传分页与截断状态）；`LitSearch` 主测全库检索、扩图与端到端交互，`DORIS-MAE` 仅在其官方标注候选池内测重排与需求方面覆盖，另对端到端输出做抽样人工核查验证证据归属。

---

## 一、 今天（11 月 22 日）提交用的简明选题登记文案

* **暂定项目名称**：面向科研智能体的低开销文献探索与图挖掘辅助工具集
* **选题大致内容**：本项目面向科研对话智能体的自然语言文献探索与细粒度找文任务，构建支持多源哈希去重与标识对齐、在线局部引文建图、度惩罚文献耦合扩展、社区分簇结果组织与正文章节证据定位的 MCP 工具集。系统基于统一的检索数据底座，结合公开检索基准（LitSearch、DORIS-MAE）上的模块确定性消融与开放环境下的端到端智能体对比实验，评估其在检索相关性、多方面覆盖度、交互轮数及上下文 Token 开销上的改进效果与方法取舍。

---

## 二、 核心契约与关键边界约定（编码前冻结）

为消除双人并行开发中的隐性依赖与概念混淆，在 `src/contracts.py` 中统一锁定以下五项规则：

1. **ID 命名空间与去重合并规则（防工具间断链）**：
   - 统一采用带前缀规范标识：`oa:W...`（OpenAlex）、`s2:...`（LitSearch/S2ORC）、`arxiv:...`（尚未入 OpenAlex 的新预印本）、`doris:...`。
   - **合并铁律**：工具 1（Track B）在合并同一工作的不同版本时**绝不生成虚拟新 ID**，必须保留后端主图 ID（如 `oa:W...` 或 `s2:...`）作为唯一 `paper_id`，将其余版本 ID 写入 `PaperNode.aliases` 并调用 `backend.register_alias_merge(...)` 登记，确保工具 1 返回的任何 `paper_id` 传给工具 2（Track A）时均可直接解析。
2. **正文解析职责单点归口（消除 A/B 重复劳动）**：
   - HTML（`ar5iv`）与 `S2ORC` 原始结构的清洗及网络回退统一由 **Track A 的 `CorpusBackend.get_paper_passages(paper_id)`** 完成，输出规范化的 `list[SectionPassage]`（含 `section_title`、`text`、`char_offset` 及 `source_scope: "fulltext" | "abstract_fallback"`）。
   - **Track B 的 `section_locator.py`** 只接收干净的 `SectionPassage` 列表，专注章节角色加权、BM25 排序、Shingle 去重与三态结果封装。
3. **显式记录分页与截断状态（不掩盖 Live 与 Bench 差异）**：
   - 所有批量/施引接口返回 `PagedResult(items, truncated: bool, fetched_count: int, total_estimate: Optional[int])`。特别是 Live 模式下 `filter=cites:W_r1|...|W_r15` 返回的是联合施引前几页而非完整倒排表，该截断状态如实写入轨迹日志并在实验分析中说明。
4. **同空间查询编码器锁定**：
   - `BenchBackend` 离线语料向量与运行时新查询编码统一固定使用同一轻量本地模型（默认 `BAAI/bge-small-en-v1.5`，`float16` 存储，保证查询短语与预计算向量严格处于同一特征空间）。
5. **共享无侵入轨迹格式与 `CorpusBackend` 六方法签名冻结**：
   - `CorpusBackend` 固定六个方法：`search_papers`、`resolve_papers`、`get_papers_batch`、`get_citing_papers`（返回 `PagedResult`）、`get_paper_passages`（返回规范化 `list[SectionPassage]`）及 `register_alias_merge`；
   - MCP 服务按会话自动向 `logs/trace_<session_id>.jsonl` 追加 `TraceEvent`（含步骤序号、工具名、输入参数、涉及的节点/耦合边/簇标签、分页截断标记与净荷字符/Token 数），供评测统计与 `inspector_ui` 回放局部图生长过程，无需大模型手动传递 `graph_id`。

---

## 三、 三个 MCP 工具的接口定义与修正后算法细节

```mermaid
flowchart TD
    subgraph Host["宿主智能体 (Codex / Claude Code)"]
        Q["自然语言调研任务"]
        NATIVE["原生联网 / 文档工具 (提供外部线索，或接力 paper_url 单篇精读)"]
    end

    subgraph MCP["对称评测的 MCP 工具层"]
        BASE["对照基线 (baseline_mcp)<br/>B0: Raw MCP (raw_search / raw_citations / raw_fulltext)<br/>B1: Strong Chunk-RAG (raw_search / raw_citations / plain_bm25)"]
        OURS["我们的数据挖掘工具集 (ours_mcp)<br/>1. search_and_cluster<br/>2. expand_by_coupling<br/>3. locate_evidence"]
    end

    subgraph Core["算法模块层 (src/algorithms)"]
        T1["LSH 候选生成+精确复核去重 + 固定种子 Louvain/导电率诊断 + Lift 词"]
        T2["度过滤两跳桥接 + 度惩罚二部耦合 + 半方和平方多源 PPR"]
        T3["章节角色启发式加权 BM25 + Shingle 去重 + 三态证据封装"]
    end

    subgraph Backend["统一数据源底座 (CorpusBackend, 含分页截断标记与规范化段落输出)"]
        LIVE["LiveBackend: OpenAlex + export.arxiv + ar5iv + SQLite 缓存"]
        BENCH["BenchBackend: LitSearch (6.4万全库) / DORIS-MAE (官方候选池)"]
        FIX["FixtureBackend: 覆盖 7 类边界异常的内置联调桩"]
    end

    Q --> Host
    Host --> BASE
    Host --> OURS
    OURS --> Core
    BASE --> Backend
    Core --> Backend
```

### 工具 1：`search_and_cluster(queries: list[str], top_n_per_cluster: int = 5)`
1. **RRF 融合后过滤**：各查询经 `CorpusBackend.search_papers` 检索后，**统一先完成跨通道 RRF（倒数排名融合）归一化，再按融合分/排名截断尾部噪声**（不在尺度不一的原始分上直接按比例截断）。
2. **LSH 候选生成 + 精确复核合并**：用字符 `4-Shingle` + 64 维 `Min-Hash` + `16×4 LSH` 生成疑似重复对；**同桶仅作为候选**，必须通过标题真实 Shingle Jaccard $\ge 0.80$ 且校验**数字/罗马数字后缀与版本号一致**（防止误合并 `Part I / Part II` 或 `Llama 2 / Llama 3`）后才合并，保留主图 `paper_id` 并登记 `aliases`、`paper_url` 与 `code_urls`。
3. **混合构图与固定种子社区划分**：利用候选自带参考文献的共享 IDF 重叠度 + 标题摘要 TF-IDF 余弦建图；首版采用**固定随机种子的 Louvain** 保证分簇确定性，计算各簇导电率 $\phi(C)$ 用于**识别剥离高导电率松散噪声点并输出簇内聚诊断指标**（跨簇自动合并列为可选开关）。
4. **双通道防漏输出（带紧凑目录上限控制）**：
   - **顶部直达区**：保留融合排名最高的前 6 篇候选及单句核心摘要（保护低被引特定目标论文不被簇中心遮蔽）；
   - **分簇概览区**：每簇输出前 3 个高 `Lift` 区分短语、2 篇锚点论文（簇内高中心度作 + 簇内最高查询相关作），以及最多 `top_n_per_cluster` 条单行 `[ID] Title (Year)` 紧凑目录（超出部分提示剩余篇数，防止极端大簇刷屏）。

### 工具 2：`expand_by_coupling(seeds: list[str], exclude_ids: list[str] = [], limit: int = 12, offset: int = 0)`
1. **度过滤两跳桥接拉取**：解析 `seeds` 后拉取其参考文献 $R_{\text{out}}(S)$ 与施引文献 $R_{\text{in}}(S)$；从 $R_{\text{out}}(S)$ 剔除超万引通用文献，按专一性选前 10～15 篇细分基石 $r^*$ 反查施引者（Bench 查完整倒排表，Live 调 OpenAlex `cites:W_r1|...|W_r15` 并记录分页截断状态），覆盖“无直接引用但共享基石”的同源文献与零被引新文。
2. **度惩罚局部传播与无阈值多源聚合**：耦合边权按共享节点连接度的对数倒数 $\frac{1}{\ln(e + \text{deg})}$ 降权；对每个种子 $s \in S$ 独立运行带重启局部传播（$\alpha = 0.75$，**不阻断 `exclude_ids` 节点的图上传播以免切断桥梁**），得到 $\pi_s(v)$。采用无额外激活阈值超参的**半方和平方（Power Mean）**聚合多源得分：
   $$
   S(v) = \left( \sum_{s \in S} \sqrt{\pi_s(v)} \right)^2
   $$
   单种子时精确还原 $\pi_1(v)$；多种子时自动放大跨线索交汇桥梁得分，且不会像连乘那样误杀单边强相关节点。
3. **输出过滤与分页截断**：在最终排序结果中剔除 `seeds` 与 `exclude_ids`（仅过滤推荐输出），按得分拐点及 `(offset, limit)` 分页返回并附带剩余候选提示。

### 工具 3：`locate_evidence(paper_ids: list[str], conditions: list[str])`
> **职责声明**：仅用于在多篇候选间横向定位具体条件证据；单篇深度阅读由宿主智能体直接访问 `paper_url`。
1. **读取规范化段落**：调用 `CorpusBackend.get_paper_passages` 获取带章节名与来源标记的段落列表。
2. **启发式章节加权与去重定位**：对 `Method / Experiments` 赋予 `1.2x` 启发式权重、`Related Work` 赋予 `0.6x` 权重（该项有效性由消融实验单独验证），经 BM25 排序与 `4-Shingle` 句子去重后，每个 `(paper_id, condition)` 最多提取 1～2 处短片段。
3. **三态明确返回（避免把检索未命中等同于事实不存在）**：
   - `MATCH_FOUND`：返回原话片段、所属章节标题（若为 `Related Work` 附带区分前人工作提示）、来源范围与 `paper_url`；
   - `NO_MATCH_IN_FULLTEXT`：已获取正文但未检出词项匹配（提示可能存在同义改写）；
   - `ABSTRACT_ONLY_NO_MATCH`：正文不可获取，仅检索了摘要未见匹配。

---

## 四、 严谨划界后的实验与评估设计

| 评估层级 | 数据集与合理使用范围 | 对比组设置（严格单变量归因）与报告指标 |
| :--- | :--- | :--- |
| **第一级：确定性模块评测**<br>（零大模型开销，先小样本核验再跑全量） | 1. **`LitSearch`（主基准，597 题 / 6.4 万全库）**：主测全库检索、两跳耦合扩图与 `inline` 子集正文重排；<br>2. **`DORIS-MAE`（辅助基准，100 题官方标注候选池）**：**仅在每题约百篇已标注池内**测重排与需求方面覆盖（避免池外未标注样本误判为负，且区分“需求方面”与“技术流派”表述）；<br>3. **Live 多源样本（30～50 题）**：测跨源去重效果。 | • **扩图消融**：对比无扩图、朴素一跳、无度惩罚耦合、度惩罚+PowerMean 耦合（`Recall@10/20`, `MRR`）；<br>• **分簇与组织消融**：在 `DORIS-MAE` 候选池测 `Aspect Coverage@K` 与 `α-nDCG@K`；<br>• **章节权重消融**：固定相同粗召回候选，在 `LitSearch inline` 子集对比开/关 `Related Work` 降权的文档重排 `MRR`；<br>• **LSH 去重核验**：统计多源流重复消除率与**误合并率（False Merge Rate）**。 |
| **第二级：端到端智能体对比 + 人工抽检**<br>（先跑精标核心规模，站稳后再按成本扩展） | 1. **封闭同源对照**：`LitSearch` 分层抽取 **25～30 题**（约 90～120 次运行）；<br>2. **开放实战对照（Live）**：真实复杂查询 **8～10 题**。 | • **四组阶梯剥离归因**：`B0 (Raw MCP)` $\to$ `B1 (Chunk-RAG: 原始搜索引文 + 相同片段定位器)` $\to$ `Ours-NoSecWeight` $\to$ `Ours-Full`（其中 `B1` 与 `Ours` 固定同一片段定位器以纯粹剥离图分簇与耦合扩图的贡献）；<br>• **全量观测指标**：相关性/召回率、任务完成率、端到端耗时、**工具净荷 Token** 与 **对话累计总 Token**（保留并展示典型失败案例）；<br>• **证据归属人工核查（Audit）**：两人共同对端到端跑出的全部引用片段做逐条核查，统计真实的 `条件支持准确率` 与 `前人工作误归因率`。 |

---

## 五、 双线并行分工与持续小步集成节奏

### 1. 均衡化调整后的职责边界
将正文清洗归口至 Track A、并将后期人工核查/海报/报告改为两人共担，避免负担向 Track B 后半程集中：

```text
scholar_dm_mcp/
├── pyproject.toml
├── data/                            # SQLite 缓存 + LitSearch / DORIS-MAE 候选池数据
├── logs/                            # 会话共享轨迹 trace_<session>.jsonl
├── src/
│   ├── contracts.py                 # 【开局冻结】ID规范、PaperNode、SectionPassage、PagedResult、EvidenceStatus、CorpusBackend
│   ├── trace_logger.py              # 【开局冻结】共享轨迹 JSONL 记录器（供评测记账与 UI 消费）
│   ├── backends/
│   │   ├── fixture_backend.py       # 【开局冻结】覆盖 7 类边界异常的构造+真实混合测试桩
│   │   ├── bench_backend.py         # 【Track A】LitSearch 混合索引(bge-small+BM25) + DORIS 候选池加载 + S2ORC 段落规范化
│   │   └── live_backend.py          # 【Track A】OpenAlex + export.arxiv + ar5iv HTML 转 SectionPassage + SQLite 缓存与截断记录
│   ├── algorithms/
│   │   ├── coupling_ppr.py          # 【Track A】工具 2：度过滤两跳桥接 + 度惩罚耦合 + 半方和平方多源 PPR
│   │   ├── search_cluster.py        # 【Track B】工具 1：LSH 候选+版本号精确复核去重 + 固定种子 Louvain/导电率诊断 + Lift 词
│   │   └── section_locator.py       # 【Track B】工具 3：基于规范化段落的章节权重、BM25、Shingle 去重与三态返回
│   ├── servers/
│   │   ├── baseline_mcp.py          # 【Track B】B0 / B1 对照 MCP Server
│   │   └── ours_mcp.py              # 【Track B】正式 MCP Server（插件化挂载三个工具并自动写 trace）
│   └── cli.py
├── eval/
│   ├── run_deterministic.py         # 【Track A 主导】第一级确定性评测与模块消融脚本
│   └── run_agentic.py               # 【Track B 主导】第二级端到端运行与双口径 Token 统计脚本
├── inspector_ui/                    # 【Track B 先做最小版】读取 trace JSONL 展示轨迹与局部图的极简页面
└── tests/
    └── test_contracts_and_fixture.py # 【开局冻结】针对 7 类边界行为的自动化契约测试
```

### 2. `FixtureBackend` 必须覆盖的 7 类边界测试场景
开局内置桩不只放正常数据，显式构造以下 7 种情况供双线自测边界逻辑：
1. **同文异号多版本**：同一篇论文同时存在 `arxiv:...` 预印本与 `oa:W...` 正式版（标题微调）；
2. **标题近似但不同文**：如 `... Part I` 与 `... Part II`（或 `v1` 与 `v2` 独立续作），检验 LSH 复核不误合；
3. **外部悬空引用**：参考文献仅有外部 ID 与全局被引数，不在本地正文库内；
4. **施引分页截断**：施引查询返回 `truncated=True`，验证日志记录与逻辑兼容；
5. **正文缺失回退摘要**：无全文时返回 `source_scope="abstract_fallback"`，验证 `ABSTRACT_ONLY_NO_MATCH` 状态；
6. **正文存在但无匹配项**：验证返回 `NO_MATCH_IN_FULLTEXT` 而非报错或空串；
7. **无直接引用的同源耦合与 `Related Work` 干扰段**：两篇论文不互引但共引同一低被引基石（另同时共引一篇 5 万引通用文测度惩罚），且正文含一段 `Related Work` 引用前人方法的干扰文本。

### 3. “早期真实闭环 + 持续小规模集成”推进节奏
1. **里程碑 0（今天，契约冻结与选题提交）**：锁死 `contracts.py`、`trace_logger.py` 与覆盖 7 类边界的 `fixture_backend.py`，确认查询编码模型，两人分别在 `track-a` / `track-b` 开工。
2. **里程碑 1（前 2 天内优先拉通：5 题最小真实 Live 闭环）**：不等全量基准和 UI 写完，一旦双方写出最小可用版，立即用 5 个真实查询跑通 **`搜索返回 ID -> 传给扩图 -> 传给证据定位 -> 落盘一条完整真实 trace JSONL`**，尽早暴露真实 API 的 ID 解析、缺摘要、超时与截断边界问题；同时测算单题真实 Agent 运行耗时与成本。
3. **里程碑 2（主基准出数与核心消融）**：Track A 跑通 `LitSearch` 全量与 `DORIS-MAE` 候选池第一级确定性消融；Track B 先跑通 `LitSearch` 25～30 题与 Live 8～10 题端到端对照及最小版 `inspector_ui`（每完成一个模块改进即合入主干回归测试）。
4. **收尾共担（展示前 2 天至 12 月 6 日）**：**两人共同承担**端到端证据片段人工核查（Audit）、现场演示热备案例挑选、A1 海报制作与《AI 使用说明报告》撰写。
