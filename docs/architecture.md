# 整体架构（早期演进草案归档）

> **重要对齐声明**：本文为前期架构推演归档，实际冻结执行规范与模块分工见 [`docs/ARCHITECTURE_AND_PLAN.md`](ARCHITECTURE_AND_PLAN.md)，冻结代码基座见 [`src/contracts.py`](../src/contracts.py) 与 [`src/backends/fixture_backend.py`](../src/backends/fixture_backend.py)。

## 1. 问题与分层

检验同一个科研宿主智能体获得结构化文献工具后，是否能够在保持任务质量与完成率的同时减少交互成本。MCP 是接入方式；研究内容落在多源对齐、局部图挖掘、输出组织与证据定位。

```mermaid
flowchart TD
    Host[宿主智能体：理解任务、拆查询、继续探索、组织回答]
    Native[宿主原生工具：外部线索与 paper_url 单篇深读]
    Ours[Ours MCP：搜索分簇 / 耦合扩展 / 证据定位]
    Base[Baseline MCP：B0 原始文本 / B1 普通 BM25 片段]
    Alg[确定性算法：RRF、去重、Louvain、耦合 PPR、片段定位]
    Contract[CorpusBackend：统一 ID、段落、分页与错误契约]
    Fixture[FixtureBackend：七类边界样例]
    Bench[BenchBackend：LitSearch 全库 / DORIS 官方候选池]
    Live[LiveBackend：OpenAlex / arXiv / ar5iv]
    Cache[(SQLite：响应缓存、别名、固定结果快照)]
    Trace[JSONL 轨迹：节点、边、簇、截断、耗时与净荷]
    Eval[评测器：模块消融 / Agent 对照 / 人工核查]
    UI[只读 inspector：重放观察到的局部图]
    Host --> Ours
    Host --> Base
    Host --> Native
    Ours --> Alg
    Base --> Alg
    Base --> Contract
    Alg --> Contract
    Contract --> Fixture
    Contract --> Bench
    Contract --> Live
    Live --> Cache
    Ours --> Trace
    Base --> Trace
    Eval --> Trace
    Trace --> UI
```

依赖由外向内：服务层调用算法与后端契约；算法依赖契约，不依赖 MCP、宿主 LLM、UI 或某个特定后端实现。后端不导入算法。B1 仅复用普通片段定位路径，不启用图算法。

## 2. 包布局与职责

Python 包使用 `src/scholar_dm_mcp/`，避免把通用名称 `src` 当作导入包。它只是对执行方案目录的包装调整，六个方法和 A/B 职责保持一致。

- `contracts.py`：共同维护唯一的数据类型与后端 Protocol；改动需先更新文档，再同步双方调用点。
- `backends/fixture_backend.py`：共同完成最早联调底座，构造数据必须明确标记。
- `backends/bench_backend.py`（A）：基准加载、同空间混合检索、引文倒排、S2ORC 段落规范化；DORIS 查询候选池由运行上下文绑定。
- `backends/live_backend.py`（A）：在线取数、ID 解析、别名登记、正文清洗／回退、SQLite 缓存、重试、分页与截断记录。
- `algorithms/coupling_ppr.py`（A）：扩图、度惩罚、单种子传播、多种子聚合、输出筛选。
- `algorithms/search_cluster.py`（B）：多查询融合、复核去重、建图分簇、标签与两种结果视图。
- `algorithms/section_locator.py`（B）：接收干净段落，做 BM25、可选章节权重、片段去重和三态封装。
- `servers/`（B）：工具注册、参数验证、依赖注入、统一错误包装与 trace；正式服务只暴露三个工具。
- `trace_logger.py`：共同确定格式；B 接服务，A 接模块观测；评测器读取同一格式。
- `cli.py`：配置加载与组件组装，不承载算法。
- `eval/`：A 主导确定性消融，B 主导 Agent 对照；人工核查双方共同完成。
- `inspector_ui/`（B）：只读轨迹，先显示时间线与节点／边增量；不成为算法和真实闭环的前置依赖。

## 3. 三条业务数据流

### 搜索与分簇

1. 宿主生成 `queries`；每个查询经同一后端检索，保留各通道排名。
2. 先进行 RRF，再按融合排名与相关性规则过滤，不直接比较不同来源的原始分。
3. 标题字符 4-shingle、64 维 MinHash、16×4 LSH 仅生成疑似重复对；复核真实 Jaccard（初始 0.80）、可靠标识与身份冲突。
4. 合并后保留已存在的主图 ID，登记 aliases；同一 arXiv 基础 ID 的修订文档保留各自版本来源，`Part I/II`、方法名数字不能轻率合并。
5. 以共享参考文献的 IDF 重叠与标题摘要 TF-IDF 相似度构建混合图；固定种子 Louvain，导电率只作诊断。
6. 输出排名前 6 的直达候选，加每簇 3 个 Lift 短语、2 个锚点和最多 `top_n_per_cluster` 条紧凑目录；保留剩余数量及展开说明，不默默丢弃簇。

### 文献耦合扩展

1. 解析种子，获取参考文献与施引者；外部参考节点即使缺正文也保留。
2. 过滤已知全局被引超过 10000 的通用基石，选择至多 15 篇参考文献反查施引并集；Live 不假定并集结果完整。
3. 引用边 `u → r` 表示 u 引用 r。耦合边连接共享参考文献的两篇论文；语义边是另一个类型，不能当作引文证据。
4. 共享基石 r 的贡献为 `1 / ln(e + degree(r))`；初版 degree 优先用已知全局被引数，缺失时用已观察局部度并标记。未知全局度不按零处理，也不据此执行高被引过滤。此约定需要在真实接入前用样例复核并固定到运行清单。
5. 各种子独立 PPR，配置中的 0.75 明确定义为**继续游走概率**，重启概率为 0.25；悬空节点回到对应种子的重启分布。
6. 聚合 `S(v) = (sum_s sqrt(pi_s(v)))^2`；同时保留普通 PPR 求和配置作消融。该分数表示多种子邻近性，不直接声称科学意义上的桥梁身份。
7. `seeds` 和 `exclude_ids` 仅从最终推荐输出移除，不能切断传播。稳定排序后做相关性／拐点筛选与分页，记录候选剩余量和排序快照。

### 条件证据定位

1. 后端唯一负责正文获取、HTML/S2ORC 解析、章节清洗与摘要回退，输出规范化 `SectionPassage`。
2. 定位器对每个论文／条件组合排序；共享实现通过开关启用 Method／Experiments 1.2、Related Work 0.6 的启发式权重。
3. 4-shingle 去重后保留 1～2 段原话，携带章节、规范化文本偏移、文档版本、来源范围和原文链接。
4. 返回匹配／全文未检出／仅摘要未检出三态。Related Work 片段提示前人工作归属；取得正文失败且没有摘要时是数据不可用错误，不伪装成“未检出”。

## 4. 状态与可复现性

三个工具均不要求模型传 `graph_id`。每次调用从显式参数和绑定的数据版本构建局部计算；多轮探索上下文由宿主维护。共享缓存与结果快照属于基础设施，不是一张自动复用的会话图。

服务／评测器自动注入 `session_id`、`run_id` 与数据快照。trace 累积的是“观察历史”；UI 合并历史节点显示生长轨迹，不能把这种回放称为服务端有状态自适应探索。

后端 `cursor` 是不透明续取标记，绑定请求与数据快照。工具 `offset` 必须切同一个固定排序结果：以规范化参数、算法配置与绑定数据版本定位缓存快照，快照缺失或失效时显式报告，不能在线重算后声称连续分页。首次 Live 响应缓存和截断边界同样进入清单。

## 5. 数据与交付边界

- 数据原件、索引、缓存、trace 与大文件放本地忽略目录；来源、版本、校验值和复现说明入库。
- 参考答案、候选相关性、方面标签与人工审计结论只供评测器读取，不进入 Agent 可调用的后端。DORIS 候选成员范围可由运行器注入，标签保持隔离。
- 固定查询编码器、文档编码器、模型 revision、预处理与索引版本。默认模型名称沿用方案，尚未下载验证；不能混用 DORIS 自带异空间向量和新查询向量。
- 冷缓存、热缓存、离线回放与真实在线延迟分别记录；离线可复现不等于在线性能已验证。
- 不预先引入图数据库、复杂前端或工具内部 LLM。Acemap、概念图谱、自动社区合并／剥离和额外任务均在首版验证后再决定。
