# CiteLode 系统架构与模块规范

更新：2026-11-27。开发与集成在 CiteLode 仓库进行，包根为 `src.*`。主线代码完整集成数据底座、确定性图/文本挖掘算法、MCP 服务端、多级评测套件与离线可视化面板。

## 一、权威依据索引

- **同步运行契约**：[`src/contracts.py`](../src/contracts.py)
- **轨迹序列化规范**：[`src/trace_logger.py`](../src/trace_logger.py) 与 [`logs/README.md`](../logs/README.md)
- **跨模块接入契约**：[`docs/track_a_integration.md`](track_a_integration.md)
- **里程碑与完成状态**：[`docs/plan.md`](plan.md)
- **评测设计与真实实验结果**：[`docs/evaluation.md`](evaluation.md) 与 [`docs/experimental_results.md`](experimental_results.md)

早期归档不作为开发依据；已删除的执行方案副本、来源清单与历史讨论不再是文档依赖。以代码签名、本文及接入文档共同维护当前基线，出现不一致时先核对实际调用方并更新文档。

共享契约与配置通过 PR #1（`047443e`）先行冻结后，双线开发（Track A 数据底座／耦合算法／基准准备与 Track B 搜索分簇／跨节定位／MCP 服务／快照评测／可视化面板）已在 `release/v1` 完成全量汇流集成（PR #2，`614a57d`）：

1. **v1 正式实证评测主线（防泄漏冻结快照闭环）**：基于真实 OpenAlex + arXiv `citelode-html-v2` 语料与只读 `SnapshotBackend`，已完成空白缓存冷启动实测、E1 参考文献补全与选种离线消融、E2 结构感知原话定位物理隔离盲评，以及 E3 宿主 Claude Code 三臂受控端到端对照，完整协议与结果汇总见 [`experimental_results.md`](experimental_results.md)。
2. **官方基准（LitSearch）大规模离线数据工程与跨源审计管线**：围绕 [`BenchBackend`](bench_backend.md) 与 [`eval/run_deterministic.py`](deterministic_evaluation.md) 完成了固定版本 LitSearch（64,183 篇／597 题）的[原始清点](litsearch_preparation.md)、[图元数据补全框架](litsearch_metadata.md)、[OpenAlex 精确身份映射](openalex_metadata.md)与[旧 MAG／arXiv 来源核验](openalex_locations.md)、[ACL 官方归档标题匹配](acl_title_matching.md)（6,689 条）、[S2ORC 标题恢复](s2orc_title_recovery.md)（39 条）、[外部来源补丁](source_overlays.md)（补齐最后 7 个标题与 1 篇同版本 HTML 正文替代）、[全量正文检查与单份导出](litsearch_documents.md)（64,161 篇 `fulltext`／22 篇 `empty_body`／0 错误）以及[显式全视图与 DBLP 计数补全](count_enrichment.md)（有效全局被引计数 53,176，剩余 11,007 个未知保持 `null` 不伪造填零；预计算稠密向量与 DORIS 数据包留作后续官方基准扩展）。

## 二、分层与职责

```mermaid
flowchart TD
    Host["宿主智能体：任务拆解、工具编排与综合推理"] --> Ours["CiteLode 三个无状态 MCP 工具"]
    Host --> Base["受控对照基线 B0 / B1 MCP"]
    Host --> Native["宿主原生深读：按 paper_url 精读关键单篇"]
    Ours --> Algorithms["确定性图与文本挖掘算法层"]
    Base --> Algorithms
    Algorithms --> Backend["同步 CorpusBackend 抽象层"]
    Base --> Backend
    Backend --> Live["LiveBackend：OpenAlex / arXiv / HTML v2 与缓存"]
    Backend --> Snapshot["SnapshotBackend：防泄漏只读冻结 SQLite 切片"]
    Backend --> Bench["BenchBackend：固定语料与 DORIS 候选池隔离"]
    Backend --> Fixture["FixtureBackend：7 类边界离线测试桩"]
    Ours --> Trace["JSONL 调用轨迹与局部图增量"]
    Base --> Trace
    Trace --> Inspector["inspector_ui：离线图生长回放与多臂对比"]
    Eval["离线模块消融 / 盲评 / 宿主三臂评测"] --> Algorithms
    Eval --> Ours
    Eval --> Base
```

后端唯一负责元数据解析、HTML/S2ORC 正文清洗与摘要回退；算法层只依赖共享数据模型与 `CorpusBackend`，不反向耦合 MCP 服务器。三个 MCP 工具保持无状态（无需宿主维护 `graph_id`），由宿主自主控制探索路径，后端负责透明缓存与别名连续性。

## 三、六方法同步契约（`CorpusBackend`）

所有后端（`LiveBackend`、`SnapshotBackend`、`BenchBackend`、`FixtureBackend`）统一实现以下六个同步方法：

```python
search_papers(query, limit=50, date_to=None) -> PagedResult[PaperNode]
resolve_papers(identifiers) -> Dict[str, PaperNode]
get_papers_batch(paper_ids) -> Dict[str, PaperNode]
get_citing_papers(paper_ids, limit=100, date_to=None) -> PagedResult[PaperNode]
get_paper_passages(paper_id) -> PagedResult[SectionPassage]
register_alias_merge(canonical_id, merged_node: PaperNode) -> None
```

1. **身份与同源合并**：主图 ID 采用 `oa:`、`s2:`、`arxiv:`、`doris:` 命名空间；`resolve_papers` 与 `get_papers_batch` 以原始输入为字典键，值为归并后的 canonical `PaperNode`；`Part I/II` 等独立工作严格区分，同源预印本与正刊合并后保留全部别名、引文与链接。
2. **段落与层级路径**：`get_paper_passages` 返回 `PagedResult[SectionPassage]`，正文规范化版本 `citelode-html-v2` 保留完整 HTML 章节祖先路径（例如 `4 Experiments > 4.1 Baselines`）与精确 Unicode `char_offset`；无全文但有摘要时标记 `abstract_fallback`，完全无文本时单独归入不可用列表而非伪装为检索未命中。
3. **截断与进程内分页快照**：上游分页截断通过 `PagedResult.truncated` 与 `source_note` 显式披露；`expand_by_coupling` 维护进程内 TTL/LRU 固定排名快照，支持 `offset` 续页而不重复发起网络请求。

## 四、三个无状态工具与核心算法

### 1. `search_and_cluster`（[`src/algorithms/search_cluster.py`](../src/algorithms/search_cluster.py)）
- 多查询 RRF 融合后，经 MinHash-LSH 生成候选对并做精确 Jaccard 与版本号/罗马数字后缀复核，安全消除多源重复。
- 在引文重叠与文本混合相似度图上运行固定种子 Louvain 社区发现（`min_cluster_size=3`），计算簇导电率诊断值与 Lift 区分短语。
- 每篇论文去重输出一次（附紧凑 `arxiv:`/`doi:` 标识），展示每簇相关性/中心性双锚点及未分簇高相关长尾工作。

### 2. `expand_by_coupling`（[`src/algorithms/coupling_ppr.py`](../src/algorithms/coupling_ppr.py)）
- 选取种子参考文献中被引数 $\le 10,000$ 的低度基石（默认至多 10 篇，Live 模式下跳过零被引死胡同），逐基石独立查询施引者，防止万引综述挤占采样窗口。
- 在观测子图上构建对称传播图：每条引用按全局被引数施加度惩罚 $w(r)=1/\ln(e+d(r))$，对超过 `hub_ref_max_candidates=150` 的局部高频共引枢纽剪枝，并对直接引用边与文献耦合边统一施加 **Salton 余弦归一化**（除以 $\sqrt{|R(u)|\cdot|R(v)|}$）。
- 对每个种子独立求解带重启概率 $1-c=0.25$ 的个性化 PageRank，经 $(\sum_s \sqrt{\pi_s(v)})^2$ 聚合平衡多源共识并对综述标题施加温和降权（`0.5`）。默认按纯分数排序（`min_coupling_share=0.0`），显式标记无直接引用关系的 `coupling_only` 候选及共享基石标题，支持 `relation_filter="coupling_only"`。

### 3. `locate_evidence`（[`src/algorithms/section_locator.py`](../src/algorithms/section_locator.py)）
- 对候选段落切分完整句窗口，执行标准 Okapi BM25 打分与 4-shingle 近重复过滤。
- **零启发式语义硬编码**：不内置章节加权乘数或规则式支持/否定裁决；`Ours` 模式完整输出后端提供的层级章节路径（如 `5 Experiments > 5.1 Baselines`），并在第二条片段得分不低于首条 40% 时优先跨不同顶层大节取样，将语义支持与本文/前人归属判断连同真实语境一并交还宿主智能体。

## 五、共享配置与双口径记账

- [`configs/default.toml`](../configs/default.toml) 管理运行期参数，[`configs/evaluation.toml`](../configs/evaluation.toml) 管理受控实验组协议，统一由 [`src/config.py`](../src/config.py) 解析校验（优先级：默认值 < TOML < 环境变量 < 显式 CLI；不自动加载 `.env`，密钥绝不写入清单）。
- 工具返回净荷（`tiktoken:cl100k_base`）与宿主真实 API 对话消耗（`provider_api_usage`）严格分离记账，完整实验结果见 [`docs/experimental_results.md`](experimental_results.md)。
