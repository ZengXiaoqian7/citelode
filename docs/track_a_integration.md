# Track A 接入契约与待办方案

更新：2026-11-23。当前依据为 `src/contracts.py`、`src/trace_logger.py` 及本地已取得的 `citelode/track-b` 提交 `9b37eff`。本轮完成下述第 1、2 项；第 3、4 项只登记方案，不修改对应实现或配置。

## 1. 共享契约：同步、单一包路径

包根统一为 `src.*`，所有实际后端必须继承 `src.contracts.CorpusBackend`，实现以下六个同步方法。旧归档不作为开发依据。

```python
search_papers(query, limit=50, date_to=None) -> PagedResult[PaperNode]
resolve_papers(identifiers) -> Dict[str, PaperNode]
get_papers_batch(paper_ids) -> Dict[str, PaperNode]
get_citing_papers(paper_ids, limit=100, date_to=None) -> PagedResult[PaperNode]
get_paper_passages(paper_id) -> PagedResult[SectionPassage]
register_alias_merge(canonical_id, merged_node: PaperNode) -> None
```

- 两个字典接口以**原始输入为键**，值中的 `PaperNode.paper_id` 为主图 canonical ID。未知 ID 可省略；下载／解析故障不得默默伪装为“论文不存在”，错误处理按第 3 项对齐。
- 引文保存在 `PaperNode.references`，不是另一套字段名。外部参考文献 ID 不能因缺正文而从引用列表删除。
- 合并传入完整 `merged_node`，后端保存合并后的别名、引文及 URL。不得返回新造的工作 ID；文档版本的来源信息由后端缓存记录，当前节点模型没有独立的 SourceRecord 字段。
- 正文接口返回带元信息的 PagedResult；Track B 读取其中 `.items`，后端唯一负责 HTML／S2ORC 清洗及摘要回退。
- `fetched_count` 是当前返回条目数，`total_estimate=None` 表示未知。截断必须说明范围，不能将联合施引结果的前几页称为完整引用图。
- 当前方法没有 cursor 入参；`next_cursor` 是保留字段，尚无通用续取调用约定。首版后端可在内部取到 limit 并报告截断。若需要外部续取，先共同扩展接口与 Fixture 测试，不由 A 私改签名。

`SectionPassage.char_offset` 以规范化文档的 Unicode 字符为单位；Track A 的真实解析应固定文本顺序与版本并验证切片。现有构造 Fixture 不等于真实文档偏移真值。

## 2. 动态挂载：后端构造与耦合结果

Track B 的 `src/servers/_runtime.py` 与 `ours_mcp.py` 尚在 `track-b` 分支，当前主干不含这些文件。以下约定与该分支实际适配器兼容。

### 后端类

- `src.backends.live_backend.LiveBackend(CorpusBackend)`：建议构造器接受可选 `cache_path` 和 `mailto`，并可额外接受可选 `api_key`。除合理默认值外，不新增工厂无法提供的必需参数。
- `src.backends.bench_backend.BenchBackend(CorpusBackend)`：接受 `dataset="litsearch"`、`data_dir`，DORIS 确定性评测可额外传入 `query_id` 绑定官方候选池。不能在缺少池范围时默认做全库负例评测。
- 当前工厂按构造签名筛选参数：Live 传入 `cache_path`／`db_path` 与 `mailto`；Bench 传入 `dataset`／`mode` 与 `data_dir`。按推荐参数命名即可接入，不必同时接收两个路径别名。
- 环境变量、API key 和 TOML 的统一读取属于第 4 项，尚未实现。本轮没有添加加载器或改变既有环境变量行为。

### 耦合模块

正式算法未来放在 `src/algorithms/coupling_ppr.py`，导出以下同步函数；本轮没有创建假算法占位。

```python
def expand_by_coupling(
    backend: CorpusBackend,
    seeds: Sequence[str],
    exclude_ids: Optional[Sequence[str]] = None,
    limit: int = 12,
    offset: int = 0,
) -> CouplingExpansionResult:
    ...
```

结果类型已放入 [`src/algorithms/coupling_contracts.py`](../src/algorithms/coupling_contracts.py)：

- `formatted_text`：实际交给宿主的可读文本，空推荐也要说明结果。
- `items`：`CouplingCandidate(node, score, shared_reference_ids)`，为确定性评测保留结构化候选及分数；不能只输出排版文本。
- `truncated`／`truncation_notes`：上游观察范围未取尽及其原因。
- `trace_nodes`／`trace_edges`：使用当前 `TraceNodeSnapshot`／`TraceEdgeSnapshot`，供日志与 UI 消费。
- `offset`／`limit`／`remaining_count`：推荐视图分页；已知剩余推荐数与上游截断分别报告。
- `ranking_snapshot_id`：固定排序结果的标识；offset 大于零必须携带。这里只验证标识存在，不代表排名缓存已经实现。

应直接返回结果对象。`.to_dict()` 仅供评测导出，不传给现有 MCP 适配器：该适配器不解析普通字典，返回字符串则无法携带图与截断元信息。算法不能反向导入服务器的私有 fallback；fallback 只作联调参照。

### 挂载验收

[`tests/test_track_a_integration.py`](../tests/test_track_a_integration.py) 验证字典键、同步方法、结构化结果及元信息；在 Track B 模块可用时，额外调用真实工厂和适配器，通过受控探针验证动态发现、参数传递、trace 与禁用 fallback。真实 A 算法出现后，再自动启用真实算法挂载测试。

主干未合入 B 时，这些 B 专属测试会明确跳过。可以在隔离临时目录叠加 B 快照与本轮接入文件验证，不能把跳过或探针通过写成真实 Live／PPR 已完成。

## 3. 待处理：完全缺文本不是“仅摘要未匹配”

**现状**：主干 Fixture 已用空 PagedResult 与 `source_note="no_text_available"` 表示无文本；B 的定位器却将空段落报告为 `abstract_only_no_match`。问题在 B 的结果解释，同时约束 A 后端必须怎样报告缺失，因此不只涉及一个分支。

本轮不改此行为。后续操作方案：

1. **Track B — `src/algorithms/section_locator.py`**：在 BM25 前区分“有正文／只有摘要／完全无文本”。完全无文本单独进入不可用列表，记录 paper_id 和原因；不生成任何证据未匹配结果。保留现有三个 EvidenceStatus 只描述已获取文本的检索，不增加“事实不满足”的状态。
2. **Track B — `src/servers/ours_mcp.py`、`baseline_mcp.py`**：在文本输出和 trace 中传递不可用项及数量；普通 BM25 和 Ours 共用同一规则。异常不能伪装为空的成功回答，有效论文仍可返回结果。
3. **Track B — `eval/run_agentic.py`**：分别记录执行完成、文本可用范围、实际核验论文数和错误。不能仅凭三条调用日志或原 verify_pool 就声称全部候选已被核验。
4. **Track A — 未来的 `live_backend.py`、`bench_backend.py`**：取得正文则 fulltext；有摘要则 abstract_fallback；二者皆无则明确 no_text_available。请求／解析失败保留原因并按约定报错，不伪造摘要或成功未命中。缓存也须保留这些状态。
5. **测试**：B 更新 `test_section_locator.py`、`test_mcp_servers.py`、`test_agentic_and_ui.py`；A 新增相应后端测试。至少覆盖有摘要未命中、完全无文本、网络失败、混合可用批次和普通／加权定位一致性。

无需为此恢复另一套包或改成异步接口。主干 Fixture 的 no_text_available 表达可继续使用；若最终决定添加共享错误／可用性字段，先以共同契约 PR 合入 main，再由 A/B 同步。

**分支顺序**：B 修正消费者 → PR 至 main → A 同步并按约定实现生产者；A 可先按已约定的数据形状开发，正式 Live 验收前必须集成 B 的修正。当前不修改其他分支或代为合并。

## 4. 待处理：配置职责、名称及加载顺序

**现状与问题**：

- `configs/default.toml` 是运行参数模板；`configs/evaluation.toml` 是实验设计模板。二者职责不同，保留有价值；但现在都没有加载器，不会自动覆盖 Python 默认值。
- `evaluation.toml` 中 B1 工具名为 `plain_bm25_snippets`，B 注册的实际名称是 `plain_bm25`。工具清单重复维护容易漂移。
- `.env.example` 的 `SCHOLAR_CONFIG`、`OPENALEX_CONTACT_EMAIL` 与 B 工厂使用的 CITELODE 变量不一致；保存 `.env` 本身也不意味着已加载。
- default 中的 `snapshot_policy`、`require_ranking_snapshot_for_offset`、`unknown_token_count` 等描述尚未实现的能力；例如当前 logger 不会因该 TOML 而把未知 Token 写成 null。
- `model_revision="UNVERIFIED"` 只能是待核验占位，不能作为可复现实验的模型版本。
- 全局 `evidence.section_weighting=true` 与实验组开关属于不同层次；未来若加载顺序不明确，可能把 B1 或 NoSecWeight 错配为加权组。

本轮保留两份 TOML 与 `.env.example` 原内容。建议后续按以下单一方案整改：

1. **共享配置 PR，进入 main**：更新这两份 TOML、`.env.example`，新增 `configs/README.md`，统一职责与状态。default 只保留实际可用的运行参数，未实现开关移到计划文档；evaluation 保留题集、组别和消融，不再手写重复工具清单，工具名从服务注册表验证／生成。
2. **统一变量**：沿用现有 `CITELODE_BACKEND`、`CITELODE_SQLITE_PATH`、`CITELODE_OPENALEX_MAILTO`、`CITELODE_DATA_DIR`；API key 使用 `OPENALEX_API_KEY`，只从明确的密钥输入读取，不放 TOML。旧名称如需兼容，仅在一个加载入口处理别名。
3. **共享加载入口**：需要真正启用 TOML 时新增 `src/config.py`，修改 `pyproject.toml` 以保持 Python 3.10 支持（tomllib 仅 3.11+，3.10 使用条件依赖 tomli）。统一顺序为 Python 默认值 < TOML < 环境变量 < 显式 CLI。受控实验组的固定约束最后校验，冲突报错，不能静默改变组名含义。是否读取 `.env` 要明确实现和测试，不能靠文件存在推定。
4. **Track B**：`src/servers/_runtime.py` 接收解析后的设置，`ours_mcp.py`、`baseline_mcp.py`、`eval/run_agentic.py` 使用同一入口和组约束；同步 CLI 与注册工具名。
5. **Track A**：未来四个核心文件使用显式参数／同一解析结果，避免各自重新读 TOML 或 `.env`；Bench 将编码器 revision、预处理、维度及 DORIS query_id 写入数据／运行清单。
6. **测试**：新增共享 `tests/test_config.py` 检查优先级、未知参数、实验组冲突、密钥缺失及旧变量兼容；A/B 分别验证实际参数传至后端／算法。

**分支影响**：模板与共享加载器属于 main 的公共变更；工厂、MCP 和 Agent 评测改在 B；后端与确定性评测接入改在 A。共同配置 PR 先进入 main，再让两条线同步。它不是只存在于 track-b 的问题。

## 5. 当前边界

第 1、2 项不修改既有六方法、证据枚举、Fixture 或 trace 序列化实现。第 3、4 项本轮只有方案，仍是 Live 联调／配置启用前的待办。日志当前规范见 [`logs/README.md`](../logs/README.md)，后续状态维护在 [`docs/plan.md`](plan.md)。
