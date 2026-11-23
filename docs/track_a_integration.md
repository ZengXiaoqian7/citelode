# Track A 接入契约与待办方案

更新：2026-11-23。共享基线为 PR #1 的 047443e，运行依据为 `src/contracts.py`、`src/trace_logger.py`，B 适配器依据为已取得的快照 9b37eff。公共配置层与 A 的耦合算法已完成；真实后端、缺文本消费者修正与 A/B 配置接入仍待推进。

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
- 环境变量、API key 和 TOML 的统一读取已放入 `src/config.py`；调用 `RuntimeSettings.backend_kwargs()` 得到显式构造参数。B 原工厂尚未采用该入口，后续须避免二次读取环境覆盖已解析设置。DORIS 的 query_id 仍由逐题调用方传入。

### 耦合模块

正式算法已放在 [`src/algorithms/coupling_ppr.py`](../src/algorithms/coupling_ppr.py)，导出以下同步函数：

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
- `ranking_snapshot_id`：固定排序结果的标识；offset 大于零必须携带。算法现已缓存完整排序，结果类型本身只验证标识存在。

应直接返回结果对象。`.to_dict()` 仅供评测导出，不传给现有 MCP 适配器：该适配器不解析普通字典，返回字符串则无法携带图与截断元信息。算法不能反向导入服务器的私有 fallback；fallback 只作联调参照。

### 已实现的算法与分页

- 默认取最多 15 个被引数不超过 10000 的种子参考文献，按被引数和 ID 排序，各自查询施引者，单次 limit=100；避免联合页把小领域新论文挤出。后台请求失败向上传递，不缓存成空成功结果。
- 在已观察论文集合上构建对称图：引用边贡献 `w(r)=1/ln(e+degree(r))`，耦合边贡献共享参考文献的 w 之和，两类贡献相加。trace 分别保留 cites 和 bib_coupling；shared_via 只示例一条参考 ID，结构化候选保留与种子的全部共享参考 ID。
- global degree 缺失时使用已观察局部入度下界并说明，真实零被引仍是零。未解析参考 ID 可参与耦合，不创建假论文节点。基石预算、API 截断与缺失度数均进入范围说明。
- 每个去重后的 canonical 种子单独做 PPR；重启与悬空质量返回该种子。无额外分数门槛，exclude_ids 只影响输出；后端已登记的别名用于统一排除，不自行做标题去重。
- 纯计算函数 build_coupling_graph / personalized_pagerank / aggregate_ppr_scores 可独立验证。CouplingExpander + CouplingOptions 接收显式消融参数，算法不重读配置文件或环境。
- 文本每个候选展示共享参考文献数量及最多三个示例；结构化候选保留完整共享集合，减少重复长清单，不裁剪图或更改分数。
- 默认快照 TTL 900 秒、LRU 最多 32 份，按同一后端实例、规范化输入集合与选项区分；limit 不参与键。第一页在快照有效期内复用排序，后续页直接切片且返回独立副本。更改种子／排除集合后必须从第一页开始。
- 缓存缺失、过期、被淘汰或换后端实例时，offset>0 抛 RankingSnapshotError。输入没有快照 ID，同参数客户端共享活动快照，不能独立校验旧客户端 ID；跨进程恢复和持久化仍未实现。

### 挂载验收

[`tests/test_track_a_integration.py`](../tests/test_track_a_integration.py) 验证字典键、同步方法、结构化结果及元信息；在 Track B 模块可用时，额外调用真实工厂和适配器，通过受控探针验证动态发现、参数传递、trace 与禁用 fallback。真实 A 算法出现后，再自动启用真实算法挂载测试。

主干未合入 B 时，四项 B 专属测试会明确跳过。隔离叠加 B 快照时，应验证真实 A 函数被发现并禁用 fallback；离线算法验收不等于真实 Live 或检索质量评测。

## 3. 待处理：完全缺文本不是“仅摘要未匹配”

**现状**：主干 Fixture 已用空 PagedResult 与 `source_note="no_text_available"` 表示无文本；B 的定位器却将空段落报告为 `abstract_only_no_match`。问题在 B 的结果解释，同时约束 A 后端必须怎样报告缺失，因此不只涉及一个分支。

本轮不改此行为。后续操作方案：

1. **Track B — `src/algorithms/section_locator.py`**：在 BM25 前区分“有正文／只有摘要／完全无文本”。完全无文本单独进入不可用列表，记录 paper_id 和原因；不生成任何证据未匹配结果。保留现有三个 EvidenceStatus 只描述已获取文本的检索，不增加“事实不满足”的状态。
2. **Track B — `src/servers/ours_mcp.py`、`baseline_mcp.py`**：在文本输出和 trace 中传递不可用项及数量；普通 BM25 和 Ours 共用同一规则。异常不能伪装为空的成功回答，有效论文仍可返回结果。
3. **Track B — `eval/run_agentic.py`**：分别记录执行完成、文本可用范围、实际核验论文数和错误。不能仅凭三条调用日志或原 verify_pool 就声称全部候选已被核验。
4. **Track A — 未来的 `live_backend.py`、`bench_backend.py`**：取得正文则 fulltext；有摘要则 abstract_fallback；二者皆无则明确 no_text_available。请求／解析失败保留原因并按约定报错，不伪造摘要或成功未命中。缓存也须保留这些状态。
5. **测试**：B 更新 `test_section_locator.py`、`test_mcp_servers.py`、`test_agentic_and_ui.py`；A 新增相应后端测试。至少覆盖有摘要未命中、完全无文本、网络失败、混合可用批次和普通／加权定位一致性。

无需为此恢复另一套包或改成异步接口。主干 Fixture 的 no_text_available 表达可继续使用；若最终决定添加共享错误／可用性字段，先以共同契约 PR 合入 main，再由 A/B 同步。

**分支顺序**：共享规则先随文档／契约 PR 进入 main → A/B 同步 → B 在 track-b 修消费者，A 在 track-a 实现生产者 → integration/ab 联合验收 → 功能完成后各自 PR main。当前主干没有 B 定位器／服务，因此无需为第 3 项提前将 B 整条功能线合入。若需新增公共字段，再单独提交共享 PR。当前不修改其他分支或代为合并。

## 4. 公共配置已完成，A/B 消费者待接入

规范见 [`configs/README.md`](../configs/README.md)。两份 TOML 保留运行参数／实验协议的不同职责，schema_version 升为 0.2；default 移除尚未生效的算法参数、快照和计量开关，保留的目标值已移到配置说明。evaluation 不再重复工具清单或组定义，实际工具名由服务注册表读取，B1 对应 plain_bm25。

[`src/config.py`](../src/config.py) 提供 load_settings/load_evaluation、后端参数转换、组约束和校验 CLI；顺序为 Python 默认值 < TOML < 环境变量 < 显式 CLI。未显式指定章节权重时由组填入，显式最终值与组冲突则报错。`.env` 不自动加载；新 CITELODE 命名为准，旧名称仅在公共入口兼容，冲突报错。API key 不写入 TOML 或导出清单。Python 3.10 通过条件 tomli 依赖兼容。

已新增 tests/test_config.py，检查覆盖顺序、路径、未知字段／类型、组冲突、题集范围、密钥缺失、旧变量兼容、实际 Fixture 构造，以及 B 可用时的真实服务组／注册工具名。

后续分工：

1. **共享基线**：公共配置、结果契约与测试已随 PR #1 合入 main；A/B 在此基础上接入各自消费者。
2. **B — `_runtime.py`、两套 MCP CLI、`run_agentic.py`**：采用同一解析结果，显式 CLI 未提供时使用 None，工厂收到设置后不再二次读环境；按 group.service_kwargs 创建服务，调用 group.tool_names 写入实际工具清单。补真正的 CLI→加载器→工厂／运行器参数传递测试。
3. **A — 四个实现文件**：后端显式接收 backend_kwargs；确定性入口加载设置并逐题传 query_id；耦合新增可调项须同时扩展公共 schema 和测试。Bench 另记模型 revision、预处理及维度，不恢复未经核验的 revision 占位。
4. **联合验收**：在 integration/ab 检查两条线接入后的真实行为；A/B 功能各自完成后再合入 main。

当前 B 原有工厂／CLI 尚未采用此入口，A 已实现耦合模块，其余三个文件仍待实现。公共加载器通过不等于消费者配置已生效，也不等于真实语料消融或实验已经执行。

## 5. 当前边界

既有六方法、证据枚举、Fixture 和 trace 序列化保持兼容。第 3 项消费者实现与第 4 项 A/B 配置接入仍是 Live／正式评测前的待办。日志规范见 [`logs/README.md`](../logs/README.md)，状态维护在 [`docs/plan.md`](plan.md)。
