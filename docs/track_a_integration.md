# Track A 接入契约与待办方案

更新：2026-11-24。共享基线为 PR #1 的 047443e，运行依据为 `src/contracts.py`、`src/trace_logger.py`，B 接入快照为 cbbc53e。A 已实现耦合、Live、本地 BenchBackend 与确定性入口；联合后端修复已同步至 9623cb5。真实基准准备及正式质量评测尚未完成；Live 修复版第五题受限流影响，用户已要求暂缓补验。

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

- LiveBackend 已实现六方法，构造器接受可选 cache_path、mailto、api_key，无新增必填参数；来源与缓存约定见 [live_backend.md](live_backend.md)。
- BenchBackend 已实现，接受 dataset="litsearch"、data_dir；DORIS 必须显式传 query_id，缺少池范围时拒绝构造。可选 query_encoder／alias_cache_path 负责获准编码器注入与隔离合并缓存；默认不运行模型。数据包、同空间校验和来源约定见 [bench_backend.md](bench_backend.md)。
- 当前工厂按构造签名筛选参数：Live 传入 `cache_path`／`db_path` 与 `mailto`；Bench 传入 `dataset`／`mode` 与 `data_dir`。按推荐参数命名即可接入，不必同时接收两个路径别名。
- 环境变量、API key 和 TOML 的统一读取已放入 `src/config.py`；调用 `RuntimeSettings.backend_kwargs()` 得到显式构造参数。B 的 cbbc53e 工厂支持 create_backend(settings=settings)，不再二次读取环境覆盖；A 可直接构造 LiveBackend(**settings.backend_kwargs())。DORIS 的 query_id 仍由逐题调用方传入。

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

## 3. 文本可用性：A 已实现，B 快照已对齐

Fixture 使用空 PagedResult 与 source_note=no_text_available 表示无文本。B 的 cbbc53e 已将此类论文放入 unavailable_papers，不再生成摘要未匹配结论；普通／加权服务与运行器分别统计可用文本、真实核验与错误。该实现尚未合入当前 A 分支。

- B 定位器／服务：全文、摘要、无文本和单篇错误分开处理；三个 EvidenceStatus 只描述已获取文本中的检索。混合批次保留可用结果，全批请求失败仍抛错。
- B 运行器：执行完成、文本可用范围和真实核验论文数分别记录；三条日志不等于所有候选已核验。
- A LiveBackend：已实现 fulltext／abstract_fallback／no_text_available。只有明确不支持或 404／410 才可回退；其他来源也未成功时，超时、认证／服务或解析错误不能伪装为空结果。
- A BenchBackend：已实现全文／摘要／无文本区分，损坏正文明确报错；缺失段落不转成条件不成立，评测标签与工具可见数据隔离。
- 验收：A 模拟来源测试和真实工厂／三工具链路已验证；真实多题数据与混合失败仍独立验收。六方法与三态枚举保持，新增未知度数字段需共同评审。

## 4. 公共配置与已接入消费者

规范见 [`configs/README.md`](../configs/README.md)。两份 TOML 保留运行参数／实验协议的不同职责，schema_version 升为 0.2；default 移除尚未生效的算法参数、快照和计量开关，保留的目标值已移到配置说明。evaluation 不再重复工具清单或组定义，实际工具名由服务注册表读取，B1 对应 plain_bm25。

[`src/config.py`](../src/config.py) 提供 load_settings/load_evaluation、后端参数转换、组约束和校验 CLI；顺序为 Python 默认值 < TOML < 环境变量 < 显式 CLI。未显式指定章节权重时由组填入，显式最终值与组冲突则报错。`.env` 不自动加载；新 CITELODE 命名为准，旧名称仅在公共入口兼容，冲突报错。API key 不写入 TOML 或导出清单。Python 3.10 通过条件 tomli 依赖兼容。

已新增 tests/test_config.py，检查覆盖顺序、路径、未知字段／类型、组冲突、题集范围、密钥缺失、旧变量兼容、实际 Fixture 构造，以及 B 可用时的真实服务组／注册工具名。

后续分工：

1. **共享基线**：公共配置、结果契约与测试已随 PR #1 合入 main；A/B 在此基础上接入各自消费者。
2. **B**：cbbc53e 已将工厂、两套 MCP CLI 和运行器接入公共设置及组约束；当前联合测试覆盖设置 → 实际 Live 工厂 → 三工具链路，正式运行固定其代码版本。
3. **A — 四个实现文件**：后端显式接收 backend_kwargs；确定性入口加载设置并逐题传 query_id；耦合新增可调项须同时扩展公共 schema 和测试。Bench 另记模型 revision、预处理及维度，不恢复未经核验的 revision 占位。
4. **联合验收**：在 integration/ab 检查两条线接入后的真实行为；A/B 功能各自完成后再合入 main。

A 四个目标模块的本地实现已完成，真实基准准备与正式质量实验仍待推进。[确定性入口说明](deterministic_evaluation.md)记录五种扩图变体、条件挂载 B 章节／组织模块、标签隔离与失败分母。当前 A 的三个 B 评测检查因模块未合入而跳过；固定 B 源码只读内存加载后已验证真实消费者，不代表实际数据收益。

## 5. 当前边界

既有六方法、证据枚举、Fixture 和 trace 序列化保持兼容。Live 同版五题完整验收仍暂缓，未收录论文的未知度数表示需共同设计；Bench 当前要求另行补全真实全局度数，不私改共享模型。日志规范见 [`logs/README.md`](../logs/README.md)，状态维护在 [`docs/plan.md`](plan.md)。
