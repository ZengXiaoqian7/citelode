# 接口契约早期设计草案（归档）

> **重要对齐声明（Single Source of Truth）**：本文为 Milestone 0 早期演进草案归档（留存供期末《AI 使用说明报告》参考）。项目**实际冻结的权威运行契约与方法签名统一以 [`src/contracts.py`](../src/contracts.py)、[`src/trace_logger.py`](../src/trace_logger.py)、[`src/backends/fixture_backend.py`](../src/backends/fixture_backend.py) 与 [`docs/ARCHITECTURE_AND_PLAN.md`](ARCHITECTURE_AND_PLAN.md) 为准**（包根路径为 `src.*`，不再使用 `src/scholar_dm_mcp/`）。

## 1. 标识与合并

规范 `paper_id` 命名空间：`oa:W...`、`s2:...`、`arxiv:...`、`doris:...`。`s2` 标识是语料提供的稳定主键，不把行号冒充外部 ID；Fixture 中的构造主键也必须显式标记为构造来源。

- 保留已存在、后端能解析的主图 ID，绝不生成 `merged:...` 或随机虚拟工作 ID。
- Live 优先保留已有 OpenAlex 主图身份；Bench 保留其固定语料主键。某一运行中已经选定的 canonical ID 不因展示标题改变而漂移。
- aliases 可以含其他规范 ID 与规范化 DOI 等解析线索；DOI 本轮不新增为主图命名空间。
- 可靠 DOI、同一 arXiv 基础 ID等身份依据优先于标题近似。arXiv `v1/v2` 是文档修订版本；保留在 `SourceRecord.document_version` 中，不误用作独立续作的排除条件。
- 只有标题近似时，LSH 同桶不是合并证据；必须精确复核 Jaccard、数字／Part 后缀及可用作者／年份。身份冲突保留为未合并候选，记录原因。
- 合并操作调用 `register_alias_merge(canonical_id, aliases)`，幂等登记所有别名，原有别名也继续可解析；若别名已指向冲突身份，显式报 `ALIAS_CONFLICT`，禁止静默覆盖或形成环。
- `paper_url`、`code_urls`、来源记录、文档版本和证据来源随合并保留；检索实体合并不表示所有版本正文相同。

## 2. 核心数据

`PaperNode` 的必需字段是 `paper_id`。标题、摘要、年份和被引数未知时为 `None`，不把缺摘要当空摘要、不把未知被引数当零。外部引用可为 `is_external=True` 的元数据不完整节点。`referenced_ids=[]` 且 `references_complete=None` 不能解释为该文没有参考文献。

`SourceRecord.record_id` 在数据快照内稳定；证据通过它定位到来源身份与文档版本。构造样例的 `source` 必须为 `fixture_synthetic`，真实采样使用实际来源并附采集记录。

`SectionPassage` 包含 passage ID、章节、文本、`char_offset`、`source_scope` 与来源记录 ID。偏移使用 Python `str` 的 Unicode 字符计数，0 起点；全文段落按原始顺序用单个换行连接成版本固定的规范化文本。片段使用 `[char_start, char_end)`，必须可从对应规范化文本精确切出原话，不指向 HTML 字节或 PDF 坐标。

`GraphEdge` 显式区分 `citation`、`coupling`、`semantic`。引用是有向 `citing → cited`；耦合和语义边逻辑上无向，序列化时端点按 ID 排序去重。耦合边 `supporting_ids` 保存共享参考文献 ID，`degree_source` 说明度数来源；详细逐基石贡献由运行产物补充。权重不能为负或非有限值。

## 3. 六个后端方法

统一使用异步接口，便于将在线 IO 与未来批处理组装；确定性离线实现遵守同一签名，不在调用时获取标注答案。

```python
async def search_papers(query: str, *, limit: int = 20, cursor: str | None = None) -> PagedResult[PaperNode]
async def resolve_papers(identifiers: Sequence[str], *, limit: int = 100, cursor: str | None = None) -> PagedResult[PaperResolution]
async def get_papers_batch(paper_ids: Sequence[str], *, limit: int = 100, cursor: str | None = None) -> PagedResult[PaperNode]
async def get_citing_papers(paper_ids: Sequence[str], *, limit: int = 100, cursor: str | None = None) -> PagedResult[PaperNode]
async def get_paper_passages(paper_id: str) -> list[SectionPassage]
async def register_alias_merge(canonical_id: str, aliases: Sequence[str]) -> None
```

- `search_papers`：一个查询的一页结果，保留排名顺序。多源检索的通道观测由后端／trace 记录，融合使用排名而非混比分值。
- `resolve_papers`：接受规范 ID、DOI、arXiv ID或相应 URL，逐输入返回 `resolved / not_found / ambiguous`，保留原输入；不把模糊结果随意定为首篇。分页按输入序列推进。
- `get_papers_batch`：规范化别名后按首次出现顺序返回可用节点，找不到的 ID 放入 issues，不能默默丢失；分页针对去重后的请求序列。
- `get_citing_papers`：返回所给论文的**施引者并集**，同页内去重。引用方向不能颠倒；联合查询前几页不代表每个种子的完整倒排。
- `get_paper_passages`：只返回一种来源范围的有序段落：正文成功则 `fulltext`，否则尝试 `abstract_fallback`。有正文也不保证完整覆盖所有附录；下载／解析完整性写入来源清单。正文和摘要均不可用时报告结构化 `TEXT_UNAVAILABLE`，不返回可被误解释为空正文的成功结果。
- `register_alias_merge`：仅登记已确认身份，canonical 必须可解析，执行幂等且冲突显式失败。

候选池范围、数据快照与缓存策略由后端工厂／运行器注入，不扩展为模型手动维护的图会话参数。

## 4. 分页、截断与错误

所有集合查询使用 `PagedResult`：

- `fetched_count == len(items)`，只统计本页实际发出的规范结果；原始响应数量另记后端观测，不混入此字段。
- `total_estimate=None` 表示未知；非空时必须不小于已知实际返回数，并注明是估计。
- `truncated=True` 表示当前请求范围未完整取尽，包括还有后页、服务端上限、配额或中途失败。无续取能力时也可能为 True。
- `next_cursor` 是绑定查询、顺序、后端与快照的不透明标记；有 cursor 时必须 `truncated=True`。True 不保证一定存在 cursor。
- Live／Bench／Fixture 的 `snapshot_id` 明示当前观察版本；Bench 仅能声称当前语料或池内完整，不能声称现实世界完整。
- 部分成功可用 items 加 `BackendIssue`；未知身份、超时、限流、解析失败与失效游标各有错误码。整体不可执行时由服务层包装为工具错误，不伪造空的成功答案。

建议错误码草案：`INVALID_ARGUMENT`、`PAPER_NOT_FOUND`、`AMBIGUOUS_ID`、`ALIAS_CONFLICT`、`TEXT_UNAVAILABLE`、`SOURCE_TIMEOUT`、`SOURCE_RATE_LIMITED`、`SOURCE_PARSE_ERROR`、`CURSOR_INVALID`、`SNAPSHOT_EXPIRED`。运行时异常实现与映射在首批契约测试中落实。

## 5. 三个正式工具

```python
search_and_cluster(queries: list[str], top_n_per_cluster: int = 5)
expand_by_coupling(seeds: list[str], exclude_ids: list[str] | None = None, limit: int = 12, offset: int = 0)
locate_evidence(paper_ids: list[str], conditions: list[str])
```

使用 `None` 表示未提供排除项，避免可变默认列表。列表中的空白字符串、空种子、非正 limit 和负 offset 均在服务入口拒绝；重复 ID 可归一去重但需保留映射。配置决定合理批量范围并报告超限，不设置人为 Token 硬上限。

共同响应外层计划为 `schema_version`、`data`、`meta`、`issues`；meta 包括运行／数据版本、耗时和截断状态，错误不混进论文正文。工具数据区的最低字段约定：

- 搜索：`direct_hits`、`clusters`、`total_candidates`、`omitted_count`。簇含稳定簇标签、关键词、锚点、紧凑论文目录、导电率及未展示数量；各候选携带 `paper_id` 和可用 `paper_url`。
- 扩图：有序 `recommendations`（论文、排序分及共享基石依据）、`offset`、`limit`、`remaining_count`、`ranking_snapshot_id`；源数据截断与结果目录分页分别注明。
- 定位：每个成功取到文本的 `(paper_id, condition)` 恰有一个 `EvidenceResult`，失败组合放 issues，整批数量可核对。片段返回范围、版本和链接；读取失败与检索无匹配不能混淆。

这些外层响应的序列化模型留给下一轮与 MCP 实际注册一同验证，本轮不声称已生成可调用 JSON Schema。

### 无状态与 offset 稳定性的约定

运行器为每次独立任务绑定数据版本。扩图用“解析后的种子／排除项、后端与数据快照、算法配置版本”作为固定结果快照键，`offset`／`limit` 只切片，不触发新候选重算。快照内得分相同时按 `paper_id` 排序。

同一上下文继续翻页命中相同快照；数据刷新必须显式开始新运行／版本，旧快照失效报告错误。快照属于内容缓存，不保存宿主探索策略；无需 `graph_id`，也不能把 `ranking_snapshot_id` 宣称为可跨任意数据刷新复用的图状态。具体持久化和过期策略待 Fixture 分页测试后实现。

## 6. 证据三态

- `MATCH_FOUND`：至少一条可定位的候选原话；含完整来源，不代表已证明条件。`ranking_score` 只是排序分。
- `NO_MATCH_IN_FULLTEXT`：已检索本次获得的全文段落，未找到词项匹配，可能存在同义改写或正文覆盖不足。
- `ABSTRACT_ONLY_NO_MATCH`：只有摘要且未检出，不能据此推断正文不满足条件。

后两态 `snippets=[]`。`source_scope` 与状态必须相容。摘要找到匹配仍为 MATCH_FOUND，但明确标为摘要。Related Work 的 `is_related_work=True` 触发前人工作归属提示；不能靠章节权重自动完成归属判断。

## 7. 轨迹与运行上下文

`run_id` 由评测器为“题目 × 实验组 × 重复次数”分配；交互启动时由服务创建。`session_id` 在服务连接建立时生成或由运行器注入，同一会话保持不变；多个会话可以同属一次运行。两者均非模型必填工具参数。

`logs/trace_<session_id>.jsonl` 每行一个完成工具调用的 `TraceEvent`，包含成功、部分成功和失败。`sequence` 从 1 单调递增，由日志层统一分配；并发写入要序列化。ID 用安全文件名字符，禁止拼入任意用户路径。

记录节点／边观察、簇标签、每次后端分页、输入、输出净荷字符／Token、耗时与 issues；回放时按 ID 合并观察，保留来源时间，不声称是数据库完整图。

`tool_payload_chars` 是实际发给宿主的工具文本／JSON 字符数；Token 使用同一实际串和已记录的 tokenizer 统计，方法未知时为 `None`，绝不填 0 冒充实测。usage 与全对话累计成本由 Agent 运行器另存，不能从工具净荷推导。失败前完全未产生响应净荷时字符数可以为 0。
