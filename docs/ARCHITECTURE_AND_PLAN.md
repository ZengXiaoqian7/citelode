# CiteLode 系统架构与双线开发基线

更新：2026-11-27。开发与集成在 CiteLode 仓库进行，包根为 `src.*`。

## 一、当前依据与实际进度

- 后端运行契约：[`src/contracts.py`](../src/contracts.py)。
- 日志序列化：[`src/trace_logger.py`](../src/trace_logger.py) 和 [日志说明](../logs/README.md)。
- A/B 接入边界、耦合返回类型及待处理事项：[Track A 接入文档](track_a_integration.md)。
- 进度、分支状态、下一步验收：[计划与待办](plan.md)。
- 实验设计：[评测协议](evaluation.md)；课程依据：[课程要求](requirements.md)。

早期归档不作为开发依据；已删除的执行方案副本、来源清单与历史讨论不再是文档依赖。以代码签名、本文及接入文档共同维护当前基线，出现不一致时先核对实际调用方并更新文档。

共享契约与配置已通过 PR #1 合入 main，公共基线为 047443e。track-a 已实现耦合、Live、本地 BenchBackend 和确定性评测入口，联合后端修复已同步至 9623cb5；LitSearch 已完成清点、全部标题补齐和单份派生正文导出，正式数据包仍缺完整图元数据、许可确认、题集划分与模型向量，具体见 [数据准备](litsearch_preparation.md)。B 的 cbbc53e 已接入配置并分离缺文本项，其模块尚未合入当前 A 或 main。联合 Live 修复版完成前四题，第五题受 429 影响且当前暂停补验；未执行正式质量或 Agent 实验。

LitSearch 的 [图元数据获取与合并](litsearch_metadata.md)已实现，使用独立持久缓存并在离线阶段补空标题与真实计数，不改变六方法契约。S2AG 首批遇 429 后，按用户安排不再等待 key，转向 [OpenAlex 替代计数](openalex_metadata.md)。本地密钥文件已接入，实际覆盖与冲突范围统一见来源说明和 [计划](plan.md)；数据身份、引用与计数来源分别保留。

[S2ORC 标题恢复](s2orc_title_recovery.md)按原 CorpusID／定位／唯一标注补回 ACL 后剩余的 39 个标题，显式合并后仍有 32 个空标题。它不调用模型、改变原数据成员或代替计数／正文验收。

[正文检查与单份导出](litsearch_documents.md)复用后端规范化，流式校验全量 CorpusID／原始定位和 Unicode 偏移；默认 check 只写小型报告，显式 export 才写一份正文，不自动生成索引或调用模型。十进制字符串偏移按实际来源格式接纳，异常仍明确保留。

[外部来源补丁](source_overlays.md)对最后 7 个空标题核验原 ID；对 1 篇失败正文核验原 PDF 明确指定的 arXiv v2，再使用相同版本 HTML。补丁须显式传入，标题和计数分别保存来源；原始数据和严格后端不改写。全量正文导出通过；后续 [OpenAlex 查询范围与 DBLP 精确标识补全](count_enrichment.md)将有效计数提高至 53,176，仍有 11,007 个未知。新视图及派生来源使用独立缓存，冲突／多对一不自动放行。

[ACL 标题匹配](acl_title_matching.md)已从固定版本官方元数据生成 6,689 条小型标题补丁，原有空标题剩 71 条；7 篇相关答案空标题全部命中。补丁显式接入离线 merge，原始语料、标签和全局计数契约保持；正式打包仍待数据、许可、题集与向量齐备。

## 二、分层与职责

```mermaid
flowchart TD
    Host[宿主智能体：任务拆解与解释] --> Ours[三个无状态 MCP 工具]
    Host --> Base[B0 / B1 基线 MCP]
    Host --> Native[原生工具：外部线索与单篇深读]
    Ours --> Algorithms[确定性算法层]
    Base --> Algorithms
    Algorithms --> Backend[同步 CorpusBackend]
    Base --> Backend
    Backend --> Fixture[Fixture：边界构造样例]
    Backend --> Live[Live：在线来源与缓存]
    Backend --> Bench[Bench：固定语料或官方候选池]
    Ours --> Trace[JSONL 调用轨迹]
    Base --> Trace
    Trace --> Inspector[只读回放]
    Eval[模块 / Agent 评测] --> Algorithms
    Eval --> Ours
    Eval --> Base
```

- **共享**：同步契约、ID 合并规则、日志形状、接入协议及边界测试。
- **Track A**：`src/backends/live_backend.py`、`src/backends/bench_backend.py`、`src/algorithms/coupling_ppr.py`、`eval/run_deterministic.py`；同时维护对应测试、配置接入和数据说明。
- **Track B**：搜索分簇、证据定位、MCP 工厂与服务、Agent 对照运行器、inspector 及相应测试。
- **共同**：真实闭环、证据人工核查、展示案例、材料与结果解释。

算法依赖共享模型和后端，不反向导入 MCP 服务器的私有 fallback。后端唯一负责正文获取、HTML/S2ORC 清洗和摘要回退；定位器只消费规范段落。此处列出的目标文件不代表均已实现。

## 三、六方法同步契约

LiveBackend 与 BenchBackend 必须继承 CorpusBackend，保持以下签名和返回类型：

```python
search_papers(query, limit=50, date_to=None) -> PagedResult[PaperNode]
resolve_papers(identifiers) -> Dict[str, PaperNode]
get_papers_batch(paper_ids) -> Dict[str, PaperNode]
get_citing_papers(paper_ids, limit=100, date_to=None) -> PagedResult[PaperNode]
get_paper_passages(paper_id) -> PagedResult[SectionPassage]
register_alias_merge(canonical_id, merged_node: PaperNode) -> None
```

### 1. ID、字典与合并

- 主图 ID 使用 oa:、s2:、arxiv:、doris: 命名空间，合并不造虚拟工作 ID。
- 两个字典接口以原始请求字符串为键，值的 paper_id 为 canonical ID；字段名使用 PaperNode.references。
- Tool 1 完成身份复核后传入完整 merged_node。后端保存其 aliases、references、URL，并维持后续解析连续性。
- 同一 arXiv 基础 ID 的修订文档与 Part I/II、不同方法数字版本区别处理。来源版本需要由后端缓存追踪；当前模型没有独立 SourceRecord 字段，不声称已完成版本级证据审计。
- 未收录、零被引、参考文献缺失是不同情况；实际取数故障不能作为论文不存在的证据。

### 2. 段落与数据范围

- get_paper_passages 返回 PagedResult，定位器消费其 items；正文成功标 fulltext，否则在确有摘要时标 abstract_fallback。
- 全文、摘要皆无的结果解释仍需按接入文档第 3 项修正，本轮未改变该实现。
- SectionPassage 保存 paper_id、section_title、text、source_scope、passage_index、char_offset。真实解析应固定规范文本和文档版本，并核对 Unicode 字符偏移。
- fetched_count 表示当前返回数量，total_estimate 为估计或 None，truncated/source_note 如实说明范围。现有 dataclass 不提供完整运行时校验，各实现和测试仍需维护这些不变量。
- 当前六方法没有 cursor 入参，next_cursor 为保留字段。首版可内部逐页获取至 limit；外部续取若要启用，需共同扩展协议，不能把字段存在当作已支持续取。

### 3. 缓存、宿主与日志

LiveBackend 的实现边界见 [`live_backend.md`](live_backend.md)。SQLite 缓存按来源保存响应、论文、持久别名／合并覆盖与规范化文档；全文记录来源 URL、内容 SHA-256、版本状态和字符偏移。认证头不进入缓存，后端接收显式设置而不自行读取环境。

三个工具不要求宿主传 graph_id。宿主维护多轮探索上下文，后端可共享响应缓存和别名。日志记录观察历史，UI 回放其节点和边；这不等于服务器自动复用一张有状态会话图。

工具 offset 切片同一固定排名。当前耦合实现按后端实例、规范化输入种子／排除集合和算法参数缓存完整排序，默认 TTL 900 秒、最多 32 份快照，返回独立副本。续页不重新取数；缓存缺失／过期时显式报错，从 offset=0 重启。当前接口未接收快照 ID，同参数调用共享活动快照，尚不支持跨进程或按客户端旧快照 ID 校验续页。

日志由调用方提供观测数据，使用 step_index、payload_chars、payload_tokens 等当前字段；没有独立 run_id 字段。运行器另存 run/session 映射，详见日志说明。

## 四、三个工具及方法边界

### search_and_cluster

接收 queries 与 top_n_per_cluster（默认 5）。先按排名做 RRF，再筛尾部；LSH 仅生成疑似重复对，精确 Jaccard 与身份复核后才能合并。混合引文重叠和文本相似图使用固定种子分簇，导电率先作诊断，不自动剥离或合并节点。

目标输出保留前 6 个直达候选，并提供每簇 3 个区分短语、2 个锚点与有限目录，剩余数量可解释。相关性、多样性与误合并效果需要实际评测。

### expand_by_coupling

A 的函数接收 backend、seeds、可选 exclude_ids、limit、offset，返回 [CouplingExpansionResult](../src/algorithms/coupling_contracts.py)。具体挂载规范见接入文档第 2 项。

实现位于 [`coupling_ppr.py`](../src/algorithms/coupling_ppr.py)。先取种子引用／施引和低度基石的施引者，再在已观察论文集合上构建对称传播图。每条引用贡献 `w(r)=1/ln(e+degree(r))`，共享参考文献另贡献这些 w 的和；同一论文对的引用与耦合贡献相加。参考文献集合去重，忽略自环，trace 分别记录两类贡献。

基石默认最多 15 篇，按被引数及 ID 排序，排除被引数大于 10000 的基石；每个基石单独查询施引者，单次请求 limit 默认 100，以免联合查询页被热门基石占满。显式报告后端截断、基石预算与未知全局度数；未知度数使用观测局部入度下界并标注，真实零被引保留为零，不伪造未解析论文。

PPR 的 0.75 是继续游走概率，重启与悬空质量回到当前种子；每个 canonical 种子单独求解，聚合为 `(sum sqrt(pi_s(v)))^2`，不附加得分门槛。CouplingOptions 可关闭度惩罚或切换普通求和，供固定候选图消融；结果分数不是相关性概率。参数由调用方显式传入，当前 TOML 不读取耦合选项。

exclude_ids 只过滤推荐输出，不阻断图上传播。上游截断、已知剩余推荐与固定排序快照分别表达。Trace 图节点／边使用当前公共快照类，不返回另一套字段。科学意义上的“桥梁论文”仍需证据和人工判断。

### locate_evidence

后端给出干净段落，B 用 BM25、可选章节权重和 shingle 去重定位少量原话。Method/Experiments 1.2、Related Work 0.6 是待验证启发式，不是事实置信度。

EvidenceStatus 的枚举名为 MATCH_FOUND、NO_MATCH_IN_FULLTEXT、ABSTRACT_ONLY_NO_MATCH，对应代码中的小写 wire 值。匹配表示找到了候选原话，未匹配不证明条件不存在；Related Work 保留前人归属提示。B 的 cbbc53e 已将完全无文本与单篇请求失败分离为不可用项，不产生摘要未匹配结论；A Live 按同一约定返回段落或抛出请求错误。

## 五、配置与日志的当前状态

`configs/default.toml` 保存运行参数，`configs/evaluation.toml` 保存实验协议；[`src/config.py`](../src/config.py) 提供公共加载器与校验 CLI。优先级为 Python 默认值 < TOML < 环境变量 < 显式 CLI，受控组在最后检查显式权重冲突。`.env` 不自动读取，密钥不放入 TOML 或运行清单。

工具清单从实际服务注册表取得，四组定义在公共配置代码中，模板不重复维护工具名。未接入的算法参数移到 [`configs/README.md`](../configs/README.md) 的计划说明。B 的 cbbc53e 已接入同一解析结果，A Live／Bench 和确定性入口接收实际设置；DORIS 题号显式逐题传入。Bench 的向量与预处理来自 [数据包清单](bench_backend.md)，模型不自动运行。

工具净荷与全对话 usage 分开统计。当前 logger 使用 cl100k_base 或字符估算，但尚未标记计数方法，不能一概称为精确账单。正式评测前按实际统计来源补齐记录。

## 六、评测边界

- **LitSearch** 主测全库检索、扩图、文档重排；inline 不提供目标论文内部证据的真值。
- **DORIS-MAE** 仅在每题官方标注池内重排与评估需求方面覆盖，不把池外样本当负例；由 A 的评测上下文绑定 query_id。
- **Live** 先跑五题取数／ID／证据／日志闭环，再确定开放任务与去重样本规模。
- **人工核查** 独立判断条件支持、本文／前人归属及不可判定范围。

四组对照为 B0（原始全文）、B1（plain_bm25，关闭章节权重）、Ours-NoSecWeight（图增强，使用相同普通定位器）、Ours-Full（仅增加章节权重）。B0 按需读全文，不强制每题全文读取。

扩图消融至少隔离“无度惩罚/有度惩罚”和“相同度惩罚下求和/半方和平方聚合”；章节权重开关固定候选与其他排序因素。正式规模先经试跑；四组 25–30 题为 100–120 次封闭运行，Live 8–10 题为 32–40 次，不含重试。

完整记录质量、完成率、墙钟、工具净荷、累计模型 usage、缓存条件和失败案例。核心证据核查以试跑估算工作量；若抽样，正式分析前登记抽样范围和分母。

## 七、推进与交付

共享基座已合入 main。A 四个目标模块的本地实现与构造回归已完成；[确定性入口](deterministic_evaluation.md)固定取数／种子／图观察、输入标签隔离与同题配对统计。下一步准备真实数据、模型空间和冻结题集；Live 补验暂停。未知被引数表示仍需共同设计，Bench 不填零或冒用局部入度。Agent／LLM 实验先说明模型、强度及完整配置并获得用户批准。进度见 [plan.md](plan.md)。

预计展示日期与提交要求以课程说明及后续通知为准。展示材料、源代码和 AI 使用说明报告仍是最终材料；当前开发仓库不保存 AI 使用记录，报告在开发完成后另行整理。
