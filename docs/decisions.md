# 设计决策记录

依据：[当前主架构](ARCHITECTURE_AND_PLAN.md)、[`src/contracts.py`](../src/contracts.py)、[`src/trace_logger.py`](../src/trace_logger.py) 和 [接入文档](track_a_integration.md)。已删除资料与早期归档不作为当前开发依据。更新：2026-11-23。

## D01：三个无状态工具与宿主协同

采用 search_and_cluster、expand_by_coupling、locate_evidence。宿主维护探索上下文，后端按需取数和缓存，JSONL 记录调用观察。没有模型必填 graph_id，也不将轨迹回放宣称为服务端自动复用会话图。

## D02：同步后端，正文规范化归 A

以当前六个同步方法为唯一后端契约。元数据解析／批量接口返回以原输入为键的字典，搜索／施引／正文接口返回 PagedResult。A 负责取数、正文清洗及摘要回退，B 只消费段落并做排序。B0/B1/Ours 共享数据底座和规范文本。

## D03：导电率先用于诊断

结构集合指标不直接决定删除哪个节点。首版不自动剥离或合并社区节点；后续规则若启用，需单独定义并检验，避免删除有价值的跨社区节点。

## D04：工作身份与文档版本分开

可靠标识与身份复核优先，LSH 同桶不直接合并。保留主图 ID、别名与 URL，Part I/II 等独立工作不可误合。同一 arXiv 工作的修订版本信息应由后端来源缓存保留；当前共享节点没有独立 SourceRecord 字段，不能声称已提供完整版本级来源链。

## D05：四组对照与单变量消融

B1 与 Ours-NoSecWeight 共用无章节权重定位器；Full 仅增加章节权重。同度惩罚下比较普通 PPR 求和与半方和平方聚合，避免同时改变边权和聚合而混淆归因。方法收益仍需真实实验；工具名由服务注册表生成，配置代码校验组约束，消费者仍需接入。

## D06：区分当前分页能力与排名快照目标

当前 PagedResult 有 next_cursor 字段，但六方法无 cursor 入参。首版后端内部取数至 limit 并显式标注截断，通用续取需另行共同扩展接口。

工具 offset 要基于同一固定排名。新耦合结果类型携带 offset／limit／remaining_count／ranking_snapshot_id，不代表缓存已经实现。上游数据截断与推荐视图剩余数量分开记录；不新增模型必填图会话参数。

## D07：标注范围和人工核查

LitSearch 主检索，DORIS 限官方候选池，inline 不充当片段真值。数据可用性、检索未命中与事实判断分别解释；完全无文本的误标按接入文档第 3 项修正。核查范围在正式分析前声明，无法判定单独报告。

## D08：包路径统一为 src/

全仓使用 src/contracts.py、src/backends/、src/algorithms/、src/servers/。不恢复另一套包根，旧仓库备份不能整批替换 CiteLode 的同步实现。A/B 通过共同主干和 PR 集成共享改动。

## D09：完整记账，明确估算

不设置为证明节省而人为设计的 Token 硬上限。报告质量、完成率、耗时、净荷、累计模型 usage 与失败。当前 logger 的计数可能是 cl100k_base，也可能是字符估算，尚无计数方法字段；正式评测前补可追溯标记，不称为精确账单。

## D10：明确 A 的动态挂载出口

后端类继承同步 CorpusBackend，构造参数匹配 B 工厂。耦合函数导出 expand_by_coupling，返回 CouplingExpansionResult 对象，保留结构化候选、截断与公共图快照。字典导出仅用于评测文件，不交给当前 MCP 适配器；算法不反向导入服务器私有 fallback。

接入测试在 B 可用时验证真实工厂和动态发现，算法完成后验证真实 A 函数被调用。探针或 fallback 通过不等于 A 的算法、Live 或检索质量已验证。

## D11：共享配置入口，实验组约束明确

default.toml 描述运行参数，evaluation.toml 描述实验协议，由 src/config.py 分别解析，schema_version 为 0.2。优先级固定为默认值 < TOML < 环境 < 显式 CLI；未指定章节权重时由组填入，显式值最终须与组一致。工具名来自实际注册表，不另写配置清单。未知字段／类型／组冲突报错，密钥仅从环境读取且不写入 manifest，.env 不自动加载。

公共层及测试已完成；B 工厂／服务 CLI／运行器和 A 后端／评测接入仍各自推进。尚未接入的算法参数和快照／计量开关移出活动配置，保留在 configs/README 的后续说明。

## D12：共享基座提前合并，功能线继续独立

当前共同契约、配置和文档从 shared-foundation PR 先进入 main，A/B 使用 merge 同步；各自功能完成后再 PR。已推送分支不要求 rebase／强推或重复 cherry-pick。B 缺文本问题的实现依赖仅在 track-b 的模块，先在 B 修复，再通过集成分支联合验证，不为修复而将 B 全部功能提前并入 main。具体命令见 [branch_workflow.md](branch_workflow.md)。

## 仍需实施和验证

- 缺文本结果、单篇错误与消费者统计的统一。
- B 工厂／CLI／运行器和 A 后端／评测采用共享配置结果，运行前验证实际工具组及参数传递。
- 真实 API／数据版本和许可、模型 revision、索引与查询预处理。
- 真实耦合排名缓存、数值方法与消融，正式运行的计量和来源说明。
- 真实五题闭环、人工核查、展示与最终材料。

课程要求仍见 [requirements.md](requirements.md)。此仓库不保存开发期 AI 使用记录，报告在开发结束后另行整理。
