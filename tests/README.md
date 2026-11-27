# 自动化测试矩阵与验收范围（`tests/`）

推荐使用 `pytest` 运行完整离线测试套件。2026-11-27 工具进程对 release/v1 的 dfefb07 与 track-a 的 2e1cf3c 集成工作树验收：使用 citelode 环境 Python 3.11.18，普通 python -m pytest -q（不启用 UTF-8 启动模式）得到 **499 passed, 228 subtests passed，0 errors／0 skipped**，耗时 64.54s；测试不请求外部 API、下载模型或运行真实模型实验。用户终端与工具进程的临时目录权限差异及独立目录运行方式见下一节。

```bash
python -m pytest -q
# 以下只运行 unittest 风格测试，不包含 pytest 函数测试，不能代替完整验收：
python -m unittest discover -s tests -v
```

Windows 默认 CP936 下曾另有 1 项 E3 测试失败：测试替身按默认编码读取实际 UTF-8 的 MCP 配置，中文路径触发 GBK 解码错误，导致模拟宿主返回空回答。已在 test_e3_offline.py 中显式按 UTF-8 读取配置与产物、增加中文路径和调用错误断言；不修改业务实现或跳过报错项。工具进程的原命令复验输出位于 outputs/local/merge_validation/pytest_after_fix.txt，按运行产物忽略，不提交；下文较早阶段的测试数量保留为历史记录。

## Windows 下的 pytest 临时目录权限

2026-11-27 用户终端报告 465 passed／34 errors。首次工具复跑未复现；随后读取用户终端保存的首个完整错误，确认 tmp_path 初始化在扫描系统临时目录的 `pytest-of-<user>` 时触发 PermissionError／WinError 5。34 个报错项均使用 tmp_path；实际目录属于工具沙箱账户，普通终端用户缺少访问权限，因此同一 Python／pytest 版本在两个进程中的结果不同。此问题与上面的 UTF-8 测试读取缺陷分别处理，启用 UTF-8 不能修复目录权限。

工具进程与普通终端均使用工作区内每轮独立的临时目录，避免复用另一账户创建的目录。先激活项目环境，在仓库根目录运行：

```powershell
New-Item -ItemType Directory -Path outputs/local/pytest-tmp -Force | Out-Null
$pytestTempPath = Join-Path (Get-Location).Path ('outputs/local/pytest-tmp/' + [Guid]::NewGuid().ToString('N'))
python -m pytest -q --basetemp "$pytestTempPath"
```

--basetemp 指定 pytest 的临时目录；pytest 会清空已存在的该目录，因此用新的 GUID 路径，不指向数据、缓存或已有运行结果。以上路径在忽略的 outputs/ 内，不修改系统目录权限、不要求管理员操作。原始终端错误保存在 outputs/local/merge_validation/user_first_error.txt；终端使用独立目录的验证结果单独保存为 user_after_temp_fix.txt。

## 核心测试模块划分

1. **共享契约、配置与边界测试桩**
   - `test_contracts_and_fixture.py`：覆盖同文异号合并、近似标题独立工作保护、悬空外部引用、联合施引截断、摘要回退、词面未命中与非直连共引拓扑等 7 类构造场景及 `TraceLogger`。
   - `test_config.py`：验证 `default.toml` 与 `evaluation.toml` 优先级覆盖、实验组工具名注册表一致性、无密钥导出清单与 `SnapshotBackend` 路径校验。
   - `test_track_a_integration.py`：验证 `CorpusBackend` 同步六方法、原始输入字典键、动态算法挂载与禁用服务端私有 fallback。

2. **三个核心工具算法测试**
   - `test_search_cluster.py` & `test_search_cluster_w1.py`：验证 RRF 融合、MinHash-LSH + 版本号身份复核去重、固定种子 Louvain 分簇、导电率诊断与紧凑标识输出。
   - `test_coupling_ppr.py` & `test_coupling_w1.py`：验证手算 PPR 稳态解、度惩罚、Hub 剪枝、Salton 余弦归一化、$\ell_{1/2}$ 多源聚合、`coupling_only` 关系过滤、同源章节折叠与进程内 TTL/LRU 分页快照。
   - `test_section_locator.py` & `test_evidence_w1.py`：验证完整句窗口 Okapi BM25、4-shingle 去重、`citelode-html-v2` 完整章节路径保留、跨顶层大节多样性取样及无文本／单篇异常隔离。

3. **多源数据底座与 MCP 协议握手**
   - `test_live_backend.py`：模拟 HTTP 验证 OpenAlex/DOI/arXiv 身份解析、同源 arXiv 多 Work ID 合并、100-ID 分块、429 限速与负缓存、native HTML `v2` 层级解析及 ar5iv 版本安全边界。
   - `test_snapshot_backend.py` & `test_acquisition.py`：验证只读 SQLite 切片防写保护、目标论文与预印本分身防泄漏屏蔽、`cutoff_date` 严格时间截断与 HTTP 预算器密钥隔离。
   - `test_bench_backend.py`：验证 LitSearch / DORIS-MAE 数据包校验、预计算向量同空间检查与逐题候选池硬隔离。
   - `test_mcp_servers.py` & `test_mcp_stdio.py`：验证 `ours_mcp` 与 `baseline_mcp` 工具 schema、真实子进程 JSON-RPC stdio 握手及三工具串联调用。

4. **评测套件与可视化面板**
   - `test_refcompletion.py`、`test_evidence_audit.py`、`test_cold_start.py`、`test_e3_offline.py`：验证旧版 HTML 离线升级 `v2`、共享真值保留、7 组单变量消融与目标级配对 Bootstrap、E2 盲审 SHA-256 指纹校验及 E3 离线快照闭环。
   - `test_deterministic_metrics.py`、`test_deterministic_eval.py`、`test_milestone_artifacts.py`、`test_source_archive.py`：验证确定性指标手算真值與内容寻址 HTTP 归档。
   - `test_agentic_and_ui.py`：验证双口径 Token 记账、中性系统提示词、`claude`/`codex` 宿主 CLI 隔离驱动及 `inspector_ui` REST 接口与离线渲染。

Fixture 含构造或示例内容，用于处理逻辑，不作为真实质量、论文版本或检索性能真值。完全无文本消费者修正已存在于 B 的 cbbc53e；当前 A 不含其模块，联合验收注明所用快照，不将构造语料结论解释为真实质量。

## A/B 接入测试

公共部分在当前分支运行：六方法同步约定、原输入字典键、候选与来源截断／视图分页的区分、结果校验以及公共 trace 快照类型。

当 src/servers/ours_mcp.py 存在时，B 专属测试才启用，调用实际适配器与工厂，使用明确标记的探针模块验证动态发现、参数传递、trace 元信息与 fallback 未被调用。真实 coupling_ppr 模块存在后，额外验证其真实函数被挂载。

B 或真实 A 算法未实现时，会显示有原因的 skip；不能将 skip 或探针通过写成实际 PPR／Live 验收。跨分支可在临时目录叠加 B 快照和本轮接入文件验证，不切换当前分支、不恢复旧仓库整套代码。

## 共享配置测试

test_config.py 验证两份实际 TOML、默认／TOML／环境／CLI 覆盖顺序、配置路径与项目相对路径、类型和未知键、实验组冲突、公平对照／候选池约束、旧环境变量兼容、密钥缺失及安全导出，并将解析参数传入真实 FixtureBackend。

B 可用时额外创建四组真实服务，核验构造参数与实际 registered_tools，包括 B1 的 plain_bm25。该测试在当前未合入 B 的分支跳过；不代表配置层测试失败。现有测试尚不代替未来 B CLI／运行器的完整配置接入测试。

## 耦合算法验收

test_coupling_ppr.py 当前包含 31 项测试，使用手算解与明确的小型内存语料验证：

- 双节点、加权星形和有向悬空图的精确稳态分布，孤立节点、零继续概率和不收敛错误。
- 共享参考文献去重、真实零被引与未知全局度数、度惩罚／普通求和的单变量比较，以及引用／耦合两类边贡献。
- Fixture 中无直接引用的零被引论文被发现；别名、重复种子与重复施引记录保持 canonical 身份和引文并集。
- 排除项仍在传播图中且不改变其他推荐的分数；请求失败不缓存为成功，来源／基石截断明确说明。
- 排名缓存中不同页无重复或漏项，无额外取数；修改返回值不能污染后续页；过期、淘汰、更改查询或换后端实例后不能静默重算续页。

B 快照可用时，原有真实挂载测试应启用实际 expand_by_coupling，并让服务器 fallback 被调用即失败。这证明离线兼容与数值行为，不证明真实检索收益、端点可用性或真实语料性能。

## LiveBackend 验收

test_live_backend.py 随 9623cb5 同步联合修复后包含 49 项测试，其中 48 项在当前分支运行，一项依赖 B 模块：

- OpenAlex／DOI／arXiv 身份、修订版本与原输入字典键；标题相近工作不误合，同名歧义不取第一篇。
- 100-ID 分块、分页认证、游标循环／页预算、联合施引去重与未知联合总数、日期和空请求范围。
- SQLite 缓存、过期／重开、原子别名合并与来源保留；真实零被引不与缺元数据混淆。
- 限速重试、长 Retry-After、凭据不落缓存、损坏响应恢复，以及原始解析失败不伪装为空成功。
- native HTML／ar5iv 版本边界、数学与 Unicode 偏移、仓库链接、摘要／无文本回退，以及负缓存到期后重查正文。
- B 的 cbbc53e 可用时，从共享设置经真实工厂构造 LiveBackend，运行真实 A 耦合及三工具链路，服务器 fallback 被调用即失败。

单独的公开来源请求与联合 Live 试跑记录见 [计划](../docs/plan.md)，不随 unittest 自动运行，也不等于正式质量实验；当前 Live 补验暂停。

## BenchBackend 验收

test_bench_backend.py 的 35 项使用临时目录及手工二维向量，并禁止 socket 连接；显式编码器测试替身只返回常量数组，不加载模型：

- 手算 BM25 两路排序对应的 RRF 分数、稳定切片、日期未知排除、查询向量缺失报错和编码器配置匹配。
- 同源文档输入／行序指纹、文件哈希、向量形状／归一化、固定 revision 与严格元数据字段。
- 原输入字典键、DOI／arXiv／CorpusID URL、标题歧义、联合施引去重、外部引用与真实零被引。
- DORIS 所有接口和别名合并的候选池限制，题号不可切换、跨题持久缓存隔离、额外标签拒绝及 qrels 不被读取。
- 身份合并后的唯一排序、引用并集、重开恢复和 SQLite 写失败回滚；冻结数据包不被改写。
- 现代 S2ORC 标注、相同段落范围去重、不同范围真实重叠报错、经典段落、Unicode 偏移、正文代码链接、摘要／无文本区分，解析失败和文件变更不伪装为摘要回退。
- 共享 RuntimeSettings 构造与真实 A 耦合算法使用本地后端，未解析外部参考文献不生成假节点。

LitSearch 原始版本的规模／ID／答案覆盖已清点，许可、缺失图元数据、真实模型空间与召回／MRR 仍待独立验收，见 [Bench 说明](../docs/bench_backend.md)。

## LitSearch 数据准备验收

test_prepare_litsearch.py 的 14 项使用临时小型 Parquet，禁止 socket 连接；只有安装 datasets／pyarrow 后启用。覆盖逐配置有界哈希抽样、可跳过重复重算、校验不匹配／分片缺失／revision 冲突、重复与不一致 ID、缺失答案不缩分母、空标题和未知计数不造假、查询与标签隔离、原入口读入、真实规范化与错误、逐文献／数据集许可分离、历史产物保留及原始目录保护。

实际下载数据的列投影清点和 3 篇正文抽查另外记录于 [数据准备说明](../docs/litsearch_preparation.md)，不在 unittest 中重复扫描真实数据或运行模型。

2026-11-25 数据清点阶段全量共 187 项：179 通过，8 项因 B 模块尚未合入跳过；新环境已安装 PyArrow，14 项数据准备测试实际执行。

## LitSearch 元数据补全验收

test_litsearch_metadata.py 的 21 项使用构造 JSON、临时 SQLite、模拟 HTTP／时钟和禁止 socket 连接的环境。覆盖批量请求体／fields／禁重定向、限速与续跑、429 跨命令冷却、传输中断、响应长度错误、空记录、真实零与缺计数、身份冲突、缓存范围隔离／外库保护、密钥不落报告、空标题补充和原文保留、答案文件不读取、语料成员不缩减及完整 papers 在真实 BenchBackend 中加载。最后一项只用手写二维测试向量，没有运行编码器。

真实三篇元数据探测、首批限流与未完成覆盖另记于 [补全说明](../docs/litsearch_metadata.md)，不在测试中重试公网接口。

元数据补全阶段全量共 208 项：200 通过，8 项因 B 尚未合入跳过；21 项新测试全部实际执行。

## ACL 标题匹配验收

test_acl_titles.py 的 18 项使用构造 XML／tar 归档、临时准备文件及禁止 socket 的环境：覆盖新旧编号和特殊卷、内联格式／Unicode、frontmatter、精确 URL、ID／DOI 冲突、歧义和未找到、DTD／错误源和缓存变更、流式不解压、补丁输入指纹、只改空标题且原文件不变、无 S2AG 计数时应用、API 标题优先级及来源、归档复用不重算哈希。真实匹配结果与离线打包边界见 [ACL 标题说明](../docs/acl_title_matching.md)，不会在 unittest 中重新下载或扫描原始数据。

ACL 阶段全量共 226 项：218 通过，8 项因 B 未合入跳过；18 项新测试全部实际执行。真实数据找到 6,689 个标题，7 篇相关答案空标题均命中，其余 71 条保留待核查。

## LitSearch 正文准备验收

test_litsearch_documents.py 使用临时小型 Parquet 和禁止 socket 的环境，覆盖数字字符串偏移及 Unicode／输入不变性、非法坐标与真实重叠、全量成员及原始行定位、源文件／分片变更、标签不读取、check 不复制／重算源哈希、单份 export 被真实 DocumentStore 接纳、流式指纹、错误不丢记录、空正文与待核查标题候选分离、输出目录保护和 CLI 状态。真实正文检查结果单列于 [正文说明](../docs/litsearch_documents.md)，不会在 unittest 中重新扫描真实数据或运行模型。

2026-11-26 正文准备新增 18 项全部通过；该阶段全量共 244 项：236 通过、8 项因 B 未合入跳过。真实全量检查仍有 5 篇源 bibentry 超出文本范围，构造回归通过不代表这些源错误已修复。

后续显式尾部投影另增 6 项回归，正文相关共 24 项；覆盖原文／有效标注／Unicode 不变、缺失／非法 paragraph、越界标注侵入正文、坐标类型、真实段落重叠仍拒绝，以及实际导出经 DocumentStore 读取和原标注审计。默认原始坏标注仍失败，不把投影通过写成源数据已修复。

来源映射及显式投影阶段最新全量共 319 项：311 通过、8 项因 B 未合入跳过；七个改动 Python 文件通过 Ruff、格式及 Python 3.10 语法检查。真实正文全量检查和元数据结构复核单独保存，均不是质量评测。

## OpenAlex 替代来源验收

test_openalex_metadata.py 的 21 项使用构造 JSON、临时 SQLite 与禁止 socket 的环境，覆盖响应乱序／截断、精确 DOI／MAG／arXiv、location 版本证据、真实零与缺计数、身份矛盾／多对一、后备标识、断点／持久冷却、压缩响应、错误不造映射、缓存／provider 隔离、Bearer／禁重定向、ACL 来源歧义、输入指纹、标签不读取、保持 s2: 成员／引用／非空原文及不完整输出。没有运行模型或在 unittest 内请求公开 API。

首轮全量 265 项：257 通过、8 项因 B 未合入跳过。实际匿名通路探测、新入口三批及离线回放另外记录于 [OpenAlex 说明](../docs/openalex_metadata.md)，不能把少量通过外推成全库覆盖。

密钥接入后追加 11 项，共 32 项 OpenAlex 回归：UTF-8／BOM 密钥文件与错误不回显、合并 MAG 来源证据、旧缓存只读派生、精确 ACL URL 与历史形式／OR 上限、计划隔离、纯离线 seed 的范围与空目标限制、audit 的小型复核输出。该阶段全量 276 项，268 通过、8 项因 B 未合入跳过；当时真实带 key 请求累计 979 篇通过。后续全量回归和元数据覆盖见下文及 OpenAlex 说明，未据此报告质量收益。

后续追加 11 项，共 43 项 OpenAlex 回归：具体冲突证据／同组不同记录保留、后备目标、可恢复传输错误与安全诊断、总请求预算和退避上限、429 不重试、指定路线不跳过未查询首选、被截断批次拆分且保留真歧义、单标识截断停止、无效 meta 拒绝。真实获取过程另行留存，unittest 不联网。

## S2ORC 剩余标题恢复验收

test_s2orc_titles.py 的 9 项使用临时小型 Parquet 与禁止 socket 的环境，覆盖同 CorpusID／源定位、数字字符串坐标、相同标题去重、多标题／缺失／非法标注、非空原文与标签隔离、输入变更及目录保护、补丁范围／指纹／片段证据、空值变化拒绝、ACL 残余范围，以及与 OpenAlex 计数／真实零分别保留来源的合并。

该阶段全量 296 项：288 通过、8 项因 B 未合入跳过。实际 39 条本地标题补丁另见 [来源与接入](../docs/s2orc_title_recovery.md)，计数覆盖统一见 [OpenAlex 说明](../docs/openalex_metadata.md)和 [计划](../docs/plan.md)。通过回归不代表元数据已全部完整或取得真实质量收益。

## OpenAlex 来源映射验收

test_openalex_locations.py 的 17 项离线测试覆盖原生 namespace／ID、旧式 arXiv、缺页／歧义、来源冲突不隐藏、首选 DOI／多对一、计数真零、复用缓存、两阶段共享预算／独立续跑、429 及主缓存服务冷却、范围保护、work ID 验证和实际 merge／audit 来源。不联网、运行编码器或 Agent。真实批量结果见 [来源映射说明](../docs/openalex_locations.md)，最新全量验收见 [计划](../docs/plan.md)。

## 外部来源补丁验收

来源补丁新增 test_source_overlays.py 的 14 项离线回归，覆盖精确 arXiv／DBLP／历史 ACL ID、同 ID 来源标题共识、Crossref DOI 占位拒绝、固定 SHA／旧式 XML 与格式错误、原正文版本／文章标题／链接、源定位／text／pdfsha 绑定、输入篡改／非空标题保护，以及实际 merge／export／DocumentStore。该阶段全量 333 项：325 通过、8 项因 B 未合入跳过；模型、真实网络和查询标签均不进入这些测试。实际全部标题及单份正文验收见 [来源补丁说明](../docs/source_overlays.md)。

## 查询范围与 DBLP 计数补全验收

test_count_enrichment.py 的 16 项使用构造 JSON、临时 SQLite 和禁止 socket 的环境，覆盖原 DBLP key／属性核验、分页截断、标题一致性门槛、显式 API 视图与旧默认兼容、精确 URL、真零／未知、原标识冲突、派生来源不一致、多对一收回旧结果、跨缓存冷却、断点／scope、真实 merge 和逐响应缓存来源。

本阶段全量共 349 项：341 通过、8 项因 B 模块未合入跳过。真实 DBLP／OpenAlex 获取独立记录在 [计数补全说明](../docs/count_enrichment.md)，不进入 unittest；未运行编码器、Agent 或质量评测。

## 确定性评测验收

test_deterministic_metrics.py 与 test_deterministic_eval.py 共 26 项，均使用构造数据与手工向量，禁止真实 socket 连接：

- 手算 Recall／RR、方面覆盖、alpha-DCG 与贪心理想序列、导电率；重复论文不占多个 K，空分母为 null。
- 五种扩图的共同初检／种子，三种耦合的同图指纹和观察重放；改标签不会改变预测。
- 查询文件不能夹带答案，标签来源／二值化显式；DORIS 完整已判池及无池外负例，缺失相关 ID 不缩分母。
- 独立 attempt、CLI 与参数优先级、密钥不导出、失败题之后继续、factory／close 错误及产物哈希。
- B 缺失时不 fallback；B 实际模块可用时，验证章节候选／段落完全相同、缺文本为 partial，组织输出在同一官方池内计分。当前 A 的这三个检查跳过；只读内存载入固定 cbbc53e 后，18 项运行器检查全部通过，未改工作树或 B 分支。

运行口径、文件格式和待完成的真实验证见 [确定性评测说明](../docs/deterministic_evaluation.md)。

## 后续配套测试

- A：获准后的 Live 补验、真实基准数据适配／模型空间、真实数据上的确定性质量与性能验证。
- B：完全缺文本、混合可用批次、普通与加权定位、MCP／运行器的不可用统计。
- 共享：A/B 运行器实际采用配置的集成验证、计量方式、真实五题集成。

具体接口与暂缓事项见 [track_a_integration.md](../docs/track_a_integration.md)，当前状态见 [plan.md](../docs/plan.md)。
