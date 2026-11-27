# 本地数据与冻结快照（内容默认不入 Git）

LiveBackend 使用 SQLite 存储响应、节点、别名／合并覆盖、规范文本与来源记录。联合 Live 曾使用本地 cache/m1_live.sqlite3，运行与来源快照留在忽略的 outputs/；同版第五题补验当前暂停。LitSearch 原始基准已下载，正式可运行数据包尚未生成。

本目录用于存放运行期缓存与离线评测数据集，内容默认被 `.gitignore` 排除（仅跟踪本说明与 `.gitkeep`）：

1. **`data/cache/`（`LiveBackend` 持久缓存）**
   - 默认路径 `data/cache/live.sqlite3`，存储 OpenAlex / arXiv HTTP 响应、规范化节点、同源别名合并覆盖、`citelode-html-v2` 层级正文段落与来源哈希记录（详细规则见 [`docs/live_backend.md`](../docs/live_backend.md)）。
2. **`data/snapshots/`（`SnapshotBackend` 防泄漏只读冻结快照）**
   - 由 [`eval/build_refcompletion.py`](../eval/build_refcompletion.py) 构建（例如 E1 快照 `data/snapshots/refcompletion_v1/` 与 E3 快照 `data/snapshots/e3_agentic_v1/`），包含 `snapshot.sqlite3`、题目/目标清单与带 SHA-256 校验值的 `manifest.json`。
   - `SnapshotBackend` 以 SQLite `mode=ro` + `PRAGMA query_only=ON` 只读挂载，严格执行目标论文隐藏与 `cutoff_date` 发表时间过滤。
3. **`data/processed/` 与 `data/evaluation/`（`BenchBackend` 固定语料包）**
   - 按 [`docs/bench_backend.md`](../docs/bench_backend.md) 与 [`docs/deterministic_evaluation.md`](../docs/deterministic_evaluation.md) 规范存放 LitSearch / DORIS-MAE 数据包与独立评测标签。

**安全与隔离原则**：API 密钥仅通过进程环境变量提供，绝不写入任何 SQLite 表或 `manifest.json`；评测真值标签仅保存在评测侧清单，不进入智能体可见的检索索引。

**数据**：
为每个数据版本保存来源、获取方式与时间、官方版本／子集、许可说明、文件校验值、截断状态、模型／tokenizer 固定 revision 和预处理／索引版本；可公开的清单经检查后放入版本管理目录。正文不保证包含全局被引数，缺失计数需另行补充有来源的元数据，不填零或用局部入度冒充。

LitSearch 已下载固定版本，原始文件位于 raw/litsearch/，本地清点与中间导出位于 staging/litsearch/，见 [数据准备说明](../docs/litsearch_preparation.md)。默认仅抽查 3／15 个原始文件哈希；来源缓存声明与本地重算结果分别记录。中间语料保留空字段和 null 被引数，查询／标签分离，不复制整批全文；正式 processed 数据包与模型向量尚未生成。

[图元数据补全](../docs/litsearch_metadata.md)的 S2AG 路线保留 cache/litsearch_metadata/ 的独立 SQLite 和 staging/litsearch_metadata/ 的历史报告，实际覆盖仍为 0。当前不再等待该 key，采用 [OpenAlex 替代来源](../docs/openalex_metadata.md)：独立 cache/litsearch_openalex/ 与 staging/litsearch_openalex/，原始 s2: 身份／引用不变。响应集中压缩保存，不逐题备份数据库、混用 provider 或重新扫描源哈希；最新覆盖统一见来源说明和 [计划](../docs/plan.md)。

[ACL 标题匹配](../docs/acl_title_matching.md)把官方固定版本归档保存在 raw/acl_anthology/，只生成 staging/litsearch_acl_titles/ 下的小型标题补丁、来源与待核查清单，不复制整套语料。后续 merge 可显式传入 --acl-titles-dir，在被引数尚缺时也能保留已补标题。正式打包仍需完整元数据、正文、题集与向量。

[正文检查与导出](../docs/litsearch_documents.md)把全量检查报告、错误和剩余空标题候选写入 staging/litsearch_documents/。默认 check 不复制正文；export 才写单份 documents.jsonl，存在解析错误时明确命名为 documents.incomplete.jsonl。复用原始抽查声明，不重新逐文件算哈希。

--repair-trailing-bibentry 是默认关闭的准备投影，排除范围仅限正文 paragraph 之后的越界参考文献标注；body_repairs.jsonl 保存原标注及源定位，原 text／paragraph／原始快照保持。报告明确区分 projected_bodies 和原始数据有效性，剩余错误继续 incomplete。

OpenAlex 密钥可放在已忽略的 local/openalex_api_key.txt，通过显式 --api-key-file 读取；不作为数据清单或 Git 内容。旧 MAG 来源标识已补充核对；独立 ACL URL 计划可离线 seed 旧响应，audit 将冲突／多对一／缺标识写成复核清单。URL 路线的真实样本尚未命中，不能据此宣称计数覆盖增加。

[S2ORC 标题补丁](../docs/s2orc_title_recovery.md)位于 staging/litsearch_s2orc_titles/，按原始定位／ID 生成 39 条小型记录，保存原始标注片段和指纹；不复制整套正文或覆盖原始空标题。正式 merge 使用 --s2orc-titles-dir，计数仍须单独验证。OpenAlex 的最新覆盖数统一见 [来源说明](../docs/openalex_metadata.md)和 [计划](../docs/plan.md)。

基准标签和人工审计答案只供评测侧读取，不进入 Agent 工具可见数据。DORIS 的候选池成员范围与相关性／方面标签分开保存。密钥由进程环境或启动器提供，不进入数据清单；公共配置入口不自动加载本地 `.env`。

[明确查询范围的计数补全](../docs/count_enrichment.md)另用 cache/litsearch_dblp/ 保存原 DBLP ID 的公开标识证据，cache/litsearch_count_enrichment/ 保存显式 OpenAlex all 视图响应。旧计数及 location 缓存只读，原生成员和未知 null 保留；相应 staging 只写审计／元数据，不复制正文或旧库。

[外部来源补丁](../docs/source_overlays.md)位于 staging/litsearch_source_overlays/，引用 external_source_probe/ 的小型冻结响应。现已补齐全部标题并导出单份约 2.85 GB 的 documents.jsonl；4 篇尾部标注投影、1 篇同版本 HTML 替代分别审计。大正文只在写入时累计指纹，后续验收抽查，不逐题复制或结束后再全量算哈希；正式数据包仍缺计数、许可、划分及向量。

[OpenAlex 来源映射](../docs/openalex_locations.md)另用 cache/litsearch_openalex/*_locations.sqlite3 保存 MAG／arXiv location→work 的精确证据和必要 work 计数；原 *_acl_url.sqlite3 只读复用。审计变化写入 staging/litsearch_openalex_locations/，不会复制原库或整套正文。merge 须显式传 --locations-cache-path，缺失计数仍为未知。

确定性入口使用独立 evaluation/<split>_queries.jsonl 与 <split>_judgments.jsonl，格式和二值化来源要求见 [评测说明](../docs/deterministic_evaluation.md)。只有查询字符串与公开条件进入算法；标签在预测保存后才参与计分。DORIS 对所有官方池成员要求显式判断，不把未知标签或池外项当作负例。
