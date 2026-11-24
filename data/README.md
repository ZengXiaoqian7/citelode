# 本地数据（内容默认不入 Git）

LiveBackend 使用 SQLite 存储响应、节点、别名／合并覆盖、规范文本与来源记录。联合 Live 曾使用本地 cache/m1_live.sqlite3，运行与来源快照留在忽略的 outputs/；同版第五题补验当前暂停。正式基准尚未下载。

BenchBackend 只读取 processed/litsearch/ 或 processed/doris/ 下显式清单引用的数据包，不触发下载。目录、清单、向量空间、正文和标签隔离规范见 [BenchBackend 说明](../docs/bench_backend.md)。papers.jsonl、document_vectors.npy 必需；documents.jsonl、query_vectors.jsonl 按需提供，DORIS 另需 candidate_pools.jsonl 并在构造时绑定 query_id。运行期别名缓存与冻结数据包分开放置。

为每个数据版本保存来源、获取方式与时间、官方版本／子集、许可说明、文件校验值、截断状态、模型／tokenizer 固定 revision 和预处理／索引版本；可公开的清单经检查后放入版本管理目录。正文不保证包含全局被引数，缺失计数需另行补充有来源的元数据，不填零或用局部入度冒充。

基准标签和人工审计答案只供评测侧读取，不进入 Agent 工具可见数据。DORIS 的候选池成员范围与相关性／方面标签分开保存。密钥由进程环境或启动器提供，不进入数据清单；公共配置入口不自动加载本地 `.env`。
