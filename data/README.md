# 本地数据与冻结快照（内容默认不入 Git）

本目录用于存放运行期持久缓存与防泄漏冻结快照，内容默认被 `.gitignore` 排除（仅跟踪本说明与 `.gitkeep`）：

1. **`data/cache/`（`LiveBackend` 与离线审计持久缓存）**
   - 默认路径 `data/cache/live.sqlite3`，存储 OpenAlex / arXiv HTTP 响应（透明双射压缩）、规范化节点、同源别名合并覆盖、`citelode-html-v2` 层级正文段落与来源哈希记录（详见 [`docs/live_backend.md`](../docs/live_backend.md)）。
2. **`data/snapshots/`（`SnapshotBackend` 防泄漏只读冻结快照）**
   - 由 [`eval/build_refcompletion.py`](../eval/build_refcompletion.py) 构建（包括 E1 快照 `data/snapshots/refcompletion_v1/` 与 E2 v2 / E3 v2 对称全文快照 `data/snapshots/e3_agentic_v2/`），包含 `snapshot.sqlite3`、题目/目标清单与带 SHA-256 校验值的 `manifest.json`。
   - `SnapshotBackend` 以 SQLite `mode=ro` + `PRAGMA query_only=ON` 只读挂载，严格执行目标论文及预印本分身隐藏与 `cutoff_date` 发表时间过滤。

> 前期公开基准 LitSearch / DORIS-MAE 的离线准备目录约定与 `BenchBackend` 规范已归档至 [`archive/litsearch-bench-v1`](https://github.com/ZengXiaoqian7/citelode/tree/archive/litsearch-bench-v1) 分支。

**安全与隔离原则**：API 密钥仅通过进程环境变量提供，绝不写入任何 SQLite 缓存表或 `manifest.json`；评测真值标签仅保存在评测侧清单，绝不进入智能体可见的检索索引。
