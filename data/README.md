# 本地数据与冻结快照（内容默认不入 Git）

本目录用于存放运行期缓存与离线评测数据集，内容默认被 `.gitignore` 排除（仅跟踪本说明与 `.gitkeep`）：

1. **`data/cache/`（`LiveBackend` 持久缓存）**
   - 默认路径 `data/cache/live.sqlite3`，存储 OpenAlex / arXiv HTTP 响应、规范化节点、同源别名合并覆盖、`citelode-html-v2` 层级正文段落与来源哈希记录（详细规则见 [`docs/live_backend.md`](../docs/live_backend.md)）。
2. **`data/snapshots/`（`SnapshotBackend` 防泄漏只读冻结快照）**
   - 由 [`eval/build_refcompletion.py`](../eval/build_refcompletion.py) 构建（例如 E1 快照 `data/snapshots/refcompletion_v1/` 与 E3 快照 `data/snapshots/e3_agentic_v1/`），包含 `snapshot.sqlite3`、题目/目标清单与带 SHA-256 校验值的 `manifest.json`。
   - `SnapshotBackend` 以 SQLite `mode=ro` + `PRAGMA query_only=ON` 只读挂载，严格执行目标论文隐藏与 `cutoff_date` 发表时间过滤。
3. **`data/processed/` 与 `data/evaluation/`（`BenchBackend` 固定语料包）**
   - 按 [`docs/bench_backend.md`](../docs/bench_backend.md) 与 [`docs/deterministic_evaluation.md`](../docs/deterministic_evaluation.md) 规范存放 LitSearch / DORIS-MAE 数据包与独立评测标签。

**安全与隔离原则**：API 密钥仅通过进程环境变量提供，绝不写入任何 SQLite 表或 `manifest.json`；评测真值标签仅保存在评测侧清单，不进入智能体可见的检索索引。
