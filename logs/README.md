# 运行轨迹规范（内容默认不入 Git）

当前规范以 [`src/trace_logger.py`](../src/trace_logger.py) 的 `TraceEvent`、`TraceLogger.log_call()` 和 `read_trace_events()` 为准，整体职责见 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md)。

## 文件与写入

- 文件名为 `trace_<session_id>.jsonl`，UTF-8，每行一个 JSON 对象，时间戳为 UTC。
- 调用方可传入 `session_id`；未传入时 logger 自动生成。运行器在运行清单中记录 `run` 与 `session` 的对应关系。
- 步号字段名为 **`step_index`**，单个 logger 实例从 1 递增，以线程锁保护步号、累计量和写入。
- logger 对同名文件追加，不自动读回已有计数；每次独立运行／重试均分配独立 `session_id`，多进程不共享同一日志文件。

## 当前事件字段

- **身份**：`session_id`、`step_index`、`timestamp_utc`、`tool_name`、`backend_name`。
- **阶段**：`phase` 为 `exploration`、`verification` 或 `other`。
- **调用与输出**：`inputs`、`output_text`（真实返回给宿主的序列化文本，供审计与 `inspector_ui` 查看）、`elapsed_ms`、`error`。
- **净荷统计**：`payload_chars`、`payload_tokens`、`cumulative_payload_tokens`。
- **范围与截断**：`truncated`、`truncation_notes`，显式记录上游观察范围截断与预算限制。
- **局部图与状态快照**：`nodes`（`TraceNodeSnapshot`）、`edges`（`TraceEdgeSnapshot`，区分 `cites`、`bib_coupling` 与混合相似度边）、`clusters`、`status_summary`。

## Token 口径说明

- `payload_tokens` 在安装 `tiktoken` 时采用 `cl100k_base` 精确分词统计工具返回文本长度（未安装时回退字符启发式估算，并由评测运行器显式标记 `payload_token_count_method`）。
- 工具净荷不等于宿主大模型账单；端到端评测由 `eval/run_agentic.py` 从宿主 CLI 返回的真实 `provider_api_usage` 独立核算 `prompt_tokens`、`completion_tokens` 与 `cached_tokens`。

## 版本管理

运行日志默认被 `.gitignore` 排除，本目录仅跟踪 `README.md` 和 `.gitkeep`。
