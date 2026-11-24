# 运行轨迹规范（内容默认不入 Git）

当前规范以 [`src/trace_logger.py`](../src/trace_logger.py) 的 `TraceEvent`、`TraceLogger.log_call()` 和 `read_trace_events()` 为准，整体职责见 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md)。早期归档不作为日志规范。

## 文件与写入

- 文件名为 `trace_<session_id>.jsonl`，UTF-8，每行一个 JSON 对象，时间戳为 UTC。
- 调用方可传入 session_id；未传入时 logger 自动生成。当前事件没有独立 run_id 字段，运行器应在运行清单中记录 run 与 session 的对应关系。
- 当前字段名为 **step_index**，不是 sequence。单个 logger 实例从 1 递增，以线程锁保护步号、累计量和写入。
- logger 对同名文件追加，但不会自动读回已有计数。因此调用方应为每次独立运行／重试分配新 session_id，不依赖重启自动续号。多进程不共享同一日志文件。
- `read_trace_events()` 读取 JSON 行，跳过空行，不存在的文件返回空列表；它目前不校验重复步号或混合会话，不应描述为严格审计校验器。

## 当前事件字段

- 身份：`session_id`、`step_index`、`timestamp_utc`、`tool_name`、`backend_name`。
- 阶段：`phase` 为 exploration、verification 或 other；当前可由工具名推断，也可显式指定。
- 调用：`inputs`、`elapsed_ms`、`error`。错误由调用方传入；logger 不会自动捕获任意异常。
- 净荷：`payload_chars`、`payload_tokens`、`cumulative_payload_tokens`。
- 范围：`truncated`、`truncation_notes`，说明观察数据的截断，不代表现实引文图完整。
- 图与结果：`nodes` 使用 TraceNodeSnapshot；`edges` 使用 TraceEdgeSnapshot；另有 `clusters`、`status_summary`。耦合返回类型见 [`track_a_integration.md`](../docs/track_a_integration.md)。

`log_call()` 接收真实 output_text 并计算字符数，调用层负责计时、提供图与截断状态。当前事件不保存 output_text 全文；若需要回放完整问答，应由运行器另存原始回答，不能从字符数重建内容。

## Token 口径与限制

当前有 tiktoken 编码器时使用 cl100k_base；否则使用字符启发式估算。事件尚未记录计数方法，所以 payload_tokens 不能一概称为宿主模型的精确 Token 用量。它也不是 API 账单或全对话累计 usage。

milestone1 在独立 manifest 中记录实际计数方法与 run/session 映射，并另存三步完整输出、来源和规范文档；现有 TraceEvent 字段保持。产物与失败判定见 [评测入口](../eval/README.md)。该驱动不调用 LLM，model_usage 为 null。

schema 1.1 的 HTTP 原始字节位于 run 内共享 gzip 对象，逐题来源索引保留版本／缺口；默认不复制 SQLite，全库备份为显式整轮选项。新旧归档均不改变 trace 格式，详见 [存储说明](../docs/live_artifact_storage.md)。

cumulative_payload_tokens 是同一 logger 实例的工具返回量累加；phase_token_totals 是其分阶段统计。正式评测前需要单独记录计数方法、API usage 与失败／缺失范围。logger 未接入计量开关，当前 TOML 不能改变这一限制。

## 版本管理

运行日志默认被 `.gitignore` 排除，此目录只跟踪 README 和 .gitkeep。需分享的演示样例应先检查输入与密钥等内容，再另行归档。代码或序列化字段发生变化时，同步更新本说明和读取方测试。
