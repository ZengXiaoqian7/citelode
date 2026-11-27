# 评测套件与运行指南（`eval/`）

本目录提供 CiteLode 从模块级确定性消融到真实宿主智能体端到端对照的完整评测套件。实验协议与真实评测结果汇总见 [`docs/experimental_results.md`](../docs/experimental_results.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)。

## 1. 主线评测入口一览

| 模块 | 用途 | 典型命令 |
| :--- | :--- | :--- |
| **`eval.build_refcompletion`** | 从只读缓存与受控预算采集防泄漏离线 SQLite 快照（`--mode refcompletion` 用于 E1/E2，`--mode e3` 用于 E3 任务全文补齐） | `.venv/bin/python -m eval.build_refcompletion --mode refcompletion --target-count 20 --dry-run` |
| **`eval.run_refcompletion`** | 在 `SnapshotBackend` 上离线运行 E1-A（7 组扩图/归一化/聚合消融）与 E1-B（扁平 Top-3 vs 跨簇锚点选种），输出 2,000 次目标级配对 Bootstrap 95% CI | `.venv/bin/python -m eval.run_refcompletion --snapshot-dir data/snapshots/refcompletion_v1 --output-dir outputs/e1` |
| **`eval.run_evidence_audit`** | 导出 `b1` vs `ours_full` 乱序盲审表 `blind.csv` 与 `key.json`，并在盲评后执行 SHA-256 指纹防篡改解盲算分 | `.venv/bin/python -m eval.run_evidence_audit --score outputs/e2/blind_llm_judged.csv --key outputs/e2/key.json --output-dir outputs/e2` |
| **`eval.run_cold_start`** | 在全新空白临时 SQLite 上实测 `expand_by_coupling` 冷启动 HTTP 请求数与墙钟延迟 | `.venv/bin/python -m eval.run_cold_start --tasks q4 q5 --http-limit 70 --execute` |
| **`eval.run_agentic`** | 运行受控多臂端到端评测（支持 `claude`、`codex`、`scripted` 与 `milestone1` 驱动，支持 `--neutral-system-prompt` 与双口径 Token 记账） | `.venv/bin/python -m eval.run_agentic --driver claude --backend snapshot --snapshot-dir data/snapshots/e3_agentic_v1 --arms b0 b1 ours_full --neutral-system-prompt` |
| **`eval.run_deterministic`** | 面向 [`BenchBackend`](../docs/bench_backend.md) 固定数据包（LitSearch / DORIS-MAE）的确定性消融评测入口 | `.venv/bin/python -m eval.run_deterministic --help` |
| **`eval.run_dedup_eval`** | 多源异构文献去重精确率／召回率评估脚本 | `.venv/bin/python -m eval.run_dedup_eval --help` |

## 2. 公开基准离线数据准备子包（`eval/litsearch_prep/`）

面向官方 LitSearch 64,183 篇语料的 Parquet 清点、ACL/S2ORC/DBLP 精确身份标题恢复、S2ORC 全文规范化导出与 OpenAlex 全局被引计数审计脚本统一位于 [`eval/litsearch_prep/`](litsearch_prep/)，各步骤命令与跨源核验漏斗详见 [`docs/litsearch_data_audit.md`](../docs/litsearch_data_audit.md)。

## 3. 公平对照与审计纪律

1. **防泄漏物理隔离**：目标论文真值与盲审密钥仅保留在评测侧文件（`targets.jsonl`、`key.json`、`judgments.jsonl`），绝不进入 MCP 工具可见索引或盲态裁判目录。
2. **双口径 Token 透明记账**：严格区分本地工具返回净荷统计（`tiktoken:cl100k_base`）与宿主 CLI 真实模型账单（`provider_api_usage`），默认禁用事后重建审计（`skip_posthoc_audit=True`）。
3. **内容寻址归档与密钥卫生**：`milestone1` 归档按未压缩字节 SHA-256 存储至 `objects/http/<sha2>/<sha256>.bin.gz`（详见 [`docs/live_backend.md`](../docs/live_backend.md)）；任何运行清单均不写入 API Key 或认证请求头；新增真实 LLM/API 运行须事先确认模型与预算。
