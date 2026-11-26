# 评测套件与运行指南（`eval/`）

本目录提供 CiteLode 从模块级确定性消融到真实宿主智能体端到端对照的完整评测脚本。实验协议与真实评测结果汇总见 [`docs/experimental_results.md`](../docs/experimental_results.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)。

## 核心评测入口一览

| 模块 | 用途 | 典型命令 |
| :--- | :--- | :--- |
| **`eval.build_refcompletion`** | 从只读缓存与受控预算采集防泄漏离线 SQLite 快照（`--mode refcompletion` 用于 E1/E2，`--mode e3` 用于 E3 端到端任务全文补齐） | `.venv/bin/python -m eval.build_refcompletion --mode refcompletion --target-count 20 --dry-run` |
| **`eval.run_refcompletion`** | 在 `SnapshotBackend` 上离线运行 E1-A（7 组单变量扩图/归一化/聚合消融）与 E1-B（扁平 Top-3 vs 跨簇锚点选种），输出目标级 2,000 次配对 Bootstrap 95% CI | `.venv/bin/python -m eval.run_refcompletion --snapshot-dir data/snapshots/refcompletion_v1 --output-dir outputs/e1` |
| **`eval.run_evidence_audit`** | 导出 `b1` vs `ours_full` 乱序盲审表 `blind.csv` 与 `key.json`，并在标注后执行 SHA-256 指纹防篡改解盲算分 | `.venv/bin/python -m eval.run_evidence_audit --score outputs/e2/blind_llm_judged.csv --key outputs/e2/key.json --output-dir outputs/e2` |
| **`eval.run_cold_start`** | 在全新空白临时 SQLite 上实测 `expand_by_coupling` 冷启动 HTTP 次数与墙钟延迟 | `.venv/bin/python -m eval.run_cold_start --tasks q4 q5 --http-limit 70 --execute` |
| **`eval.run_agentic`** | 运行受控多臂端到端评测（支持 `claude`、`codex`、`scripted` 与 `milestone1` 驱动，支持 `--neutral-system-prompt` 与双口径 Token 记账） | `.venv/bin/python -m eval.run_agentic --driver claude --backend snapshot --snapshot-dir data/snapshots/e3_agentic_v1 --arms b0 b1 ours_full --neutral-system-prompt` |
| **`eval.run_deterministic`** | 面向 `BenchBackend` 固定数据包（LitSearch / DORIS-MAE）的确定性模块评测入口（详见 [`docs/deterministic_evaluation.md`](../docs/deterministic_evaluation.md)） | `.venv/bin/python -m eval.run_deterministic --help` |
| **`eval.run_dedup_eval`** | 多源异构文献去重精确率／召回率评估辅助脚本 | `.venv/bin/python -m eval.run_dedup_eval --help` |

## 公平对照与审计纪律

1. **防泄漏隔离**：目标论文真值与盲审密钥仅保留在评测侧文件（`targets.jsonl`、`key.json`），绝不暴露给 MCP 工具或盲态裁判。
2. **双口径 Token 透明记账**：严格区分本地工具返回净荷统计（`tiktoken:cl100k_base`）与宿主 CLI 真实模型账单（`provider_api_usage`），默认禁用事后伪造重建审计（`skip_posthoc_audit=True`）。
3. **来源归档与密钥卫生**：`milestone1` 归档按原始响应 SHA-256 存储至 `objects/http/*.bin.gz`（详见 [`docs/live_artifact_storage.md`](../docs/live_artifact_storage.md)）；任何运行清单均不包含 API Key 或认证请求头。
