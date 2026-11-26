# 本地实验与展示产物（内容默认不入 Git）

本目录按需保存离线与端到端实验输出，所有生成文件默认被 `.gitignore` 排除（仅跟踪本 `README.md`）：

- `outputs/cold_start/`：空白临时 SQLite 冷启动实测结果（`eval.run_cold_start`）。
- `outputs/e1/`：参考文献补全快照构建清单、7 组单变量消融与跨簇选种配对 Bootstrap 统计表（`eval.run_refcompletion`）。
- `outputs/e2/`：跨节原话定位预冻结条件（`cells.json`）、脱敏盲审表（`blind.csv` / `blind_llm_judged.csv`）、解盲密钥（`key.json`）与计分结果（`scores.json`）。
- `outputs/e3/`：宿主 CLI 三臂受控端到端对照结果（`comparison_summary.md` / `.csv`、`agentic_summary.json`）。
- `outputs/runs/` & `outputs/deterministic/`：Milestone 闭环归档（含内容寻址 `objects/http/*.bin.gz`）与第一级确定性评测产物（详见 [`docs/live_artifact_storage.md`](../docs/live_artifact_storage.md) 与 [`docs/deterministic_evaluation.md`](../docs/deterministic_evaluation.md)）。

已完成的实验核心指标汇总与复现命令已整理至受版本管理的 [`docs/experimental_results.md`](../docs/experimental_results.md)。
