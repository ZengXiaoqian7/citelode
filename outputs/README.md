# 本地实验与展示产物（内容默认不入 Git）

本目录按需保存离线与端到端实验输出，所有生成文件默认被 `.gitignore` 排除（仅跟踪本 `README.md`）：

- `outputs/cold_start/`：空白临时 SQLite 冷启动实测结果（`eval.run_cold_start`）。
- `outputs/e1/`：参考文献补全快照构建清单、7 组单变量消融与跨簇选种配对 Bootstrap 统计表（`eval.run_refcompletion`）。
- `outputs/e2_v2/`（及初版 `outputs/e2/`）：跨节原话定位预冻结条件（`cells.json`）、脱敏盲审表（`blind.csv` / `blind_llm_judged.csv`）、解盲密钥（`key.json`）与论文簇配对统计结果（`scores.json`）。
- `outputs/e3_v2/`（及初版 `outputs/e3/`）：宿主 CLI 四臂 96 会话端到端对照与跨模型池化全文盲审结果（`e3_v2_summary.md` / `.csv`、`pool_judgments.json`、`agentic_summary.json`）。
- `outputs/dedup_eval/`：多源异构文献去重 3 变体压力消融与候选对审计表（`eval.run_dedup_eval`）。
- `outputs/runs/` & `outputs/deterministic/`：多臂端到端运行摘要与第一级确定性评测产物（详见 [`docs/evaluation.md`](../docs/evaluation.md)）。

已完成的实验核心指标汇总与复现命令已整理至受版本管理的 [`docs/experimental_results.md`](../docs/experimental_results.md)。
