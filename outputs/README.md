# 实验证据产物（v2 核心证据已入库，可第三方复核）

本目录保存离线与端到端实验输出。**自 2026-11-29 起，v2 正式实验的核心证据文件纳入版本管理**，使 [`docs/experimental_results.md`](../docs/experimental_results.md) 中报告的所有数字可被第三方独立复核，无需重跑实验：

## E4 artifact policy

E4 product-comparison runs keep only distilled evaluation artifacts in Git (`outputs/e4_pilot/` and `outputs/e4_full/`): `agentic_summary.json`, comparison tables, operator summaries, and any future blind-adjudication tables. Raw Claude session transcripts, MCP trace JSONL, per-session SQLite caches, fetched fulltext, and network caches remain local under `logs/e4_*/` or `data/cache/` and are intentionally ignored by Git. The committed artifacts must be sufficient to audit scores and cost accounting, but not expected to byte-level replay live web/OpenAlex acquisition.

## 已入库（`git log` 可查）

- `outputs/cold_start/`：空白临时 SQLite 冷启动实测结果（`results.json` / `results_q5.json`，采集并发化改造前的测量值）。
- `outputs/e1/`：参考文献补全 280 次消融运行的逐次记录与配对 Bootstrap 输入（`summary.json`，约 3 MB）、汇总表（`summary.csv` / `summary.md`）。**未入库**：`build_manifest.json`（16 MB 快照构建溯源，快照本体无法随仓库分发，单独留存无独立复核价值）。
- `outputs/e2_v2/`：预冻结条件（`cells.json`）、脱敏盲审表（`blind.csv` / `blind_llm_judged.csv`）、人工复核子集（`human_subset_blind.csv`，当前未填写）、解盲密钥（`key.json` / `human_subset_key.json`）、LLM 评审理由（`llm_judge_rationales.json`）与配对统计结果（`scores.json`）。
- `outputs/e3_v2/`：四臂 96 会话端到端对照的完整证据链——逐会话记录（`runs/` 96 份与汇总 `agentic_summary.json`）、池化盲审真值（`pool_judgments.json`、逐候选 `pool_ckpt/`）、审计表（`pool_audit_sheet.csv`）与最终对比表（`e3_v2_summary.*` / `comparison_summary.*`）。
- `outputs/e3_v2_jbf/`：裁判侧全文回填精化后的同构证据链——29 篇原摘要孤本候选以 arXiv HTML 全文重判（`pool_judgments.json` 与逐候选 `pool_ckpt/`），75 篇证据未变候选逐字命中检查点；实验报告第 4 节数字以本目录为准。
- `outputs/dedup_eval/`：去重三变体压力消融审计表与清单。

## 仍不入库

- 原始会话轨迹（`logs/`，约 229 MB）：包含完整对话上下文，体积过大；`outputs/e3_v2/runs/` 的逐会话记录已蒸馏出全部指标与判定输入，原始轨迹可向作者索取。
- `outputs/e1/build_manifest.json`、初版 `outputs/e2/` / `outputs/e3/`、`outputs/milestone1_live*/`、`outputs/claude_smoke/` 等被 v2 正式实验取代的中间产物。
- `data/`（快照与缓存，约 1.9 GB）与 `logs/` 保持本地。

已完成的实验核心指标汇总与复现命令已整理至 [`docs/experimental_results.md`](../docs/experimental_results.md)；指标口径与实验协议见 [`docs/evaluation.md`](../docs/evaluation.md)。
