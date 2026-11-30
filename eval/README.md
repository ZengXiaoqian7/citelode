# 评测套件与运行指南（`eval/`）

本目录提供 CiteLode 从模块级确定性消融到真实宿主智能体端到端对照的完整评测套件。实验协议与真实评测结果汇总见 [`docs/experimental_results.md`](../docs/experimental_results.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)。

## 1. 主线评测入口一览

| 模块 | 用途 | 典型命令 |
| :--- | :--- | :--- |
| **`eval.build_refcompletion`** | 从只读缓存与受控预算采集防泄漏离线 SQLite 快照（`--mode refcompletion` 用于 E1/E2，`--mode e3` 用于 E3 任务全文补齐） | `.venv/bin/python -m eval.build_refcompletion --mode refcompletion --target-count 20 --dry-run` |
| **`eval.run_refcompletion`** | 在 `SnapshotBackend` 上离线运行 E1-A（7 组扩图/归一化/聚合消融）与 E1-B（扁平 Top-3 vs 跨簇锚点选种），输出 2,000 次目标级配对 Bootstrap 95% CI | `.venv/bin/python -m eval.run_refcompletion --snapshot-dir data/snapshots/refcompletion_v1 --output-dir outputs/e1` |
| **`eval.run_evidence_audit`** | 导出 `b1` vs `ours_full` 乱序盲审表 `blind.csv` 与 `key.json`，并在盲评后执行 SHA-256 指纹防篡改解盲与论文簇配对 Bootstrap / McNemar 统计检验 | `.venv/bin/python -m eval.run_evidence_audit --score outputs/e2_v2/blind_llm_judged.csv --key outputs/e2_v2/key.json --paired-stats --output-dir outputs/e2_v2` |
| **`eval.run_cold_start`** | 在全新空白临时 SQLite 上实测 `expand_by_coupling` 冷启动 HTTP 请求数与墙钟延迟 | `.venv/bin/python -m eval.run_cold_start --tasks q4 q5 --http-limit 70 --execute` |
| **`eval.run_agentic`** | 运行受控四臂端到端评测（支持 `claude`、`codex` 与 `scripted` 驱动，支持 `--neutral-system-prompt`、`--repeats` 与双口径 Token 记账） | `.venv/bin/python -m eval.run_agentic --driver claude --backend snapshot --snapshot-dir data/snapshots/e3_agentic_v2 --arms b0 b1 ours_no_sec_weight ours_full --neutral-system-prompt --max-turns 25 --repeats 3` |
| **`eval.run_e3_pool_audit`** | 对 E3 v2 多臂推荐并集执行物理隔离的跨模型全文盲态 Cranfield 真值审计与配对 Bootstrap 统计汇总 | `.venv/bin/python -m eval.run_e3_pool_audit --agentic-summary outputs/e3_v2/agentic_summary.json --tasks-file data/snapshots/e3_agentic_v2/tasks.jsonl --snapshot-dir data/snapshots/e3_agentic_v2 --output-dir outputs/e3_v2` |
| **`eval.run_dedup_eval`** | 多源异构文献去重 3 变体压力消融（`--mode stress`）与 30 题真实多源候选对审计导出（`--mode live`） | `.venv/bin/python -m eval.run_dedup_eval --mode stress --output-dir outputs/dedup_eval` |
| **`eval.freeze_e4_tasks`** | 校验并冻结 E4 naturalistic task suite 的 provenance、E3 overlap、schema 与 deterministic manifest | `.venv/bin/python -m eval.freeze_e4_tasks --check` |

E4 已改为两臂产品级对照（`bare_agent` vs `ours_full`），专用入口为 `eval.run_e4_product`。Pilot：`.venv/bin/python -m eval.run_e4_product --pilot --repeats 1 --workers 1`；全量：`.venv/bin/python -m eval.run_e4_product --repeats 2 --workers 1 --resume`。运行使用 unbounded budget（无宿主 turn cap / token cap / harness wall-clock timeout），并记录时间、tokens、MCP/native 工具调用。2026 年 OpenAlex keyless 日额度只适合测试；正式 live 运行应在本机环境注入 `OPENALEX_API_KEY`（例如从用户私有文件 `~/.config/citelode/openalex_api_key` 读取，切勿提交）。

## 2. 公开基准历史支线归档说明

前期面向官方 LitSearch（64,183 篇语料清点、6,760 个空标题 100% 精确恢复、283 万段落零错误流式规范化与 OpenAlex 全局被引计数核验）及 `BenchBackend` 离线向量底座的子包与审计文档已完整冻结于永久归档分支 [`archive/litsearch-bench-v1`](https://github.com/ZengXiaoqian7/citelode/tree/archive/litsearch-bench-v1)（提交 `c95f722`）。

## 3. 公平对照与审计纪律

1. **防泄漏物理隔离**：目标论文真值与盲审密钥仅保留在评测侧文件（`targets.jsonl`、`key.json`、`judgments.jsonl`），绝不进入 MCP 工具可见索引或盲态裁判目录。
2. **双口径 Token 透明记账**：严格区分本地工具返回净荷统计（`tiktoken:cl100k_base`）与宿主 CLI 真实模型账单（`provider_api_usage`）。
3. **离线快照与密钥卫生**：正式实验切片统一由 `SnapshotBackend` 只读挂载；任何运行清单均不写入 API Key 或认证请求头；新增真实 LLM/API 运行须事先确认模型与预算。
| **`eval.run_e4_pool_audit`** | E4 两臂推荐并集的 live OpenAlex/arXiv 证据包构建、Codex 空气隔离池化盲审、checkpoint 断点续判与任务级配对统计 | `.venv/bin/python -m eval.run_e4_pool_audit --judge-driver codex --model gpt-6.1-terra --workers 2` |
