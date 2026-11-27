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

BenchBackend 数据包与向量空间约定见 [Bench 说明](../docs/bench_backend.md)。A 入口已校验固定数据包、为 DORIS 逐题传 query_id 并导出 get_index_manifest()；不得把未标注池外结果判为负例。v1 正式实证评测主线已基于只读防泄漏 `SnapshotBackend` 完成冷启动、E1、E2 与 E3 全套闭环（详见 [`docs/experimental_results.md`](../docs/experimental_results.md)）；与此同时，LitSearch 64,183 篇语料已完成清点、全部标题恢复、单份正文导出与 53,176 篇全局被引计数核验（剩余未知计数与预计算向量留待后续扩展，见 [数据准备入口](../docs/litsearch_preparation.md)）。任何新增 Agent／LLM 运行须先报模型、强度、服务、提示词／工具、样本及预算并取得用户明确批准；早期 Milestone-1 Live 第五题 429 补验保持暂停。

eval.enrich_litsearch 提供 fetch／merge 两个独立子命令，按 Semantic Scholar CorpusID 获取／合并有来源的全局被引数与缺失标题。支持预算、限速、持久进度及 429 冷却；不运行模型或读取查询答案。入口、实际限流结果和后续续跑步骤见 [元数据补全](../docs/litsearch_metadata.md)。

当前替代路线为 eval.enrich_openalex plan／fetch：按 DOI／MAG／arXiv 精确映射，支持固定 ACL 源 DOI、匿名小批量核验、断点与冲突审计。merge 显式选择 --provider openalex，保留原 s2: 身份及引用，不能混填两种图的计数；命令及实际覆盖见 [OpenAlex 说明](../docs/openalex_metadata.md)。

eval.openalex_locations 通过独立缓存继续核验旧 MAG／arXiv 的完整来源标识，按 work_id 复用或获取计数。两阶段共享请求预算；audit／merge 通过显式 --locations-cache-path 应用来源证据，不更改原缓存、跳过首选标识或自动消除多对一。规则和命令见 [来源映射](../docs/openalex_locations.md)。

eval.enrich_dblp 按原记录 key 核验 DOI／论文页，eval.enrich_count_sources 显式使用 OpenAlex 全部范围和独立缓存补取计数；原缓存只读、DBLP 标题矛盾／多 work 映射保留。真实查询范围差异、固定基线、合并参数及结果见 [计数补全](../docs/count_enrichment.md)。

后续增加可选 --include-acl-url、--api-key-file、seed／audit。前者绑定独立查询计划，seed 只向空目标离线复用旧响应，audit 输出原始元数据／冲突证据；都不自动运行模型或修改原语料。--lookup-kinds 可分阶段调度，显式 --transport-retries／--split-truncated-batches 可在总请求上限内处理已核验的断连／分页问题；最新通过数与缺口统一见来源说明和计划。

eval.match_acl_titles 提供固定版本 ACL 元数据归档获取与本地精确标题匹配，覆盖新旧编号、内联格式、DOI 冲突和来源记录；只补原空标题。输出小型补丁，可通过 enrich_litsearch merge 的 --acl-titles-dir 显式应用，独立于被引数补全。命令与离线打包含义见 [ACL 标题说明](../docs/acl_title_matching.md)。

eval.prepare_litsearch_documents 提供纯本地 check／export：全量绑定 S2ORC 成员及原始行定位，复用后端规范化和 Unicode 偏移检查，保留正文错误及余下空标题候选。check 只写报告，export 仅写一份原始正文投影，指纹随写入累计；不复制缓存或运行模型。范围与命令见 [正文检查与导出](../docs/litsearch_documents.md)。

显式 --repair-trailing-bibentry 只对位于所有合法 paragraph 之后的越界 bibentry 生成派生副本，保存 body_repairs.jsonl 原标注审计。原文／有效标注不变，原始快照和后端严格校验保留；段落重叠或其他错误不能因此降级成成功。

eval.match_s2orc_titles 将剩余空标题的原始 title 标注按精确 CorpusID／定位复核，生成独立小型补丁；唯一标题才接纳，多标题／缺失／非法标注继续未解决。merge 显式接收 --s2orc-titles-dir，保留原文和独立来源，不依赖全局计数已补齐。实际 39 条补丁与剩余 32 条见 [S2ORC 标题恢复](../docs/s2orc_title_recovery.md)。

## 公平对照与审计纪律

1. **防泄漏隔离**：目标论文真值与盲审密钥仅保留在评测侧文件（`targets.jsonl`、`key.json`），绝不暴露给 MCP 工具或盲态裁判。
2. **双口径 Token 透明记账**：严格区分本地工具返回净荷统计（`tiktoken:cl100k_base`）与宿主 CLI 真实模型账单（`provider_api_usage`），默认禁用事后伪造重建审计（`skip_posthoc_audit=True`）。
3. **来源归档与密钥卫生**：`milestone1` 归档按原始响应 SHA-256 存储至 `objects/http/*.bin.gz`（详见 [`docs/live_artifact_storage.md`](../docs/live_artifact_storage.md)）；任何运行清单均不包含 API Key 或认证请求头。

eval.prepare_source_overlays 根据已保存的原始 ID 来源快照补齐剩余标题，并按原 S2ORC PDF 的明确 arXiv 修订号准备正文替代；不联网、读取标签或改变计数。merge／正文准备通过 --source-overlays-dir 显式接入。全部空标题及单份正文导出的实际结果见 [外部来源补丁](../docs/source_overlays.md)。

[确定性评测说明](../docs/deterministic_evaluation.md)列出独立 queries／judgments JSONL、三个 suite、共同种子／图观察、失败统计、MRR 深度和贪心 alpha-nDCG 分母。默认只使用预计算查询向量，不运行模型或 Agent；expansion 在当前 A 可用，section／diversity 需要 B 的实际算法。运行会创建独立 outputs/deterministic/det_<UTC>_<uuid>，保留预测、真实后端观察、逐题指标及完整配对差值；不覆盖先前尝试。

## 建议的本地产物

```text
outputs/runs/<run_id>/
  manifest.json          # 组别、题目、版本、配置、数据和宿主
  answer.json            # 最终回答及执行状态
  usage.jsonl            # 逐调用 usage，未知字段为 null
  metrics.json           # 逐题指标与计算版本
  attempts.jsonl         # 失败、重试与总消耗
outputs/audits/
  protocol.json          # 全量或抽样、样本框与分母
  evidence_reviews.jsonl
```

以上为目标文件约定，不是现有实验结果。当前 TraceEvent 没有独立 run_id，运行器需在 manifest 中记录 session 对应关系；日志字段见 logs/README.md。原始参考答案只在评测侧保存，禁止交给 Agent 可见工具。

## 每条人工核查字段

`run_id`、`question_id`、`group`、`paper_id`、`condition`、`snippet`、`section_title`、`source_record_id`、`document_version`、`source_url`、`supports_condition`（是／否／无法判定）、`attribution`（本文／前人／无法判定）、`agent_attribution`、`reviewer`、`disagreement_resolution`。

先双人独立核查重叠样本，再解决分歧。上述来源版本字段是审计目标，当前共享结果尚不完整导出，需由后端来源／版本清单补齐，不能伪造。构造样例、真实检索样本和基准评测不能混在同一个质量指标中。
