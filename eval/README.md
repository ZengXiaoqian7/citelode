# 评测入口与人工核查

Track A 负责 `eval/run_deterministic.py`（模块消融），Track B 负责 `eval/run_agentic.py`（端到端对照与双口径 Token 记账）。评测协议参考 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)，组配置参考 [`configs/evaluation.toml`](../configs/evaluation.toml)。

共享解析入口为 src.config.load_settings/load_evaluation，四组构造参数和工具名校验由公共组定义提供，具体见 [`configs/README.md`](../configs/README.md)。B 的 cbbc53e 已接入运行器与文本可用性统计；A 确定性入口仍待实现，正式实验尚未执行。Live 的来源／规范文本可通过 [`LiveBackend 辅助方法`](../docs/live_backend.md) 取出，当前快照缓存不等于永久实验归档。

BenchBackend 已实现；数据包与向量空间约定见 [Bench 说明](../docs/bench_backend.md)。未来 A 入口须先校验固定数据包、为 DORIS 逐题传 query_id，再导出 get_index_manifest()；不得把未标注池外结果判为负例。当前仅完成构造语料测试，真实数据与模型尚未准备。Agent／LLM 实验须先报模型、强度、服务、提示词／工具、样本及预算并取得用户明确批准；Live 补验当前暂停。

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
