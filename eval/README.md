# 评测入口与人工核查

Track A 负责 `eval/run_deterministic.py`（模块消融），Track B 负责 `eval/run_agentic.py`（端到端对照与双口径 Token 记账）。评测协议参考 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)，组配置参考 [`configs/evaluation.toml`](../configs/evaluation.toml)。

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

以上为目标文件约定，不是现有实验结果。原始参考答案只在评测侧保存，禁止交给 Agent 可见工具。

## 每条人工核查字段

`run_id`、`question_id`、`group`、`paper_id`、`condition`、`snippet`、`section_title`、`source_record_id`、`document_version`、`source_url`、`supports_condition`（是／否／无法判定）、`attribution`（本文／前人／无法判定）、`agent_attribution`、`reviewer`、`disagreement_resolution`。

先双人独立核查重叠样本，再解决分歧。构造样例、真实检索样本和基准评测不能混在同一个质量指标中。
