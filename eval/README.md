# 评测入口与人工核查

Track A 负责 `eval/run_deterministic.py`（模块消融），Track B 负责 `eval/run_agentic.py`（端到端对照与双口径 Token 记账）。评测协议参考 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)，组配置参考 [`configs/evaluation.toml`](../configs/evaluation.toml)。

共享解析入口为 src.config.load_settings/load_evaluation，四组构造参数和工具名校验由公共组定义提供，具体见 [`configs/README.md`](../configs/README.md)。B 的 cbbc53e 已接入运行器与文本可用性统计；A 确定性入口仍待实现，正式实验尚未执行。Live 的来源／规范文本可通过 [`LiveBackend 辅助方法`](../docs/live_backend.md) 取出，当前快照缓存不等于永久实验归档。

## 单题预检与五题真实 Live 闭环

联合分支已提供固定顺序的 milestone1 入口；它直接调用服务对象，不调用 LLM，也不包含 MCP stdio 握手或宿主决策验收。先运行一题，再运行内置五题：

```powershell
python -X utf8 -m eval.run_agentic --driver milestone1 --backend live --question-limit 1 --output-dir outputs/runs --log-dir logs/live_m1
python -X utf8 -m eval.run_agentic --driver milestone1 --backend live --output-dir outputs/runs --log-dir logs/live_m1
```

每次在 output-dir 下新建唯一 m1_<UTC时间>_<随机值> 目录；Python 调用未指定 output_dir 时位于日志目录的 milestone_runs 下。运行器会保存 manifest.json（代码提交、父提交、源码哈希、解释器、安全设置、题目／条件、session 映射、工具净荷计数方式）、attempts.json、summary.json、checksums.json，以及每题的：

```text
tasks/<序号与安全题目名>/
  task.json
  steps/01_search_and_cluster.json  # 输入、完整返回文本、错误、时间与执行状态
  steps/02_expand_by_coupling.json
  steps/03_locate_evidence.json
  trace.json
  papers.json
  passages.json
  sources.json
  documents.json
  snapshot.json
  cache_snapshot.sqlite3            # Live 时的完整一致性缓存备份，包含原始 HTTP 字节
  result.json
```

同名题目每次使用独立 session，不删除旧日志；失败步骤、部分结果与初始化错误仍落盘。运行目录和缓存均在忽略目录内；源码哈希用于追踪未提交的联调代码，导出不包含 API key 或请求认证头。manifest 的 cache_before 记录启动前文件存在性与大小，复用缓存还需结合来源 fetched_at 解释，不能仅凭文件存在就声称整题全热或全冷。缓存备份可能同时包含此前采集条目；它不是自动离线重放器。大文件校验使用分块读取。

Live 模式显式挂载 A 的真实 expand_by_coupling，不能退回 B 的 fallback。完成要求三步 trace 顺序正确、有实际取得的可检索文本且没有调用／单篇／归档错误；取得部分可用结果但有错误时为 partial，没有可用核验结果时为 failed。范围截断与摘要回退单列，不自动算调用失败。CLI 存在不完整题目时返回非零退出码。

运行器根据定位时的同一次后端观察统计文本可用性，不为统计再次下载正文。MATCH_FOUND 是词项定位结果，条件支持与本文／前人归属仍需人工核查；全局质量、真实 LLM usage 与 MCP 连接独立验收。当前单题／五题实际状态见 [进度](../docs/plan.md)。

逐题 elapsed_ms 包含后端初始化、三工具、来源快照留存和关闭；纯工具调用时间可从该题 trace 的 elapsed_ms 求和。两种口径不混作宿主端到端延迟，缓存获取条件也需单独说明。

当前真实试跑：首轮 m1_20261123T131514Z_365274a1b0 为 4 complete／1 partial；修复版 m1_20261123T151301Z_5a56856f1c 前四题通过，第五题遇 OpenAlex HTTP 429、Retry-After=31372 秒。用户选择先收尾、稍后补验。同一修复版整批 5/5 仍未达成，不拼接不同代码／获取条件的成功项冒充同批结果；后续遵守冷却，或在本地配置合法 API key 后复验。密钥不写入代码或产物，加载器不自动读取 .env。

## 正式实验建议的本地产物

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

以上为正式实验目标文件约定，区别于上面的 milestone1 产物。当前 TraceEvent 没有独立 run_id；milestone1 已在 manifest 记录 run/session 映射，其他入口按实际实现验收。日志字段见 logs/README.md。原始参考答案只在评测侧保存，禁止交给 Agent 可见工具。

## 每条人工核查字段

`run_id`、`question_id`、`group`、`paper_id`、`condition`、`snippet`、`section_title`、`source_record_id`、`document_version`、`source_url`、`supports_condition`（是／否／无法判定）、`attribution`（本文／前人／无法判定）、`agent_attribution`、`reviewer`、`disagreement_resolution`。

先双人独立核查重叠样本，再解决分歧。上述来源版本字段是审计目标，当前共享结果尚不完整导出，需由后端来源／版本清单补齐，不能伪造。构造样例、真实检索样本和基准评测不能混在同一个质量指标中。
