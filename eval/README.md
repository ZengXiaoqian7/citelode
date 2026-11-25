# 评测入口与人工核查

Track A 负责 `eval/run_deterministic.py`（模块消融），Track B 负责 `eval/run_agentic.py`（端到端对照与双口径 Token 记账）。评测协议参考 [`docs/ARCHITECTURE_AND_PLAN.md`](../docs/ARCHITECTURE_AND_PLAN.md) 与 [`docs/evaluation.md`](../docs/evaluation.md)，组配置参考 [`configs/evaluation.toml`](../configs/evaluation.toml)。

共享解析入口为 src.config.load_settings/load_evaluation，四组构造参数和工具名校验由公共组定义提供，具体见 [`configs/README.md`](../configs/README.md)。A 的 run_deterministic.py 已接入设置与协议，B 的 cbbc53e 已接入 Agent 运行器与文本可用性统计；正式质量实验尚未执行。Live 来源／规范文本可通过 [`LiveBackend 辅助方法`](../docs/live_backend.md) 取出，当前快照缓存不等于永久实验归档。

BenchBackend 数据包与向量空间约定见 [Bench 说明](../docs/bench_backend.md)。A 入口已校验固定数据包、为 DORIS 逐题传 query_id 并导出 get_index_manifest()；不得把未标注池外结果判为负例。当前仅完成构造语料测试，真实数据与模型尚未准备。Agent／LLM 实验须先报模型、强度、服务、提示词／工具、样本及预算并取得用户明确批准；Live 补验当前暂停。

## 已实现的第一级入口

[确定性评测说明](../docs/deterministic_evaluation.md)列出独立 queries／judgments JSONL、三个 suite、共同种子／图观察、失败统计、MRR 深度和贪心 alpha-nDCG 分母。默认只使用预计算查询向量，不运行模型或 Agent；expansion 在当前 A 可用，section／diversity 需要 B 的实际算法。运行会创建独立 outputs/deterministic/det_<UTC>_<uuid>，保留预测、真实后端观察、逐题指标及完整配对差值；不覆盖先前尝试。

## 单题预检与五题真实 Live 闭环

联合分支已提供固定顺序的 milestone1 入口；它直接调用服务对象，不调用 LLM，也不包含 MCP stdio 握手或宿主决策验收。当前 Live 补验暂停，以下命令仅供之后恢复时使用：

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
  http_requests.jsonl              # 实际 HTTP 读取事件，含缓存命中与错误响应
  raw_sources.json                 # 关联本轮共享 gzip 对象及历史缺口
  snapshot.json
  result.json
```

schema 1.1 默认取消逐题全库复制，原始响应按未压缩 SHA 保存至 run 内 objects/http/*.bin.gz，跨题去重，raw_objects.json 列出对象与两种校验值。元数据／段落／来源／规范文档仍保留完整 JSON，使用紧凑序列化。HTTP 在读取时留存字节，不能用同 URL 的较新页面代替旧版本；暖缓存仅有哈希而缺字节的历史来源会明确标为 unavailable。

只有显式添加 --backup-cache，才在整轮结束保存 run 根目录唯一的 cache_snapshot.sqlite3.gz；SQLite 在线备份包含已提交 WAL，原始临时副本随后回收。该选项要求一份共享文件型缓存；备份失败保留题目结果，但 summary.artifact_errors 非空、all_complete=false，CLI 返回非零。它表示整轮末状态，不是每题历史，仍不是自动回放器。

同名题目每次使用独立 session，不删除旧日志；失败步骤、部分结果与初始化错误仍落盘。源码哈希追踪联调代码，导出不含 API key 或认证请求头。cache_before 记录缓存存在性与大小，复用条件结合 fetched_at 解释；默认不为可变主库另扫完整 SHA。gzip 对象复用写入时校验值，避免收尾重复读取大文件。完整格式、范围与旧产物保留约定见 [存储说明](../docs/live_artifact_storage.md)。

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
