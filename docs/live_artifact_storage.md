# Live 联合运行的归档与存储

更新：2026-11-24。适用于 integration/ab-live 的 milestone1 固定流程；不改变 CorpusBackend、TraceEvent、HTTP 缓存格式或现有历史尝试。

## 已确认的问题

原实现每题 snapshot() 都完整备份同一个累积 SQLite。2026-11-24 本地只读盘点：outputs/runs 约 16.93 GB，其中 15 份 tasks/*/cache_snapshot.sqlite3 共约 15.59 GB，占约 92%。这才是主要重复来源；未据此删除任何历史文件。

主缓存约 1.93 GB，http_body 约 1.46 GB，规范 documents 约 8.4 MB。不能把全部体积归因于正文 JSON，也不能在实际压缩前保证最终小于 200 MB。这里使用十进制 GB，与 GiB 不混用。

## 默认行为：逐题索引，整轮共享响应对象

MilestoneArtifacts schema 从 1.0 增加到 1.1：

```text
outputs/runs/m1_<UTC>_<uuid>/
  manifest.json
  attempts.json
  summary.json
  checksums.json
  raw_objects.json
  objects/http/<sha256前两位>/<原始字节sha256>.bin.gz
  tasks/<题目>/
    task.json
    steps/*.json
    trace.json
    papers.json
    passages.json
    sources.json
    documents.json
    http_requests.jsonl     # 确实经过 HTTP 客户端读取时生成
    raw_sources.json
    snapshot.json
    result.json
```

默认不生成 SQLite 全库副本。HTTP 原始响应按**未压缩字节**取 SHA-256，以 gzip 保存；相同内容在同一 run 内只写一次，跨题共享，跨 run 保持独立。状态、来源和请求事件分开记录，相同空响应体不等于相同 HTTP 状态。

CachedHTTPClient 的观察回调在实际读响应时触发，覆盖网络成功、缓存命中、404／410、429／5xx 等收到的错误响应。发生重试、覆盖或 JSON 解析后驱逐之前，原字节已落盘；传输层失败没有收到字节时仍由步骤错误记录说明。归档失败向上传递，不能因此多发一次网络请求。

http_requests.jsonl 记录请求／最终 URL、状态、原获取时间、观察时间、缓存命中、重试序号、原始哈希和对象路径。仅记录 content-type、etag、last-modified、retry-after 响应头，不复制请求认证头／API key，也不保存 Set-Cookie 等无关头。

papers／passages／sources／documents JSON 保留原有字段和文件名，改用紧凑序列化；原话、Unicode 位置和来源记录不被裁剪。步骤输出、trace 与 manifest 仍可读。没有将源记录和规范文本混成一个不可核对的摘要。

## 暖缓存与历史版本的范围

缓存中的论文／规范文档可能直接命中，因此本轮未必重新执行 HTTP 读取。snapshot() 会将 sources.json 的来源哈希关联到已捕获对象，或只读匹配缓存中的原始字节；允许读取仍在库里的过期行，且支持重定向后的来源 URL。此读取不刷新 TTL、不写缓存、不联网。

不能因为 URL 相同就以最新正文替代旧版本。只有字节 SHA 与来源记录一致才关联；否则在 raw_sources.json 的 unavailable_historical_sources 中保留 hash_only 原因。没有哈希的来源另计 unhashed_source_record_count，不伪装成已持有原始证据。

raw_objects.json 列出 gzip 路径、原始／存储哈希和两种大小。raw_sources.json 是每题使用或关联的对象索引，sources.json 保留论文到来源的关系。工程 complete 只证明工具链和已执行归档无错误，**不证明全部历史来源都有原始字节**，覆盖缺口须一起报告。

原始响应包提供来源审计，不是自动重建全部后端状态的回放器。需要最终缓存的完整数据库状态时使用下面的显式选项。

## 可选整轮备份

仅 milestone1 支持 `--backup-cache`：

```powershell
python -X utf8 -m eval.run_agentic --driver milestone1 --backend live --backup-cache --output-dir outputs/runs --log-dir logs/live_m1
```

这只是以后获准运行时的命令形式，本轮没有执行真实 Live 试跑。开启后，在整轮结束、逐题后端关闭后，对同一个**文件型**缓存使用 SQLite 在线备份 API，再流式生成 run 根目录唯一的 cache_snapshot.sqlite3.gz。备份包含已提交 WAL 状态，附解压后与 gzip 的 SHA、大小和时间；临时未压缩文件用完即回收。该选项需要额外临时磁盘空间。

它表示整轮末的逻辑状态，不是每题历史状态。内存缓存或多个不同 SQLite 源不能假装成一份完整最终备份，显式报错；Fixture 无 SQLite 时标记 not_applicable。

请求了备份但备份失败时，保留已完成题目的结果，同时 summary.artifact_errors 列出归档错误，all_complete=false，CLI 返回非零。不能因为题目已跑通就隐去备份失败。

默认只记录缓存位置／体积及实际响应对象哈希，不为一个仍可变化的主库额外扫全文件 SHA，更不把忽略 WAL 的物理文件哈希当作逻辑快照。checksums.json 复用创建时已计算的不可变 gzip 对象校验值，避免收尾再次读取这些大对象；JSON／JSONL 则在最终状态计算校验值。

summary 另记 finalization_elapsed_ms 和 run_elapsed_ms，包含整轮备份／压缩及主体校验工作，最后小型元文件的写入在计时点之后；不能把挪出单题循环的收尾成本隐藏到平均题目耗时之外。备份同时记录 SQLite 逻辑快照开始／完成时间与压缩完成时间。

## 历史产物与共享主库

- 本轮不修改、覆盖、压缩迁移或删除已有尝试和主缓存；旧 checksums.json 仍对应旧格式。
- “最新一个库包含全部过去状态”不是成立的清理依据：缓存条目会过期、更新或被驱逐，别名／规范文档也可能改变。保留 JSON 与哈希不等于保留所有原始网页。
- 后续若清理，先逐来源核对各尝试需要的字节／版本，导出和校验可独立使用的压缩对象或归档，再确定可删副本。删旧快照会使旧校验清单缺文件；应保留清理／迁移记录，不能重写旧清单冒充原快照完整。
- gzip 对象去重只在新 run 内进行，不创建跨 run 的隐式依赖，因此移走一个新 run 不会破坏另一个。
- 共享 live_cache 表和 http_body 字节格式保持原样。主库的 zlib 行压缩留给独立、有版本标记和旧读端兼容验证的改动，避免暂停中的 A 分支误读新格式。无需为本次修复迁移主库。

## 验收

[test_source_archive.py](../tests/test_source_archive.py) 使用构造响应／临时 SQLite：验证跨题去重、同 URL 两版本、缓存命中、过期／重定向读取、错误响应和凭据过滤、写失败不重试、默认零全库备份、显式仅一份 gzip、WAL 一致性、备份失败和 CLI 非零；全部不访问公开网络。

原有 [产物测试](../tests/test_milestone_artifacts.py)继续验证实际 Live 类／A 耦合的离线挂载、全文切片、来源字节和校验值。[计划](plan.md)记录实际测试结果；Live 补验与 Agent 实验均保持暂停。
