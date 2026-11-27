# LitSearch 图元数据补全与来源合并

更新：2026-11-27。入口为 [`eval/enrich_litsearch.py`](../eval/enrich_litsearch.py)，S2AG 的 HTTP／SQLite 支撑为 [`eval/s2ag_metadata.py`](../eval/s2ag_metadata.py)。输入为第一阶段[本地准备](litsearch_preparation.md)的完整语料和 metadata_requests.jsonl，查询与答案不参与请求或合并。

当前不再等待 Semantic Scholar key，已按用户安排接入 [OpenAlex 替代来源](openalex_metadata.md)，先完成匿名小批量核验和代码。下面 S2AG fetch 命令保留为可选历史路线，未继续请求；merge 默认为 s2ag，显式 --provider openalex 时只读 OA 缓存并保留独立计数／身份来源，不混填两个图的数值。

标题可显式组合 --acl-titles-dir 和 --s2orc-titles-dir：先应用 ACL 的 6,689 条，再应用 [原始 S2ORC 标注恢复](s2orc_title_recovery.md)的 39 条，最后使用所选 provider 的有效观察补剩余空标题；不覆盖原非空原文，也不因标题完整就填造计数。

当前已实际完成全 64,183 行的 OpenAlex 离线合并。[扩大查询范围及 DBLP 精确来源补全](count_enrichment.md)后，53,176 个计数有效、11,007 个未知保持 null；最后 7 个标题通过 [外部精确来源补丁](source_overlays.md)补齐，空标题仍为 0。输出仍为 papers.incomplete.jsonl，不将它标为正式可加载数据包；旧阶段覆盖保留在各自来源文档中。

--source-overlays-dir 显式接入原 ID 来源核验的标题补丁，位于 ACL／S2ORC 补丁之后、provider 标题之前；原空值和原始 externalids 必须相同，不接受覆盖非空原文或与其他补丁重叠。标题证据单独保存，不把 DBLP／Crossref 计数填入 OpenAlex 图。

后续通过 [查询范围及 DBLP 标识补全](count_enrichment.md)继续核验计数，merge 须同时显式传入 --count-enrichment-cache-path、--dblp-cache-path、--count-baseline-dir；后者固定为生成 DBLP 原 key 目标的旧合并目录。新 API 视图和派生来源记录在 count_enrichment 与逐行 provenance 中，缺失、身份矛盾和多对一继续保留。

后续可通过 --locations-cache-path 显式应用 [原始 MAG／arXiv 来源映射](openalex_locations.md)，仅用于 OpenAlex provider；所有计数和 location 分别保留缓存路径／响应指纹，缺失和多对一继续保留。原 work 缓存及既有合并产物不覆盖，最新覆盖见来源记录和计划。

## 来源与固定范围

使用 [Semantic Scholar Academic Graph 官方批量接口](https://api.semanticscholar.org/api-docs/) `POST /graph/v1/paper/batch`，按 `CorpusId:<id>` 请求 paperId、corpusId、title、citationCount、externalIds、year；fields 放在 URL 查询参数，IDs 放在 JSON 请求体。官方接口单次最多 500 个论文 ID、响应最多 10 MB。

选择该来源是因为 LitSearch 本身使用 Semantic Scholar CorpusID，可以直接验证返回 corpusId 是否等于原请求 ID。不同 ID 的合并／跳转只记为 identity_mismatch，不自行改写语料、相关答案或 canonical ID，也不使用近似标题匹配。

全局计数指该来源图中的 citationCount，不是当前 LitSearch 语料的入度，也不是全球所有文献的完整引用数。API 持续更新，缓存保存实际获取时间和原始响应；不能把当前抓取值声称为 LitSearch 2024 发布时的计数。

## 获取、限速与恢复

示例在项目根目录及已激活的 citelode 环境执行。将 `<prep_id>` 替换成 input_integrity_ok=true 的准备目录。先在终端进程环境中配置 `SEMANTIC_SCHOLAR_API_KEY`；这是 Semantic Scholar 数据服务的 key，和模型 key 分开。CLI 不自动加载 .env，不在参数、报告或缓存中写请求密钥。

```powershell
$litSearchPrep = "data/staging/litsearch/9573fb284a1026c998df47024b888a163f0f0e25/<prep_id>"
$litSearchMetadataCache = "data/cache/litsearch_metadata/9573fb284a1026c998df47024b888a163f0f0e25.sqlite3"

# 先获取一批，默认每批 500；全量尚未完成时返回 1 并保留进度
python -X utf8 -m eval.enrich_litsearch fetch --preparation-dir $litSearchPrep --cache-path $litSearchMetadataCache --max-batches 1

# 显式允许处理全部剩余 ID
python -X utf8 -m eval.enrich_litsearch fetch --preparation-dir $litSearchPrep --cache-path $litSearchMetadataCache --max-batches 0
```

- 默认串行，两个请求开始时间至少相隔 1.1 秒；命令重启也读取上次请求开始时间。可通过 interval 调慢，不能低于 1 秒；默认单请求超时 30 秒。
- 每批成功后独立提交缓存；重启只请求没有观察记录的 ID。HTTP 200 的 null、缺计数或身份不匹配是已观察结果，不自动反复请求；后续需单独解决，或在明确准备新快照时使用新缓存。
- HTTP 429 立即停止，不在进程内反复重试或长时间等待。Retry-After 支持秒数和 HTTP 日期；如果缺少该头，采用本地 60 秒冷却，并注明这是客户端回退值。冷却时间保存到缓存，尚未到期时重启不会联网。
- 401／403、其他 HTTP 错误、传输错误和无效批量 JSON 同样停止；已经提交的批次保留，不把失败批次当作空论文或零被引。
- API 响应长度必须与请求长度一致，按位置和 corpusId 双重核对后才能登记。缓存绑定数据 revision、完整有序 ID 指纹、官方 endpoint 及 fields，拒绝混用其他范围或已有 Live SQLite 库。
- 返回码 0 表示本次要求的 ID 均已获得一个观察结果；还需检查 all_counts_resolved 和 observation_statuses。返回 1 表示预算用尽、限流、传输／响应错误或中断，2 表示输入、缓存或参数错误。fetch 完成不等于正式数据包已就绪。

[官方 API 介绍](https://webflow.semanticscholar.org/product/api)说明匿名调用共享限额，可能额外限流；新申请 key 的起始额度为每秒 1 次请求。匿名小样本成功不能保证全量批次成功。

## 缓存与审计存储

一个 SQLite 缓存集中保存批次请求的 ID、HTTP 状态、获取时间、压缩原始响应和标准化观察，每个 ID 保留首次观察。每次命令只另写一个很小的 fetch 报告，不复制整个缓存，不重复保存论文全文或逐题数据库。

每个新响应在内存中计算一次内容 SHA256 后压缩保存；这不是重读／逐文件检查大量既有数据。该入口不扫描原始 Parquet 或历史运行目录，也不重算原始文件哈希。输入范围指纹只依据本次读取的轻量 ID 流生成。

```text
data/cache/litsearch_metadata/<revision>.sqlite3
data/staging/litsearch_metadata/<revision>/<fetch_id>/report.json
```

缓存只属于本地准备阶段。正式来源清单另行冻结其内容与时间范围；原始 API [使用条款](https://www.semanticscholar.org/product/api/license)与 LitSearch 数据卡许可分别记录，不能相互替代。

## 离线合并

```powershell
python -X utf8 -m eval.enrich_litsearch merge --preparation-dir $litSearchPrep --cache-path $litSearchMetadataCache
```

merge 以只读方式打开元数据缓存，逐行保留原语料顺序和完整成员。有效全局计数必须为非负整数，真实 0 保留；未请求、未找到、缺计数或身份不符时保留 null 并写入 unresolved.jsonl，不用局部入度补齐。

可加 --acl-titles-dir 显式传入 [ACL 标题补丁](acl_title_matching.md)。先校验其数据 revision、有序 ID 范围、原始空标题、ACL ID 及小文件指纹，再应用补丁；之后仅对仍空的标题采用 S2AG 返回。ACL 标题在没有任何 S2AG 观察时也能应用，被引数仍为 null。来源分别记为 acl_exact_id／s2ag_fill_missing，未传该参数时保留既有行为。

官方非空标题和摘要保持原值；原 null 文本在后端字符串字段中转为空串。除显式 ACL 补丁外，仅在原始标题为空、API corpusId 精确一致且计数有效时采用 API 标题；仍缺标题时不生成占位文字。采用补充标题会改变这些论文的检索输入，因此在来源和实验协议中明确记录，不声称与官方原始标题／摘要输入逐字相同。BM25 与向量后续必须同时使用同一份最终文本。

```text
data/staging/litsearch_enriched/<revision>/<merge_id>/
  report.json
  papers.jsonl                 # 只有全部元数据通过时存在
  papers.incomplete.jsonl      # 有缺口时使用此名，保留全部论文
  metadata_provenance.jsonl
  unresolved.jsonl
```

两个 papers 文件互斥。来源文件逐篇记录标题来源、请求位置、响应哈希、获取时间和返回身份；写入时生成整体 metadata_revision 指纹，不再回读全部输出重算。report 引用原有查询／标签位置，合并过程不读取这些文件、不缩小 Recall 分母、不改写原始准备目录。

metadata_complete=true 仅表示标题和全局计数完整；正式数据包仍需许可确认、正文导出、冻结题集及获准编码器的向量。此阶段不生成 manifest 或模型向量，不执行质量评测或 Agent。

## 本轮实际结果与后续

2026-11-25 先以单次 3 篇匿名请求验证官方接口，HTTP 200，返回 ID、标题与计数可读；该探测不写入正式补全缓存，也不计入正式覆盖率。正式入口随后以 500 篇为首批请求，收到 HTTP 429；服务端未给 Retry-After，脚本记录本地冷却后退出，无重试，正式已观察论文为 **0／64,183**。报告与原始错误响应保存在上述忽略目录。

上述为 S2AG 阶段的历史状态。2026-11-26 用户安排不再等待该 key，转向 [OpenAlex](openalex_metadata.md)，S2AG 缓存原样保留且未继续请求。若未来重新选择 S2AG，须显式使用其缓存和 provider，不能将它与当前 OA 观察拼成统一计数来源。

本地新增 21 项模拟 HTTP／SQLite／输入边界测试全部通过；全量共 208 项，200 通过、8 项因 B 未合入跳过。真实 BenchBackend 也已使用手写二维向量加载构造的完整合并结果；这不等于真实数据补全成功或执行了模型实验。

上游 [S2ORC 官方仓库](https://github.com/allenai/s2orc)声明其自身采用 ODC-By 1.0；这项来源信息已核实，但不据此自动补写整个 LitSearch 查询／正文数据包的许可。相关待办继续保留。
