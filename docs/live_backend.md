# LiveBackend：来源、缓存与文本范围

更新：2026-11-28。实现为 [`live_backend.py`](../src/backends/live_backend.py)，HTTP／SQLite 支撑为 [`live_http.py`](../src/backends/live_http.py)。公共六方法保持同步，返回类型遵循 [`src/contracts.py`](../src/contracts.py)。

## 已实现的能力

- OpenAlex 元数据搜索与 arXiv Atom 候选发现，按 canonical ID 去重，以 RRF（k=60）融合来源排名。
- OpenAlex ID／URL、DOI、现代及旧格式 arXiv ID／URL解析；修订版本从工作身份中分离。字典始终以原输入为键。
- 标题查询使用 OpenAlex 的 scoped exact search，再做完整标题核对；保留数字、Part I/II 等差别。多篇同名或查询范围不完整时报明确错误，不随意取第一篇。
- 元数据批量查询与联合施引查询，每个 OR 过滤器最多 100 个目标。跨分块施引集合去重；范围不完整时不把各块总数相加冒充联合总数。
- ID 批量查询读取 meta.merged_ids 的官方旧 ID → 存续 ID 映射。完整 ID 过滤未返回的项记录为该次查询未观察到，不为每个缺失 ID 再发一次请求；截断批次仍保留单条补查。用于判断缺失的缓存列表超过 600 秒会重查，不将 HTTP 200 的空列表伪记为 404；显式 resolve_papers 仍独立解析并传播真实错误。[官方合并规则](https://help.openalex.org/api/get-single-entities/)
- SQLite 缓存响应、论文、身份别名、合并覆盖、规范化文档与来源记录。别名合并原子写入，刷新元数据仍保留登记的引用／别名合并结果。
- 同一 arXiv／DOI 的多条 OpenAlex 记录归入已登记的 canonical ID，保存引用／别名并集；读取时修复旧缓存中的冲突别名。只使用已证明的类型化身份，不依靠相似标题合并。不同来源页面与联合列表返回前再次按 canonical ID 去重。
- native arXiv／ar5iv HTML 段落解析、真实摘要回退和明确无文本状态。全文中的仓库链接被动提取至缓存节点，正文获取不访问这些仓库。

## 配置与调用

后端接收显式参数，不读取 `.env` 或进程环境。调用入口先使用共享加载器：

```python
from src.config import load_settings
from src.backends.live_backend import LiveBackend

settings = load_settings(overrides={"backend.mode": "live"})
with LiveBackend(**settings.backend_kwargs()) as backend:
    nodes = backend.resolve_papers(["arxiv:2305.18290"])
```

推荐构造参数为 `cache_path`、`mailto`、`api_key`，供运行时后端工厂直接调用。`timeout`、`cache_ttl_seconds`、`max_retries`、`max_pages` 和 `include_arxiv_search` 是显式 Python 参数；它们尚未映射到共享 TOML schema。默认缓存 TTL 为 86400 秒，单个列表查询最多 100 页，arXiv 搜索单次最多观察 15 个候选并批量预热元数据。缓存为 `:memory:` 时不生成数据文件；仓库内运行时默认位于 `data/cache/live.sqlite3`，独立安装运行时默认位于用户缓存目录 `~/.cache/citelode/live.sqlite3`。

服务端运行时已接入共享设置，可调用 `create_backend(settings=settings)`；显式 `create_backend("live", **settings.backend_kwargs())` 也保留兼容。API key 来自进程环境，`.env` 不自动读取。

## 已核验的官方请求规则

- [OpenAlex 认证](https://help.openalex.org/api/authentication/)：支持匿名基础查询；key 通过 Bearer header 发送，不放查询 URL。错误密钥／权限错误直接报告，不静默改用匿名身份。
- [分页](https://help.openalex.org/api/paging/)：使用支持的 per_page≤100；初始 cursor=*，后续 cursor 页需要 key。未配置 key 时保留第一页并明确截断，不擅自绕过认证续取。
- [过滤](https://help.openalex.org/api/filtering/) 与 [单条查询](https://help.openalex.org/api/get-single-entities/)：OR 最多 100 值，支持 DOI、arXiv ID lookup；本实现的列表查询明确使用 corpus=all。
- [arXiv API](https://info.arxiv.org/help/api/user-manual.html) 和 [请求频率](https://info.arxiv.org/help/api/tou.html)：Atom 元数据由官方 endpoint 获取；默认客户端在本进程内按来源域名族独立限速——`export.arxiv.org` 串行且间隔至少 `3.0` 秒，`arxiv.org` 静态 HTML 间隔 `1.0` 秒，`ar5iv.labs.arxiv.org` 间隔 `0.5` 秒，`api.openalex.org` 间隔 `0.12` 秒，并统一处理 `429`／`Retry-After`。限速约束的是请求**发起速率**：起点时戳在锁内串行盖章后网络往返允许跨线程在途重叠，因此 `expand_by_coupling` 的逐基石施引查询与 `locate_evidence` 的多篇 HTML 抓取可在并发波次中执行（`CouplingOptions.acquisition_workers`，仅在后端声明 `thread_safe_acquisition` 时启用），采集结果始终按确定性计划序合并，输出与串行完全一致。
- 缓存存储透明使用双射帧头 `zlib` 压缩（`\x00CLZ1:`）保存大于 256 B 的 `http_body`，兼容读取旧版未压缩 BLOB；可通过 `python -m src.backends.live_http --compact` 原地无损压缩旧缓存库。
- [ar5iv](https://ar5iv.labs.arxiv.org/)：只提供单个修订版本，不能保证与指定 vN 一致。指定修订时只接受最终 URL 确认该版本的 native HTML；不使用 ar5iv 充当指定版本。

默认至多重试两次暂时性传输错误、429 或部分 5xx；尊重 Retry-After。冷却时间超过 10 秒时直接报告 retry_after，由调用方之后重试，不在冷却结束前重发。成功与明确的 404／410 响应可缓存；404／410 响应及摘要／无文本回退记录最多缓存 600 秒，避免长期掩盖后来可用的正文。暂时错误不会缓存为成功。请求头不入缓存，跨主机重定向不转发认证头。

真实 ar5iv 页面也可能以 HTTP 200 返回标题为 No content available 的空 article。仅对这一明确不可用模板回退真实摘要；保存原始 200、哈希与 explicit_no_html_content 原因，不改写成 404。该响应按原获取时间限制缓存最多 600 秒。普通空文章／其他解析错误仍报错，防止误把转换故障当作无正文。

## 元数据不足与失败规则

OpenAlex 响应必须明确含有非负被引数及参考文献列表。缺字段、损坏 JSON／Atom、网络／认证失败都抛出 LiveBackendError 子类。字典可省略明确不存在的单条记录，或完整 ID 过滤未返回的条目；后者保留查询范围与来源说明，截断查询不能据此省略。

真实扩图中观察到摘要倒排索引位置缺口。按 [OpenAlex 字段说明](https://help.openalex.org/data/works/attributes/)，它只提供词项及其位置；本实现保守地停用无法完整重建的该条摘要，并在来源 reason 标注 text_withheld，仍保留有效引用元数据。负数／非整数／冲突位置仍报错。arXiv 正文或 Atom 摘要可独立补齐文本；不跨缺口拼接出可引用原话。

当前 PaperNode.cited_by_count 为整数，没有未知值表示。对已存在但尚未被 OpenAlex 收录的 arXiv 论文，缓存 Atom 来源后抛 LiveMetadataUnavailableError；联邦搜索若还有可用条目，则返回这些条目并标注遗漏范围。不会为未收录条目编造被引数 0。**把这些论文作为完整图候选需要先共同扩展未知度数契约**；已被 OpenAlex 收录且真实被引数为 0 的论文可正常处理。

date_to 分别过滤 OpenAlex 的 publication_date 和 arXiv 的 submittedDate；附加 arXiv 元数据时可使用该次已观察到的更早发布日期。它不是“截至该日的历史引用图”快照，当前引用计数仍是采集时的观测。

## 正文、摘要与无文本

正文只解析已识别的 LaTeXML `article.ltx_document`，不将浏览器验证页或普通错误页面当作全文。支持段落、列表项、图／表标题、层级章节标题栈（`citelode-html-v2`）和文本数学表达；去除导航、脚本、摘要重复段与参考文献目录。`Related Work` / `Preliminaries` / `Baselines` 正文完整保留其祖先标题路径，交由宿主智能体结合上下文做归属判断。此处没有 PDF／OCR 或任意出版社网页解析。

各段文本按 Unicode NFC 和空白规范化，按文档顺序以两个换行连接为 normalized_text；章节标题单独保存在 section_title。char_offset 是此 normalized_text 中的 Unicode 字符位置，返回时再次验证切片，不表示原始 HTML 字节偏移。

- 已取得并解析正文：source_scope=fulltext。
- 支持的 HTML 来源明确 404／410，或论文没有受支持的 arXiv HTML 来源，且有真实摘要：abstract_fallback，并说明限制。
- 以上条件下连摘要也没有：空 PagedResult，source_note 以 no_text_available 开头。
- 来源超时、403／5xx、转换结果无法解析：若其他受支持来源也未成功则抛错，不伪装成无文本或摘要未匹配。另一来源成功时保留此前失败说明。

## 来源记录与复现边界

除六方法外，LiveBackend 提供两个只读辅助方法，供测试和后续评测审计使用，不增加 MCP 工具或 CorpusBackend 抽象方法：

- get_source_records(paper_id)：来源 URL、可用的 HTTP 状态、真实获取时间／尝试时间、内容 SHA-256、来源类型、版本及失败原因；合并别名的既有来源仍可查询。
- get_document_record(paper_id)：规范化文本、段落、原始 HTML SHA-256、normalization_version、来源 URL和版本。ar5iv 标为 ar5iv_single_version_unverified，native URL 未明确版本时保留未知；摘要回退标为 metadata_snapshot，不冒充某版全文。

缓存不是永久历史归档。正式评测仍需固定并另存运行所依赖的来源／规范文档与参数快照；这些辅助记录不代表当前共享结果已经具备完整 SourceRecord 模型或跨进程排名快照。

正式离线评测与现场无网演示通过 [`SnapshotBackend`](../src/backends/snapshot_backend.py)（由 [`eval/build_refcompletion.py`](../eval/build_refcompletion.py) 从缓存与受控预算导出只读 SQLite 切片）固化来源、时间边界与脱敏运行清单；同时 `CachedHTTPClient.cached_response(..., include_expired=True, expected_sha256=...)` 支持按 SHA-256 只读核验历史缓存字节与重定向后的来源 URL，不触发联网或刷新 TTL。

## 验证与评测覆盖

- **离线契约与异常边界单测**（[`tests/test_live_backend.py`](../tests/test_live_backend.py)）：使用确定性模拟 HTTP 传输层与真实 SQLite／HTML 解析，验证 OpenAlex / DOI / arXiv 身份解析、同源多 Work ID 合并、100-ID 批量分块、429 `Retry-After` 限速与负缓存、native HTML `citelode-html-v2` 层级解析、`v1 → v2` 零网络内存升级及 `ar5iv` 版本安全边界。
- **空白缓存冷启动与在线连通性**（[`eval/run_cold_start.py`](../eval/run_cold_start.py) & `citelode doctor --live`）：支持在全新空白临时 SQLite 上实测真实网络 RTT 下的 HTTP 请求数与墙钟耗时（实测结果见 [`experimental_results.md`](experimental_results.md) 第 1 节）。匿名访问受上游公共池速率约束，日常使用建议配置 `CITELODE_OPENALEX_MAILTO` 或环境变量 `OPENALEX_API_KEY`（参见 [OpenAlex 官方认证说明](https://help.openalex.org/api/authentication/) 与 [错误说明](https://help.openalex.org/api/errors/)）。
