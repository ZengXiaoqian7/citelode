# OpenAlex 替代计数来源与精确映射

更新：2026-11-26。用户安排不再等待 Semantic Scholar key，先进行匿名核验和接入实现。入口为 [`eval/enrich_openalex.py`](../eval/enrich_openalex.py)，HTTP／缓存／映射支撑为 [`eval/openalex_metadata.py`](../eval/openalex_metadata.py)。当前没有进行全量抓取、模型编码、Agent 实验或 Live 补验。

## 来源与范围

[OpenAlex Work](https://help.openalex.org/data/works/attributes/) 的 cited_by_count 是 OpenAlex 全库图中该 work 的施引计数，范围记录为 openalex_graph_global_work；它不是 LitSearch 局部入度，也不能视为全球所有文献的完整引用数。数值是本次获取时的观察，不是 LitSearch 发布时的历史计数。

[官方单实体查询](https://help.openalex.org/api/get-single-entities/)支持外部标识；[过滤接口](https://help.openalex.org/api/filtering/)支持批量 OR。当前 DOI／MAG 每批最多 100 个，arXiv 使用单实体请求；含逗号／竖线的 DOI 用单实体 URL 编码，避免把标识解释成过滤表达式。请求只选 id、doi、ids、display_name、cited_by_count、publication_year、locations。

[认证说明](https://help.openalex.org/api/authentication/)允许基本匿名查询，匿名预算按公网 IP 共享。免费 key 可在官网注册、验证邮箱后从 Settings → API key 自助获取，无需 Semantic Scholar 的申请审核。当前官方说明匿名预算 $0.10／天，免费账户 $1／天；额度会变化，实际 HTTP 限流和 Retry-After 为准。本入口默认一次请求，不因匿名小样本成功就自行执行全量。

CLI 默认读取进程环境 OPENALEX_API_KEY，不自动加载 .env。也可显式传 --api-key-file，读取一个 UTF-8 纯密钥文件；该参数优先于进程环境。文件只写一行原始 token，不加变量名或引号。当前用户采用 data/local/openalex_api_key.txt，已确认被 Git 忽略；本地编辑器输入避免终端未隐藏粘贴的问题。有 key 时放入 Authorization: Bearer 头，不放入 URL／报告／缓存。禁止 HTTP 重定向，密钥不随跳转发送。无 key 时正常尝试匿名请求，不代用户注册、发邮件或开通付费。

OpenAlex [元数据为 CC0](https://openalex.org/transparency)。这项许可只适用于补充的 OpenAlex 元数据，不替代 LitSearch、ACL 或论文正文各自的许可核实。

## 身份与计数政策

- 保留所有原始 s2: ID、行序、成员、出向引用、非空标题和答案，不加入 OA alias 或自动合并基准成员。
- 按 DOI → MAG → arXiv 精确查询。只有上一标识明确 not_found 才尝试下一个；传输错误、歧义、缺计数或标识冲突不是未收录，不自动换一种匹配掩盖问题。
- 原 DOI 缺失时，可从指定的固定 ACL 快照按精确 ACL ID 提取 DOI。归档的歧义 ID 排除；来源 revision／归档指纹绑定缓存。无此参数与有此参数是不同 lookup plan，不能混用缓存。
- 返回顺序不作为身份依据：按 ids、主 DOI、locations 中的 DOI／arXiv URL 验证；返回内容没有请求标识证据时整批失败。meta.count 与返回条数不一致时拒绝把截断结果登记成 not_found。
- 已有 DOI／MAG／arXiv 与返回的相应标识冲突，记 identifier_conflict_requires_review。MAG 对照既包括主 ids.mag，也包括 location.id 中的 mag: 来源标识；后者可证明已被合并的旧 MAG ID，不能仅因主 ID 不同就判冲突。多个 s2: 映射到同一 OA work，记 shared_work_requires_review，不自动接受计数或合并标签。
- 缺少可查询标识记 no_supported_identifier；没找到、无计数和未知保持未知。真实非负整数 0 可以使用，布尔／负数／null 不能变成 0。不做标题近似搜索。
- 一次 merge 明确选择 s2ag 或 openalex，只读一个对应缓存。OpenAlex 计数不与 S2AG／Crossref／局部入度混填；正文仍由原 S2ORC 提供，引用仍是原 LitSearch 观察范围。

## 命令与恢复

在 citelode 环境、项目根目录执行。下列变量指当前固定输入；另一个准备版本应相应更换路径并使用独立缓存。

```powershell
$litSearchPrep = "data/staging/litsearch/9573fb284a1026c998df47024b888a163f0f0e25/prep_20261125T052243Z_bb0ec54a4a"
$aclSnapshot = "data/raw/acl_anthology/a19cb456c5ebdf36a176ca8f3926687fcf0dbf73"
$openAlexCache = "data/cache/litsearch_openalex/9573fb284a1026c998df47024b888a163f0f0e25.sqlite3"

# 只检查标识路线，不联网，也不声称实际收录覆盖
python -X utf8 -m eval.enrich_openalex plan --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot

# 示例：最多 3 次请求、每批最多 10 个 ID；以后重复可复用检查点
python -X utf8 -m eval.enrich_openalex fetch --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --cache-path $openAlexCache --batch-size 10 --max-requests 3

# 计数、身份和标题解决后再合并；补丁目录须来自相同准备范围
python -X utf8 -m eval.enrich_litsearch merge --provider openalex --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --cache-path $openAlexCache --acl-titles-dir <acl_title_output_directory>
```

plan／fetch 的报告位于 data/staging/litsearch_openalex/<revision>/ 的独立目录；全局缓存位于 data/cache/litsearch_openalex/。每个响应压缩保存一次并随写入生成指纹，成功请求逐次提交；不逐题复制整库、重算原始 Parquet 或历史快照哈希。

fetch 默认 batch-size=100、max-requests=1、interval=1.1 秒、timeout=30 秒；max-requests=0 才显式允许全部剩余请求。429 立即停止，持久保存 Retry-After；缺失时客户端冷却 60 秒。401／403、传输或格式错误同样停止。续跑复用已观察标识，不重新请求 not_found；可进入其下一种确切标识路线。

返回码：plan 成功为 0；fetch 只有全部论文的计数均已通过身份校验才为 0，预算结束／未知／未命中／限流等为 1，配置或文件错误为 2。小批量请求全成功时仍可能返回 1，需同时读 requests_sent 和 observation_statuses。

merge 共用 [现有合并入口](litsearch_metadata.md)，并记录 work_id、匹配种类／标识、映射回的 CorpusID、实际标识证据、响应哈希和时间。OpenAlex 不返回 S2 CorpusID，因此 resolved_corpus_id 保持 null，单列 mapped_corpus_id，不能把本地映射冒充服务端 CorpusID 确认。原有 ACL 标题优先级保留。未解决元数据只产生 papers.incomplete.jsonl，始终不在这一步生成向量或正式 manifest。

## 2026-11-26 核验结果

- 固定 LitSearch 完整 64,183 篇。仅按原字段分配首选路线：DOI 34,891、MAG 21,564、arXiv 1,230、无上述标识 6,498。
- 加入固定 ACL 精确 DOI 后：DOI 35,911、MAG 21,258、arXiv 1,175、无支持标识 5,839。因此 58,344 篇具备当前支持的查询路线，**不等于已匹配 58,344 篇**。
- 先进行 3 次匿名通路探测：DOI 批量／MAG 批量／arXiv 单篇均 HTTP 200，测试 DOI 中有未命中，测试 MAG 未命中，arXiv 单篇找到计数。探测原始 JSON 独立留存，不计为正式缓存覆盖。
- 正式新入口再发出 3 次匿名请求，每次 10 个 DOI，均 HTTP 200；缓存 30 个 lookup：28 个得到源 work、2 个 not_found。加入论文已有标识的交叉检查后，27 篇为 found、1 篇冲突待核查；2 个未命中的 DOI 可继续其后备路线。
- 冲突示例为 s2:5763832，不能仅因 DOI 命中就覆盖已有标识矛盾。实际原始响应与映射已离线回放通过，没有追加网络请求。
- 正式缓存为 49,152 字节，报告为小型 JSON；未生成整份不完整语料副本、向量或数据包，未重新扫描全文／源哈希，也未调用 S2AG、模型或 Agent。

首轮 fetch 报告为 fetch_20261126T092203Z_9293c0d35e；缓存绑定 lookup_plan_sha256=f70bf1857c05a7e11cc941e7fc7eec72d5e28122aa9700b2b10eefdd39b22c72。未知／冲突和另外 5,839 篇缺映射仍待解决；不能删除这些论文缩减基准分母。若后续确认替代图也未收录，须共同明确未知计数的表示或实验协议，不在 Track A 私改冻结契约。

首轮新增 21 项离线回归通过，当时全量 265 项中 257 通过、8 项因 B 未合入跳过；原 S2AG／ACL 合并路径保持通过。最新回归及续跑记录见下文。

## 密钥接入后的续跑与复核

2026-11-26 后续用户已配置本地密钥文件。新增 --api-key-file 已实际通过带 key 请求验证，密钥内容未写入终端、报告或缓存。文件读取错误和格式错误只报告固定说明，不回显输入；UTF-8 BOM／换行可接受，空文件、多行或变量赋值格式不接纳。

本轮没有变更冻结契约或原始数据，实际完成：

- s2:5763832 的旧 MAG 2951660942 明确存在于原响应的 location.id，主 MAG 为 2556096037。按来源标识核对后该条可通过；旧 lookup JSON 在内存中从原响应补充证据，不改写历史响应。先前“1 篇冲突”是当时解析器的结果，不能继续作为当前缺口。
- 使用 key 续跑 20 次请求、每次最多 50 个 DOI，全部成功，无限流。连同之前 30 个 lookup，累计 1,030 个 lookup；按全部已知输入标识及多对一检查后，979 篇 found、21 篇标识冲突、12 篇 shared_work 待核查。预算到达后正常保留断点，返回 1 不代表这 20 次请求失败。
- v1 缓存仍保留；固定范围及源 archive 版本保持不变，原始分片／历史快照未重算哈希。

### 可选 ACL URL 路线

[OpenAlex location 说明](https://help.openalex.org/data/locations/)支持按 locations.landing_page_url 查询。--include-acl-url 显式启用精确 ACL 页面路线，作为 DOI／MAG／arXiv 未命中后的后备：查询 canonical URL 及历史 aclweb.org 形式，返回记录必须带同一 ACL ID 的官方 URL 证据，不能按标题相似度合并。每篇 6 种 URL、每批最多 16 篇，保持 OR 值不超过 100。

该选项使用独立 policy=exact_external_id_v2_acl_url 和 lookup plan。它给 5,657 篇添加了可尝试路线，另 182 篇仍无支持标识；**这不是计数收录覆盖提升**。实际 ACL 小样本及已知论文 URL 都未命中；已知论文的 DOI 记录只保留 doi.org location，是 URL 缺失的真实例子。MAG 旧 ID 的单篇／过滤查询也可能未命中，因此只能将成功响应中的 location 标识作为证据，不能把主 ID 不同解释成计数已解决或伪造新查询映射。

默认参数继续兼容 v1 缓存。新路线可用 seed 子命令纯离线导入旧响应：目标必须为空、原范围／计划必须匹配、所有请求标识必须属于新计划；重新解析时保留原响应哈希和获取时间，并复制限流状态。旧缓存不改写，不再联网获取同一批响应。seed 失败的目标不能作为已完成快照，需先核查错误。本次实际复用 23 个响应，网络请求 0；旧、新缓存各 647,168 字节，不是逐题快照。

```powershell
$openAlexCacheV2 = "data/cache/litsearch_openalex/9573fb284a1026c998df47024b888a163f0f0e25_acl_url.sqlite3"

# 下列 seed 已执行，目标非空时不再重复；保留供新版本范围准备时参考
python -X utf8 -m eval.enrich_openalex seed --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --seed-cache-path $openAlexCache

# 本地只读复核，不联网、不复制 papers 或全文
python -X utf8 -m eval.enrich_openalex audit --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2

# 后续有界续跑示例；会读取已保存的本地密钥文件
python -X utf8 -m eval.enrich_openalex fetch --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --api-key-file data/local/openalex_api_key.txt --batch-size 50 --max-requests 20
```

v2 对应的 merge 也须显式传 --include-acl-url，否则缓存范围校验拒绝混用。plan／seed／audit 不读取 key，也不联网，成功返回 0；这不表示全部论文计数已解决。

实际 audit_20261126T112640Z_3008797671 写出 239 条复核记录：182 无支持标识、24 等待后备查询、21 标识冲突、12 多对一。crosswalk_review.jsonl 为 72,632 字节，保留输入标识及来源证据，没有复制完整语料、读取答案或把待复核项计入 found。源 fetch 报告为 fetch_20261126T112154Z_cfc49f2d26，离线 seed 报告为 seed_20261126T112406Z_61b56a0573。

本轮新增 11 项回归，OpenAlex 测试共 32 项；全量 276 项中 268 通过、8 项因 B 未合入跳过。新增密钥文件、合并 MAG 证据、旧缓存只读兼容、ACL URL／请求上限、离线 seed 和只读 audit 边界均通过；原 S2AG／ACL 路径继续通过。未运行编码器／Agent、Live 补验或正式质量评测。

## 分阶段获取、连接中断与来源分页

后续真实续跑先后遇到两种独立问题，成功请求均已提交：

- TLS 连接提前关闭，诊断为 SSLEOFError。默认仍不重试；显式 --transport-retries 2 时，最多对连续传输中断做 2 次退避重试（2、4 秒）。每次尝试单独留档并计入 max-requests；只处理可识别的连接／超时类错误，不重试 HTTP 429、认证或格式错误。
- 一批请求返回 meta.count=101、results 仅 100 条。默认继续拒绝；显式 --split-truncated-batches 时保存被截断响应，拆小待查询批次再请求，后续成功才登记查到／未查到。拆批也计入总上限；单一标识仍截断或预算已到时停止，不把漏页记为 not_found。真正一标识多 work 仍为 ambiguous。

--lookup-kinds doi mag 只调度指定路线，未查询的首选标识不能被跳过。指定路线耗尽返回 selected_routes_exhausted，并明确其他后备仍待处理；这不表示全部论文计数已解决。此选项不改变 lookup plan／缓存范围。request_policy 记录实际批量、预算、限速、超时和重试／拆批配置，transport_failures 与 truncated_batch_splits 单列。

```powershell
python -X utf8 -m eval.enrich_openalex fetch --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --api-key-file data/local/openalex_api_key.txt --lookup-kinds doi mag --batch-size 100 --max-requests 650 --timeout 45 --transport-retries 2 --split-truncated-batches
```

audit 现在逐条记录原始标题／年份／外部标识、具体冲突字段及双方取值、多对一组的全部成员和各自源记录、下一条待查询标识。原始成员和矛盾记录保留；不同标题／不同 DOI 碰到同一 OA work 的情况也存在，因此多对一不能直接当作重复论文合并。原始语料只做轻量元数据读取，不扫描／复制全文或逐文件重算哈希。

已用单篇和批量各一次查询验证 /locations 的旧 MAG 路线：mag:2951660942 返回 work_id=https://openalex.org/W2556096037；同批另一个待核查 MAG 未返回记录。此通路可以为后续补充精确来源证据，但当前尚未自动用于消除其他冲突，也没有将未命中填零。原始核验响应分别保存在 openalex_probe/20261126T121337Z 与 20261126T121637Z。

标题方面，[S2ORC 标题补丁](s2orc_title_recovery.md)另找回 39 个原空标题。2026-11-26T12:05:41Z 的只读缓存快照显示，其余 32 篇中有 15 篇已有可供后续合并的有效 provider 标题，17 篇仍无有效观察。它只是获取过程中的可用性快照，不是已应用的补丁或最终数据包；后续身份冲突／多对一复核仍可能改变可接纳范围。

## 当前 DOI／MAG 阶段结束结果

末轮 fetch_20261126T114810Z_4661fd5e2b 已于选定路线耗尽后结束：selected_routes_exhausted，共尝试 576 次请求（上限 650），20 次传输中断全部恢复、6 次分页拆批，无 HTTP 限流。该数包含失败／拆批尝试，不能当作成功批次数；全部原始响应和断点保留。arXiv／ACL 后备没有在该轮调度，也没有用新查询掩盖身份冲突。

当前缓存共有 57,255 个 lookup。结束后的 audit_20261126T122709Z_d431c583be 对全部 64,183 篇得到：

- found 49,287；这是已通过身份检查的计数覆盖，不是召回质量结果。
- not_requested 9,931，尚需后备路线；no_supported_identifier 182。
- not_found 297；ambiguous 14。
- identifier_conflict_requires_review 4,119：MAG 4,104、arXiv 5、DOI 10。
- shared_work_requires_review 353，分属 170 个多对一组；不自动合并任何原生论文。

复核 JSONL 为 8,064 条、7,530,626 字节，只包含已有问题／待后备／无标识记录，不包括所有从未查询的论文；完整未知分母仍以 64,183 篇的状态统计为准。当前 v2 缓存为 33,976,320 字节，旧 v1 缓存和历史报告保留，未逐题备份数据库。

随后已实际运行一次离线 merge，显式应用 ACL＋S2ORC 两份标题补丁并使用当前 OA 观察：

- 完整保留 64,183 行及原顺序、344,703 条引用、原摘要和所有原非空标题。
- 49,287 个有效计数，包括 3,358 个真实零；其余 14,896 行计数为 null，不填零。
- 补回 6,747 个原空标题：ACL 6,689、S2ORC 39、有效 provider 19；目前仍缺 13 个标题。
- 输出为 papers.incomplete.jsonl，metadata_complete=false、ready_for_bench=false；未写正式 manifest、正文副本或向量。原始准备和查询／标签没有改写。

实际目录为 data/staging/litsearch_enriched/9573fb284a1026c998df47024b888a163f0f0e25/merge_20261126T122740Z_d4c4478870/，含元数据、来源、未解决列表及 verification.json，合计约 116 MB。结构复核逐行对照当前准备与新输出，验证 ID 顺序、引用／摘要／非空原文不变；没有重算原始 Parquet 或历史文件哈希。metadata_revision 为 a747f432f78671bb5c17ec28f5ea0505e3152768db07d254ffd8999dbd89cdbd。

本阶段 OpenAlex 新增 11 项回归至 43 项，S2ORC 标题另有 9 项；全量 296 项中 288 通过、8 项因 B 未合入跳过。后续应继续补查 arXiv／ACL／旧 MAG 来源映射，核查冲突及多对一；仍需解决 13 个标题、5 篇正文源错误、许可、题集划分和获准模型向量。当前不是完整数据包或正式质量评测。

## 后续来源 location 核验

上述为 DOI／MAG 阶段快照。后续独立 [MAG／arXiv 来源映射](openalex_locations.md)完成 13,947 个待决原生标识的来源查询，并显式接入 audit／merge；该阶段有效计数 51,837（净增 2,550），12,346 个未知，空标题余 7 个。再经全部标题补齐及 [明确查询范围／DBLP 标识补全](count_enrichment.md)，最新有效计数为 53,176、未知 11,007、空标题 0；新增证据导致的冲突与旧结果撤回均如实计入，不自动合并身份或覆盖旧缓存。请求预算、原始记录、最新产物和剩余工作见各阶段说明及 [计划](plan.md)。
