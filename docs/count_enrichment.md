# OpenAlex 查询范围与 DBLP 标识补全

更新：2026-11-27。入口为 [`eval.enrich_dblp`](../eval/enrich_dblp.py)和 [`eval.enrich_count_sources`](../eval/enrich_count_sources.py)。本阶段只获取公开元数据、核验标识及离线合并；不读取查询标签、运行编码器／Agent 或改变共享契约。

## 查询范围与独立缓存

[OpenAlex Work 属性](https://help.openalex.org/data/works/attributes/)及[查询默认规则](https://help.openalex.org/data/works/pulled/)说明默认列表视图存在过滤。当前代码将新查询显式固定为 corpus=all、include_pulled=true，以保留固定 LitSearch 成员的可核验记录；不据此筛选／删除基准论文。被引数字段仍来自 OpenAlex，同一 work 的计数来源保持，不混填 DBLP 或其他图的计数。

实际 4 次配对探测保存在 count_probe/20261126T155523Z：20 个旧未命中 work ID，默认视图 0 命中，显式视图 20 命中；20 个旧未命中 DOI 从 0 命中变为 12 命中。新返回记录中分别有 5／1 个 is_xpac=true、0 个 is_pulled=true；小样本证明旧未命中不等于未收录，不能外推成全库已补齐。

旧 *_acl_url.sqlite3、*_locations.sqlite3 只读。新计数 SQLite 位于 cache/litsearch_count_enrichment/<revision>.sqlite3，scope 同时绑定原生查询计划、DBLP 固定目标范围、明确 API 视图和新解释策略；默认视图下的负结果不能作为新视图的负结果。原响应只在各自缓存集中压缩保存，新来源不用逐题备份或复制旧库。

## DBLP 原始标识核验

固定基线 merge_20261126T152506Z_9b2a2be3b1 的未知计数中，选取带原 DBLP ID 且属于 not_requested／no_supported_identifier／not_found 的 3,562 篇，共 3,554 个唯一原记录 key。此选择不使用标签或已知答案，不把已有身份冲突、歧义、多对一当作可自动重映射记录。

[DBLP 官方 SPARQL](https://blog.dblp.org/2024/09/09/introducing-our-public-sparql-query-service/)实际字段为 doi、documentPage、primaryDocumentPage、title。先前用 primaryElectronicEdition 的小样本只返回标题，随后通过原记录属性核验改正；没有把缺属性解释为无论文。已完整保存 3,554 个 key：209 个有 DOI，0 个有 arXiv 链接，3,419 个有其他官方论文页。共尝试 76 次请求，低于 80 次上限；连接中断有界恢复，没有跳过 HTTP 限流或人机验证。

独立 cache/litsearch_dblp/<revision>.sqlite3 绑定基线和目标摘要，按原 key 保存原始 SPARQL 响应及指纹。Windows 使用 [`fetch_dblp_windows.ps1`](../eval/fetch_dblp_windows.ps1)的正常系统 TLS 校验；只允许官方 HTTPS SPARQL endpoint，不关闭证书验证或附带任何 key。

计数候选使用原始标识，以及经 DBLP 原 key＋基线标题一致性核验后的 DOI／论文页；标题只统一 NFC、空白、大小写和末尾句点。按论文统计，2,682 篇标题一致、880 篇继续待复核；后者不会引入 DBLP 新路线。官方论文页用精确 URL 查询 OpenAlex，响应须重复对应 landing_page_url／pdf_url，不能按标题搜索猜测身份。

## 合并与冲突规则

- 原首选 DOI 保持优先。新增路线只作用于原未解决成员，避免未查询的新链接阻断原有已通过记录。
- 每个返回 work 继续检查原 DOI／MAG／arXiv 及已有 location 证据；同 work 的新增标识证据单独留档，原缓存不改写。
- 同一个 DBLP 记录／原始 ACL 页面指向不同 work、与原候选 work 不同，或原生标识仍冲突，均保留待复核；不选一个有计数的版本掩盖矛盾。
- 所有 64,183 个原生成员共同重新检查多对一，新证据可能使旧成功记录转入待复核；不只累加新成功。
- 未知仍为 null，真实零为整数 0；原 ID、引用、摘要和非空标题保持。查询／API／预算错误与未收录分别留存。

## 运行与产物

```powershell
# 固定旧合并作为 DBLP 目标基线；新合并不覆盖它
python -X utf8 -m eval.enrich_dblp fetch --preparation-dir <prep> --baseline-dir <fixed_baseline_merge> --cache-path <dblp_cache> --batch-size 50 --max-requests 10 --transport-retries 2 --split-truncated-batches

python -X utf8 -m eval.enrich_count_sources fetch --preparation-dir <prep> --baseline-dir <fixed_baseline_merge> --cache-path <native_oa_cache> --locations-cache-path <native_location_cache> --dblp-cache-path <dblp_cache> --enrichment-cache-path <new_count_cache> --acl-source-dir <acl_snapshot> --include-acl-url --api-key-file data/local/openalex_api_key.txt --max-requests 10 --transport-retries 3 --split-truncated-batches

# 两入口 audit 均只读、不联网；fetch 的请求／重试／拆批共用预算
# enrich_litsearch merge 沿用原缓存、location 与三份标题补丁参数，并显式追加：
# --count-enrichment-cache-path <new_count_cache> --dblp-cache-path <dblp_cache> --count-baseline-dir <fixed_baseline_merge>
```

DBLP 报告位于 staging/litsearch_dblp/，新计数报告与 crosswalk_changes.jsonl 位于 staging/litsearch_count_enrichment/。scope 绑定固定目标范围，报告另记当次已观察的 DBLP key 数和实际派生计划指纹；新增 source 行可继续断点获取，历史 key 不重写。原始大型分片／已有正文不重复算哈希、不再次导出。

完整新合并仍使用独立目录，计数／派生标识／查询范围及每个响应的缓存来源分别保存。当前 5 次预检查询 489 个 DOI，473 个返回匹配，经全库身份核验净增加 398 篇，达到 52,235 篇；该数是过程快照，最终覆盖在本页后续记录及 [计划](plan.md)维护。

## 本轮完整获取及合并结果

本轮实际保存全部 19,523 个候选查询：DOI 489、MAG 6,039、work ID 124、精确论文页 URL 12,871。预检 5 次、主获取 196 次，共 201 次 OpenAlex 请求，低于包含预检的 240 次上限；4 次 TLS 断连在有界重试后恢复，197 次 HTTP 200，无 HTTP 429。DOI 返回 473 个匹配／16 个未命中，MAG 为 1,465／4,574，work ID 全部 124 个匹配，URL 为 1,116 个匹配／11,754 个未命中／1 个歧义。这里是查询观察数，不是新增可用论文数；未命中仅针对本轮确切标识和视图，不能外推为图中一定没有该论文。

DBLP 缓存为 1,527,808 字节，新 OpenAlex 缓存为 5,275,648 字节；旧 OpenAlex／location 缓存仍分别为 33,976,320／7,020,544 字节，只读使用。没有备份整库、复制正文或重算原始分片／已有 2.85 GB 正文的哈希。

产物均位于固定 LitSearch revision 9573fb284a1026c998df47024b888a163f0f0e25 对应的 staging 子目录：

- DBLP 最终获取：`litsearch_dblp/<revision>/fetch_20261126T160813Z_8552987bfd`。
- OpenAlex 主获取：`litsearch_count_enrichment/<revision>/fetch_20261126T162146Z_4efa7d72d6`。
- 全缓存只读复核：`litsearch_count_enrichment/<revision>/audit_20261126T162953Z_30ee14e0be`，与主获取的有效计数／状态及派生计划指纹一致；派生计划 SHA256=37f1c6c0e8ceca5fa9208063c5bb28bb68516b605ebecf11a892f7a664d26858。
- 新离线合并：`litsearch_enriched/<revision>/merge_20261126T163009Z_72d77db297`；metadata_revision=9dc058eee7f9315f128f80514eae13f6326076d375dba68a25f169c4927bdc9d。

最终全 64,183 篇中，计数有效 53,176、未知 11,007，真实零为 3,844；空标题仍为 0。原未知中补齐 1,343 篇，同时新多对一证据使 4 篇旧成功转回待复核，因此净增加 1,339，不能报告为单纯累计新增。其余 51,833 篇旧成功的计数值未改变。新增成功的最终匹配路线为 URL 916、DOI 396、MAG 21、arXiv 10；路线包括原标识、原 ACL 页及 DBLP 补充，不能把全部增量归因于 DBLP。

剩余 11,007 篇分别为：身份冲突 5,150、多对一 379、歧义 15、无支持标识 84、本轮未命中且后备已耗尽 85、后备尚未请求 5,294。最后一类的 next_lookup 均为既有 ACL 路线：本轮新增的精确 canonical URL 已查，但旧 ACL 路线还包括其他 URL 形式，不能把前者未命中写成所有后备查询已完成。后续可先有界执行原 ACL 备用形式，再按冲突证据分组复核；880 篇 DBLP 标题不一致仍不能自动引入新标识。

新合并目录中的 verification.json 逐行核对 64,183 个原 ID 顺序、344,703 条引用、原摘要／非空标题及 year 保持，计数类型、真零／未知与来源状态一致；count_availability.json 记录剩余范围及计数增减，count_changes.jsonl 保留具体增减 ID。复核未读取标签或正文。输出继续为 papers.incomplete.jsonl，metadata_complete／ready_for_bench=false；不删除成员、不把未知填零，也不绕过冻结的严格 Bench 输入要求。

新增 16 项离线回归；全量 349 项中 341 通过、8 项因 B 模块未合入跳过。本轮仅元数据获取、合并及实现验证，没有运行编码器、Agent 或确定性质量评测；正式打包仍需计数处理协议、许可确认、dev/test 冻结及获准后的同配置向量。
