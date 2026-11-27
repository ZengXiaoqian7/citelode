# OpenAlex 原始来源标识映射

更新：2026-11-26。入口为 [`eval.openalex_locations`](../eval/openalex_locations.py)，用于继续准备固定 LitSearch 的元数据，不运行模型或读取查询／答案。

## 来源与接纳规则

[OpenAlex Locations 官方说明](https://help.openalex.org/data/locations/)明确区分原始来源标识和聚合后的 work：`mag:<id>`、`pmh:oai:arXiv.org:<id>` 指向来源记录，`work_id` 指向其当前所属 work。来源 ID 区分大小写，旧式 arXiv 编号中的斜线保留。列表 work 只显示前 100 个 locations，因此不能仅根据主 MAG 不同或列表缺少原始 location 判断身份。

本入口按 namespace＋完整 native_id 批量查询，不使用标题搜索或相似度匹配；同时验证响应的 id、native_id、namespace 和 work_id。缺页、非法响应和多条来源记录不会变成唯一匹配。

- 同一原生标识精确指向当前候选 work，才补充 MAG／arXiv 身份证据；不覆盖原输入或改写历史响应。
- 只有原 lookup 缺失／未命中时，才可使用同种标识的 location→work 路线。未查询的首选 DOI 不会被跳过。
- work 计数优先复用当前缓存中同一 work 的有效记录；确需补取时通过 OpenAlex work ID 查询，并验证返回 ID。真实零可接纳，缺计数保持未知。
- 来源 location 指向其他 work、仍有 DOI 矛盾，或多个原生论文落到同一 work，均保留待复核；不合并 CorpusID 或筛除论文。
- location 未命中只表示这条来源通路未命中，不能据此把原 work 查询判为不存在或将计数补零。

原始论文 ID、引用及查询标签保持。补充标识只供身份核验，计数仍来自 OpenAlex，不能把多个 provider 的计数混成一份图。

## 缓存、预算与来源记录

原 work 缓存只读。独立 locations SQLite 绑定完整原 work scope、固定 revision 与 lookup plan，使用 policy=exact_native_location_v1；不得与主缓存使用同一路径或写入源目录。

缓存按请求集中压缩保存原始响应，MAG／arXiv location 与按 work ID 获取的计数分别登记。输出记录 location 的 namespace／原始 ID／work ID、时间、响应指纹与缓存路径；计数沿用其自身来源指纹及时间。跨库 response_id 由缓存路径区分，不把来源记录的标题当作已核验的计数。

获取分为 native_locations 和 work_counts 两阶段，**共享同一个正整数请求预算**；失败、重试和拆批都计入预算。默认每次仅 1 个请求；支持显式限次传输重试和预算内拆批。HTTP 429／认证／格式错误停止，429 冷却保存后下次继续遵守。原始分片和历史快照不重新逐文件算哈希，不复制全库或整套正文。

--stages native 可只获取来源映射，--stages work 可只补取已缓存精确映射对应的计数；默认两阶段依次进行。后者不绕过冷却，也不重复取来源。主 work 缓存已有的服务冷却／最近请求时间同样遵守。阶段报告使用 total_targets／all_targets_found 表示该阶段目标，不把 location 命中数称作全语料有效计数。

## 命令

在已激活 citelode 环境的项目根目录运行；下列变量沿用 [OpenAlex 主入口](openalex_metadata.md)中的准备目录、固定 ACL 快照及 v2 work 缓存。

```powershell
$openAlexLocations = "data/cache/litsearch_openalex/9573fb284a1026c998df47024b888a163f0f0e25_locations.sqlite3"

# 有界获取；密钥只从本地忽略文件读取
python -X utf8 -m eval.openalex_locations fetch --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --locations-cache-path $openAlexLocations --api-key-file data/local/openalex_api_key.txt --batch-size 100 --max-requests 10 --timeout 45 --transport-retries 2 --split-truncated-batches

# 只读审计，不联网，不读取 key
python -X utf8 -m eval.enrich_openalex audit --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --locations-cache-path $openAlexLocations

# 显式应用来源证据；两份标题补丁也须按原参数传入
python -X utf8 -m eval.enrich_litsearch merge --provider openalex --preparation-dir $litSearchPrep --acl-source-dir $aclSnapshot --include-acl-url --cache-path $openAlexCacheV2 --locations-cache-path $openAlexLocations --acl-titles-dir <acl_overlay_directory> --s2orc-titles-dir <s2orc_overlay_directory>
```

新入口另有 audit 操作，输出 `staging/litsearch_openalex_locations/<revision>/<operation_id>/report.json` 和 crosswalk_changes.jsonl。后者只保存相对原 work 缓存发生变化的记录，包含前状态和完整新证据。请求预算耗尽返回 1 并保存断点；返回 0 不表示全语料计数／正式数据包已完整，仍须查看各阶段状态及最终 observation_statuses。

最终合并继续生成新目录，不覆盖上轮中间数据。缺标题／计数时仍为 papers.incomplete.jsonl；来源映射通过不代表已准备正文、许可、向量或正式确定性质量评测。实际覆盖统一维护在 [项目计划](plan.md)及本页后续记录。

## 2026-11-26 实际续跑结果

固定原 LitSearch revision、准备目录和 ACL 快照，原 work 缓存为 *_acl_url.sqlite3（33,976,320 字节），只读复用；新 *_locations.sqlite3 为 7,020,544 字节。原始分片／历史快照未重算哈希。

本入口四次获取共尝试 208 个请求，分别为 5 次预检、29 次续跑、9 次仅计数续跑和 165 次完成续跑。后一阶段发生 TLS 断连后按上限停止，断点保留；后续显式续跑恢复，不重复已登记 lookup。共记录 18 次传输错误，无 HTTP 429；末次 165 次的 native／work 阶段分别为 122／43 次，含 10 次已恢复传输失败，低于其 200 次上限。主批次及两次续跑 29＋9＋165＝203 次，仍在最初说明的 240 次预算内；5 次预检另计。此前独立小样本探测另有一次 arXiv 成功和一次 MAG 传输错误，不混入本入口的请求数。

末次报告为 fetch_20261126T134821Z_e85c34a045：

- 13,947 个目标原生标识全部有来源通路观察：8,520 个 found、5,427 个 not_found。未命中不等于 work 不存在。
- 需要补取或已有缓存的 4,568 个 work 目标中，4,444 个返回有效计数，124 个该 ID 通路未命中。已有同 work 的主缓存计数继续复用；这些数量不是全库有效论文分母。
- 全 64,183 篇最终为 found 51,837、not_requested 6,663、no_supported_identifier 182、not_found 132、identifier_conflict_requires_review 4,989、shared_work_requires_review 366、ambiguous 14。
- 相对原缓存净增加 2,550 个有效计数：2,557 篇转为 found，另 7 篇因新证据转为冲突／多对一。不会只累加新成功而保留已被来源证据否定的旧结果。

随后 audit_20261126T135928Z_c9ac357ca5 输出 6,675 条待复核记录，包含 175 个多对一组；字段冲突计数按证据条目统计，同篇可能有多个同类证据，不能相加当作论文数。

已实际生成新合并 merge_20261126T135922Z_1731a4686d，位于 data/staging/litsearch_enriched/9573fb284a1026c998df47024b888a163f0f0e25/：51,837 个有效计数含 3,453 个真零，其余 12,346 个保持 null；累计补回 6,753 个空标题，余 7 个。逐行结构复核验证全部 ID 顺序、344,703 条引用、原摘要／非空标题保持，verification.json 和 remaining_titles.jsonl 单列结果；没有读取查询答案。

metadata_revision=6242e17c5ea0ace9248540e8135625ad5945b12770ba38548800f8afd2ab8027，metadata_complete=false、ready_for_bench=false。未生成正式清单、向量或质量评测。后续 [明确查询视图与 DBLP 标识补全](count_enrichment.md)的新合并为有效 53,176／未知 11,007；本页保留原阶段来源和产物，不覆盖旧缓存。待决身份／ACL 路线及未知计数处理仍需核验，保留原生论文，不私改共享契约。
