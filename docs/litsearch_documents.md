# LitSearch 正文检查与单份导出

更新：2026-11-26。入口为 [`eval/prepare_litsearch_documents.py`](../eval/prepare_litsearch_documents.py)。只读本地固定版本数据，不访问网络、读取答案或运行编码器／Agent。它检查正文接入条件，不代替完整的基准数据包验收。

## 两种操作

在项目根目录、citelode 环境执行。prep 目录必须来自 input_integrity_ok=true 的 [原始准备](litsearch_preparation.md)；ACL 补丁可选，指定后会校验版本、有序 ID 范围、原始空标题及 ACL ID。

```powershell
python -X utf8 -m eval.prepare_litsearch_documents check --preparation-dir <prep_directory> --acl-titles-dir <acl_title_output_directory>

python -X utf8 -m eval.prepare_litsearch_documents export --preparation-dir <prep_directory> --acl-titles-dir <acl_title_output_directory>

# 显式准备副本策略；严格默认行为保持，实际范围见下文
python -X utf8 -m eval.prepare_litsearch_documents check --preparation-dir <prep_directory> --acl-titles-dir <acl_title_output_directory> --repair-trailing-bibentry
```

check 流式读取全量 S2ORC，仅写小型检查报告、正文错误清单及剩余空标题核查清单，不复制正文。export 在同样检查的同时写一份 documents.jsonl，不生成逐题正文副本、passages.json 或 SQLite 快照。不要为了获取同样的检查报告重复运行 export；导出的报告已包含完整检查结果。

两种操作均保留全部语料成员，验证 CorpusID 与原准备的分片／行定位一致；S2ORC 源顺序可以与 clean 论文顺序不同。正文文件按源分片顺序输出，以 paper_id 绑定，未来向量仍须按最终 papers.jsonl 的行序生成。

## 规范化与异常

所有正文复用后端 [`normalized_document`](../src/backends/bench_data.py)；评测器没有另一套清洗实现。逐条验证规范化段落的 Unicode 字符偏移与文本切片。

部分真实 S2ORC 的 start／end 是十进制数字字符串。后端现接受这种表示，并在副本中转换；布尔、浮点、负数、带符号／空白／小数点的字符串和越界仍报错。完全相同的段落范围去重，不同范围真实重叠继续报错。

空正文保留为空，由 BenchBackend 按实际摘要决定摘要回退或无文本；解析错误单列，不能伪装成摘要回退。export 保留全部错误记录，但有任何正文解析错误时文件名为 documents.incomplete.jsonl，只有全量正文校验通过才命名为 documents.jsonl。

返回码 0 表示正文检查通过，不表示 ready_for_bench=true；正文错误或输入范围／文件错误返回 2。源文件发生变更、定位错误或缺少成员时直接失败，不能把不完整输出接入正式清单。

## 输出与存储

```text
data/staging/litsearch_documents/<dataset_revision>/<check_or_export_id>/
  report.json
  body_issues.jsonl
  title_review.jsonl
  body_repairs.jsonl           # 仅显式启用尾部 bibentry 投影时
  body_overrides.jsonl         # 仅显式传入同版本来源替代时
  documents.jsonl              # 仅 export 且正文检查通过
  documents.incomplete.jsonl   # 仅 export 且正文检查未通过
```

两种 documents 文件名互斥。导出只保留后端需要的原始 content.text 及 title／abstract／bibentry／sectionheader／paragraph 标注，不另外保存规范正文和段落。逐文献许可统计与原始定位继续由原准备报告和固定来源提供，这种投影不构成许可确认。

原始分片复用既有来源声明和抽查结果，只核对分片列表、大小／mtime、行数、完整 ID 及定位，不重新计算所有源文件哈希。新导出的唯一正文文件在写入时累计一次 SHA-256，不在结束后再读一遍；check 不计算正文输出指纹。报告明确记录 raw_files_rehashed=0，不能把所有来源声明当作本地逐文件哈希验证。

title_review.jsonl 仅包含应用可选 ACL 补丁后仍为空标题的论文，记录已有外部 ID、原始正文位置及可提取的原始 title 标注候选；多个候选、缺失标注或格式问题如实保留，applied=false。它供进一步核查，不是可应用的标题补丁，也不依据查询答案筛选论文。

## 后续打包条件

正文通过或导出完成，仍须通过 [元数据合并](litsearch_metadata.md)解决所有非空标题及有来源的全局计数，确认许可、冻结查询划分，并在获准后生成同空间文档／查询向量。这里始终不生成 processed/manifest.json；ready_for_bench 保持 false，readiness_blockers 明列尚未验收的条件。正式布局见 [BenchBackend](bench_backend.md)。

## 2026-11-26 实际全量检查

固定 LitSearch revision 9573fb284a1026c998df47024b888a163f0f0e25、原准备 prep_20261125T052243Z_bb0ec54a4a 和 ACL 补丁 acl_20261125T083941Z_c95d060541 的纯本地 check 得到：

- 全部 64,183 个 CorpusID 与原始分片／行定位对应，输入大小／mtime、行数及成员校验通过，未重新计算原始分片哈希。
- 64,156 篇规范正文通过，22 篇正文为空；成功规范化得到 2,831,061 段，所有段落的 Unicode 偏移与切片一致。
- 5 篇明确报 Invalid S2ORC bibentry character range：s2:263889455、s2:5161803、s2:201486、s2:257353585、s2:7454685，均在 corpus_s2orc/full-00000-of-00008.parquet。进一步只读取这 5 个定位核实，源 bibentry 的 end 超出实际 content.text 长度，属于源数据范围不一致，不能靠数字字符串兼容解决。
- bodies_valid=false，错误和定位完整保留；未裁剪标注、跳过论文、伪装摘要回退或导出正式正文包。下一步需核查这 5 篇的同版本完整文本／标注或另行明确正文来源策略，不直接修改原始快照。
- 剩余 71 个空标题全部进入 title_review.jsonl：39 篇有一个去重后的原始 title 候选，32 篇无候选；自动应用数为 0。它们仍不计作已解决的标题。
- check 报告、错误和候选合计 41,567 字节，未复制整套正文、创建正式索引、运行模型或重试 S2AG。

报告目录为 data/staging/litsearch_documents/9573fb284a1026c998df47024b888a163f0f0e25/check_20261126T085150Z_81ec32dd32/，与历史尝试分别保留。全文检查是数据适配验收，不是 Recall／MRR 或性能收益实验。

新增 18 项小型离线回归通过，全量 244 项中 236 通过、8 项因 B 未合入跳过；包含超出文本的 bibentry 不裁剪／不忽略的专门回归。单份 export 已在构造数据上经真实 DocumentStore 验证；本次真实数据只运行 check，没有再写一份大体积正文文件。

后续仅对上述 5 篇做定位检查，发现 paragraph／title／abstract／sectionheader 坐标均在原文范围内；错误只出现在 bibentry，且其起点晚于最后一个正文 paragraph 的终点。此结果为进一步修复提供依据，但当前解析器仍明确报错，没有直接删除或裁剪标注。

39 个标题候选已通过另一独立步骤生成 [同 CorpusID 的 S2ORC 标题补丁](s2orc_title_recovery.md)，不再只是候选。原正文 check 报告保留当时的 71 条核查结果，不改写历史产物；标题补丁不等于正文源错误已解决。

## 显式派生正文策略

--repair-trailing-bibentry 默认关闭，只适用于确认为 Invalid S2ORC bibentry character range 的记录。必须存在坐标合法、去重后不重叠的 paragraph 标注；每个待排除 bibentry 都须具有合法整数／十进制字符串坐标，满足 end 超出 text 长度，且 start 不早于所有 paragraph 的最大 end。此时该标注不会与任何正文 paragraph 相交，才从准备副本中排除它。

text、paragraph、有效 bibentry 及其他标注保持；负坐标、浮点／布尔、反向区间、侵入正文范围、缺 paragraph、真实段落重叠等仍明确报错。投影后再调用同一严格 normalized_document 校验，全部通过才登记修复；后端不增加忽略错误的开关，原始 Parquet 和历史失败报告也不改写。论文级 references ID 列表属于独立元数据，保持原值。

body_repairs.jsonl 每篇记录原 bibentry、排除的原始跨度、源分片／行定位、正文长度／最大 paragraph end 和小型文本指纹。报告的 policy=drop_invalid_trailing_bibentries_v1、validity_scope=projected_bodies 明确表示派生正文，不把原始有错快照标成通过；未完全通过的记录保留原始内容和错误，不登记成功修复。

实际只读取原 5 篇所在行组定位核验后，4 篇可按此策略通过，合计排除 223 个越界尾部标注、得到 409 段正文。另 s2:263889455 存在 75 处不同 paragraph 区间重叠，不能按该规则修复；仍需核验其他正文来源或设计另一独立可审计方案，不用重复段落合并来隐藏真实重叠。全量结果另行留存，定位核验不代替全库检查。

### 实际全量投影检查

check_20261126T135557Z_05e99cbefc 已完成全 64,183 篇的显式投影检查：64,160 篇 fulltext、22 篇 empty_body、1 篇 normalization_error；2,831,470 个规范段落、1,472,944,636 个规范字符及全部 Unicode 切片校验通过。4 篇成功投影记录排除 223 个无正文交集的越界尾部标注，原标注完整写入 body_repairs.jsonl；另 1 篇仍为 Overlapping S2ORC paragraphs，未登记成功修复。

目录为 data/staging/litsearch_documents/9573fb284a1026c998df47024b888a163f0f0e25/check_20261126T135557Z_05e99cbefc/。bodies_valid=false、ready_for_bench=false，未导出正文 JSONL、创建索引、读取标签或运行模型。原始分片复用已有来源声明及大小／mtime 核验，raw_files_rehashed=0。

剩余 s2:263889455 的原元数据指向 arXiv:2309.04669（由 DOI 精确给出），后续可核查相同论文及版本的替代正文来源，并记录正文来源差异；当前尚未获取或替换该正文。check 的标题核查仍只应用 ACL 补丁，不能把其中的 71 条历史空标题当作最终元数据余量；最新元数据合并后仅余 7 个，见 [来源映射结果](openalex_locations.md)。

## 同版本来源替代及实际完整导出

后续已从原 content.source.pdfurls 精确确认 s2:263889455 的来源为 export.arxiv.org/pdf/2309.04669v2.pdf。使用 [来源补丁](source_overlays.md)冻结同一 v2 HTML，校验文章标题、版本链接、源定位、原 text 指纹及 pdfsha 后，经同一严格后端规范化得到 73 段。通过 --source-overlays-dir 显式接入，原始有错 S2ORC 和历史报告保留。

实际 export_20261126T151723Z_fe7e70f6f5 全量导出完成：64,183 篇保持成员完整，64,161 篇 fulltext、22 篇 empty_body、0 个 normalization_error；2,831,543 段、1,472,984,804 个规范字符及所有 Unicode 切片通过。4 篇尾部标注投影保留 body_repairs.jsonl，1 篇正文替代保留 body_overrides.jsonl。

唯一 documents.jsonl 为 2,846,693,296 字节（约 2.85 GB），SHA256=9734b65c429bde1ea804b56044234b72766968c14a7a20da217ed76ccc90ceb4，在写入时累计一次。抽查首／中／末记录通过，verification.json 记录实际偏移；没有重新扫描整个正文文件算哈希，raw_files_rehashed=0。正文部分 bodies_valid=true，正式 Bench 数据包仍待计数、许可、题集与向量，ready_for_bench=false。

全标题补丁完成后的 metadata 空标题为 0。正文步骤的 title_review 仍只基于原清洗标题＋ACL 补丁，71 条是该步骤输入范围，不代表最终标题缺口。正文导出使用早期 4 标题／1 正文补丁；最终 7 标题补丁的 document_updates 指纹相同，已经复核，正文无需再次导出。
