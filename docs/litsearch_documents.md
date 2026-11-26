# LitSearch 正文检查与单份导出

更新：2026-11-26。入口为 [`eval/prepare_litsearch_documents.py`](../eval/prepare_litsearch_documents.py)。只读本地固定版本数据，不访问网络、读取答案或运行编码器／Agent。它检查正文接入条件，不代替完整的基准数据包验收。

## 两种操作

在项目根目录、citelode 环境执行。prep 目录必须来自 input_integrity_ok=true 的 [原始准备](litsearch_preparation.md)；ACL 补丁可选，指定后会校验版本、有序 ID 范围、原始空标题及 ACL ID。

```powershell
python -X utf8 -m eval.prepare_litsearch_documents check --preparation-dir <prep_directory> --acl-titles-dir <acl_title_output_directory>

python -X utf8 -m eval.prepare_litsearch_documents export --preparation-dir <prep_directory> --acl-titles-dir <acl_title_output_directory>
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
