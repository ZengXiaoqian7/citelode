# LitSearch 本地清点与数据准备

更新：2026-11-27。第一阶段入口为 [`eval/prepare_litsearch.py`](../eval/prepare_litsearch.py)。只读取本地 Parquet、下载元数据与数据卡，不联网取数、不调用模型，也不执行质量评测。后续 [图元数据获取／离线合并](litsearch_metadata.md)使用独立入口。

## 获取来源与实际版本

后续准备已补齐全部 6,760 个原空标题，单份正文导出全量通过（64,161 篇有正文、22 篇空正文）；来源及输入差异见 [外部补丁](source_overlays.md)。经 [查询范围与 DBLP 补全](count_enrichment.md)，全局计数有效 53,176、未知 11,007；许可／题集划分／模型向量尚未完成，当前不能作为正式 Bench 数据包。

官方来源为 [princeton-nlp/LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch)，当前下载的固定 revision 为 `9573fb284a1026c998df47024b888a163f0f0e25`。`query`、`corpus_clean`、`corpus_s2orc` 分别存放查询、清洗语料和带结构标注的语料。

数据已位于 `data/raw/litsearch/<revision>/`。数据准备使用单独的 Conda 环境 `citelode`，本次实际解释器为 Python 3.11.18。基础／开发依赖与 `datasets` 已安装；Parquet 读取使用其依赖 PyArrow，采用[按列、分批读取](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html)，不把整批正文加载到内存。

## 运行与验证范围

在项目根目录及已激活的环境中运行：

```powershell
python -X utf8 -m eval.prepare_litsearch --raw-dir data/raw/litsearch/9573fb284a1026c998df47024b888a163f0f0e25 --revision 9573fb284a1026c998df47024b888a163f0f0e25
```

- 每个配置默认只重算 1 个文件的 SHA256，共抽查 3／15 个 Parquet。文件名采样按种子 42 固定；其余文件只记录下载缓存中的声明值，不声称已在本地重算验证。
- 全部文件的路径、大小、下载 revision 和 Parquet 页脚用于核对分片与 schema；全量 ID、引用和轻量元数据通过列投影读取，用于检查重复项、语料集合一致性及相关答案覆盖。这些结构检查不需要逐文件重算哈希。
- 正文只抽查某个固定采样 S2ORC 分片的前 3 条记录，调用后端的真实规范化函数并检查 Unicode 偏移。这不代表全语料正文通过。
- `--hash-files-per-config 0` 可在仅复核转换／解析代码时跳过重新计算源文件哈希；报告明确记为未抽查。`--body-sample-size 0` 可跳过正文抽查。
- 每次生成独立 `prep_<UTC>_<uuid>` 目录。返回码 0 只表示已执行的输入完整性检查通过；1 表示发现分片、版本、采样哈希、ID／答案覆盖等错误；2 表示参数或文件无法读取。是否可接入后端另看 `ready_for_bench` 与 `readiness_blockers`。

校验策略按实际范围记录，不默认递归计算大量历史文件哈希。[正式数据包](bench_backend.md)仍须保存所引用文件与模型输入的必要指纹；原始文件抽查和冻结索引的同空间校验是不同阶段。

## 中间产物

```text
data/staging/litsearch/<revision>/<prep_id>/
  report.json
  corpus_records.jsonl
  metadata_requests.jsonl
  queries.jsonl
  judgments.jsonl
  query_origins.jsonl
```

`corpus_records.jsonl` 按原始 clean 行序保留全部论文、标题／摘要、出向引用、S2ORC 外部 ID／年份及原始文档行定位。缺失全局被引数显式为 null，空标题与摘要按原样保留。它是中间格式，含有后端数据包未接纳的字段，**不能作为正式 papers.jsonl 或 manifest.json 使用**。

`metadata_requests.jsonl` 为每篇论文列出待补全局计数及缺失标题，包含 CorpusID 和已有外部 ID；不含查询答案或相关性。原始正文通过源文件／行定位引用，本轮不再复制多 GB 正文。

`queries.jsonl` 与 `judgments.jsonl` 分开保存全部查询及官方正例，符合[确定性入口](deterministic_evaluation.md)的输入 schema；`inline_*` 映射为 inline，`manual_*` 映射为 author。`query_origins.jsonl` 单独保留来源行、质量和具体性注释。原文仅去掉查询首尾空白，搜索词和条件暂为整条查询，不调用模型拆解。

查询 ID 为固定版本、固定分片顺序下从 0 起的 `litsearch-0000`。当前保留完整查询池，不按质量筛题、不声明已有官方 dev/test 划分，也不根据答案丢弃论文。标签来源保守记为 official_unspecified；官方 corpusids 为正例，未列出的论文不新增负例或方面标签。

原始数据、中间文件和查询／答案池全部位于已忽略的 data 目录；提交代码与技术说明，不提交数据正文或答案。

## 本地清点结果

2026-11-25 的列投影检查得到：

- 15 个 Parquet：查询 1 份、clean 6 份、S2ORC 8 份，总计约 2.85 GB。
- 597 条查询，无重复查询文本、无空正例列表；574 个唯一相关论文 ID 全部存在于语料。
- inline_acl／inline_nonacl／manual_acl／manual_iclr 分别为 98／253／155／91 条；quality 1／2 分别为 294／303 条；specificity 0／1 分别为 155／442 条。未据此筛选。
- 两套语料均为 64,183 条，各自无重复 CorpusID，ID 集合相同。
- clean 中 6,760 条标题为空，7,989 条摘要为空，6,197 条两者皆空；其中 7 篇空标题论文在相关答案中，不能简单删除。
- 344,703 条按每篇去重的出向边，35,978 个不同引用目标，均在本次语料中。这里只证实已导出的边范围，不把这些边声称为全球完整引用或把语料内入度当作全局被引数。
- 实际 schema 没有全局被引数字段；64,183 篇都需要补充有来源的计数。
- 数据卡没有声明整体数据许可。S2ORC 的逐文献 OA license 元信息有 50,202 条缺失，其余包含 CCBY 等不同值；逐文献信息不能替代整个数据集的许可声明。

首次抽查的 3 个文件哈希与本地 Hugging Face 下载缓存声明一致。正文样本发现 s2:1178199 的 40 条 paragraph 标注中包含 20 条完全重复范围，原解析器将其误判为重叠。现已只合并起止位置完全相同的标注，真实不同范围的重叠及越界仍报错。固定的 3 篇正文样本修复后均通过；复核时跳过了重复的源文件哈希计算。初次与修复后准备报告分别保留，不覆盖历史尝试。

以上是数据适配结果，不是 Recall／MRR 或运行速度实验。

## 后续接入条件

正文可独立运行 [全量检查／单份导出](litsearch_documents.md)，无需等待计数 API 或先生成向量；check 仅保存报告，不再复制多 GB 正文。原始准备的 3 篇抽查仍是历史抽样结果，全量正文检查另有独立报告。

1. S2AG 首批匿名调用遇 429，正式覆盖为 0／64,183；现按用户安排不再等待该 key，接入 [OpenAlex 替代计数](openalex_metadata.md)，最新通过数与待复核范围统一见来源说明及 [计划](plan.md)。不使用局部入度或默认零。
2. [ACL 标题匹配](acl_title_matching.md)已生成 6,689 条可显式应用的空标题补丁，7 篇相关答案空标题全部命中，余 71 条待处理。原始语料保留原貌；后续 merge 先应用同一数据范围的 ACL 补丁，再使用精确 CorpusID 的 API 结果，不覆盖非空原文、不改写基准成员或删除相关项。

   后续 [S2ORC 原始标注恢复](s2orc_title_recovery.md)再生成 39 条标题补丁。合并优先级为原非空标题 → ACL → 同 CorpusID 的 S2ORC → 所选 provider；两份补丁显式合用后剩余 32 个空标题，原始准备不改写。
3. 核实数据许可及正文可用范围，完成正式 papers／documents 导出；不要把本地下载成功当作许可已经确认。
4. 冻结开发／测试查询池与实验参数，再报告待使用编码器、固定 revision、预处理、设备和资源预算，获准后生成真实文档及查询向量。
5. 生成并验证正式清单后再运行确定性消融；Agent 实验单独说明配置并取得批准。当前没有下载、加载或执行编码器，也没有调用 Agent。
