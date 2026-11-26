# ACL 标题精确匹配与小型补丁

更新：2026-11-25。入口为 [`eval/match_acl_titles.py`](../eval/match_acl_titles.py)，归档／XML 支撑为 [`eval/acl_metadata.py`](../eval/acl_metadata.py)。只处理原始 LitSearch 空标题，不调用模型，也不补全被引数。

## 官方来源与固定版本

[ACL 官方数据访问说明](https://aclanthology.org/faq/api/)将论文元数据指向官方仓库的 data/xml。这里固定使用 ACL 官网 2026-11-24 构建所引用的 Git 提交 `a19cb456c5ebdf36a176ca8f3926687fcf0dbf73`，来源是 [acl-org/acl-anthology](https://github.com/acl-org/acl-anthology/tree/a19cb456c5ebdf36a176ca8f3926687fcf0dbf73)。

仅下载一次固定提交的压缩源归档，不克隆完整历史、不逐篇抓网页或下载论文全文。归档下载上限 200 MiB；本地流式读取时只解析缺标题条目所需的 collection XML，不解压整仓库到磁盘。单 XML 上限 32 MiB，声明的展开体积上限 2 GiB，DTD／实体声明不接纳。

归档指纹在下载写入时计算一次，后续复用仅检查已记录大小／mtime，不重读归档或逐 XML 重算哈希。标题补丁也在写入时生成指纹，显式应用时只核对这一份小文件及其输入范围，不扫描历史快照或原始 Parquet。

源许可记录采用 [ACL 官方材料政策](https://aclanthology.org/faq/copyright/)链接，注意政策区分年份和第三方材料；本轮不把仓库的软件许可证套用到整个 LitSearch 数据包。

## 获取与匹配

在项目根目录、citelode 环境中执行；`<prep_id>` 为 input_integrity_ok=true 的原始准备目录。

```powershell
python -X utf8 -m eval.match_acl_titles fetch --revision a19cb456c5ebdf36a176ca8f3926687fcf0dbf73

python -X utf8 -m eval.match_acl_titles match --preparation-dir data/staging/litsearch/9573fb284a1026c998df47024b888a163f0f0e25/<prep_id> --acl-source-dir data/raw/acl_anthology/a19cb456c5ebdf36a176ca8f3926687fcf0dbf73
```

两条命令分别负责联网获取源归档和纯本地匹配。fetch 可直接复用完整缓存；不覆盖来源、旧准备或既有输出目录。match 返回 0 表示匹配流程完成，不代表全部空标题都已解决，需读 counts 和 unresolved_reasons；参数、归档、XML 或输入结构错误返回 2。

精确身份规则：

- 保留原有 s2: ID、论文顺序、非空标题、摘要、引用和查询答案。匹配不读取 queries／judgments 文件，也不依据答案优先取数。
- 支持新版 YEAR.VENUE-VOLUME.NUMBER 和旧版 ACL ID。旧版 W、C69、D19 的特殊编号按 [官方规则](https://aclanthology.org/info/ids/)处理，不使用标题相似度。
- 从 XML 内联标签提取纯文本，保留 Unicode，做 NFC 与空白归一化；同一 ID 的不同源标题记为歧义，不任意选第一条。
- 已有 DOI 与源 DOI 均存在但不一致时进入待核查清单，即使可能是预印本／发表版本的差异也不自动认定等同。
- 对 proceedings frontmatter 的 0 号条目，使用该卷 meta/booktitle，并标明来源字段；这与 [ACL 官方 frontmatter 页面](https://aclanthology.org/P19-1000/)的标题一致，不生成占位论文名。

## 输出与后续消费

```text
data/raw/acl_anthology/<acl_revision>/
  source.tar.gz
  snapshot.json
data/staging/litsearch_acl_titles/<dataset_revision>/<match_id>/
  report.json
  title_updates.jsonl
  unresolved_titles.jsonl
```

title_updates.jsonl 每篇只保存 paper_id、acl_id、原始空标题、新标题及源页面／XML 字段／Git revision／归档指纹。每次输出独立目录，不复制整份语料和正文。未找到、缺 ID、空源标题、DOI 冲突及歧义逐篇保留，不删除相关论文。

后续 [离线元数据合并](litsearch_metadata.md)显式传入补丁目录：

```powershell
python -X utf8 -m eval.enrich_litsearch merge --preparation-dir <prep_directory> --cache-path <s2ag_cache.sqlite3> --acl-titles-dir <acl_title_output_directory>
```

合并先验证数据 revision、有序论文 ID 指纹、原始空标题及 ACL ID，应用 ACL 标题，再由精确 CorpusID 的 S2AG 观察补剩余空标题及被引数。ACL 标题不依赖 S2AG 是否已有计数；只有计数和标题全部完整时才生成 papers.jsonl，否则保留 papers.incomplete.jsonl。来源文件单列 acl_exact_id 及其 XML／版本，不能把 ACL 标题冒充 S2AG 返回。

## 离线打包的含义与边界

离线打包是后续将已确定版本的原始语料、标题补充、图元数据和编码结果，整理为 [BenchBackend 数据包](bench_backend.md)：

- papers.jsonl：最终元数据、原始引用与有来源的全局计数；论文身份和行序固定。
- documents.jsonl：本地 S2ORC／正文记录，规范化仍由后端统一负责，不由评测器重复解析。
- document_vectors.npy、query_vectors.jsonl：获准编码器按同一最终文本和固定配置生成的同空间向量。
- manifest.json：实际来源、许可、文件指纹、数据范围与模型／预处理信息。
- 查询和标签在评测侧另存，冻结 dev/test；不打进工具可见的 corpus 文件。

这里的“打包”主要指转换格式并固定输入，不要求再压一份 zip 或复制整套缓存。后续检索／扩图／计分直接读取本地数据包。当前标题补丁只完成其中一项，仍缺全局计数、许可确认、正式正文导出、冻结题集和获准模型向量，本轮不生成正式 manifest 或运行模型。

## 2026-11-25 实际匹配结果

- 一次下载的压缩归档为 64,440,965 字节，流式遍历的声明展开体积约 224 MB；未解压整仓库或抓取论文 PDF。
- 64,183 篇论文中原有 6,760 个空标题：4,200 条新版 ACL ID、2,540 条旧版 ID，20 条无 ACL ID。
- 成功生成 **6,689 条标题补丁**，剩余 **71 条**：20 条无 ACL ID，41 条当前快照未命中，9 条 DOI 冲突待核查，1 条 ACL ID 格式无效。原有 57,423 个非空标题保持不变。
- 所需 685 个 collection 中读到 683 个；当前快照缺少 2015.eamt 和 J79。检查了归档中的官方重定向配置，未找到剩余条目的明确对应，不通过年份补写或标题近似猜测。
- 匹配完成后，独立核查原先 7 篇相关答案空标题，全部存在于补丁中；该核查没有用于匹配或请求选择。原始论文／答案 ID 和标签文件保留。
- 标题补丁、未解决清单与报告共约 3.2 MB；没有额外复制 64,183 篇语料或全文。原始准备文件仍保留原貌，补丁将在后续显式合并时应用。

实际输出位于 staging/litsearch_acl_titles/ 下的独立目录，具体位置由 CLI 和 report.directory 给出。余项可先按未命中／DOI 冲突逐条核查，再考虑其他官方元数据源；全局被引数仍未补全。

2026-11-26 继续核查：20 条无 ACL ID 的记录中有 17 条显式 arXiv ID，另 1 条 DOI 为 arXiv DOI，其余 2 条有 DBLP ID；这些是下一步精确元数据路线，尚未取得并合并新标题。41 条未命中、9 条 DOI 冲突及 1 条格式错误继续保留，不根据相似编号补写。[正文全量检查](litsearch_documents.md)另找到 39 篇的原始 title 候选，余 32 篇无候选，71 篇均保存原始定位且未应用补丁。

后续 [S2ORC 标题恢复](s2orc_title_recovery.md)已将这 39 篇重新按原始 CorpusID／定位／标注验证并生成独立补丁。ACL 补丁本身仍为 6,689 条，原 DOI 冲突及未命中记录保留；两份补丁合用后可补 6,728 个空标题，剩余 32 个。没有覆盖原始准备或将 S2ORC 结果标为 ACL 命中。

ACL 阶段新增 18 项离线回归通过；当时全量 226 项，218 通过、8 项因 B 未合入跳过。最新回归见 [计划](plan.md)。正式数据包、编码与确定性质量评测仍未执行。
