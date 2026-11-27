# 外部来源标题与同版本正文补丁

更新：2026-11-26。入口为 [`eval/prepare_source_overlays.py`](../eval/prepare_source_overlays.py)。它只读取已保存的公开来源快照和固定 LitSearch 准备目录，不联网、读取查询标签或执行模型。补丁通过显式参数接入元数据 merge／正文准备；运行时六方法契约及严格后端解析保持。

## 身份、标题及正文规则

标题只补原始空值，使用原 externalids 中的精确 arXiv／DBLP／DOI／ACL ID。arXiv 页面须具有匹配的 citation_arxiv_id；DBLP SPARQL 须返回完整原记录 URI；Crossref 须返回请求 DOI；历史 ACL XML 必须来自官方仓库完整 40 位提交 SHA，且 collection／旧式 volume 和 paper ID 一致。不同标题继续待复核；共识比较仅统一 NFC、空白、大小写及末尾句点，保存选定来源原文。URL、DOI 本身和占位文字不会被接受为标题。

正文替代只适用于原严格解析失败的记录：从原 S2ORC content.source.pdfurls 取得唯一、明确的 arXiv 修订号，匹配原论文标识；HTML 的版本 URL、返回的摘要链接及文章标题均须对应。随后复用 Live 的纯 HTML 规范化函数，投影为 Bench 接受的 body_text，并验证二者规范文本一致。源定位、原 text 指纹、pdfsha、原 PDF URL 和原错误全部绑定；通过原解析的正常正文不能被该入口替换。

标题和计数分别记录来源；外部标题不会消除图身份矛盾或填入其他 provider 计数。应用时继续校验原空值／外部 ID／成员，拒绝与已有 ACL／S2ORC 标题补丁重叠；正文原快照不改写，数据清单须单列输入差异。

## 来源快照与命令

每个 source directory 的 responses.json 是列表，成功记录含 url、status=200、path（目录内单一文件名）、bytes、sha256、retrieved_at_utc。非 200／传输失败只进问题清单。来源只接受 arxiv.org、sparql.dblp.org、api.crossref.org，以及官方仓库固定 SHA 的 raw.githubusercontent.com XML。校验这些新建小型响应，不重算大型原始分片／历史快照哈希。DBLP XML 返回的人机验证 HTML 不作为元数据；实际通过其[官方 SPARQL API](https://blog.dblp.org/2024/09/09/introducing-our-public-sparql-query-service/)取得记录 URI 和标题，TLS 验证保持开启。

```powershell
python -X utf8 -m eval.prepare_source_overlays --preparation-dir <prep_directory> --baseline-merge-dir <baseline_metadata_directory> --source-dirs <response_directory_1> <response_directory_2> --replace-body s2:263889455

# 元数据合并沿用 provider、缓存和两份旧标题补丁参数，并追加：
# --source-overlays-dir <new_overlay_directory>

# 正文 export 沿用准备目录与 ACL 参数，并显式追加：
# --repair-trailing-bibentry --source-overlays-dir <new_overlay_directory>
```

输出为 staging/litsearch_source_overlays/<revision>/overlay_<UTC>_<uuid>/，含 title_updates.jsonl、document_updates.jsonl、unresolved_titles.jsonl、source_problems.json、report.json。补丁文件写入时计算指纹；加载时复核原响应证据。正文最终只导出一份，指纹随写入累计，验收抽查首／中／末记录，不再整文件重算。

## 实际来源及结果

固定 LitSearch revision 9573fb284a1026c998df47024b888a163f0f0e25。最后 7 个标题已全部补回：

- s2:54438210：arXiv:1812.00332 与 DBLP conf/iclr/CaiZH19 的标题一致。
- s2:256868328、s2:1882658、s2:11074539：分别使用原 DBLP conf/iclr/EsfandiariKK0MV23、journals/corr/Tetelman13、journals/jmlr/ZelenkoAR03。Crossref 对最后一条返回的标题只是 DOI，被拒绝；ACL／DOI 发表版本矛盾仍留在计数审计中。
- s2:2346992：原 J79-1045，使用移除该卷前的 [J79.xml](https://raw.githubusercontent.com/acl-org/acl-anthology/3a3d9c1d4d50033ed04aa424c688c5d2a731c0e2/data/xml/J79.xml)，标题为 Syntax in Automatic Speech Understanding。
- s2:226239374：原 2015.eamt-1.38，使用移除重复卷前的 [2015.eamt.xml](https://raw.githubusercontent.com/acl-org/acl-anthology/be76342c8b0e403c7b7beecad7e56cc9d19b1b16/data/xml/2015.eamt.xml)。
- s2:230102151：原 2020.webnlg-papers.21，使用保留原 papers 卷号的 [2020.webnlg.xml](https://raw.githubusercontent.com/acl-org/acl-anthology/96f800b0431a1e5bbb15f21e0f5661b4758b929b/data/xml/2020.webnlg.xml)。没有把旧 ID 静默改成当前卷号。

原 s2:263889455 的 source.pdfurls 精确指向 2309.04669v2.pdf。已获取[同版本 HTML](https://arxiv.org/html/2309.04669v2)，验证标题和 /abs/2309.04669v2 链接，生成 73 段规范正文。v1 标题和修订不同，没有用于替换；原始坏 S2ORC 和历史失败报告保留。

最终补丁为 overlay_20261126T152350Z_bdcde6207e：7 个标题、1 个正文；title_updates SHA256=d698c2bf43199b26a66b0b1909b3e5f186efd0a806a8b89e6ab7492964500952，document_updates SHA256=623e18692fdbd3fee27de4c26755804648b4d9393fa78efc0a7d1709f3b57e59。此前 4 标题的中间补丁保留，正文补丁指纹相同，因此正文无需再次导出。

已生成 merge_20261126T152506Z_9b2a2be3b1：完整 64,183 篇、全部 6,760 个原空标题补齐；51,837 个计数有效，12,346 个仍未知（null），有效真零 3,453。verification.json 逐行核实 ID 顺序、344,703 条引用、原摘要及原非空标题不变；metadata_revision=9176d785581b989832fd210c92998658a28cac1bc4aeaf8838d970eaafb55162。

正文 export_20261126T151723Z_fe7e70f6f5 包含 64,161 篇 fulltext、22 篇 empty_body、0 个解析错误，合计 2,831,543 段。唯一 documents.jsonl 为 2,846,693,296 字节，指纹随写入生成；保留 4 篇尾部标注投影和 1 篇正文替代审计。首／中／末抽查通过，没有重新扫描整文件算哈希；此阶段正文通过属于派生输入验收。

上述合并的 metadata_complete／ready_for_bench 为 false：缺计数、许可确认、dev/test 冻结与获准模型向量未完成。当时 count_availability.json 中 3,562 篇带原 DBLP ID 且属于尚未请求／无支持标识／未命中，已作为固定目标进入后续 [计数来源补全](count_enrichment.md)。该阶段覆盖改为有效 53,176／未知 11,007，不覆盖本页历史产物；身份冲突／多对一仍需独立核验，不能删论文或填零。
