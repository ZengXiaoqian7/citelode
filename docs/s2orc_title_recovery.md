# 从固定 S2ORC 标注补回剩余标题

更新：2026-11-26。入口为 [`eval/match_s2orc_titles.py`](../eval/match_s2orc_titles.py)，合并消费者为 [`eval/enrich_litsearch.py`](../eval/enrich_litsearch.py)。仅使用同一 LitSearch 固定版本中已有的 S2ORC 标题标注，不访问网络、运行模型或读取查询／答案。

## 规则与来源

[ACL 补丁](acl_title_matching.md)找回 6,689 个标题后，还有 71 个原空标题。[正文检查](litsearch_documents.md)找到其中 39 篇有原始 title 标注候选；这里将候选重新绑定到原始分片／行定位和 CorpusID 后，生成独立的小型补丁。

- 保留全部语料成员和原有非空标题，只处理应用指定 ACL 补丁后仍为空的标题。
- 复用正文准备的完整成员／定位校验，复用后端的严格字符坐标解析和 NFC／空白规范化。数字字符串坐标可接纳，非法坐标和越界不修猜。
- 按原定位读取 S2ORC corpusid、content.text 和 content.annotations.title；原始 CorpusID 必须等于该位置所属的 s2: ID。只投影目标所需列和行组，不复制全文。
- 多次标注得到同一规范标题时可接纳；多个不同标题、缺失／空标注或非法标注单列未解决，不能选择第一条或生成占位标题。
- 每条补丁保留原始空值、精确源定位、原始标题片段及起止坐标。补丁绑定数据 revision、全量有序 ID 指纹、同一份 ACL 补丁指纹；不把原文提取冒充 ACL／OpenAlex 返回。

原始分片只核对既有大小／mtime、行数和身份定位，复用先前抽查及来源声明，不重新逐文件算哈希。新补丁写入时累计一次 SHA-256，显式加载只核对该小文件及其字段／来源证据。

## 生成与合并

在 citelode 环境、项目根目录执行：

```powershell
python -X utf8 -m eval.match_s2orc_titles --preparation-dir <prep_directory> --acl-titles-dir <acl_title_overlay_directory>

python -X utf8 -m eval.enrich_litsearch merge --provider openalex --preparation-dir <prep_directory> --acl-source-dir <acl_snapshot_directory> --include-acl-url --cache-path <openalex_v2_cache> --acl-titles-dir <acl_title_overlay_directory> --s2orc-titles-dir <s2orc_title_overlay_directory>
```

第一条为纯本地操作，成功返回 0 代表完成检查和补丁生成，不代表所有标题已解决。第二条仅说明后续合并形式；全局计数尚未补齐时仍输出 papers.incomplete.jsonl，不生成正式数据包或向量。

合并优先保留原非空标题，再应用 ACL 补丁、剩余 S2ORC 补丁，最后使用所选计数 provider 的已验证观察补空标题。两份标题补丁不能重叠；S2ORC 补丁须使用生成时同一 ACL 补丁。逐条核对原始空值及文档定位，发生变化时拒绝使用旧补丁。计数未知保持 null，不因标题已解决而补 0。

输出位于 data/staging/litsearch_s2orc_titles/<revision>/<run_id>/：report.json、title_updates.jsonl、unresolved_titles.jsonl。原始准备、ACL 补丁、原始分片、查询和标签不被改写。

## 实际结果

固定 revision 9573fb284a1026c998df47024b888a163f0f0e25，准备目录 prep_20261125T052243Z_bb0ec54a4a，ACL 补丁 acl_20261125T083941Z_c95d060541：

- 剩余 71 篇均按原始定位核对；39 篇存在唯一规范标题，32 篇缺少 title 标注，继续保留未知。
- 标题长度为 46～117 个 Unicode 字符，未使用模型改写或标题相似度判定。
- 补丁原始片段、坐标、报告和未解决记录合计 35,204 字节。正式输出为 s2orc_20261126T115847Z_e7eb321818，补丁 SHA-256 为 db9ede94f42c77c948cab9953a3be84a9d2fca06927763db235ddfc82b54656a。
- 原先 6,760 个空标题中，ACL＋S2ORC 两份补丁共可补 6,728 个，剩余 32 个；原准备仍保留原始空值，只有显式 merge 才应用补丁。
- 没有重新扫描全部正文、重算原始分片哈希、创建完整语料副本或调用 S2AG／模型。正文的 5 篇源标注错误仍未修复，这项标题恢复不能代替正文验收。

新增 9 项小型 Parquet／来源／合并回归，包含与 OpenAlex 计数分别保留来源的路径；测试禁止 socket 连接，不重读本地真实语料。最新全量回归见 [计划](plan.md)。

后续已在完整 64,183 行上实际合并 ACL＋S2ORC 补丁与有效 OpenAlex 观察，6,747 个原空标题得到补充，剩余 13 个。这里的 32 是仅应用两份本地补丁后的缺口，另 19 个来自有效 provider 标题。完整合并保留原成员／引用／非空原文，计数未知仍使结果为 incomplete；位置和验证结果见 [当前来源状态](openalex_metadata.md)。
