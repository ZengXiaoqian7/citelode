# LitSearch 大规模语料准备与跨源元数据审计（`eval/litsearch_prep/`）

本文档汇总针对官方公开基准 [princeton-nlp/LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch)（固定提交 `9573fb284a1026c998df47024b888a163f0f0e25`）构建的离线数据清点、正文规范化与多源精确身份元数据补全管线。相关脚本统一收敛于 [`eval/litsearch_prep/`](../eval/litsearch_prep/)，对应 123 项离线单测位于 [`tests/litsearch_prep/`](../tests/litsearch_prep/)。

> **定位说明**：CiteLode v1 正式实证主线基于真实 OpenAlex + arXiv `citelode-html-v2` 防泄漏快照完成（见 [`experimental_results.md`](experimental_results.md)）。本管线服务于 [`BenchBackend`](bench_backend.md) 公开基准扩展底座，严守「零标题模糊猜测、零未知被引补零、零答案泄漏」原则。

---

## 1. 原始语料清点与基础规模

通过列投影流式扫描 15 个 Parquet 分片（`query` 1 份、`corpus_clean` 6 份、`corpus_s2orc` 8 份，约 2.85 GB）：

- **查询与真值**：共 **597 条查询**（`inline_acl` 98、`inline_nonacl` 253、`manual_acl` 155、`manual_iclr` 91），关联 **574 个唯一相关论文 ID**，100% 存在于语料中；查询与评测标签物理隔离为 `queries.jsonl` 与 `judgments.jsonl`。
- **语料与局部引文图**：`corpus_clean` 与 `corpus_s2orc` 各含 **64,183 篇论文**（`s2:<CorpusID>`），集合完全一致，含 **344,703 条**去重出向引用边（指向语料内 35,978 个目标）。
- **原始缺口**：原始 `corpus_clean` 缺失 **6,760 个标题**（其中 7 篇位于官方相关答案中，不可简单剔除）、7,989 个摘要，且**全量缺少全局被引计数（`cited_by_count`）**。

---

## 2. 跨源精确身份补全漏斗（标题与全局被引数）

由于 Semantic Scholar 批量接口在无专用配额下触发 HTTP 429，管线转向以 **OpenAlex 全视图（`corpus=all, include_pulled=true`）** 作为统一全局被引计数来源，并结合固定版本 ACL Anthology、S2ORC 原生标注与 DBLP SPARQL 构建多级精确外部 ID 映射（保留全部原始 `s2:` 身份与引文边，绝不混填不同来源图的被引数）：

### 2.1 空标题 100% 精确恢复（`6,760 → 0` 缺失）
| 优先级阶段 | 数据源与核验规则 | 恢复篇数 | 累计剩余空标题 |
| :--- | :--- | ---: | ---: |
| 1. ACL 官方归档精确匹配 | 固定 `acl-org/acl-anthology` 提交 `a19cb456`，解析新旧版 ACL ID 与 frontmatter `booktitle`（排除 DOI 冲突） | **6,689** | 71（含全部 7 篇真值论文已找回） |
| 2. S2ORC 原生标注恢复 | 按原始分片定位提取同 `CorpusID` 唯一合法 `title` 字符区间标注 | **39** | 32 |
| 3. OpenAlex 核验记录补全 | 仅在外部 ID 交叉验证无冲突的已确认 Work 上采纳标题 | **25** | 7 |
| 4. 外部精确来源快照补丁 | 原 `externalids` 对应的 arXiv/DBLP SPARQL 记录及固定 40 位提交 SHA 的历史 ACL XML（`J79`、`2015.eamt`、`2020.webnlg`） | **7** | **0** |

### 2.2 全局被引计数跨源核验（`64,183` 篇）
| 阶段 | 核验机制 | 有效计数篇数 | 未知（保持 `null`） |
| :--- | :--- | ---: | ---: |
| 1. 主标识查询 | `DOI → MAG → arXiv` 精确映射（含固定 ACL 快照补充的精确 DOI），校验返回 `ids`/`locations` | 49,287 | 14,896 |
| 2. 原生 Location 映射 | 通过 `/locations` 核验历史合并的 `mag:<id>` 与 `pmh:oai:arXiv.org:<id>` 归属 `work_id`（净增 2,550，撤回 7 篇新发现冲突） | 51,837 | 12,346 |
| 3. 全视图与 DBLP 补全 | 显式启用 `corpus=all&include_pulled=true` 找回默认过滤记录，并核验 3,554 个 DBLP 原始 key（仅标题一致的 2,682 篇引入精确 DOI/URL 路线；净增 1,339，撤回 4 篇多对一） | **53,176**（含真零 3,844） | **11,007** |

- **未决项诚实保留**：剩余 11,007 篇（外部标识冲突 5,150、多对一映射 379、歧义 15、无支持标识 84、已耗尽未命中 85、待查备用 ACL URL 形式 5,294）在合并输出中保持 `cited_by_count = null`，输出命名为 `papers.incomplete.jsonl`（`ready_for_bench = false`），绝不用局部语料入度或 `0` 伪造全局计数。

---

## 3. 全量 S2ORC 正文规范化与单份流式导出

复用 [`src/backends/bench_data.py`](../src/backends/bench_data.py) 的严格 `normalized_document` 校验器（兼容十进制数字字符串偏移、合并完全相同起止的重复段落标注，严格拦截越界与真实区间重叠）：

1. **尾部越界书目投影（4 篇）**：`--repair-trailing-bibentry` 仅剔除位于最末合法正文 `paragraph` 之后、与正文零交集的越界 `bibentry` 标注，原标注完整留存于 `body_repairs.jsonl`。
2. **同版本 HTML 精确替代（1 篇）**：针对存在 75 处源段落重叠的 `s2:263889455`，依据原 `content.source.pdfurls` 明确指向的 `2309.04669v2.pdf` 冻结同版本 arXiv `v2` HTML（73 段），审计记录留存于 `body_overrides.jsonl`。
3. **最终导出验收**：全量 **64,183 篇**导出为单份 `documents.jsonl`（约 2.85 GB，流式累计 SHA-256，不重复扫描源文件）：**64,161 篇 `fulltext`、22 篇 `empty_body`、0 篇解析错误**，共计 **2,831,543 个规范段落**全部通过 Unicode 字符偏移切片核验。

---

## 4. 子包模块与典型命令

所有准备产物与 SQLite 响应缓存均位于 `.gitignore` 忽略的 `data/staging/` 与 `data/cache/` 下，API Key 仅从进程环境或本地忽略文件读取：

```bash
# 1. 本地 Parquet 清点与查询/真值分离导出
.venv/bin/python -m eval.litsearch_prep.prepare_litsearch \
  --raw-dir data/raw/litsearch/9573fb284a1026c998df47024b888a163f0f0e25 \
  --revision 9573fb284a1026c998df47024b888a163f0f0e25

# 2. 标题精确恢复（ACL 官方归档 / S2ORC 原生标注 / 外部精确来源快照）
.venv/bin/python -m eval.litsearch_prep.match_acl_titles match --preparation-dir <prep_dir> --acl-source-dir <acl_dir>
.venv/bin/python -m eval.litsearch_prep.match_s2orc_titles --preparation-dir <prep_dir> --acl-titles-dir <acl_titles_dir>
.venv/bin/python -m eval.litsearch_prep.prepare_source_overlays --preparation-dir <prep_dir> --baseline-merge-dir <merge_dir> --source-dirs <probe_dir> --replace-body s2:263889455

# 3. OpenAlex 精确标识、原生 Location 与 DBLP 计数获取/只读审计
.venv/bin/python -m eval.litsearch_prep.enrich_openalex audit --preparation-dir <prep_dir> --acl-source-dir <acl_dir> --include-acl-url --cache-path <oa_cache>
.venv/bin/python -m eval.litsearch_prep.openalex_locations fetch --preparation-dir <prep_dir> --cache-path <oa_cache> --locations-cache-path <loc_cache> --max-requests 10
.venv/bin/python -m eval.litsearch_prep.enrich_dblp fetch --preparation-dir <prep_dir> --baseline-dir <merge_dir> --cache-path <dblp_cache> --max-requests 10
.venv/bin/python -m eval.litsearch_prep.enrich_count_sources audit --preparation-dir <prep_dir> --baseline-dir <merge_dir> --cache-path <oa_cache> --locations-cache-path <loc_cache> --dblp-cache-path <dblp_cache> --enrichment-cache-path <count_cache> --acl-source-dir <acl_dir> --include-acl-url

# 4. 离线合并元数据与导出单份规范正文
.venv/bin/python -m eval.litsearch_prep.enrich_litsearch merge --provider openalex --preparation-dir <prep_dir> --cache-path <oa_cache> --acl-titles-dir <acl_titles_dir> --s2orc-titles-dir <s2orc_titles_dir> --source-overlays-dir <overlay_dir>
.venv/bin/python -m eval.litsearch_prep.prepare_litsearch_documents export --preparation-dir <prep_dir> --acl-titles-dir <acl_titles_dir> --repair-trailing-bibentry --source-overlays-dir <overlay_dir>
```

### 正式打包剩余前置条件
在将上述产物转为 `data/processed/litsearch/manifest.json` 正式索引前，仍需：（1）明确未知全局被引计数（11,007 篇）的共享契约或子集协议；（2）确认数据集与正文分发许可；（3）冻结 `dev`/`test` 划分并用固定 revision 编码器生成同空间 `document_vectors.npy` 与 `query_vectors.jsonl`。
