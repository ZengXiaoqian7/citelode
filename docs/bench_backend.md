# BenchBackend：本地语料、混合检索与候选池

更新：2026-11-27。实现位于 [`bench_backend.py`](../src/backends/bench_backend.py)，检索与解析支撑分别为 [`bench_index.py`](../src/backends/bench_index.py)、[`bench_data.py`](../src/backends/bench_data.py)。统一实现 [`src/contracts.py`](../src/contracts.py) 的六个同步方法；不读取进程环境、不访问网络、不下载或隐式加载编码器模型。

针对官方 LitSearch（64,183 篇／597 题）的离线数据清点、100% 空标题恢复、单份 S2ORC 正文规范化导出（64,161 篇 `fulltext`／22 篇 `empty_body`／0 错误）与 OpenAlex/ACL/DBLP 全局被引计数核验（有效 53,176、未决 `null` 11,007）已收敛于 [`eval/litsearch_prep/`](../eval/litsearch_prep/)，完整审计结论与剩余打包条件见 [`litsearch_data_audit.md`](litsearch_data_audit.md)。

## 调用与共享配置

```python
from src.backends.bench_backend import BenchBackend
from src.config import load_settings

settings = load_settings(overrides={"backend.mode": "litsearch"})
# 需要先准备下面约定的数据包，否则明确报错。
with BenchBackend(**settings.backend_kwargs()) as backend:
    papers = backend.search_papers("一个已准备查询向量的原始检索短语", limit=20)
    manifest = backend.get_index_manifest()

# DORIS 每题构造独立上下文；"0" 是官方 Query 列表的第一个条目。
with BenchBackend(dataset="doris", data_dir="data", query_id="0") as backend:
    pass
```

构造器接受 dataset、data_dir、query_id，可选 query_encoder 和 alias_cache_path。匹配 B 的动态工厂；DORIS 的 query_id 由逐题调用方显式传入，不能只改 backend.mode 就运行无池的 DORIS。

query_encoder 是显式注入的 QueryEncoder，包含 EncoderSpec 与 encode_query(text)。后端将 query_prefix 加到文本前再调用它。默认只接受数据包中预先生成的查询向量；遇到新短语明确报错，不悄悄切换 BM25、不加载默认模型。开发者可在获得授权后实现本地模型或 API 适配器，再显式注入。**本轮只使用返回常量数组的测试替身，没有执行模型推理。**

## 数据包布局与清单

`data_dir` 表示公共数据根，后端只读取 `data_dir/processed/<litsearch|doris>/manifest.json` 引用的文件：

```text
data/processed/litsearch/       # 或 doris/
  manifest.json
  papers.jsonl
  document_vectors.npy
  query_vectors.jsonl           # 可选，有注入编码器时也可省略
  documents.jsonl               # 可选，正文未提供时使用真实摘要
  candidate_pools.jsonl         # 仅 DORIS 必需
```

schema_version 为 `1.0`。manifest 的顶层字段必须恰为：

- schema_version、dataset。
- scope：LitSearch 为 full_corpus，DORIS 为 official_labeled_candidate_pool_per_query。
- citation_count_scope：必须为 global。
- sources：非空列表，每项恰含 url、revision、license；revision 不能使用 main/latest 等浮动名字。语料、额外图元数据分别记录实际来源及版本；未声明的许可不能自行套用代码许可证。
- files：papers、document_vectors 必需；documents、query_vectors 可选；DORIS 另需 candidate_pools。每项恰含相对 path 与文件 sha256，路径不得逃出数据包。原始查询答案、qrels 和 Annotation 不放入这个映射。
- index：恰含 encoder、document_fingerprint。

encoder 使用 EncoderSpec 全字段：name、revision、tokenizer_revision、dimension、max_seq_length、pooling、query_prefix、document_prefix、normalize、preprocessing。模型与 tokenizer revision 要求 40～64 位十六进制固定提交／哈希；normalize=true，preprocessing=title_abstract_v1。不能填 UNVERIFIED 或沿用活动分支名。

检索原文固定为 `Title: {title}\nAbstract: {abstract}`，模型文档输入在前面追加 document_prefix。document_fingerprint 是按 papers.jsonl 行序，对每行 `[paper_id, 完整模型文档输入]` 进行 `json.dumps(..., ensure_ascii=False)`、追加真实换行后累积的 SHA-256；可使用 document_fingerprint() 计算。不能只对 ID 列表取哈希。

向量文件为不含 pickle 的浮点 NPY，形状为论文行数 × dimension；行序必须一致。文档及查询向量必须有限、非零、L2 归一化。查询缓存每行只有 query 与 vector，query 是**未追加前缀的完整原始检索字符串**。它不是题号到答案向量的映射；准备时同样要使用声明的 query_prefix 和编码器配置。

## 元数据、图与身份

papers.jsonl 每行使用 PaperNode 字段，paper_id、title、references、cited_by_count 必需；拒绝额外字段及非零预置 raw_score。不能把检索分数或相关性标签伪装成论文元数据。

- LitSearch CorpusID 转为 s2:；DORIS 原始 abstract ID 转为 doris:。真实已有 oa:/arxiv: 别名可登记，不做模糊标题合并。
- references 为出向参考文献，保留悬空 ID；它既不是入向列表，也不能直接当作 cited_by_count。
- 当前冻结契约没有未知全局被引数表示。因此**缺少该字段时拒绝数据包**，需要在离线准备阶段另行补充有来源的全局计数；不能填 0，也不能把固定语料内的入度冒充全局计数。真实的 0 合法。
- resolve_papers 支持类型化 ID、DOI、arXiv ID／版本及严格完整标题。标题歧义报错，字典以原输入为键。
- get_citing_papers 返回本地语料／当前候选池中引用任意目标的去重并集，按被引数与 ID 稳定排序，截断与联合总数明确。这个总数是**当前固定范围**的精确计数，不是全球施引总数。
- date_to 使用真实 pub_date；缺精确日期的论文被保守排除，source_note 单列 unknown_dates_excluded，不根据年份猜日期。

register_alias_merge 保存明确指定的 canonical 身份、引用并集和 URL；不接受吸收池外论文或违反命名空间优先级的合并。检索仍使用冻结的原始文档向量，每个通道按合并后实体的最佳排名计一次 RRF，避免重复版本叠加分数。正文优先使用 canonical 对应的可用版本，并保留 source_paper_id。

默认别名状态仅在该实例内保存；显式传入 alias_cache_path 时写入独立 SQLite，不修改冻结数据包。状态按清单哈希及 query_id 隔离，跨实例恢复；数据更新或换题不会继承另一题的合并。正式各组试验使用独立实例／缓存，避免身份状态跨组污染。

## 混合检索

BM25 与向量使用同一顺序、同一标题／摘要集合。BM25 使用 Unicode 字母数字分词、casefold，k1=1.5、b=0.75；统计量固定在整个数据包语料上。向量按余弦排序，两路分别稳定排序、以 k=60 做 RRF；不把融合分数解释成相关性概率。

DORIS 和日期限制先过滤可返回的论文，再对范围内的结果排名；BM25 的全包统计量保持固定。`limit` 只截取最后结果。total_estimate 指有资格参加向量排序的 canonical 实体数，并非相关文献数。全部实体可参加向量通道，所以 BM25 无词项匹配也可能有返回。

get_index_manifest() 导出实际来源、文件校验值、数据／题目范围、编码器配置、预处理、BM25／RRF 设置与合并次数。它不读取评测标签，也不声称存在模型账单 usage。

## S2ORC 与文本可用范围

documents.jsonl 每行包含 paper_id，另且仅含以下一种正文字段：

- s2orc：LitSearch 官方 corpus_s2orc 的 content.text / content.annotations 记录；支持 JSON 字符串或列表形式的 paragraph、sectionheader、title、abstract、bibentry 标注。
- body_text：经典 S2ORC 段落列表，每项含 section 与 text。
- full_text：已提取的纯文本；按空行分段，章节记为 Body，不凭词项猜测章节角色。用于 corpus_clean.full_paper 等无结构正文。

现代 S2ORC 标注按原文本字符范围解析，剔除已标注的标题／摘要／书目，保留章节名称；相同起止位置的重复 paragraph 标注只处理一次，不同范围的重叠仍报错。经典段落剔除明确 References/Bibliography 节。规范化仅做 NFC 和空白折叠，按双换行拼接为规范文档。每段 char_offset 都能在 get_document_record() 的 normalized_text 中切片复核。

文件初始化只保留正文行偏移及哈希，按需读取正文，不把整批多 GB 正文留在内存中。正文记录损坏、越界或运行中被改写均报错；不借摘要回退掩盖解析失败。已明确缺失／为空的正文才可回退真实 abstract，摘要也为空则返回空 PagedResult，source_note 以 no_text_available 开头。正文中的代码仓库链接只做被动提取。

## 官方适配与待完成的数据准备

2026-11-24 仅核对官方说明／代码，没有下载基准档案：

- [LitSearch 数据卡](https://huggingface.co/datasets/princeton-nlp/LitSearch)：query、corpus_clean、corpus_s2orc 分开提供。litsearch_record() 将 corpus_clean 的 corpusid 与出向 citations 映射为 s2:；不读取 query 配置的 gold corpusids。[官方字段读取代码](https://github.com/princeton-nlp/LitSearch/blob/main/utils/utils.py)确认 content.text 与字符串化 annotations 的形式。
- [DORIS 官方数据处理代码](https://github.com/Real-Doris-Mae/Doris-Mae-Dataset/blob/main/benchmarking/dataset_util.py)：Query 列表位置用于 query_id，candidate_pool 为成员 ID，Corpus 使用 original_abstract。doris_record() 与 doris_pools() 只选取元数据及成员，不复制 masked_abstract、方面答案或分数。[官方说明](https://github.com/Real-Doris-Mae/Doris-Mae-Dataset)说明数据与代码的许可不同，实际归档版本、规模和条款仍须取得数据后逐项清点。
- [S2ORC 官方说明](https://github.com/allenai/s2orc)：S2ORC 与图元数据是不同数据来源；不能假定每份正文记录必含全局被引数。

2026-11-25 至 11-27 已在本地完成固定 LitSearch 版本的全量清点、标题恢复、正文导出与跨源计数核验，详见 [`litsearch_data_audit.md`](litsearch_data_audit.md)。正式生成 `manifest.json` 前仍需明确未知全局计数协议、确认许可并生成固定 revision 编码器的同空间向量。

## 验收

[`test_bench_backend.py`](../tests/test_bench_backend.py) 使用临时目录、二维构造向量和禁止 socket 连接的测试环境：检查手算 RRF、六方法、共享设置、池隔离、未知元数据、向量／内容错配、身份合并与缓存回滚、S2ORC 偏移和真实 A 耦合挂载。运行入口见 [测试说明](../tests/README.md)，后续计划见 [plan.md](plan.md)。
