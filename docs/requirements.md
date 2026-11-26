# 课程要求与项目范围对齐

基准参考：[课程项目说明原文](references/course_project.md) 与 [先导项目说明原文](references/pilot_project.md)。

## 1. 选题定位与课程数据挖掘映射

CiteLode 面向科研对话智能体的文献调研场景，将数据挖掘核心方法内聚于三个无状态 MCP 工具中：

- **高维近似相似检索与实体对齐**：`search_and_cluster` 采用 Shingle + MinHash + LSH 筛查多源异构检索结果中的近似重复对，结合精确 Jaccard 与版本号／分卷后缀复核完成安全实体合并。
- **引文网络与图挖掘**：在引文重叠与文本混合图上执行固定种子 Louvain 社区发现、簇导电率（Conductance）结构诊断与区分短语提取；`expand_by_coupling` 构建度惩罚、Hub 剪枝与 Salton 余弦归一化的文献耦合对称图，通过多源个性化 PageRank（PPR）挖掘无直接引用关系的共享基石盲区文献（`coupling_only`）。
- **结构感知文本检索**：`locate_evidence` 基于 Okapi BM25、4-shingle 近重复消除、`citelode-html-v2` 完整 HTML 层级章节路径与跨顶层大节多样性取样定位原话，防止将 Related Work / Baselines 误归因为论文自身贡献。

## 2. 时间节点与评分构成（摘自课程安排）

- **时间节点**：2026-12-01 线下课堂海报与系统展示；2026-12-06 最终材料归档与线上投票截止。
- **评分构成**：选题（5%）、工作量与完成度（15%）、问题与创新性（10%）、技术正确性（10%）、展示材料（20%，纸质海报为 A1 尺寸）、课堂汇报（20%）、组间互评（10%）、配套总结材料（10%）。

## 3. 项目边界原则

系统辅助宿主智能体完成方向分簇、盲区扩展与跨篇条件原话初筛，并将值得精读的单篇通过 `paper_url` 交还宿主深入阅读：
- 严格区分“词项字面命中（`HIT`）”与“科学事实支持”，工具层不做规则硬编码语义裁决；
- 严格区分“无全文回退摘要（`abstract_fallback`）”、“全文词面未命中（`FT_MISS`）”与“完全无可用文本（`NO_TEXT`）”；
- 实验坚持单变量消融、防时间穿越快照隔离与双口径 Token 诚实记账（详见 [`evaluation.md`](evaluation.md) 与 [`experimental_results.md`](experimental_results.md)）。
