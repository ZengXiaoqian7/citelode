# 项目里程碑与交付状态

更新：2026-11-28。当前分支 `release/v1` 已完成核心架构、三套轻量化数据底座、三个无状态 MCP 工具、可视化面板与离线实证套件的全链路精修收口。

## 1. 核心系统与数据底座（已完成）

- [x] **权威契约与配置基座**：冻结同步六方法契约 `CorpusBackend`（[`src/contracts.py`](../src/contracts.py)）、线程安全 `TraceLogger`（[`src/trace_logger.py`](../src/trace_logger.py)）与双 TOML 配置加载器（[`src/config.py`](../src/config.py)）。
- [x] **三个无状态 MCP 工具**：
  - `search_and_cluster`（[`src/algorithms/search_cluster.py`](../src/algorithms/search_cluster.py)）：多路 RRF 融合、MinHash-LSH + 版本身份复核去重、混合图固定种子 Louvain 分簇、导电率诊断与 Lift 短语提取。
  - `expand_by_coupling`（[`src/algorithms/coupling_ppr.py`](../src/algorithms/coupling_ppr.py)）：逐基石施引采集、度惩罚 $1/\ln(e+d)$、Hub 剪枝、Salton 余弦归一化、逐种子 PPR 与 $\ell_{1/2}$ 聚合、`coupling_only` 盲区标注与进程内快照分页。
  - `locate_evidence`（[`src/algorithms/section_locator.py`](../src/algorithms/section_locator.py)）：完整句窗口 Okapi BM25、4-shingle 去重、`citelode-html-v2` 完整 HTML 层级章节路径与跨顶层大节多样性取样。
- [x] **三套同步数据底座**：
  - `LiveBackend`（[`live_backend.md`](live_backend.md)）：OpenAlex + arXiv API + native arXiv/ar5iv HTML `v2` 解析、透明压缩 SQLite 缓存与速率控制；
  - `SnapshotBackend`：只读 SQLite 冻结切片、目标论文及预印本别名物理隔离、严格 `cutoff_date` 时间过滤；
  - `FixtureBackend`：覆盖 7 类图与文本边界场景的零网络测试桩。
- [x] **MCP 服务端、技能包与可视化面板**：`ours_mcp.py`、`baseline_mcp.py`（`B0` / `B1`）、Claude Code / Codex 技能配置（[`skills/`](../skills/)）及零外网依赖的离线多臂对比面板 [`inspector_ui/`](../inspector_ui/)。

## 2. 实证评测闭环与公开基准归档（已完成）

完整协议、统计结果与复现命令见 [`experimental_results.md`](experimental_results.md)：

- [x] **空白缓存冷启动实测**（`eval.run_cold_start`）：全新临时 SQLite 下实测真实网络 RTT 请求预算与高引密度邻域边界。
- [x] **E1 参考文献补全与选种离线消融**（`eval.run_refcompletion`）：基于 20 篇 2024–2026 目标论文（75,502 篇节点防泄漏快照）完成 7 组扩图/归一化/聚合阶梯消融（E1-A）与零泄题跨簇锚点选种对比（E1-B），输出 2,000 次目标级配对 Bootstrap 95% CI。
- [x] **E2 跨节原话定位物理隔离盲评**（`eval.run_evidence_audit`）：12 篇 `citelode-html-v2` 全文 × 2 条件双臂乱序盲排，经无工具隔离盲态裁判与 SHA-256 指纹校验解盲，`Context Ambiguity Trap Rate` 从 `9.52%` 清零至 `0.00%`。
- [x] **E3 宿主 Claude Code 三臂受控端到端对照**（`eval.run_agentic`）：5 题 × 3 臂 = 15 次独立离线快照会话（`--neutral-system-prompt`，上限 12 轮），验证 `ours_full` 完成率达 `100%`、真实累计 API Token 较 `b0` 节省 `61.7%` 且挖掘出多篇 `coupling_only` 非直连盲区文献。
- [x] **多源异构去重三变体受控压力消融**（`eval.run_dedup_eval`）：在 30 组多源池（150 条记录、5 类版本/分卷/代际对抗陷阱）上验证 `100.0%` 合并精确率（零误合并）与 `86.7%` 成对召回率。
- [x] **公开基准（LitSearch）大规模清洗与向量底座独立归档**：64,183 篇论文清点、6,760 个空标题 100% 精确恢复、283 万段落零错误流式导出、53,176 篇 OpenAlex 全局被引计数核验及 `BenchBackend` 实现已永久归档至 [`archive/litsearch-bench-v1`](https://github.com/ZengXiaoqian7/citelode/tree/archive/litsearch-bench-v1) 分支（提交 `c95f722`）。

## 3. 课程交付收尾待办

- [ ] 合入 `main` 分支并冻结最终提交标签。
- [ ] **12 月 1 日**：线下课堂展示材料定稿（A1 学术海报、演示幻灯片、`inspector_ui` 断网现场回放与备用录屏）。
- [ ] **12 月 6 日**：完成课程最终材料归档、AI 使用说明整理与线上组间互评。
