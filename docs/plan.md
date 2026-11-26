# 开发里程碑与完成状态

更新：2026-11-26。本文件以主线实际落地代码、312 项自动化测试与已完成实验为准记录项目状态。

## 1. 公共基座与配置（已完成）

- [x] 冻结同步 `CorpusBackend` 六方法契约、canonical ID／同源别名合并规则、`SectionPassage` 与三态 `EvidenceStatus`（[`src/contracts.py`](../src/contracts.py)）。
- [x] 覆盖 7 类边界场景的零网络 `FixtureBackend` 与线程安全 `TraceLogger`（含完整 `output_text` 记录）。
- [x] 共享配置加载器 [`src/config.py`](../src/config.py)（`default.toml` + `evaluation.toml`，环境变量优先级校验与无密钥清单导出）。

## 2. 核心算法、后端与服务端集成（已完成）

- [x] **工具 1 `search_and_cluster`**：多查询 RRF、MinHash-LSH + 精确身份复核去重、固定种子 Louvain 分簇（`min_cluster_size=3`）、导电率诊断、Lift 短语与紧凑 `arxiv:`/`doi:` 标识输出。
- [x] **工具 2 `expand_by_coupling`**：逐基石独立施引采集、度惩罚 $1/\ln(e+d)$、Hub 剪枝、两类边统一 Salton 余弦归一化、逐种子 PPR 与 $\ell_{1/2}$ 多源聚合、`coupling_only` 盲区标注与进程内快照分页。
- [x] **工具 3 `locate_evidence`**：移除规则式语义裁决与硬编码章节乘数，采用完整句窗口 Okapi BM25 + 4-shingle 去重 + `citelode-html-v2` 完整 HTML 层级章节路径 + 跨顶层大节多样性取样。
- [x] **数据底座**：
  - `LiveBackend`：OpenAlex / arXiv API / native arXiv & ar5iv HTML `v2` 层级解析、SQLite 缓存与速率控制（规则见 [`live_backend.md`](live_backend.md)）；
  - `SnapshotBackend`：只读 SQLite 切片、目标论文与同源预印本防泄漏屏蔽、严格 `cutoff_date` 过滤及 64 MB 缓存索引加速；
  - `BenchBackend`：固定数据包校验与 DORIS 逐题候选池隔离（规则见 [`bench_backend.md`](bench_backend.md)）。
- [x] **MCP 服务与技能包**：`ours_mcp.py`、`baseline_mcp.py`（`B0` / `B1`）、stdio 握手测试及 Claude Code / Codex CLI 技能模板（[`skills/`](../skills/)）。
- [x] **离线可视化面板 `inspector_ui`**：零外网字体依赖、支持 `claude`/`codex` 三臂会话自动编组、`coupling_only` 紫色菱形盲区高亮与共享基石标题展示、`v2` 跨节原话矩阵回放。

## 3. 真实语料实验与自动化验证（已完成）

- [x] 全量离线回归：**`pytest` 312 passed（163 subtests passed）**，`ruff check .` 零告警，全仓 Markdown 相对链接零断链。
- [x] **冷启动实测**（`eval.run_cold_start`）：空白临时 SQLite 下实测 `q4`（33 次 HTTP，74.3s）与高密度 NLP 邻域 `q5` 边界表现。
- [x] **E1 参考文献补全离线评测**（`eval.run_refcompletion`）：基于 20 篇 2024–2026 目标论文（75,502 篇节点快照）完成 7 组单变量消融（E1-A）与原生零泄题跨簇选种对比（E1-B），输出 2,000 次目标级配对 Bootstrap 95% CI。
- [x] **E2 原话定位盲态核查**（`eval.run_evidence_audit`）：12 篇 `v2` 全文 × 2 条件双臂乱序盲排，经无工具物理隔离盲态裁判与 SHA-256 指纹校验解盲，验证语境歧义陷阱率从 `9.52%` 清零至 `0.00%`。
- [x] **E3 宿主 Claude Code 三臂对照**（`eval.run_agentic`）：5 题 × 3 臂 = 15 次独立离线快照会话（`--neutral-system-prompt`），验证 `ours_full` 完成率达 `100%`、API 对话 Token 较 `b0` 节省 `61.7%` 且成功发现多篇非直连盲区文献（详见 [`experimental_results.md`](experimental_results.md)）。

## 4. 收尾交付事项

- [ ] 12 月 1 日线下展示材料定稿（A1 海报、幻灯片、离线现场 Demo 与备用录屏）。
- [ ] 12 月 6 日前完成课程最终提交与线上交流互评。
