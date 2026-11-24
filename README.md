# CiteLode

面向科研对话智能体的低开销文献探索与图挖掘辅助 MCP 工具集（AI3602 数据挖掘期末项目）。

完整架构设计与双线并行规范见 [`docs/ARCHITECTURE_AND_PLAN.md`](docs/ARCHITECTURE_AND_PLAN.md)。

开发在 CiteLode 的 track-a／track-b 推进；联合分支 integration/ab-live 的 35c2095 已组合 A 的 21976aa 与 B 的 cbbc53e，用于真实 Live 验收。主干尚未包含这些功能。同步运行契约以 src/contracts.py 为准；早期归档不再作为实现依据。

Track A 的构造参数、耦合返回类型及挂载验收见 [`docs/track_a_integration.md`](docs/track_a_integration.md)，当前日志字段见 [`logs/README.md`](logs/README.md)，实际进度见 [`docs/plan.md`](docs/plan.md)。

联合分支归档修复后通过 152 项测试。此前真实五题修复版前四题通过，第五题遇 OpenAlex HTTP 429；当前用户要求暂停补验，尚无统一 5/5 或正式质量／Agent 结论。默认按内容去重 gzip 留存响应，逐题不复制全库，整轮副本仅由 --backup-cache 显式开启，见 [存储约定](docs/live_artifact_storage.md)。

## 目录与双线分工边界

- `src/contracts.py`：**开局冻结契约**（ID 命名空间、合并规则、`PaperNode`、`SectionPassage`、`PagedResult`、三态证据枚举与 `CorpusBackend` 抽象基类）。
- `src/trace_logger.py`：**开局冻结轨迹记录器**（按会话输出 `logs/trace_<session>.jsonl`，供评测统计与 `inspector_ui` 共用）。
- `src/backends/fixture_backend.py`：**开局冻结测试桩**（覆盖 7 类边界场景，零外部依赖）。
- `src/algorithms/coupling_contracts.py`：Track A 的结构化候选／返回类型和同步调用签名，兼容 B 的动态适配器；不包含 PPR 实现。
- `src/algorithms/coupling_ppr.py`：已实现引用／文献耦合图、每种子 PPR、多源聚合和进程内排名快照；已验证数学与挂载边界，真实检索质量仍待评测。
- `src/backends/live_backend.py`：已实现六方法、SQLite 观察缓存／别名、OpenAlex／arXiv 来源融合、HTML 规范化与来源记录；HTTP 限速和缓存支撑见 live_http.py，范围与失败约定见 [`LiveBackend 说明`](docs/live_backend.md)。Bench／确定性入口已在 track-a 的 cf4ecb8 完成本地实现，当前暂停且尚未合入本联合分支；真实质量评测仍待推进。
- **Track A 负责**：
  - `src/backends/bench_backend.py`（`LitSearch` 混合索引与 S2ORC 段落规范化、`DORIS-MAE` 官方候选池加载）
  - `src/backends/live_backend.py`（`OpenAlex + export.arxiv + ar5iv` 获取与段落规范化、SQLite 缓存及分页截断记录）
  - `src/algorithms/coupling_ppr.py`（工具 2 `expand_by_coupling`）
  - `eval/run_deterministic.py`（第一级确定性评测与模块消融）
- **Track B 负责**：
  - `src/algorithms/search_cluster.py`（工具 1 `search_and_cluster`：LSH 候选+版本号复核去重、固定种子 Louvain 与导电率诊断、Lift 短语、双通道输出）
  - `src/algorithms/section_locator.py`（工具 3 `locate_evidence`：章节角色加权、BM25、Shingle 去重与三态返回）
  - `src/servers/baseline_mcp.py` & `src/servers/ours_mcp.py`
  - `eval/run_agentic.py` & `inspector_ui/`

## 快速自检

安装项目依赖后运行；Live 的 HTML 解析使用已声明的 beautifulsoup4。

```bash
python3 -m unittest discover -s tests -v
```

未合入 Track B 时，四项真实服务／挂载测试会明确跳过。耦合数值、取数边界和分页测试直接运行；跨分支隔离验收时使用真实算法并禁用服务器 fallback。离线测试通过不表示已完成真实 Live 或检索质量评测。

共享配置入口为 [`src/config.py`](src/config.py)，运行参数和实验协议分别从两份 TOML 加载。可用 `python -m src.config --group b1` 校验优先级和组约束；详细变量与接入边界见 [`configs/README.md`](configs/README.md)。联合分支已包含 B 的工厂／CLI／运行器；单题预检、五题闭环及产物说明见 [评测入口](eval/README.md)。

共享契约与配置已通过 PR #1 进入 main；A/B 继续基于同一接口开发，功能完成后集成。此仓库当前不保存 AI 使用记录；课程要求的 AI 使用报告在开发完成后另行整理。
