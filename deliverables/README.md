# 展示与交付材料说明

本目录用于维护线下展示与课程交付材料的索引说明；大体积展示产物（高分辨率海报 PDF/PNG、演示录屏、运行快照等）默认保存在本地被 `.gitignore` 忽略的 `outputs/` 目录中，避免膨胀代码仓库。

## 展示与交付核对清单

- [x] **核心系统实现**：三个无状态 MCP 工具（`search_and_cluster`、`expand_by_coupling`、`locate_evidence`）、四套同步 `CorpusBackend`（`Fixture` / `Live` / `Snapshot` / `Bench`）、受控基线服务与 `inspector_ui` 离线可视化面板。
- [x] **真实数据评测闭环**：完成空白缓存冷启动实测、E1 参考文献补全 7 组单变量消融与跨簇选种对比、E2 结构感知片段定位盲态核查、E3 Claude Code 15 会话三臂受控对照（详见 [`docs/experimental_results.md`](../docs/experimental_results.md)）。
- [ ] **线下展示材料（12 月 1 日）**：A1 海报（PDF/PNG）、精炼展示幻灯片、基于冻结快照与真实轨迹的离线现场 Demo、备用演示录屏及长短双版讲稿（含 BM25 词汇鸿沟 → `paper_url` 交接等真实边界案例）。
- [ ] **期末归档材料（12 月 6 日前）**：可复现源代码归档、线上项目介绍与互评交流，以及按课程要求独立提交的配套文档。
