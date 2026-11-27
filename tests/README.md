# 自动化测试矩阵与运行指南（`tests/`）

推荐使用 `pytest` 运行完整离线测试套件。所有测试均使用构造语料、临时 SQLite 或模拟传输层，禁止访问外部公开网络、不下载编码器模型、不调用付费 LLM API：

```bash
# 运行完整测试套件（未安装可选依赖 pyarrow/datasets 时，tests/litsearch_prep 中依赖 Parquet 的测试按条件自动跳过）
.venv/bin/python -m pytest -q

# 仅运行核心主线测试（不含 LitSearch 离线数据准备子包）
.venv/bin/python -m pytest -q --ignore=tests/litsearch_prep
```

> **Windows 沙箱与普通终端临时目录提示**：若在同一台 Windows 机器上混用不同权限账户运行 `pytest` 遇到系统 `%TEMP%\pytest-of-<user>` 权限报错（`WinError 5`），请显式传入每次独立的 `--basetemp outputs/local/pytest-tmp/<run_id>`。

## 测试模块划分

1. **共享契约、配置与测试桩**
   - `test_contracts_and_fixture.py`：覆盖同文异号合并、近似标题独立工作保护（`Part I/II`）、悬空外部引用、联合施引截断、摘要回退、词面未命中与非直连共引拓扑等 7 类边界场景及线程安全 `TraceLogger`。
   - `test_config.py`：验证 `default.toml` 与 `evaluation.toml` 优先级覆盖、四组实验工具注册表一致性、无密钥清单导出与 `SnapshotBackend` 路径校验。

2. **三个核心工具算法测试**
   - `test_search_cluster.py`：验证多查询 RRF 融合、MinHash-LSH + 版本号身份复核去重（含多源异构去重压力评估）、固定种子 Louvain 分簇、导电率诊断与紧凑标识输出。
   - `test_coupling_ppr.py`：验证手算 PPR 稳态解、度惩罚、Hub 剪枝、Salton 余弦归一化、$\ell_{1/2}$ 多源聚合、`coupling_only` 过滤、同源章节折叠、返回值防篡改隔离与进程内 TTL/LRU 分页快照。
   - `test_section_locator.py`：验证完整句窗口 Okapi BM25、4-shingle 去重、`citelode-html-v2` 完整章节路径保留、跨顶层大节多样性取样及无文本／单篇异常隔离。

3. **多源数据底座与 MCP 协议握手**
   - `test_live_backend.py`：模拟 HTTP 验证 OpenAlex/DOI/arXiv 身份解析、同源多 Work ID 合并、100-ID 分块、429 限速与负缓存、native HTML `v2` 层级解析及 ar5iv 版本安全边界。
   - `test_snapshot_backend.py` & `test_acquisition.py`：验证只读 SQLite 切片防写保护、目标论文与预印本分身防泄漏屏蔽、`cutoff_date` 严格时间截断与 HTTP 预算器密钥隔离。
   - `test_bench_backend.py`：验证 LitSearch / DORIS-MAE 数据包指纹校验、预计算向量同空间检查与逐题候选池硬隔离。
   - `test_mcp_servers.py` & `test_mcp_stdio.py`：验证 `CorpusBackend` 同步边界契约、`ours_mcp` 与 `baseline_mcp` 工具 schema、后端工厂环境变量映射与真实子进程 JSON-RPC stdio 握手。

4. **离线评测套件与可视化面板**
   - `test_refcompletion.py`、`test_evidence_audit.py`、`test_cold_start.py`：验证 HTML 离线升级 `v2`、7 组消融与目标级配对 Bootstrap、E2 盲审 SHA-256 指纹防篡改解盲与冷启动预算门控。
   - `test_deterministic_metrics.py`、`test_deterministic_eval.py`、`test_milestone_artifacts.py`、`test_source_archive.py`：验证确定性指标手算真值、同图拓扑重放与内容寻址 HTTP 归档。
   - `test_agentic_and_ui.py`：验证双口径 Token 记账、中性系统提示词、`claude`/`codex` 宿主 CLI 隔离驱动、E3 离线快照闭环及 `inspector_ui` REST 接口与内置三臂轨迹回放。

5. **公开基准离线数据准备子包（`tests/litsearch_prep/`）**
   - 包含 `test_prepare_litsearch.py`、`test_litsearch_metadata.py`、`test_litsearch_documents.py`、`test_acl_titles.py`、`test_s2orc_titles.py`、`test_openalex_metadata.py`、`test_openalex_locations.py`、`test_source_overlays.py` 与 `test_count_enrichment.py` 共 9 个测试模块（详见 [`docs/litsearch_data_audit.md`](../docs/litsearch_data_audit.md)）。
