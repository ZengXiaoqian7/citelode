# 自动化测试矩阵与验收范围（`tests/`）

推荐使用 `pytest` 运行完整离线测试套件（全程零外部网络请求、不下载模型，共 **312 passed, 163 subtests passed**）：

```bash
.venv/bin/python -m pytest -q
# 亦兼容标准库 unittest：
.venv/bin/python -m unittest discover -s tests -v
```

## 核心测试模块划分

1. **共享契约、配置与边界测试桩**
   - `test_contracts_and_fixture.py`：覆盖同文异号合并、近似标题独立工作保护、悬空外部引用、联合施引截断、摘要回退、词面未命中与非直连共引拓扑等 7 类构造场景及 `TraceLogger`。
   - `test_config.py`：验证 `default.toml` 与 `evaluation.toml` 优先级覆盖、实验组工具名注册表一致性、无密钥导出清单与 `SnapshotBackend` 路径校验。
   - `test_track_a_integration.py`：验证 `CorpusBackend` 同步六方法、原始输入字典键、动态算法挂载与禁用服务端私有 fallback。

2. **三个核心工具算法测试**
   - `test_search_cluster.py` & `test_search_cluster_w1.py`：验证 RRF 融合、MinHash-LSH + 版本号身份复核去重、固定种子 Louvain 分簇、导电率诊断与紧凑标识输出。
   - `test_coupling_ppr.py` & `test_coupling_w1.py`：验证手算 PPR 稳态解、度惩罚、Hub 剪枝、Salton 余弦归一化、$\ell_{1/2}$ 多源聚合、`coupling_only` 关系过滤、同源章节折叠与进程内 TTL/LRU 分页快照。
   - `test_section_locator.py` & `test_evidence_w1.py`：验证完整句窗口 Okapi BM25、4-shingle 去重、`citelode-html-v2` 完整章节路径保留、跨顶层大节多样性取样及无文本／单篇异常隔离。

3. **多源数据底座与 MCP 协议握手**
   - `test_live_backend.py`：模拟 HTTP 验证 OpenAlex/DOI/arXiv 身份解析、同源 arXiv 多 Work ID 合并、100-ID 分块、429 限速与负缓存、native HTML `v2` 层级解析及 ar5iv 版本安全边界。
   - `test_snapshot_backend.py` & `test_acquisition.py`：验证只读 SQLite 切片防写保护、目标论文与预印本分身防泄漏屏蔽、`cutoff_date` 严格时间截断与 HTTP 预算器密钥隔离。
   - `test_bench_backend.py`：验证 LitSearch / DORIS-MAE 数据包校验、预计算向量同空间检查与逐题候选池硬隔离。
   - `test_mcp_servers.py` & `test_mcp_stdio.py`：验证 `ours_mcp` 与 `baseline_mcp` 工具 schema、真实子进程 JSON-RPC stdio 握手及三工具串联调用。

4. **评测套件与可视化面板**
   - `test_refcompletion.py`、`test_evidence_audit.py`、`test_cold_start.py`、`test_e3_offline.py`：验证旧版 HTML 离线升级 `v2`、共享真值保留、7 组单变量消融与目标级配对 Bootstrap、E2 盲审 SHA-256 指纹校验及 E3 离线快照闭环。
   - `test_deterministic_metrics.py`、`test_deterministic_eval.py`、`test_milestone_artifacts.py`、`test_source_archive.py`：验证确定性指标手算真值與内容寻址 HTTP 归档。
   - `test_agentic_and_ui.py`：验证双口径 Token 记账、中性系统提示词、`claude`/`codex` 宿主 CLI 隔离驱动及 `inspector_ui` REST 接口与离线渲染。
