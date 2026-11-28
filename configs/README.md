# 共享配置规范

更新：2026-11-23。加载与校验实现为 [`src/config.py`](../src/config.py)。两份 TOML 保留不同职责：

- [`default.toml`](default.toml)：后端选择（`fixture` / `snapshot` / `live`）、SQLite 缓存路径、联系邮箱、Fixture 上限和日志路径。
- [`evaluation.toml`](evaluation.toml)：启用的实验组（`groups`）与受控公平对照约束（`controls`）。它是实验协议，加载成功不表示实验已执行。
- [`.env.example`](../.env.example)：环境变量说明。加载器**不自动读取 `.env`**；由 shell 或启动器设置进程环境。

当前 schema_version 为 `0.2`；旧 `0.1` 文件需按本规范更新，未知字段会报错。MCP 服务端、后端工厂、确定性入口与端到端评测运行器均已统一接入该配置加载器。

## 加载与校验

```powershell
python -m src.config
python -m src.config --group b1 --backend fixture
python -m unittest discover -s tests -v
```

上面前两条只读取、校验并打印不含密钥的设置，不启动 MCP、不请求 API、不下载模型。Python 调用入口为：

```python
from src.config import load_evaluation, load_settings

protocol = load_evaluation()
settings = load_settings(group="b1", overrides={"backend.mode": "fixture"})
# backend = FixtureBackend(**settings.backend_kwargs())  # Fixture 路径可直接使用
manifest = settings.to_manifest()
```

参数优先级：**Python 默认值 < TOML < 环境变量 < 显式 CLI 参数**。CLI 调用方用 `None` 表示用户未提供选项，不能把 argparse 自带默认值当作显式覆盖。`overrides` 使用点分字段名，例如 `backend.mode`、`tracing.directory`。

配置文件选择：显式 `config_path` > `CITELODE_CONFIG` > `configs/default.toml`；实验协议选择：显式路径 > `CITELODE_EVALUATION_CONFIG` > `configs/evaluation.toml`。在源码仓库内运行时，相对配置路径及相对数据／缓存／日志路径均以仓库根目录为基准，不依赖启动时的工作目录；脱离源码仓库独立安装运行（如 `pipx` / Wheel 安装且未显式指定 `--config`）时，自动回退至内置默认值并将默认缓存与日志目录解析至用户级缓存目录 `~/.cache/citelode/`（遵循 `XDG_CACHE_HOME` / `LOCALAPPDATA`）。自定义 TOML 替换默认文件；文件中省略的字段继承 Python 默认值，不另行叠加默认 TOML。

未知键、类型错误、不支持的后端、非正 Fixture 上限、空路径、无效组名／重复组名和实验范围冲突会明确报错，不静默忽略。

## 统一环境变量与后端参数

- `CITELODE_CONFIG`、`CITELODE_EVALUATION_CONFIG`：上述两份文件的路径。
- `CITELODE_BACKEND`：`fixture` / `snapshot` / `live`。
- `CITELODE_SNAPSHOT_DIR`、`CITELODE_TARGET_PAPER_ID`、`CITELODE_CUTOFF_DATE`：映射为 `SnapshotBackend` 构造参数。
- `CITELODE_SQLITE_PATH`：解析后映射为 `LiveBackend` 构造参数 `cache_path`。
- `CITELODE_OPENALEX_MAILTO`：映射为 `LiveBackend` 构造参数 `mailto`。
- `CITELODE_FIXTURE_CITING_CAP`：正整数，映射为 `FixtureBackend` 的 `default_citing_cap`，默认 6。
- `CITELODE_LOG_DIR`：日志目录，默认 `logs`。
- `CITELODE_SECTION_WEIGHTING`：可选的 `true` / `false`，只接受明确布尔文本。探索模式默认启用；受控实验通常不设置，由组别决定。
- `OPENALEX_API_KEY`：仅从进程环境读取，不允许写入 TOML。`LiveBackend` 参数可取得 `api_key`；`FixtureBackend`／`SnapshotBackend` 不收到该密钥。加载配置本身不要求凭据；调用需要认证的真实端点时由消费者调用 `require_openalex_api_key()` 检查。

其他不属于配置层的环境变量（如 MCP 会话标识或宿主 CLI 路径）由其所属模块处理。

`RuntimeSettings` 的 repr 和 `to_manifest()` 不输出 API key；后者仅记录是否已配置。`backend_kwargs()` 含实际认证参数时只用于构造后端，不用于日志或实验导出。

## 实验组与工具名

组定义只保存在 `src.config` 的公共注册表中，evaluation.toml 只选择组名：

- `b0`：Baseline 的 `b0` 模式，原始全文，关闭结构感知定位（`section_weighting=false`）。
- `b1`：Baseline 的 `b1` 模式，扁平纯 BM25，关闭结构感知定位（`section_weighting=false`）。
- `ours_no_sec_weight`：Ours，关闭完整章节路径展示与跨顶层大节取样（兼容旧配置键 `section_weighting=false`）。
- `ours_full`：Ours，开启完整章节路径展示与跨顶层大节取样（兼容旧配置键 `section_weighting=true`，不含语义章节乘数）。

`experiment_group(name).service_kwargs()` 生成对应 MCP 服务构造器参数；创建服务后，调用 `.tool_names(service)` 验证模式／权重，再从实际 `registered_tools()` 取得工具名，写入运行清单。配置文件不维护第二套工具清单。B1 的实际工具是 `plain_bm25`，配置单测直接检查真实服务注册结果。

共享 default.toml 不再设置全局章节权重，以免污染 B0/B1/NoSecWeight。若用户在自定义 TOML、环境或 CLI 中显式设置该开关，先按普通优先级解析，**最终值必须与组约束相同，否则报错**。例如 b1 + 显式 true 不会被静默改成 Full。未显式设置时由组填入；未选择组的探索模式默认为 true。

公平对照与数据范围是固定约束，不能在同名协议下改为不共享后端、将 DORIS 未标注项视为负例或人为增加 Token 硬上限。改变研究协议需修改代码、文档和测试共同评审。题数和已登记消融可选择合法子集，但不能用配置声明某消融算法已实现。

## 从活动配置移出的参数

这些是算法常量或模块级显式可选项，不作为“修改 TOML 即生效”的全局开关：

- 搜索／分簇：固定随机种子 `42`、`top_n_per_cluster=5`、`direct_hits=6`、`labels=3`、`anchors=2`、RRF `k=60`，由 `src/algorithms/search_cluster.py` 维护。
- 去重：4-shingle、64 维 MinHash、16×4 LSH、精确 Jaccard `0.80`，以及数字／分卷 `Part I/II` 和 arXiv 版本保留规则。身份安全守卫是必须遵守的契约，不做运行期关闭开关。
- 社区：固定种子 Louvain 与导电率 $\phi(C)$ 边界诊断（`curr_phi > 0.50` 时仅将极弱连接边界节点剥离至 `Unclustered but relevant`，绝不丢弃相关论文）；不由 TOML 控制。
- 耦合：基石上限 `10`、`citing_limit=40`、排除 `cited_by_count > 10000` 的万引基石、局部枢纽剪枝 `hub_ref_max_candidates=150`、Salton 余弦归一化、PPR 继续概率 `0.75`、$(\sum \sqrt{\pi_s})^2$ 聚合与 `time_budget_s=45.0` 统一由 `CouplingOptions` 维护，评测消融通过 Python 参数显式注入。
- 证据：每条件最多 2 个非冗余完整句窗口、4-shingle 去重、保留后端完整层级章节路径（`citelode-html-v2`）并支持跨顶层大节多样性取样；不设置硬编码章节加权乘数。
- `snapshot_policy=pin_per_run`、`require_ranking_snapshot_for_offset=true`：不作为 TOML 开关。算法现有进程内排名快照；离线固定切片通过 `backend.mode = "snapshot"` 与 `SnapshotBackend` 实现。
- `unknown_token_count=null`、`include_graph_observations=true`：图快照由调用方传入，Token 统计方法由评测运行器显式记录（`tiktoken:cl100k_base` 与 `provider_api_usage`）。
- stdio 是目前服务运行方式；未支持其他传输时不提供可选 transport 字段。

## 已接入消费者

公共加载器、参数转换、组约束与测试已全面集成，运行口径见 [评测说明](../docs/evaluation.md)：

1. `_runtime.create_backend` 统一接收 `settings`（支持 `fixture`、`snapshot`、`live`），提供时不二次读取环境；两套 MCP CLI 与 `eval.run_agentic` 共用同一入口和组约束。
2. `LiveBackend`／`SnapshotBackend`／`FixtureBackend` 可由 `settings.backend_kwargs()` 直接构造；耦合消融通过 `CouplingOptions` 显式传入而不隐式读环境变量。
