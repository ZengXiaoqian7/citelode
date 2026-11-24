# 共享配置规范

更新：2026-11-23。加载与校验实现为 [`src/config.py`](../src/config.py)。两份 TOML 保留不同职责：

- [`default.toml`](default.toml)：后端选择、路径、联系邮箱、Fixture 上限和日志路径。
- [`evaluation.toml`](evaluation.toml)：启用的实验组、题集范围、公平对照约束、消融与试跑规模。它是实验协议，加载成功不表示实验已执行。
- [`.env.example`](../.env.example)：环境变量说明。加载器**不自动读取 `.env`**；由 shell 或启动器设置进程环境。

当前 schema_version 为 `0.2`；旧 `0.1` 文件需按本规范更新，未知字段会报错。B 的 cbbc53e 已将配置接入 CLI／工厂／运行器，当前 A 分支尚未包含这些模块。A 的 LiveBackend／BenchBackend 接收显式设置；确定性入口已接入同一加载器，耦合通过显式选项消融。接入分工见下文。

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

配置文件选择：显式 `config_path` > `CITELODE_CONFIG` > `configs/default.toml`；实验协议选择：显式路径 > `CITELODE_EVALUATION_CONFIG` > `configs/evaluation.toml`。相对配置路径及相对数据／缓存／日志路径均以项目根目录为基准，不依赖启动时的工作目录。自定义 TOML 替换默认文件；文件中省略的字段继承 Python 默认值，不另行叠加默认 TOML。

未知键、类型错误、不支持的后端、非正 Fixture 上限、空路径、无效组名／重复组名和实验范围冲突会明确报错，不静默忽略。

## 统一环境变量与后端参数

- `CITELODE_CONFIG`、`CITELODE_EVALUATION_CONFIG`：上述两份文件的路径。
- `CITELODE_BACKEND`：fixture / live / bench / litsearch / doris / doris-mae。
- `CITELODE_SQLITE_PATH`：解析后映射为 Live 构造参数 `cache_path`。
- `CITELODE_OPENALEX_MAILTO`：映射为 Live 构造参数 `mailto`。
- `CITELODE_DATA_DIR`：映射为 Bench 构造参数 `data_dir`；bench 默认 LitSearch，doris / doris-mae 选择 DORIS。评测的 `query_id` 仍由逐题上下文显式传入，不作为全局默认题号。
- `CITELODE_FIXTURE_CITING_CAP`：正整数，映射为 Fixture 的 `default_citing_cap`，默认 6。
- `CITELODE_LOG_DIR`：日志目录，默认 logs。
- `CITELODE_SECTION_WEIGHTING`：可选的 true / false，只接受明确布尔文本。探索模式默认启用；受控实验通常不设置，由组别决定。
- `OPENALEX_API_KEY`：仅从进程环境读取，不允许写入 TOML。Live 参数可取得 `api_key`；Fixture／Bench 不收到该密钥。加载配置本身不要求凭据；调用需要认证的真实端点时由消费者调用 `require_openalex_api_key()` 检查。端点的具体认证要求须在实现 Live 时核验。

只有共享加载器兼容 `SCHOLAR_CONFIG` → `CITELODE_CONFIG`、`OPENALEX_CONTACT_EMAIL` → `CITELODE_OPENALEX_MAILTO`，使用时提示弃用；新旧变量同时设置且值不同时报错。其他不属于配置层的环境变量（如 B 的 session 或 LLM 凭据）由其所属模块处理。

`RuntimeSettings` 的 repr 和 `to_manifest()` 不输出 API key；后者仅记录是否已配置。`backend_kwargs()` 含实际认证参数时只用于构造后端，不用于日志或实验导出。

## 实验组与工具名

组定义只保存在 `src.config` 的公共注册表中，evaluation.toml 只选择组名：

- b0：Baseline 的 b0 模式，原始全文，关闭章节权重。
- b1：Baseline 的 b1 模式，普通 BM25，关闭章节权重。
- ours_no_sec_weight：Ours，关闭章节权重。
- ours_full：Ours，开启章节权重。

`experiment_group(name).service_kwargs()` 生成当前 B 构造器参数；创建服务后，调用 `.tool_names(service)` 验证模式／权重，再从实际 `registered_tools()` 取得工具名，写入运行清单。配置文件不维护第二套工具清单。B1 的实际工具是 `plain_bm25`，跨分支测试会检查真实服务注册结果。

共享 default.toml 不再设置全局章节权重，以免污染 B0/B1/NoSecWeight。若用户在自定义 TOML、环境或 CLI 中显式设置该开关，先按普通优先级解析，**最终值必须与组约束相同，否则报错**。例如 b1 + 显式 true 不会被静默改成 Full。未显式设置时由组填入；未选择组的探索模式默认为 true。

公平对照与数据范围是固定约束，不能在同名协议下改为不共享后端、将 DORIS 未标注项视为负例或人为增加 Token 硬上限。改变研究协议需修改代码、文档和测试共同评审。题数和已登记消融可选择合法子集，但不能用配置声明某消融算法已实现。

## 从活动配置移出的参数

这些是算法参数、实现常量或尚未验证的能力，不作为“修改 TOML 即生效”的开关；后续接入配置时逐项增加类型、消费者与测试：

- 检索：预选 BAAI/bge-small-en-v1.5、float16；模型 revision 与查询预处理必须经 A 核验并写入索引清单，移除 `UNVERIFIED` 活动占位。
- 搜索／分簇：seed 42、top_n_per_cluster 5、direct_hits 6、labels 3、anchors 2、RRF k 60；当前 B 的具体参数／常量由实现负责，统一可调参数尚未接入。
- 去重：4-shingle、64 维 MinHash、16×4 LSH、Jaccard 0.80，以及数字／Part 和 arXiv 版本保留规则。身份规则是必须遵守的契约，不做随意关闭的运行开关。
- 社区：Louvain、导电率诊断，不自动剪枝／并簇；当前不是由 TOML 控制。
- 耦合：基石上限 15、排除 cited_by_count > 10000 的基石、PPR 继续概率 0.75、默认输出 12、global degree 与缺失标记策略、半方和平方聚合已由 CouplingOptions／默认入口实现，尚未映射到 TOML。
- 证据：Method/Experiments 1.2、Related Work 0.6、其他 1.0、每条件最多 2 个片段、4-shingle；当前 B 实现维护，不由此 TOML 覆盖。
- `snapshot_policy=pin_per_run`、`require_ranking_snapshot_for_offset=true`：不作为 TOML 开关。算法现有进程内排名快照；它不等于后端数据按 run 持久化固定，也不支持跨进程恢复。
- `unknown_token_count=null`、`include_graph_observations=true`：当前 logger 未读取这些开关，图由调用方传入，计量方法标记仍待共同补充。
- stdio 是目前服务运行方式；未支持其他传输时不提供可选 transport 字段。

## A/B 接入与分支传播

公共加载器、参数转换、组约束与测试已完成。B 消费者接入已存在于 cbbc53e；A 的确定性运行器已读取实际设置与实验变体选择，运行口径见 [评测入口说明](../docs/deterministic_evaluation.md)。

1. 共享配置已随 PR #1 合入 main，A/B 消费者接入同一解析结果。
2. **B**：cbbc53e 的 `_runtime.create_backend` 接受 settings，提供时不二次读环境；CLI／run_agentic 采用同一入口和组约束。旧的显式 backend_spec／kwargs 调用保留兼容。A/B 联合验收须使用包含该修正的 B 版本。
3. **A**：Live／Bench 可用 settings.backend_kwargs() 直接构造，确定性入口已加载同一设置并通过 CLI 覆盖预算。DORIS 显式逐题传 query_id，不从全局环境继承；向量配置来自 [冻结数据包](../docs/bench_backend.md)，该入口只使用预计算查询向量。变体来自 evaluation.deterministic；耦合用 CouplingExpander(backend, CouplingOptions(...)).expand(...) 显式消融，不在算法内读文件／环境。
4. 独立功能继续保留各自分支；联合验收可在 integration/ab 完成，A/B 功能完成后再分别 PR 到 main。B 尚未合入主干的服务缺文本修复无需为此提前整体合入 main。
