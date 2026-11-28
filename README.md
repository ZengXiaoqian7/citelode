# CiteLode

面向科研与编码智能体（Claude Code / Codex）的**低上下文负担、无状态学术文献探索与图挖掘 MCP 工具集**（上海交通大学 AI3602《数据挖掘》2026 秋季期末项目）。

针对智能体直接检索学术文献时的三大痛点——**平铺关键词检索视野单一、一跳直接引用陷入局部同温层、批量塞入全文消耗数十万 Token 且易将 Related Work / Baselines 误归因为本文贡献**——CiteLode 将探索拆解为三个无状态、确定性的 MCP 工具，由宿主智能体自主串联决策，并将值得精读的单篇通过 `paper_url` 交还宿主深读：

| 工具 | 核心职责与图/文本挖掘算法 | 输出与上下文控制 |
| :--- | :--- | :--- |
| **`search_and_cluster`** | 多路查询 RRF 融合 → MinHash-LSH 候选筛查 + 精确 Jaccard/版本号身份复核去重 → 引文重叠与文本混合图固定种子 Louvain 分簇、导电率诊断与 Lift 区分短语提取 | 每篇去重展示一次（含紧凑 `arxiv:`/`doi:` 标识），输出跨簇双锚点与长尾未分簇高相关条目 |
| **`expand_by_coupling`** | 逐基石独立施引采集（防万引枢纽挤占）→ 度惩罚（$1/\ln(e+d)$）+ Hub 剪枝 + Salton 余弦归一化的直接引用与文献耦合对称图 → 逐种子 PPR（$c=0.75$）与 $\ell_{1/2}$ 多源聚合 | 显式标注无直接引用关系的共享基石盲区文献（`coupling_only`）及基石标题；支持 `relation_filter` 与进程内排名快照分页 |
| **`locate_evidence`** | 基于完整句窗口的 Okapi BM25 + 4-shingle 去重 + `citelode-html-v2` 完整 HTML 层级章节路径（如 `5 Experiments > 5.1 Baselines`）+ 跨顶层大节多样性取样 | 每条件返回至多 2 段非冗余原话与四态覆盖标记（`HIT` / `FT_MISS` / `ABS_MISS` / `NO_TEXT`），不做启发式语义硬编码裁决 |

---

## 目录结构

- [`src/contracts.py`](src/contracts.py)：权威同步运行契约（ID 命名空间、同源合并规则、`PaperNode`、`SectionPassage`、`PagedResult`、证据状态枚举与 `CorpusBackend` 抽象基类）。
- [`src/algorithms/`](src/algorithms/)：核心确定性算法实现（`search_cluster.py`、`coupling_ppr.py`、`section_locator.py`）。
- [`src/backends/`](src/backends/)：三种统一实现 `CorpusBackend` 的同步数据底座：
  - `live_backend.py` & `live_http.py`：OpenAlex + arXiv API + native arXiv/ar5iv HTML（`citelode-html-v2` 层级段落规范化）、SQLite 持久缓存与限速控制；
  - `snapshot_backend.py`：防时间穿越与目标泄漏的只读冻结 SQLite 切片底座（离线可复现评测与无网现场演示）；
  - `fixture_backend.py`：覆盖 7 类边界场景的零网络单测测试桩。
- [`src/servers/`](src/servers/)：`ours_mcp.py`（CiteLode 服务）与 `baseline_mcp.py`（受控对照基线 `B0` / `B1` MCP 服务）。
- [`eval/`](eval/)：冻结快照采集与完整离线评测套件（`build_refcompletion.py`、`run_refcompletion.py`、`run_evidence_audit.py`、`run_cold_start.py`、`run_agentic.py`、`run_e3_pool_audit.py`、`run_dedup_eval.py` 与 8 题基准 `e3_v2_tasks.jsonl`；前期公开基准 LitSearch 大规模清洗与 `BenchBackend` 离线向量底座已独立归档至 [`archive/litsearch-bench-v1`](https://github.com/ZengXiaoqian7/citelode/tree/archive/litsearch-bench-v1) 分支）。
- [`inspector_ui/`](inspector_ui/)：零外网依赖的局部引文/耦合图生长回放与多臂轨迹对比可视化面板。
- [`skills/`](skills/)：面向 Claude Code 与 Codex CLI 的技能定义与一键挂载模板（详见 [`skills/README.md`](skills/README.md)）。
- [`docs/`](docs/)：系统架构（[`ARCHITECTURE_AND_PLAN.md`](docs/ARCHITECTURE_AND_PLAN.md)）、评测设计（[`evaluation.md`](docs/evaluation.md)）与完整实验结果（[`experimental_results.md`](docs/experimental_results.md)）。

---

## 快速安装与离线自检

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 运行完整离线测试套件（252 passed，零跳过、零外部网络依赖）与静态检查
.venv/bin/python -m pytest -q
.venv/bin/ruff check .

# 校验运行配置与 MCP stdio 协议握手
.venv/bin/python -m src.config --group ours_full --backend fixture
```

---

## 挂载至宿主智能体与启动可视化面板

### 1. Claude Code 一键挂载（Live 模式）

```bash
REPO_ROOT="$(pwd)"
claude mcp add --scope user citelode \
  -e PYTHONPATH="$REPO_ROOT" \
  -e CITELODE_OPENALEX_MAILTO="your_email@example.edu" \
  -- "$REPO_ROOT/.venv/bin/python" -m src.servers.ours_mcp \
     --config "$REPO_ROOT/configs/default.toml" --backend live
mkdir -p ~/.claude/skills && ln -sfn "$REPO_ROOT/skills/citelode" ~/.claude/skills/citelode
```

> 可选环境变量 `OPENALEX_API_KEY` 请仅由终端会话环境注入以提升请求配额，切勿写入配置文件。Codex CLI 配置方式见 [`skills/README.md`](skills/README.md)。

### 2. 启动离线轨迹与耦合图生长查看器（`inspector_ui`）

```bash
.venv/bin/python -m inspector_ui.server --log-dir logs --port 8765
# 浏览器访问 http://127.0.0.1:8765 （内置演示样例，支持断网秒开与 Claude/Codex 多臂同题对比）
```

---

## 核心实验结果速览

完整实验协议、复现命令与局限性分析见 [`docs/experimental_results.md`](docs/experimental_results.md)：

1. **E1 参考文献补全消融（20 篇 2024–2026 目标论文，75,502 节点冻结快照，2,000 次目标级配对 Bootstrap）**：
   - **非直连盲区召回破零**：`ours_salton` 相比仅直接引用 `one_hop`，将 `Non-adjacent Recall@20` 从 `0.03%` 提升至 **`0.61%`（20×，95% CI `[+0.10%, +1.15%]`）**，`Non-adjacent Recall@50` 从 `0.03%` 提升至 **`1.67%`（55×，95% CI `[+0.64%, +2.85%]`）**，总 `nDCG@20` 达 **`0.1544`**（优于 `one_hop` `0.1318` 与 `raw_coupling` `0.1123`）。
   - **Salton 余弦归一化 + Hub 剪枝的关键贡献**：相比未归一化度惩罚 PPR（`deg_ppr_sqrt`），`Recall@20` **+98%**（`2.30% → 4.56%`）、`nDCG@20` **+81%**（`0.0855 → 0.1544`）。
   - **跨簇选种（E1-B）**：在 OpenAlex 原生关键词/主题零泄题候选池上，`search_and_cluster` 跨簇锚点选种相比扁平 Top-3 将 `Non-adjacent Recall@20` 提升近 **3 倍**（`0.19% → 0.53%`）。
2. **E2 v2 扩容版跨节原话定位物理隔离盲评（38 篇 `citelode-html-v2` 全文 = 6 篇综述 + 32 篇方法论文，76 个查询单元 / 152 行乱序盲排，独立跨模型 Codex `gpt-6.1-terra` 无工具隔离盲评）**：
   - 方法论文词面命中子集自身章节命中率由 `56.82%` 提升至 **`61.36%`**（总体 `32.89% → 35.53%`），同时将 **`Context Ambiguity Trap Rate`**（语境缺失导致的基线/前人工作/综述误归因陷阱率）从扁平 BM25（`b1`）的 **`14.47%`（11/76；命中子集 `20.37%`）显著降至 `5.26%`（4/76；命中子集 `7.41%`）**（相对降低 **63.6%**，论文簇配对 Bootstrap 95% CI **`[-17.11%, -1.32%]`**，综述命中陷阱率 `30.0% → 0.0%`）。
3. **E3 v2 精准率主轴·四臂 96 会话端到端对照与池化全文盲审（8 道三条件交集任务 × 4 臂 × 3 重复 = 96 次 Claude Code `swe-2-max` 独立会话，235 篇对称预取全文快照，上限 25 轮，104 个池化候选由独立跨模型 Codex `gpt-6.1-terra` 全文盲审）**：
   - **单变量阶梯跃升（`b0` → `b1` → `ours_no_sec_weight` → `ours_full`）**：25 轮完结率 `45.8%` → `54.2%` → **`95.8%` (23/24)** → **`95.8%` (23/24)**；宏平均 **`Strict Precision`** `14.8%` → `27.3%` → **`55.3%`** → **`54.6%`**（微平均纯度 `37.8%` → `50.3%` → **`60.2%`** → **`60.1%`**，`b0 → ours_full` 差值 **`+39.9%`**，CI `[+24.2%, +53.2%]`）；**`Pooled Recall`** `14.5%` → `39.9%` → **`74.0%`** → **`72.1%`**（**`Strict F1`** `0.139` → `0.301` → **`0.597 ± 0.095`** → **`0.587 ± 0.010`**，开启层级路径使跨重复 F1 标准差缩小 **9.4×**、全文误判总数减少 **16%**）；
   - **盲区发现与 Token 成本**：非直连盲区召回率由 `b0`/`b1` 的 `16.7%`/`29.6%` 提升至 **`59.3%`/`51.9%`**（每轮均发现 `4.67` 篇零直接引用盲区有效论文），**每找到 1 篇严格有效论文消耗的 API Token 由 `b0` 的 `237.2 万`、`b1` 的 `87.0 万` 降至 `10.8 万`～`13.7 万`（降低 6.4×～21.9×）**。
4. **多源异构去重受控压力消融（30 组检索池、150 条记录、5 类版本/卷次/代际对抗陷阱）**：
   - `citelode_full_verified` 相比朴素 LSH 并集（误合并率 `66.7%`）与纯 4-shingle 阈值（误合并率 `55.6%`），通过显式 ID/DOI 身份优先 + 版本/分卷/作者年份冲突硬拦截实现 **`100.0%` 合并精确率（零误合并、0 污染簇）** 与 **`86.7%` 成对召回率（F1 `0.9286`）**。
