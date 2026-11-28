# 实验协议、真实评测结果与局限性分析

本文档汇总 CiteLode 在真实学术语料、受控多源压力基准与宿主智能体环境下完成的五项评测：**空白缓存冷启动实测**、**E1 离线参考文献补全单变量消融与选种实验**、**E2 结构感知片段定位盲态核查**、**E3 宿主 Claude Code 三臂受控端到端对照**与**多源异构文献去重三变体受控消融**。大型 SQLite 快照与原始运行日志按 `.gitignore` 留在本地 `data/snapshots/`、`outputs/` 与 `logs/`，下文给出完整协议口径、汇总数据与复现命令。

---

## 1. 空白 SQLite 冷启动实测（`eval.run_cold_start`）

### 实验设计
在不复用任何本地缓存的全新临时 SQLite（`empty_temporary_sqlite`）上直接运行 `expand_by_coupling`（默认 `bridge_reference_limit=10`、`time_budget_s=45.0`），测量真实网络 RTT 下的 HTTP 请求次数、端到端耗时与截断行为。

### 实测结果
| 任务 | 种子领域 | HTTP 请求数 | 墙钟耗时 | 返回状态与观察 |
| :--- | :--- | ---: | ---: | :--- |
| `q4` | 数据流 Heavy Hitters 与学习型 Sketch | **33** | **74.30 s** | `partial`（10/84 合格基石正常按上限扩展），成功返回 8 篇排序候选 |
| `q5` | RAG 细粒度引文归因评估 | **55**（触顶） | **139.83 s** | `failed`（高密度 2023–2025 NLP 引文邻域产生 >1,500 篇共享引文，在同步批量补全共享引文度数阶段触及 55 次请求安全上限；温缓存/快照模式下 `<0.3 s`） |

---

## 2. E1 参考文献补全离线消融与选种对比（`eval.run_refcompletion`）

### 防泄漏快照协议（`data/snapshots/refcompletion_v1`）
- **目标样本**：从缓存中按 OpenAlex 原生子领域轮询选取 **20 篇**带完整 arXiv HTML（已离线升级为 `citelode-html-v2`）的 2024–2026 年计算机科学论文。
- **严格时间与目标隔离**：`SnapshotWriter.protect_targets` 从全文检索索引（`search`）、引文边表（`citations`）与公开候选池中物理移除全部目标论文及其同源预印本别名分身；每个目标仅允许观测 `pub_date` 严格早于目标发表日的文献。快照共包含 **75,502 篇论文**，公开池（`native` / `search` / `citing` / `gold_metadata`）采集失败数为 **0**（273 批低频共享引文在预算上限后统一采用观测局部入度下界 `observed_local_lower_bound`，所有离线变体严格共享同一观测切片；注：快照中的被引数为采集时刻累计计数，非历史回滚计数）。
- **统计单位**：在目标级别对随机种子（`42`, `43`）先取均值，再做 **2,000 次目标级配对 Bootstrap** 计算 95% 置信区间。

### E1-A：7 组单变量扩图与排序消融（20 篇目标 × 2 组种子 = 280 次运行）
从每篇目标的合格前序参考文献（被引数 $\le 10,000$）随机抽取 3 篇作为已知种子，评测其余未揭示参考文献的召回率（特别是与全部种子既无引用也无被引用关系的非直连盲区真值 `Non-adjacent Recall@K`）：

| 变体（单变量阶梯） | Non-adj Recall@20 | Non-adj Recall@50 | Recall@20 | Recall@50 | nDCG@20 | 有效目标 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_hop`（仅直接引用邻域按被引排序） | 0.03% | 0.03% | 4.35% | 8.62% | 0.1318 | 20 |
| `raw_coupling`（原始共享参考文献计数） | 0.36% | 1.38% | 3.41% | 8.48% | 0.1123 | 20 |
| `deg_ppr_sum`（+度惩罚 $1/\ln(e+d)$ + PPR 求和） | 0.31% | 0.78% | 2.18% | 7.20% | 0.0754 | 20 |
| `deg_ppr_sqrt`（+$\ell_{1/2}$ 多源聚合 $(\sum \sqrt{\pi_s})^2$） | 0.30% | 0.78% | 2.30% | 7.23% | 0.0855 | 20 |
| `deg_ppr_salton`（+**Salton 余弦归一化 + Hub 剪枝 150**） | **0.61%** | 1.67% | 4.52% | 9.78% | 0.1525 | 20 |
| **`ours_salton`（+综述降权 0.5，CiteLode 默认配置）** | **0.61%** | 1.67% | **4.56%** | **9.90%** | **0.1544** | 20 |
| `pure_coupling_salton`（诊断组：剔除直接引用边） | 0.59% | **1.79%** | 4.21% | 8.83% | 0.1343 | 20 |

**关键配对 Bootstrap 95% 置信区间与消融归因说明（右减左）**：
> **单变量与组合阶梯口径说明**：上表中 `deg_ppr_sum → deg_ppr_sqrt`（仅切换多源聚合算子）、`deg_ppr_salton → ours_salton`（仅引入综述标题温和降权 `0.5`）与 `ours_salton → pure_coupling_salton`（仅剔除直接引用边）为严格单变量对照；而 `raw_coupling → deg_ppr_sum`（由共引计数切换为度惩罚图上的 PPR 求和）与 `deg_ppr_sqrt → deg_ppr_salton`（同时引入边级 Salton 余弦归一化与局部 `hub_ref_max_candidates=150` 枢纽剪枝）属于组合阶梯对照，解读时应按组合机制归因。

- **`one_hop → ours_salton`**：`Non-adjacent Recall@20` 均值差 **`+0.58%`**（95% CI **`[+0.10%, +1.15%]`**，显著 $>0$）；`Non-adjacent Recall@50` 均值差 **`+1.64%`**（95% CI **`[+0.64%, +2.85%]`**，显著 $>0$）。
- **`deg_ppr_sqrt → ours_salton`**（验证 Salton 归一化与枢纽剪枝的必要性）：`Recall@20` **`+2.26%`**（CI **`[+1.03%, +3.57%]`**），`nDCG@20` **`+0.0689`**（CI **`[+0.0285, +0.1170]`**），消除长参考文献综述吸走随机游走概率质量的偏差。
- **`raw_coupling → ours_salton`**：`Recall@20` **`+1.15%`**（CI **`[+0.07%, +2.30%]`**），`nDCG@20` **`+0.0421`**（CI **`[+0.0064, +0.0813]`**）。
- **`ours_salton → pure_coupling_salton`**：剔除直接引用边虽使 `Non-adjacent Recall@50` 微增 `+0.12%`，但导致总 `Recall@20`（CI `[-0.74%, -0.06%]`）与 `nDCG@20`（`-0.0201`，CI `[-0.0362, -0.0064]`）显著下降，验证了默认双边融合排序并辅以 `relation_filter="coupling_only"` 按需过滤的合理性。

### E1-B：零泄题原生查询下的扁平选种 vs 跨簇锚点选种（20 篇目标）
仅使用 OpenAlex 原生 `keywords` 与 `topics` 构造查询，在同一 RRF 检索池上对比直接取前 3 篇（`flat_top3_seeds`）与经 `search_and_cluster` 分簇后取跨簇锚点（`cross_cluster_anchors`）再送入 `ours_salton` 的效果：

| 选种策略 | Non-adj Recall@20 | Non-adj Recall@50 | Recall@20 | Recall@50 | nDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `flat_top3_seeds` | 0.19% | 1.04% | **4.61%** | **10.00%** | **0.1901** |
| `cross_cluster_anchors` | **0.53%** | **1.28%** | 3.93% | 8.64% | 0.1788 |

> **分析**：扁平 Top-3 集中在最热门主流簇，主流直接相关召回略高；`search_and_cluster` 跨簇锚点将 `Non-adjacent Recall@20` 提升近 **3 倍**（`0.19% → 0.53%`），有效拓展跨子方向视野。

---

## 3. E2 结构感知原话定位盲态核查（`eval.run_evidence_audit`）

### 实验与物理隔离盲评协议
- 在未查看任何检索输出前，预先冻结 12 篇 `citelode-html-v2` 全文论文（10 篇各领域方法论文 + 2 篇综述论文）× 每篇 2 个原子技术条件 = 每臂 24 个查询单元，导出双臂（`b1` 扁平纯 BM25 vs `ours_full` 完整 HTML 层级路径 + 跨顶层大节多样性 BM25）乱序混排的 48 行 `blind.csv`（其中 42 行命中全文，6 行 `no_match_in_fulltext`）。
- **评估方式声明（Isolated Air-Gapped Blind LLM Judge）**：采用物理隔离的无工具盲态 LLM 裁判（在仓库外空 `/tmp` 目录运行 `claude -p --tools "" --strict-mcp-config empty_mcp.json`，模型 `swe-2-max`，完全无法读取 `key.json` 或仓库代码），严格对照 `protocol.txt` 对 42 条匹配项独立判定 `own_section_hit_at_2` 与 `context_ambiguity_trap`，再经 SHA-256 指纹校验解盲计分（不报告双人一致性，不冒充人工标注）。

### 解盲结果
| 指标 | `b1`（扁平 BM25） | `ours_full`（层级路径 + 跨大节 BM25） | 说明 |
| :--- | ---: | ---: | :--- |
| 总体 `Own-Section Hit@2`（可评匹配项 $N=21$） | 76.19% (16/21) | 76.19% (16/21) | 2 篇综述的 3 项匹配在双臂下均按协议正确判 `0/3` |
| 10 篇方法论文子集 `Own-Section Hit@2`（$N=18$） | 88.89% (16/18)* | **88.89%** (16/18) | *`b1` 含 1 例将 `Baselines` 图注误判为本文实验的假阳性 |
| **`Context Ambiguity Trap Rate`（越低越好）** | **9.52% (2/21)** | **0.00% (0/21)** | **语境缺失导致的误归因陷阱清零** |

> **典型成对判例**：在 *Optimized Learned Count-Min Sketch*（`oa:W4417448198`）上，`b1` 返回无章节标题的误差-内存图注，盲态裁判将其误判为本文实验（`own=1, trap=1`）；`ours_full` 展示完整层级路径 `(5 Experiments > 5.1 Baselines)`，盲态裁判当即识别其为传统基线描述并拦截假阳性（`own=0, trap=0`）。

---

## 4. E3 宿主 Claude Code 三臂受控端到端对照（`eval.run_agentic`）

### 实验设计
- **冻结快照**（`data/snapshots/e3_agentic_v1`）：覆盖 5 个跨领域多条件科研调研任务（KV Cache 压缩/LSH、无草稿模型无损投机解码、GNN 曲率/谱间隙重连、数据流学习型 Heavy Hitters、RAG 句子级引文归因），共 **8,435 篇论文、58 篇完整 `citelode-html-v2` 全文**，全程只读离线 `SnapshotBackend`。
- **严格公平控制**：本机 Claude Code CLI（返回模型 `swe-2-max`），启用 `--neutral-system-prompt`（三臂系统提示词字节级完全一致，不注入各臂私有技能提示），`--tools ""` 禁用一切本地文件、Shell 与外部搜索工具，仅暴露对应臂的 3 个 MCP 工具，每会话最大轮数 `--max-turns 12`，共 `5 题 × 3 臂 = 15` 次独立会话。

### 三臂汇总指标
| 评测臂 | 任务完成率 (5题) | 平均工具调用数 | 平均横向核验论文数 | 工具净荷 Token (`tiktoken`) | 真实累计 API 对话 Token (`provider_api_usage`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `b0`（`raw_search` + `raw_citations` + `raw_fulltext`） | 20% (1/5) | 15.8 | 3.2 篇 | 42,969（探索 41,832 + 核验 1,137） | 294,647（in: 289,118 / out: 5,528） |
| `b1`（`raw_search` + `raw_citations` + `plain_bm25`） | 60% (3/5) | 18.4 | 10.2 篇 | 52,085（探索 49,933 + 核验 2,151） | 277,523 *(4 次完结会话均值；含 `q1` 超时保底估算为 235,087)* |
| **`ours_full`（CiteLode 三工具套件）** | **100% (5/5)** | **9.0** | **20.2 篇** | **14,646**（探索 **8,368** + 核验 6,278） | **112,818**（in: 102,626 / out: 10,192） |

- **非直连盲区发现**：`ours_full` 在 5 题中共经原话核验推荐了 **5 篇 `coupling_only` 纯文献耦合盲区好文**（如 *Nexus Sampling*、*BinaryPC*、*FRONT* 等），以及 **28 篇 `b0`/`b1` 均未覆盖的有效文献**。
- **端到端防误归因**：在 `m1_q4`（*OptLCMS*）与 `m1_q5`（*Correctness is not Faithfulness*）最终回答中，宿主智能体依据层级章节路径主动注明引文来自 Related Work / 前人方法描述，未发生张冠李戴。

---

## 5. 多源异构去重三变体受控压力消融（`eval.run_dedup_eval`）

### 实验设计（`--mode stress` 受控真值基准，严格与在线无标签采样分离）
构造 **30 组多源检索池**（共 **150 条原始记录、120 个真实独立工作实体、30 对跨源同文异号正例**，覆盖 `oa:` / `arxiv:` 副标题增删、冠词/连字符漂移与显式别名/DOI 映射），并注入 **5 类高相似非重复对抗陷阱**（`v1` vs `v2`、`Part I` vs `Part II`、`Llama 2` vs `Llama 3` 模型代际数字、`Alpha` vs `Beta` 版本后缀、同名异作者跨年代独立论文）及前缀碰撞近邻（64 维 4-shingle MinHash-LSH 共检出 **90 对候选对**：30 对真重复 + 60 对非重复陷阱/近邻）。在固定分母下对比 Tool 1（`search_and_cluster`）去重管线的 3 个单变量变体：

| 去重变体 | LSH 候选召回 | 合并决策精确率 | 传递闭包成对精确率 | 传递闭包成对召回率 | 传递闭包 F1 | 决策误合并率 | 污染实体簇占比 | 真重复消除率 | 过合并记录数 | 伪造 ID 违规 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_lsh_union`（LSH 碰撞直接并集） | 100.0% | 33.3% (30/90) | 31.2% (30/96) | 100.0% (30/30) | 0.4762 | 66.7% | 41.7% (30/72) | 100.0% | 48 (32.0%) | 0 |
| `lsh_plus_4shingle_no_guard`（+精确 4-shingle $\ge 0.80$，无身份/版本守卫） | 100.0% | 44.4% (24/54) | 44.4% (24/54) | 80.0% (24/30) | 0.5714 | 55.6% | 31.2% (30/96) | 80.0% | 30 (20.0%) | 0 |
| **`citelode_full_verified`（+显式 ID/DOI 身份优先 + 版本/分卷/作者年份守卫）** | **100.0%** | **100.0% (26/26)** | **100.0% (26/26)** | **86.7% (26/30)** | **0.9286** | **0.0%** | **0.0% (0/124)** | **86.7%** | **0 (0.0%)** | **0** |

> **关键发现**：仅靠 4-shingle Jaccard 阈值（`0.80`）仍会将 `Part I/II`、`v1/v2`、`Llama 2/3` 等仅差单个标识词的独立续作误合并（误合并率 `55.6%`、污染实体簇 `30` 个）；`citelode_full_verified` 通过**显式类型化身份（canonical/alias ID、精确 DOI）优先放行 + 版本/卷次/代际数字与作者年份冲突硬拦截**，在保持 **零误合并（`100.0%` 精确率、0 污染簇）** 的同时，将成对召回率从 `80.0%` 反超提升至 **`86.7%`**（救回副标题漂移较大但具备显式身份关联的跨源同文记录）。

---

## 6. 局限性与边界声明

1. **BM25 词汇鸿沟（Lexical Gap）**：`locate_evidence` 采用纯确定性词面检索，当目标论文使用等价数学符号或异名术语表述条件时（例如 E3 中 `LASER` `oa:W4387355850` 与 `ALCE` `oa:W4389520670` 个别条件返回 `FT_MISS`），工具会诚实报告未命中并附上 `paper_url` 供宿主按需深读，不将词面未命中等同于事实否定。
2. **冷启动在线延迟**：在空缓存且身处高引密度领域（如 `q5` NLP 引文网）时，在线同步补全上千篇共享引文全局被引数可能超出单次交互理想等待时间；生产使用建议配合持久化 `live.sqlite3` 温缓存或预构建领域快照。
3. **快照累计被引计数**：OpenAlex 公开接口不提供任意历史时间点的精确被引快照，离线评测已严格按 `pub_date` 过滤节点与施引边，但节点度数采用快照观测时刻累计被引数。

---

## 7. 核心复现命令参考

```bash
# 1. 离线运行 E1-A（7 组单变量消融）与 E1-B（选种对比）
.venv/bin/python -m eval.run_refcompletion \
  --snapshot-dir data/snapshots/refcompletion_v1 \
  --output-dir outputs/e1 --random-seeds 42 43 --bootstrap-samples 2000

# 2. 导出或解盲计分 E2 原话定位盲审包
.venv/bin/python -m eval.run_evidence_audit \
  --score outputs/e2/blind_llm_judged.csv \
  --key outputs/e2/key.json --output-dir outputs/e2

# 3. 离线运行 E3 Claude Code 三臂受控对照
.venv/bin/python -m eval.run_agentic \
  --driver claude --backend snapshot \
  --snapshot-dir data/snapshots/e3_agentic_v1 \
  --queries-jsonl data/snapshots/e3_agentic_v1/tasks.jsonl \
  --arms b0 b1 ours_full --neutral-system-prompt --max-turns 12 \
  --log-dir logs --output-dir outputs/e3

# 4. 运行多源异构去重三变体受控压力消融
.venv/bin/python -m eval.run_dedup_eval \
  --mode stress --output-dir outputs/dedup_eval
```
