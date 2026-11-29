# 实验协议、真实评测结果与局限性分析

本文档汇总 CiteLode 在真实学术语料、受控多源压力基准与真实宿主智能体环境下完成的五项评测：**空白缓存冷启动实测**、**E1 离线参考文献补全单变量消融与选种实验**、**E2 v2 扩容版结构感知原话定位盲态核查**、**E3 v2 精准率主轴·四臂 96 会话端到端对照与池化全文真值审计**，以及**多源异构文献去重三变体受控消融**。大型 SQLite 快照与原始运行轨迹按 `.gitignore` 留在本地 `data/snapshots/`、`outputs/` 与 `logs/`，下文给出完整协议口径、汇总数据、统计显著性与复现命令。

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
- **严格时间与目标隔离**：`SnapshotWriter.protect_targets` 从全文检索索引（`search`）、引文边表（`citations`）与公开候选池中物理移除全部目标论文及其同源预印本别名分身；每个目标仅允许观测 `pub_date` 严格早于目标发表日的文献。快照共包含 **75,502 篇论文**，公开池采集失败数为 **0**（注：快照中的被引数为采集时刻累计计数，非历史回滚计数）。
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
> **单变量与组合阶梯口径说明**：`deg_ppr_sum → deg_ppr_sqrt`（仅切换多源聚合算子）、`deg_ppr_salton → ours_salton`（仅引入综述标题温和降权 `0.5`）与 `ours_salton → pure_coupling_salton`（仅剔除直接引用边）为严格单变量对照；而 `raw_coupling → deg_ppr_sum` 与 `deg_ppr_sqrt → deg_ppr_salton`（同时引入边级 Salton 余弦归一化与局部 `hub_ref_max_candidates=150` 枢纽剪枝）属于组合阶梯对照。

- **`one_hop → ours_salton`**：`Non-adjacent Recall@20` 均值差 **`+0.58%`**（95% CI **`[+0.10%, +1.15%]`**，显著 $>0$）；`Non-adjacent Recall@50` 均值差 **`+1.64%`**（95% CI **`[+0.64%, +2.85%]`**，显著 $>0$）。
- **`deg_ppr_sqrt → ours_salton`**：`Recall@20` **`+2.26%`**（CI **`[+1.03%, +3.57%]`**），`nDCG@20` **`+0.0689`**（CI **`[+0.0285, +0.1170]`**），消除长参考文献综述吸走随机游走概率质量的偏差。
- **`raw_coupling → ours_salton`**：`Recall@20` **`+1.15%`**（CI **`[+0.07%, +2.30%]`**），`nDCG@20` **`+0.0421`**（CI **`[+0.0064, +0.0813]`**）。
- **`ours_salton → pure_coupling_salton`**：剔除直接引用边导致总 `Recall@20`（CI `[-0.74%, -0.06%]`）与 `nDCG@20`（`-0.0201`，CI `[-0.0362, -0.0064]`）显著下降，验证了默认双边融合排序并辅以 `relation_filter="coupling_only"` 按需过滤的合理性。

### E1-B：零泄题原生查询下的扁平选种 vs 跨簇锚点选种（20 篇目标）
| 选种策略 | Non-adj Recall@20 | Non-adj Recall@50 | Recall@20 | Recall@50 | nDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `flat_top3_seeds` | 0.19% | 1.04% | **4.61%** | **10.00%** | **0.1901** |
| `cross_cluster_anchors` | **0.53%** | **1.28%** | 3.93% | 8.64% | 0.1788 |

> **分析**：`search_and_cluster` 跨簇锚点将 `Non-adjacent Recall@20` 提升近 **3 倍**（`0.19% → 0.53%`），有效拓展跨子方向视野。

---

## 3. E2 v2 扩容版结构感知原话定位盲态核查（`eval.run_evidence_audit`）

### 样本扩容与跨模型物理隔离盲评协议（`outputs/e2_v2`）
- **预先冻结样本（零检索泄漏）**：在未接触任何定位器输出前，从 `data/snapshots/e3_agentic_v2` 的 `citelode-html-v2` 全文中按 8 个计算机子领域均衡冻结 **38 篇论文（6 篇领域综述 + 32 篇含丰富 `Related Work` / `Baselines` 对比的方法论文）× 每篇 2 个原子技术条件 = 每臂 76 个查询单元**（保存在 `outputs/e2_v2/cells.json`）。
- **双臂乱序脱敏与人工复核子集**：导出 `b1`（扁平纯 BM25，无标题路径、无跨大节取样）与 `ours_full`（完整 `citelode-html-v2` 层级章节路径 + 跨顶层大节多样性取样）混排脱敏的 **152 行 `blind.csv`**（100% 具备完整 HTML 全文：其中 108 行词面命中全文、44 行 `no_match_in_fulltext`），并分层导出 30 对（60 行）空白双人复核表 `outputs/e2_v2/human_subset_blind.csv`。
- **独立跨模型物理隔离盲态裁判声明（Air-Gapped Cross-Model Blind Judge）**：在仓库外全新空 `/tmp` 目录调用独立模型家族 **OpenAI Codex CLI（`gpt-6.1-terra`）**（`codex exec --sandbox read-only -C /tmp/... -c mcp_servers={} -c web_search="disabled"`，完全无法接触 `key.json` 或仓库源码），严格依据 `protocol.txt` 对每条盲审项独立判定 `own_section_hit_at_2` 与 `context_ambiguity_trap`，再经 `eval.run_evidence_audit --score --paired-stats` 校验 SHA-256 原文指纹无篡改后解盲计分，并执行 **2,000 次论文簇级（Paper-Cluster）配对 Bootstrap** 与精确双侧 McNemar 检验。

### 解盲与配对统计结果
| 统计范围与指标 | `b1`（扁平 BM25） | `ours_full`（层级路径 + 跨大节 BM25） | 配对差值与统计检验（`ours_full - b1`） |
| :--- | ---: | ---: | :--- |
| 全部单元 `Own-Section Hit@2`（$N=76$） | 32.89% (25/76) | **35.53%** (27/76) | `+2.63%`（论文簇 Bootstrap 95% CI `[-2.63%, +7.89%]`；分歧对 `3` vs `1`） |
| 词面命中子集 `Own-Section Hit@2`（$N=54$） | 46.30% (25/54) | **50.00%** (27/54) | 跨顶层大节多样性取样救回被 `Related Work` 挤占的正文证据 |
| 32 篇方法论文词面命中子集 `Own-Section Hit@2`（$N=44$） | 56.82% (25/44) | **61.36%** (27/44) | **`+4.55%`**（6 篇综述的 10 个命中单元在双臂下均按协议正确判 `0/10`） |
| **全部单元 `Context Ambiguity Trap Rate`（$N=76$，越低越好）** | **14.47% (11/76)** | **5.26% (4/76)** | **`-9.21%`（相对降低 `63.6%`，95% CI `[-17.11%, -1.32%]` 显著 $<0$；分歧对 `2` vs `9`，McNemar $p=0.0654$）** |
| **词面命中子集 `Context Ambiguity Trap Rate`（$N=54$）** | **20.37% (11/54)** | **7.41% (4/54)** | 综述命中子集陷阱率由 **`30.00%` (3/10) 降至 `0.00%` (0/10)** |

> **典型成对判例**：在 *Improved Frequency Estimation Algorithms with and without Predictions*（`oa:W7133241065`）查询 `Count-Sketch concentration bound with predictions` 时，`b1` 返回无章节标题的片段 *"These items predicted to be heavy-hitters are stored in a separate table which maintains their counts exactly..."*，极易将 Hsu et al. 的前人学习型 Sketch 架构误认为本文算法（`own=0, trap=1`）；`ours_full` 显式附带三级 HTML 层级路径 **`(1 Introduction > 1.1 Preliminaries > Learning-Augmented Sketches [ 36 ])`**，一眼标明该段系背景预备知识对文献 `[36]` 的引述（`own=0, trap=0`）。*(注：前期 12 篇 / 48 行小样本初版 E2 结果保留于 `outputs/e2/`，趋势完全一致：`Trap Rate` `9.52% → 0.00%`。)*

---

## 4. E3 v2 精准率主轴·四臂 96 会话端到端对照与池化全文真值审计（`eval.run_agentic` & `eval.run_e3_pool_audit`）

### 实验设计：对称无偏快照 + 四臂单变量阶梯 + 跨模型池化盲态 Cranfield 审计
1. **8 道跨领域“三条件交集（$C_1 \wedge C_2 \wedge C_3$）”硬核任务与对称快照（`data/snapshots/e3_agentic_v2`）**：
   - 覆盖 8 个高区分度计算机方向（[`eval/e3_v2_tasks.jsonl`](../eval/e3_v2_tasks.jsonl)）：`q1` 无训练 KV Cache 稀疏/LSH 驱逐、`q2` 无外部草稿模型无损投机解码、`q3` GNN 曲率/谱间隙无标签重连、`q4` 亚线性数据流学习型 Heavy Hitters 实测、`q5` RAG 句子级引文精确率/召回率归因、`q6` 冻结生成器测试时计算扩展与步级奖励树搜索、`q7` 硬件感知 Triton/CUDA 线性注意力/状态空间模型、`q8` 免逐样本梯度实例化的 $(\varepsilon,\delta)$-DP 训练。每题均含至少 1 项严格方法边界或排除约束。
   - **对称无偏全文预取红线**：快照共含 **29,587 篇论文、235 篇完整 `citelode-html-v2` 全文**（OpenAlex 采集失败数为 `0`）。构建时对 `B0/B1` 路径（`raw_search` Top 结果 + 一跳 `raw_citations` 进出双向高引邻居）、`Ours` 路径（`search_and_cluster` 锚点 + `expand_by_coupling` 耦合候选）及领域综述/近似基线工作执行 `2:2:1` 轮询预取，每题对称池均含 **28～31 篇全文**（且 `b_path` 全文数 `19～28` 篇略高于 `ours_path` `16～22` 篇，彻底杜绝偏向 `Ours` 补全文的偏差）。
2. **四臂单变量阶梯与 96 次真实宿主会话**：
   - 宿主 CLI：本机 Claude Code（`swe-2-max`），启用 `--neutral-system-prompt`（**四臂系统提示词逐字 100% 相同**，明确执行**宁缺毋滥 Precision-first** 契约：仅允许推荐经工具返回文本证实**本文自身方法与实验**同时满足全部三项条件的原创论文，按把握度降序排列，并将综述、仅在 `Related Work`/`Baselines` 提及或仅凭摘要无法核实的候选归入 `excluded_or_uncertain`）。
   - 放宽单会话上限至 **`--max-turns 25`**（解除前版 12 轮预算饥饿）、超时 `600s`，执行 **`b0` → `b1` → `ours_no_sec_weight` → `ours_full`** 四臂 × 8 题 × **`repeats=3`** = **96 次物理隔离独立会话**（空 `/tmp` 工作目录，`--tools ""` 禁用一切本地文件、Shell 与外部联网搜索）。
3. **TREC 池化盲态全文真值审计（`eval.run_e3_pool_audit`）**：
   - 提取全部 96 次会话推荐并对齐 canonical ID 后的**唯一候选并集共 104 个 `(task_id, paper_id)` 对**，彻底剥离实验臂名称、推荐频次、排名与宿主回答文本。
   - 在空 `/tmp` 沙箱调用独立跨模型 **OpenAI Codex CLI（`gpt-6.1-terra`）**（`--sandbox read-only`，零工具、零联网，消除同模型家族自偏好），逐条件对照快照内**完整 `citelode-html-v2` 全文**（无全文则显式标注 `abstract_only`）核验并附上原文引文，将 104 个候选对严格划分为四类：
     - `STRICT_VALID`（**42 篇**，含 **8 篇与该题关键词检索 Top 种子无任何一跳直接引用边的非直连盲区真值**）：原创研究论文且本文自身方法与实验满足全部条件；
     - `MISATTRIBUTION_TRAP`（**8 篇**）：综述，或仅在 `Related Work` / `Baselines` 提及关键条件而本文自身不满足/违背排除项（如 *Twilight* `oa:W4407208976` 与 *RocketKV* `oa:W4407806278` 仅将 H2O/LSH 作为对比基线）；
     - `PARTIAL_ONLY`（**18 篇**）：原创论文但自身方法/实验仅满足部分条件；
     - `UNVERIFIABLE_ABS_ONLY`（**36 篇**）：快照内仅有摘要且至少一项实验/方法边界无法仅凭摘要证实。

### 四臂核心指标表（`repeats=3`，每臂 24 次会话的跨重复 `Mean ± Std`）

#### 表 4.1 准确性、防误归因与非直连盲区发现（精准率主轴）
| 评测臂（单变量消融阶梯） | 宏平均 `Strict Precision` | 微平均 `Strict Precision` (`TP/Rec`) | `Precision@5` | `Misattribution Trap Rate` (宏 / 微) | `Pooled Recall` | `Strict F1` | 非直连盲区发现数/轮 | `Blind-Spot Recall` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0`（`raw_search` + `raw_citations` + `raw_fulltext`） | 14.8% ± 10.7% | 37.8% ± 23.8% (23/61) | 16.7% ± 12.2% | 0.8% ± 1.4% / 1.8%* | 14.5% ± 6.5% | 0.139 ± 0.088 | 1.33 ± 1.53 | 16.7% ± 16.7% |
| `b1`（`raw_search` + `raw_citations` + `plain_bm25`） | 27.3% ± 16.7% | 50.3% ± 0.6% (44/87) | 29.3% ± 19.3% | 1.7% ± 1.5% / 3.7%* | 39.9% ± 20.1% | 0.301 ± 0.169 | 2.33 ± 2.08 | 29.6% ± 28.0% |
| **`ours_no_sec_weight`（分簇 + 耦合 PPR + 扁平定位）** | **55.3% ± 6.5%** | **60.2% ± 5.8%** (95/158) | **61.1% ± 5.9%** | 6.7% ± 3.6% / 5.8% | **74.0% ± 15.1%** | **0.597 ± 0.095** | **4.67 ± 1.15** | **59.3% ± 16.0%** |
| **`ours_full`（+完整 HTML 层级路径与跨大节取样）** | **54.6% ± 4.9%** | **60.1% ± 3.4%** (93/155) | **55.4% ± 4.4%** | 6.5% ± 2.0% / **5.1%** | **72.1% ± 5.1%** | **0.587 ± 0.010** | **4.67 ± 1.53** | **51.9% ± 17.0%** |

> *口径注记：未完结且输出空集的饥饿会话按 `Strict Precision = 0`、`Trap Rate = 0` 计入宏平均（防止因超时不输出而虚增精确率），同时并列报告全部推荐条目的微平均纯度（`STRICT_VALID / Total Recommended`）。`b0`/`b1` 的表面 `MISATTRIBUTION_TRAP` 占比较低，是因为两臂有约一半会话在 25 轮内未完结（输出 0 篇），且 `b0` 已输出的 61 篇推荐中有 **42.6%（26/61）属于未核实正文的摘要盲猜 `UNVERIFIABLE_ABS_ONLY`**（`ours_no_sec_weight` 与 `ours_full` 该比例仅 `8.2%` 与 `12.9%`）。另外，池化真值中的 8 篇非直连盲区 `STRICT_VALID` 论文分布于 `q2`、`q5`、`q6` 三道高耦合密度任务（即 `Blind-Spot Recall` 任务级分母 $N=3$；`ours_full` 精确均值为 `51.85%`，按四舍五入记为 `51.9%`；`ours_no_sec_weight` 平均净荷精确值为 `30,796.5`，记为 `30,797`），与第 2 节 E1 在 20 篇目标 / 75,502 节点快照上统计显著的 `20×–55×` 非直连召回形成互补印证。*

#### 表 4.2 完结率、上下文净荷与单篇有效文献 API 成本
| 评测臂 | 25 轮完结率 | 平均交互轮数 | 工具净荷 Token (`Exp + Ver`) | 真实累计 API 对话 Token | **每找到 1 篇 `STRICT_VALID` 消耗的 API Token** | 24 会话推荐四分类总计 (`Valid / Trap / Partial / AbsOnly`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `b0` | 45.8% ± 14.4% (11/24) | 39.3 ± 7.8 | 243,499 ± 46,543 (`69.1k + 174.4k`) | 1,169,752 ± 86,602 | **2,371,825 ± 2,352,523** | `23 / 1 / 11 / 26`（共 61） |
| `b1` | 54.2% ± 31.5% (13/24) | 31.6 ± 5.1 | 83,125 ± 19,625 (`73.1k + 10.0k`) | 1,181,578 ± 128,629 | **870,485 ± 564,350** | `44 / 3 / 20 / 20`（共 87） |
| **`ours_no_sec_weight`** | **95.8% ± 7.2%** (23/24) | **15.1 ± 1.0** | **30,797 ± 1,220** (`14.9k + 15.9k`) | **423,828 ± 25,773** | **108,072 ± 15,313** | `95 / 9 / 41 / 13`（共 158） |
| **`ours_full`** | **95.8% ± 7.2%** (23/24) | **16.2 ± 0.8** | **35,796 ± 1,838** (`18.0k + 17.8k`) | **528,410 ± 29,892** | **136,729 ± 5,821** | `93 / 8 / 34 / 20`（共 155） |

#### 四臂阶梯配对 Bootstrap 95% CI 与机制归因分析
1. **`b0 → b1`（用批量扁平 BM25 片段替代整篇全文灌入）**：核验阶段净荷降低 **17.4×**（`174.4k → 10.0k`），推动 `Strict Precision` 提升 **`+12.6%`**（95% CI **`[+5.2%, +19.4%]`**）、`Pooled Recall` 提升 **`+25.4%`**（CI **`[+13.5%, +39.2%]`**）、`Strict F1` 提升 **`+0.162`**（CI **`[+0.084, +0.244]`**）。但平铺 `raw_search` + 一跳 `raw_citations` 仍产生 `73.1k` 探索净荷与 `118 万` 对话 Token，导致 `45.8%` 的会话即便在 25 轮预算下仍无法收敛。
2. **`b1 → ours_no_sec_weight`（将平铺检索 + 一跳引用升级为多路分簇去重 + 度惩罚耦合 PPR）**：探索阶段净荷压缩 **4.9×**（`73.1k → 14.9k`），累计 API 对话 Token 降低 **2.8×**，完结率跃升至 **`95.8%` (23/24)**；同时将 `Strict Precision` 再提升 **`+27.9%`**（CI **`[+15.1%, +39.3%]`**）、`Precision@5` 提升 **`+31.8%`**（CI **`[+17.6%, +45.2%]`**）、`Pooled Recall` 提升 **`+34.1%`**（CI **`[+21.8%, +45.3%]`**）、**非直连盲区召回率 `Blind-Spot Recall` 翻倍提升 `+29.6%`（`29.6% → 59.3%`，CI `[+11.1%, +44.4%]`）**（成功挖出 *Goose* `oa:W7148990043`、*Sparse Glimpse* `oa:W7171963079`、*Wider or Deeper* `oa:W4416113464` 等零直接引用盲区原创工作），单篇有效文献 API 成本骤降 **8.1×**（较 `b0` 降低 **21.9×**）。
3. **`ours_no_sec_weight → ours_full`（单变量开启 `citelode-html-v2` 层级章节路径与跨大节多样性取样）**：
   - 在 25 轮充裕交互下，强推理宿主模型面对 `ours_no_sec_weight` 的无标题歧义片段会主动追加二次查询核实，因此两臂端到端宏平均 `Strict Precision`（`55.3%` vs `54.6%`，CI `[-8.4%, +6.5%]`）与 `Strict F1`（`0.597` vs `0.587`）在均值上统计持平；
   - 但开启结构感知路径带来了两项明确增益：（a）**全文误判总数下降 16%**（24 次会话中 `MISATTRIBUTION_TRAP + PARTIAL_ONLY` 由 `9 + 41 = 50` 篇降至 `8 + 34 = 42` 篇，微平均陷阱率由 `5.8%` 降至 `5.1%`）；（b）**跨重复稳定性大幅提升**（`Pooled Recall` 标准差缩小 **3.0×** `15.1% → 5.1%`，`Strict F1` 标准差缩小 **9.4×** `0.095 → 0.010`，单篇有效文献成本标准差缩小 **2.6×**）。结合第 3 节单轮盲评 E2 v2 中 `Context Ambiguity Trap Rate` 的显著下降（`14.47% → 5.26%`，CI `[-17.11%, -1.32%]`），完整印证了“图结构发现解决视野与预算瓶颈、层级章节定位消除单次阅读语境歧义并稳定多轮表现”的分工假设。

---

## 5. 多源异构去重三变体受控压力消融（`eval.run_dedup_eval`）

### 实验设计（`--mode stress` 受控真值基准，严格与在线无标签采样分离）
构造 **30 组多源检索池**（共 **150 条原始记录、120 个真实独立工作实体、30 对跨源同文异号正例**），并注入 **5 类高相似非重复对抗陷阱**（`v1` vs `v2`、`Part I` vs `Part II`、`Llama 2` vs `Llama 3` 模型代际数字、`Alpha` vs `Beta` 版本后缀、同名异作者跨年代独立论文；64 维 4-shingle MinHash-LSH 共检出 **90 对候选对**：30 对真重复 + 60 对非重复陷阱/近邻）：

| 去重变体 | LSH 候选召回 | 合并决策精确率 | 传递闭包成对精确率 | 传递闭包成对召回率 | 传递闭包 F1 | 决策误合并率 | 污染实体簇占比 | 真重复消除率 | 过合并记录数 | 伪造 ID 违规 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_lsh_union`（LSH 碰撞直接并集） | 100.0% | 33.3% (30/90) | 31.2% (30/96) | 100.0% (30/30) | 0.4762 | 66.7% | 41.7% (30/72) | 100.0% | 48 (32.0%) | 0 |
| `lsh_plus_4shingle_no_guard`（+精确 4-shingle $\ge 0.80$，无身份/版本守卫） | 100.0% | 44.4% (24/54) | 44.4% (24/54) | 80.0% (24/30) | 0.5714 | 55.6% | 31.2% (30/96) | 80.0% | 30 (20.0%) | 0 |
| **`citelode_full_verified`（+显式 ID/DOI 身份优先 + 版本/分卷/作者年份守卫）** | **100.0%** | **100.0% (26/26)** | **100.0% (26/26)** | **86.7% (26/30)** | **0.9286** | **0.0%** | **0.0% (0/124)** | **86.7%** | **0 (0.0%)** | **0** |

---

## 6. 局限性与边界声明

1. **BM25 词汇鸿沟（Lexical Gap）**：`locate_evidence` 采用纯确定性词面检索，当目标论文使用等价数学符号或异名术语表述条件时（如 E2 v2 中 `44/152` 行返回 `no_match_in_fulltext`），工具会诚实报告 `FT_MISS` 并附上 `paper_url` 供宿主按需深读，不将词面未命中等同于事实否定。
2. **多轮强推理宿主的自适应补偿**：在 25 轮宽松预算下，强推理宿主智能体面对无章节路径片段时可通过多轮补查缩小与 `ours_full` 的终态精确率差距（代价是更高的跨轮波动率与略高的全文部分匹配误选数）；而在单次证据定位（E2 v2）或紧轮数预算下，层级章节路径的防误归因优势更为直接。
3. **冷启动在线延迟与快照累计被引计数**：空缓存在高引密度子领域同步补全共享引文度数耗时较高，建议配合持久化 `live.sqlite3` 温缓存或预构建快照使用；快照节点度数采用采集时刻累计被引计数（已按 `pub_date` 严格截断未来文献与施引边）。*（更新：采集阶段已改为有界并发波次，实测冷启动 `expand_by_coupling` 从 21.7s 降至 8.3s，见 `docs/decisions.md` D07b；上述冷启动数字仍为改造前测量值。）*
4. **E3 v2 工具描述不对称混淆（已在当前版本修正）**：E3 v2 的 96 次会话运行时的工具描述存在使用手册质量不对称——`locate_evidence` 的描述包含原子条件拆分、`|` 同义词连接、2-5 词长与状态词汇解读等使用指导，而 `plain_bm25` 仅有一句简述。由于 `plain_bm25` 字面复用同一 `locate_evidence` 实现（仅关闭章节权重），这些查询语法与状态词汇对 b1 臂完全有效，故 E3 中 b1 臂的表现可能被低估，`ours_*` 与 `b1` 的端到端差距有一部分可归因于手册质量而非算法能力。当前版本已将两臂描述对称化（使用指导逐字一致，仅保留"无章节路径/无章节多样性"这一真实消融差异）；后续在线对照实验将以对称描述重新测量，E3 v2 现有数字应按此限定解读。

---

## 7. 核心复现命令参考

```bash
# 1. 构建 8 题对称无偏高密度全文快照 e3_agentic_v2
CITELODE_OPENALEX_MAILTO="your_email@example.edu" .venv/bin/python -m eval.build_refcompletion \
  --mode e3 --cache data/cache/live.sqlite3 \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --tasks-file eval/e3_v2_tasks.jsonl --html-per-task 28 --http-limit 800

# 2. 离线运行 E1-A（7 组单变量消融）与 E1-B（选种对比）
.venv/bin/python -m eval.run_refcompletion \
  --snapshot-dir data/snapshots/refcompletion_v1 \
  --output-dir outputs/e1 --random-seeds 42 43 --bootstrap-samples 2000

# 3. 导出并解盲计分 E2 v2 原话定位盲审包（含论文簇配对 Bootstrap CI 与 McNemar 检验）
.venv/bin/python -m eval.run_evidence_audit \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --cells outputs/e2_v2/cells.json --output-dir outputs/e2_v2 \
  --export-human-subset outputs/e2_v2/human_subset_blind.csv --human-subset-pairs 30
.venv/bin/python -m eval.run_evidence_audit \
  --score outputs/e2_v2/blind_llm_judged.csv \
  --key outputs/e2_v2/key.json --paired-stats --output-dir outputs/e2_v2

# 4. 并发运行 E3 v2 四臂 96 会话端到端对照与跨模型池化盲态全文真值审计
.venv/bin/python -m eval.run_agentic \
  --driver claude --backend snapshot \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --queries-jsonl data/snapshots/e3_agentic_v2/tasks.jsonl \
  --arms b0 b1 ours_no_sec_weight ours_full \
  --neutral-system-prompt --max-turns 25 --repeats 3 --workers 4 --timeout-sec 600 \
  --log-dir logs/e3_v2 --output-dir outputs/e3_v2
.venv/bin/python -m eval.run_e3_pool_audit \
  --agentic-summary outputs/e3_v2/agentic_summary.json \
  --tasks-file data/snapshots/e3_agentic_v2/tasks.jsonl \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --output-dir outputs/e3_v2 --judge-driver codex --model gpt-6.1-terra --workers 4

# 5. 运行多源异构去重三变体受控压力消融
.venv/bin/python -m eval.run_dedup_eval --mode stress --output-dir outputs/dedup_eval
```
