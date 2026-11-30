# 实验协议、真实评测结果与局限性分析

本文档汇总 CiteLode 在真实学术语料、受控多源压力基准与真实宿主智能体环境下完成的六项评测：**空白缓存冷启动实测**、**E1 离线参考文献补全单变量消融与选种实验**、**E2 v2 扩容版结构感知原话定位盲态核查**、**E3 v2 精准率主轴·四臂 96 会话端到端对照与池化全文真值审计**，以及**多源异构文献去重三变体受控消融**。大型 SQLite 快照与原始运行轨迹按 `.gitignore` 留在本地 `data/snapshots/`、`outputs/` 与 `logs/`，下文给出完整协议口径、汇总数据、统计显著性与复现命令。

> **复核后的证据等级声明（2026-11-29）**：以下结果应统一按**探索性 pilot 证据**阅读，而非确认性基准结论。独立复核（[`docs/experimental_review.md`](experimental_review.md)）确认：E3 的 8 道题无预冻结真值且被反复用于开发循环；pooled/blind-spot recall 的分母来自各臂推荐并集，不能解释为绝对召回；空输出计 0 的全会话 precision 与完成率强混杂；`b0` 是成本压力参照而非现代公平 baseline；轮数统计与 `--max-turns` 口径尚不一致；LLM 裁判尚缺人工校准。E4 预注册见 [`docs/e4_preregistration.md`](e4_preregistration.md)。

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

## 3. E2 v3 机制解绑三臂原话定位盲态核查（`eval.run_evidence_audit`）

> **版本关系**：E2 v3 是对 v2 的方法论升级——v2 的消融标志位把"章节路径标签"与"跨节多样性择优"两个机制捆绑在同一个布尔量中，导致收益无法归因。v3 将接口解绑为 `section_labels` × `section_diversity` 两个独立开关，在**完全相同的冻结样本**（`outputs/e2_v2/cells.json`，38 篇 × 2 条件 = 每臂 76 单元）与**完全相同的数据库快照**上以三臂重测，并升级为**双裁判 + 评审间一致性报告**。v3 的 `flat` 与 `labels_diversity` 两臂的展示文本与 v2 的 `b1` / `ours_full` **逐字节一致**（152/152 回归校验通过），因此 v2 数值可与 v3 直接对照；v2 两臂结果作为历史参照保留于 `outputs/e2_v2/`。

### 实验设计：机制解绑三臂 + 双家族物理隔离盲态裁判（`outputs/e2_v3`）

- **三臂定义（BM25 打分在所有臂中逐字相同，唯一变量是结构信息的使用方式）**：`flat`（无标签、无多样性，≡ v2 `b1`）；`labels`（仅章节路径标签）；`labels_diversity`（标签 + 第二条跨顶层大节择优，≡ v2 `ours_full`）。预注册对比对：① `labels − flat`（隔离标签机制）；② `labels_diversity − labels`（隔离多样性机制）；③ `labels_diversity − flat`（与 v2 连续的组合对比）。
- **关键因果结构事实**：`flat` 与 `labels` 的检索结果**76/76 完全相同**（同一 BM25、同一选取逻辑），唯一差异是引用是否带章节路径——因此这两臂间的一切判定差异**纯粹是标签对读者（裁判/宿主）裁决行为的因果效应**，与检索质量无关。`labels_diversity` 与 `labels` 的检索在 10/76 单元（13.2%）上确实不同（多样性机制真实生效），为归因提供了有效的干预对比。
- **乱序脱敏导出**：228 行 `blind.csv`（76 单元 × 3 臂），SHA-256 原文指纹防篡改，分层导出 30 单元（90 行）空白人工复核表 `human_subset_blind.csv`。
- **双裁判物理隔离盲评**：在仓库外全新空 `/tmp` 目录分别以 **OpenAI Codex CLI（`gpt-6.1-terra`）**（主裁判，与 v2 同家族保证连续性）与 **Claude CLI（`swe-2-max`）**（独立复判）逐行判定，两裁判互不可见、均无法接触 `key.json`。双裁判设计直接回应了 v2"单一裁判无校验锚点"的批评。

### 三臂解盲结果（主裁判 codex，`N=76`）

| 统计范围与指标 | `flat` | `labels` | `labels_diversity` |
| :--- | ---: | ---: | ---: |
| 全部单元 `Own-Section Hit@2` | 27.63% (21/76) | **34.21%** (26/76) | 30.26% (23/76) |
| 词面命中子集 `Own-Section Hit@2`（$N=54$） | 38.89% | **48.15%** | 42.59% |
| **全部单元 `Context Ambiguity Trap Rate`（越低越好）** | **26.32%** (20/76) | **11.84%** (9/76) | 13.16% (10/76) |
| 词面命中子集 `Context Ambiguity Trap Rate`（$N=54$） | 37.04% | **16.67%** | 18.52% |

### 机制归因：预注册配对检验（论文簇 Bootstrap 2,000 次 + 精确 McNemar）

| 配对对比 | 指标 | 差值 | 95% CI | McNemar $p$ | 结论 |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **`labels − flat`（标签机制）** | Trap Rate | **−14.47%** | **[−25.00%, −5.26%]** | **0.0074** | **显著获益** |
| 同上 | Hit@2 | +6.58% | [0.00%, +14.47%] | 0.125 | 正向边缘 |
| **`labels_diversity − labels`（多样性机制）** | Trap Rate | +1.32% | [−6.58%, +9.21%] | 1.0 | **无效（反向噪声）** |
| 同上 | Hit@2 | −3.95% | [−10.53%, +1.32%] | 0.375 | **无效（反向噪声）** |
| `labels_diversity − flat`（组合，v2 连续） | Trap Rate | −13.16% | [−23.68%, −2.63%] | 0.0213 | 显著 |

**独立裁判复判（claude）结论完全一致**：标签机制 Trap Rate `−7.89%`（CI `[−14.47%, −2.63%]`，$p=0.031$ 显著；逐单元分解为 6 次"救援翻转"对 0 次反向翻转）；多样性机制两项指标差值分别为 `0.00%` 与 `−1.32%`（$p=1.0$）。**两位独立裁判一致裁定：误归因防护收益几乎全部来自章节路径标签；跨节多样性择优在 13.2% 单元上真实改变了输出，但对两个目标指标均无可见收益。**

> **典型判例**（claude 裁判下的救援翻转）：查询 `Ricci curvature negative bottleneck edges` 时，`flat` 臂返回 *"They introduce a rewiring method known as stochastic discrete Ricci Flow (SDRF)..."* ——无上下文时极易误认为本文方法（trap=1）；`labels` 臂同一段引用显式标注 **`(1 Introduction > 1.2 Related works)`**，非归属一目了然（trap=0）。检索内容逐字相同，唯一差异是标签。

### 裁判信度与测量效度校验（v3 新增，回应 v2 无锚批评）

| 校验 | 指标 | 结果 | 解读 |
| :--- | :--- | :--- | :--- |
| 跨版本同裁判稳定性（v2-codex vs v3-codex，152 行逐字节相同文本） | Hit@2 / Trap | 原始一致率 **94.7% / 87.5%**，κ=0.879 / 0.514 | 测量仪器跨批次高度可复现 |
| 评审间一致性（codex vs claude，228 行） | Hit@2 / Trap | 原始一致率 81.1% / 83.3%，κ=0.622 / 0.178 | Hit 实质一致；Trap κ 低属稀有正例悖论——两位裁判的**臂间差值方向与显著性完全一致**，配对设计对裁判宽严差异稳健 |

注意两位裁判的绝对宽严不同（codex 显著更严：`flat` 陷阱率 26.3% vs claude 10.5%），但**配对差值在裁判间一致**——这正是逐单元配对设计的目的。Hit@2 的提升为判定介导效应（检索完全相同，标签帮助读者正确识别本文证据），应按此口径解读而非检索质量提升。

> **后续处置（已执行）**：依据上述双裁判一致裁决，跨节多样性择优机制已从 `locate_evidence` 中删除——证据定位收敛为扁平 BM25 纯分数序 Top-2（保留资格过滤）加章节路径标签，`ours_full` 服务语义随之等于本实验的 `labels` 臂。该删除不改变 E3 v2 数字的解读：E3 运行时的 `ours_full` 虽含多样性逻辑，但该机制本就惰性（对两个目标指标无可见效应），且 E3 内 `ours_no_sec_weight` 与 `ours_full` 的端到端差值本就统计不显著。重新生成 v3 三臂盲审包需检出删除前提交；`flat` 与 `labels` 两臂在当前代码下逐字节可复现。

---

## 4. E3 v2 精准率主轴·四臂 96 会话端到端对照与池化全文真值审计（`eval.run_agentic` & `eval.run_e3_pool_audit`；裁判侧全文回填精化）

### 实验设计：对称无偏快照 + 四臂单变量阶梯 + 跨模型池化盲态 Cranfield 审计
1. **8 道跨领域“三条件交集（$C_1 \wedge C_2 \wedge C_3$）”硬核任务与对称快照（`data/snapshots/e3_agentic_v2`）**：
   - 覆盖 8 个高区分度计算机方向（[`eval/e3_v2_tasks.jsonl`](../eval/e3_v2_tasks.jsonl)）：`q1` 无训练 KV Cache 稀疏/LSH 驱逐、`q2` 无外部草稿模型无损投机解码、`q3` GNN 曲率/谱间隙无标签重连、`q4` 亚线性数据流学习型 Heavy Hitters 实测、`q5` RAG 句子级引文精确率/召回率归因、`q6` 冻结生成器测试时计算扩展与步级奖励树搜索、`q7` 硬件感知 Triton/CUDA 线性注意力/状态空间模型、`q8` 免逐样本梯度实例化的 $(\varepsilon,\delta)$-DP 训练。每题均含至少 1 项严格方法边界或排除约束。
   - **对称无偏全文预取红线**：快照共含 **29,587 篇论文、235 篇完整 `citelode-html-v2` 全文**（OpenAlex 采集失败数为 `0`）。构建时对 `B0/B1` 路径（`raw_search` Top 结果 + 一跳 `raw_citations` 进出双向高引邻居）、`Ours` 路径（`search_and_cluster` 锚点 + `expand_by_coupling` 耦合候选）及领域综述/近似基线工作执行 `2:2:1` 轮询预取，每题对称池均含 **28～31 篇全文**（且 `b_path` 全文数 `19～28` 篇略高于 `ours_path` `16～22` 篇，彻底杜绝偏向 `Ours` 补全文的偏差）。
2. **四臂单变量阶梯与 96 次真实宿主会话**：
   - 宿主 CLI：本机 Claude Code（`swe-2-max`），启用 `--neutral-system-prompt`（**四臂系统提示词逐字 100% 相同**，明确执行**宁缺毋滥 Precision-first** 契约：仅允许推荐经工具返回文本证实**本文自身方法与实验**同时满足全部三项条件的原创论文，按把握度降序排列，并将综述、仅在 `Related Work`/`Baselines` 提及或仅凭摘要无法核实的候选归入 `excluded_or_uncertain`）。
   - 放宽单会话上限至 **`--max-turns 25`**（解除前版 12 轮预算饥饿）、超时 `600s`，执行 **`b0` → `b1` → `ours_no_sec_weight` → `ours_full`** 四臂 × 8 题 × **`repeats=3`** = **96 次物理隔离独立会话**（空 `/tmp` 工作目录，`--tools ""` 禁用一切本地文件、Shell 与外部联网搜索）。
3. **TREC 池化盲态全文真值审计（`eval.run_e3_pool_audit`）**：
   - 提取全部 96 次会话推荐并对齐 canonical ID 后的**唯一候选并集共 104 个 `(task_id, paper_id)` 对**，彻底剥离实验臂名称、推荐频次、排名与宿主回答文本。
   - 在空 `/tmp` 沙箱调用独立跨模型 **OpenAI Codex CLI（`gpt-6.1-terra`）**（`--sandbox read-only`，零工具、零联网，消除同模型家族自偏好），逐条件对照快照内**完整 `citelode-html-v2` 全文**（无全文则显式标注 `abstract_only`）核验并附上原文引文。
   - **裁判侧全文回填精化（`eval/backfill_e3_truth_fulltext.py`，`outputs/e3_v2_jbf`）**：初审有 **36** 个候选因快照对称预取预算外而仅具摘要（`UNVERIFIABLE_ABS_ONLY`——这是测量伪影而非真值）。回填管线经 `LiveBackend` 为这些论文补采 arXiv HTML 全文（OpenAlex 无 arXiv 别名时回退规范化标题精确匹配的 arXiv API 检索，标题词重叠校验通过方采纳），写入快照副本 `data/snapshots/e3_agentic_v2_jbf`（仅裁判侧使用，宿主会话为不可变历史记录），**29/36 成功取得全文**（其余 7 篇经双渠道确认无 arXiv HTML），删除对应检查点后以同一裁判、同一提示词重判——75 个证据未变候选项逐字命中检查点零改动。29 篇重判转化：**15 篇 `STRICT_VALID`、9 篇 `PARTIAL_ONLY`、5 篇 `MISATTRIBUTION_TRAP`**（摘要下不可见的隐藏陷阱，如 *ThinKV* `oa:W4414815213` 自身方法为 K-means 聚类驱逐，heavy-hitter 机制仅出现于附录相关工作引述）。精化后 104 个候选对的四分类真值：
     - `STRICT_VALID`（**57 篇**，含 **12 篇与该题关键词检索 Top 种子无任何一跳直接引用边的非直连盲区真值**）：原创研究论文且本文自身方法与实验满足全部条件；
     - `MISATTRIBUTION_TRAP`（**13 篇**）：综述，或仅在 `Related Work` / `Baselines` 提及关键条件而本文自身不满足/违背排除项（如 *Twilight* `oa:W4407208976` 与 *RocketKV* `oa:W4407806278` 仅将 H2O/LSH 作为对比基线）；
     - `PARTIAL_ONLY`（**27 篇**）：原创论文但自身方法/实验仅满足部分条件；
     - `UNVERIFIABLE_ABS_ONLY`（**7 篇**）：经 OpenAlex 别名与 arXiv 标题检索双渠道确认无 HTML 全文，仅凭摘要无法证实。

### 四臂核心指标表（`repeats=3`，每臂 24 次会话的跨重复 `Mean ± Std`）

#### 表 4.1 准确性、防误归因与非直连盲区发现（精准率主轴）
| 评测臂（单变量消融阶梯） | 宏平均 `Strict Precision` | 微平均 `Strict Precision` (`TP/Rec`) | `Precision@5` | `Misattribution Trap Rate` (宏 / 微) | `Pooled Recall` | `Strict F1` | 非直连盲区发现数/轮 | `Blind-Spot Recall` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0`（`raw_search` + `raw_citations` + `raw_fulltext`） | 24.5% ± 10.3% | 59.8% ± 15.8% (36/61) | 27.3% ± 13.4% | 0.8% ± 1.4% / 1.8%* | 19.7% ± 6.1% | 0.210 ± 0.075 | 3.00 ± 1.73 | 24.3% ± 13.2% |
| `b1`（`raw_search` + `raw_citations` + `plain_bm25`） | 32.5% ± 20.0% | 62.6% ± 3.8% (55/87) | 33.5% ± 22.1% | 2.6% ± 2.9% / 5.8%* | 37.9% ± 22.1% | 0.328 ± 0.194 | 3.00 ± 2.65 | 23.7% ± 20.7% |
| **`ours_no_sec_weight`（分簇 + 耦合 PPR + 扁平定位）** | **59.8% ± 4.2%** | **65.8% ± 2.1%** (104/158) | **63.6% ± 4.9%** | 6.7% ± 3.6% / 5.8% | **61.8% ± 11.3%** | **0.570 ± 0.067** | **5.33 ± 1.15** | **41.9% ± 11.7%** |
| **`ours_full`（+完整 HTML 层级路径；运行时另含已删除的跨大节取样）** | **60.7% ± 7.4%** | **67.4% ± 5.1%** (104/155) | **60.4% ± 6.9%** | 7.7% ± 2.4% / 6.5% | **64.2% ± 4.3%** | **0.584 ± 0.025** | **5.67 ± 1.53** | **46.3% ± 15.7%** |

> *口径注记：未完结且输出空集的饥饿会话按 `Strict Precision = 0`、`Trap Rate = 0` 计入宏平均，同时并列报告全部推荐条目的微平均纯度（`STRICT_VALID / Total Recommended`）。宏平均因此同时测量“能否完成”和“完成后的推荐质量”，不是纯推荐精度。逐会话复核的条件 precision（仅非空输出会话）为：`b0` 0.535（11 个非空会话）、`b1` 0.601（13）、`ours_no_sec_weight` 0.624（23）、`ours_full` 0.634（23）；全会话口径则分别为 0.245、0.325、0.598、0.607。也就是说，大部分宏平均 precision 差距来自基线饥饿/空输出，而不是非空会话中的巨大纯度差。池化真值中的非直连盲区 `STRICT_VALID` 只分布于 `q2`、`q5`、`q6` 三道题（`Blind-Spot Recall` 任务级分母 $N=3$），不能支撑通常意义上的 inferential recall 结论。*

#### 表 4.2 完结率、上下文净荷与单篇有效文献 API 成本
| 评测臂 | 25 轮完结率 | 平均交互轮数 | 工具净荷 Token (`Exp + Ver`) | 真实累计 API 对话 Token | **每找到 1 篇 `STRICT_VALID` 消耗的 API Token** | 24 会话推荐四分类总计 (`Valid / Trap / Partial / AbsOnly`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `b0` | 45.8% ± 14.4% (11/24) | 39.3 ± 7.8 | 243,499 ± 46,543 (`69.1k + 174.4k`) | 1,169,752 ± 86,602 | **937,994 ± 419,829** | `36 / 1 / 19 / 5`（共 61） |
| `b1` | 54.2% ± 31.5% (13/24) | 31.6 ± 5.1 | 83,125 ± 19,625 (`73.1k + 10.0k`) | 1,181,578 ± 128,629 | **699,211 ± 437,255** | `55 / 6 / 20 / 6`（共 87） |
| **`ours_no_sec_weight`** | **95.8% ± 7.2%** (23/24) | **15.1 ± 1.0** | **30,797 ± 1,220** (`14.9k + 15.9k`) | **423,828 ± 25,773** | **98,097 ± 7,638** | `104 / 9 / 41 / 4`（共 158） |
| **`ours_full`** | **95.8% ± 7.2%** (23/24) | **16.2 ± 0.8** | **35,796 ± 1,838** (`18.0k + 17.8k`) | **528,410 ± 29,892** | **121,959 ± 1,125** | `104 / 10 / 35 / 6`（共 155） |

#### 四臂阶梯配对 Bootstrap 95% CI 与机制归因分析（回填精化后真值）
1. **`b0 → b1`（用批量扁平 BM25 片段替代整篇全文灌入）**：核验阶段净荷降低 **17.4×**（`174.4k → 10.0k`），推动 `Pooled Recall` 提升 **`+18.2%`**（95% CI **`[+6.2%, +34.8%]`**）与 `Strict F1` 提升 **`+0.118`**（CI **`[+0.024, +0.220]`**）；但 `Strict Precision` 差值 **`+8.0%`（CI `[-3.1%, +17.1%]`）在精化真值下不再显著**——初审摘要口径夸大了该阶梯的精准率收益，因为 `b0` 凭摘要盲推的候选在全文核验下多数竟为真值。平铺 `raw_search` + 一跳 `raw_citations` 仍产生 `73.1k` 探索净荷与 `118 万` 对话 Token，与较低完成率相伴（但当前 `num_turns` 与 `--max-turns` 口径不一致，终止机制仍待修正）。
2. **`b1 → ours_no_sec_weight`（将平铺检索 + 一跳引用升级为多路分簇去重 + 度惩罚耦合 PPR）**：探索阶段净荷压缩 **4.9×**（`73.1k → 14.9k`），累计 API 对话 Token 降低 **2.8×**，完结率跃升至 **`95.8%` (23/24)**；同时将 `Strict Precision` 再提升 **`+27.3%`**（CI **`[+14.6%, +39.5%]`**）、`Precision@5` 提升 **`+30.1%`**（CI **`[+15.6%, +44.6%]`**）、`Pooled Recall` 提升 **`+23.9%`**（CI **`[+13.3%, +34.0%]`**）、`Strict F1` 提升 **`+0.242`**（CI **`[+0.130, +0.350]`**）、**非直连盲区召回率提升 `+18.2pp`（`23.7% → 41.9%`，CI `[+11.1%, +26.7%]`）**（成功挖出 *Goose* `oa:W7148990043`、*Sparse Glimpse* `oa:W7171963079`、*Wider or Deeper* `oa:W4416113464` 等零直接引用盲区原创工作），单篇有效文献 API 成本骤降 **7.1×**（较 `b0` 降低 **9.6×**）。**该核心算法阶梯的多项探索性 CI 在精化真值下仍不跨零；但由于仅 8 个任务单元、多指标/多臂对未做多重性控制，且主指标与完成率混杂，这些结果不能作为确认性因果证据。**
3. **`ours_no_sec_weight → ours_full`（单变量开启 `citelode-html-v2` 层级章节路径标签；运行时版本另含跨大节多样性取样，该机制事后经 E2 v3 裁定无效并已删除）**：
   - 在 25 轮充裕交互下，强推理宿主模型面对 `ours_no_sec_weight` 的无标题歧义片段会主动追加二次查询核实，两臂端到端宏平均 `Strict Precision`（`+0.9%`，CI `[-7.2%, +8.4%]`）与全部其他准确性指标统计持平；
   - 精化真值**不再支持**初审口径下"全文误判总数下降"的说法（`TRAP + PARTIAL` 由 `50` 篇微降至 `45` 篇，微平均陷阱率 `5.8%` vs `6.5%` 反而因 `ours_full` 推荐基数中隐藏陷阱暴露而略升）——端到端场景中宿主的主动二次核实已大部分代偿单轮阅读歧义；
   - 保留的明确增益是**跨重复稳定性**（`Pooled Recall` 标准差缩小 **2.6×** `11.3% → 4.3%`，`Strict F1` 标准差缩小 **2.7×** `0.067 → 0.025`，单篇有效文献成本标准差缩小 **6.8×** `7,638 → 1,125`）。结合第 3 节 E2 v3 单轮盲评中章节标签对 `Context Ambiguity Trap Rate` 的显著因果性降低（双裁判一致），分工假设修正为："图结构发现解决视野与预算瓶颈；章节路径标签在单次阅读层面显著消除语境歧义，而在多轮端到端场景中主要贡献输出稳定性"。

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

---

## 6. E4 naturalistic 产品级两臂端到端对照与池化盲审（`eval.run_e4_product` & `eval.run_e4_pool_audit`）

### 协议

E4 使用 16 道预冻结 LitSearch naturalistic lookup 任务，比较真实产品级配置：`bare_agent`（宿主仅有原生 `WebSearch`/`WebFetch`）vs `ours_full`（完整 CiteLode MCP 三工具 + 产品 Skill，同时保留宿主原生 Web 工具）。首轮覆盖为 **16 任务 × 2 臂 × 1 repeat = 32 个独立 Claude Code 会话**，unbounded budget（无 turn/token/wall-clock cap），严格串行执行且任务内交错臂顺序。两臂均为 16/16 完成。

裁判侧将两臂推荐按任务合并、去标识化，共 **131 个 canonical task–paper 候选**；使用 Codex CLI `gpt-6.1-terra` 在空目录、无 MCP/联网/工具的隔离环境中逐候选盲审。证据范围：**117 个全文、13 个 abstract-only、1 个 unavailable**。初审发现 OpenAlex resolver 无法解析 `bare_agent` 返回的 ACL Anthology/CEUR web-native ID，若直接判 unavailable 会造成臂相关评测器偏差；因此正式结果前加入仅限 ACL Anthology/CEUR 的 PDF 全文回填（`pdftotext`），并重判受影响候选。盲审 artifacts 位于 `outputs/e4_full/adjudication_codex/`；27/131（20.6%）人工复核子样本已按任务分层导出，但**人工校准尚未完成**。

### 配对任务级结果（`ours_full − bare_agent`，n=16）

| 指标族 | 指标 | `bare_agent` | `ours_full` | Δ | exact sign-flip p | Holm p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| quality | primary strict precision | **0.8039** | 0.7083 | **−0.0957** | 0.1533 | 0.4600 |
| quality | precision@5 | **0.8604** | 0.8104 | −0.0500 | 0.3906 | 0.7812 |
| quality | trap rate | 0.0356 | 0.0380 | +0.0024 | 0.9375 | 0.9375 |
| coverage | verified yield | 2.9375 | **4.0625** | **+1.1250** | 0.0273 | 0.0352 |
| coverage | relative pooled recall | 0.6950 | **0.8653** | **+0.1703** | 0.0176 | 0.0352 |
| coverage | recommended count | 4.2500 | 6.5000 | +2.2500 | 0.0073 | 0.0220 |
| efficiency | elapsed ms | 157,990.7 | **132,410.4** | −25,580.3 | 0.9936 | 1.0000 |
| efficiency | API cost/session | $0.4214 | **$0.3517** | −$0.0698 | 0.1835 | 0.7339 |
| efficiency | API total tokens | 94,518.9 | 115,778.1 | +21,259.2 | 0.5850 | 1.0000 |
| efficiency | tool calls | 8.0625 | **6.3750** | −1.6875 | 0.2782 | 0.8346 |

微观汇总：verified valid/recommended 为 `bare_agent` **47/68**（micro precision 0.6912）vs `ours_full` **65/104**（micro precision 0.6250）；每篇 verified-valid 的成本为 **$0.1435 vs $0.0866**，耗时为 **0.896 vs 0.543 分钟/篇**。

### 当前解释（必须保守）

1. **E4 首轮不支持“安装插件提高 precision”的假设。** 任务级主 precision 点估计反而为 `−0.0957`（95% CI `[−0.216, +0.019]`），不显著但方向为负；precision@5 也略低。这推翻了“更多推荐必然代表更差检索”或“插件全面提高纯度”的简单叙事。
2. `ours_full` 的清晰收益是**覆盖/产出量**：relative pooled recall `+0.170`、verified yield `+1.125`，在 coverage 族 Holm 校正后仍显著。它更倾向于多找、广覆盖，而不是更精确。
3. 成本/效率方向有利于 `ours_full`（更少平均耗时、费用与工具调用；每篇 valid 的成本和时间明显下降），但单 repeat、任务异质性大，任务级效率检验均未显著。API total tokens 反而更高，主要受缓存口径影响，不能单独解释为账单效率。
4. 这些仍是**单一 Codex 裁判、单 repeat**结果；人工校准子样本未复核前，只能作为预注册口径下的初步裁判估计，不能作为最终确认性事实。relative pooled recall 也不是绝对语料召回。

复现命令：

```bash
.venv/bin/python -m eval.run_e4_product --repeats 1 --workers 1 --resume
.venv/bin/python -m eval.run_e4_pool_audit --judge-driver codex --model gpt-6.1-terra --workers 2
.venv/bin/python -m eval.analyze_e4_adjudication
```


## 7. 局限性与边界声明

1. **BM25 词汇鸿沟（Lexical Gap）**：`locate_evidence` 采用纯确定性词面检索，当目标论文使用等价数学符号或异名术语表述条件时（如 E2 v2 中 `44/152` 行返回 `no_match_in_fulltext`），工具会诚实报告 `FT_MISS` 并附上 `paper_url` 供宿主按需深读，不将词面未命中等同于事实否定。
2. **多轮强推理宿主的自适应补偿**：在 25 轮宽松预算下，强推理宿主智能体面对无章节路径片段时可通过多轮补查基本追平 `ours_full` 的终态精确率（代价是更高的跨轮波动率）；而在单次证据定位（E2 v3 双裁判一致显著）或紧轮数预算下，层级章节路径的防误归因优势更为直接。
3. **冷启动在线延迟与快照累计被引计数**：空缓存在高引密度子领域同步补全共享引文度数耗时较高，建议配合持久化 `live.sqlite3` 温缓存或预构建快照使用；快照节点度数采用采集时刻累计被引计数（已按 `pub_date` 严格截断未来文献与施引边）。*（更新：采集阶段已改为有界并发波次，实测冷启动 `expand_by_coupling` 从 21.7s 降至 8.3s，见 `docs/decisions.md` D07b；上述冷启动数字仍为改造前测量值。）*
4. **E3 v2 工具描述不对称混淆（已在当前版本修正）**：E3 v2 的 96 次会话运行时的工具描述存在使用手册质量不对称——`locate_evidence` 的描述包含原子条件拆分、`|` 同义词连接、2-5 词长与状态词汇解读等使用指导，而 `plain_bm25` 仅有一句简述。由于 `plain_bm25` 字面复用同一 `locate_evidence` 实现（仅关闭章节权重），这些查询语法与状态词汇对 b1 臂完全有效，故 E3 中 b1 臂的表现可能被低估，`ours_*` 与 `b1` 的端到端差距有一部分可归因于手册质量而非算法能力。当前版本已将两臂描述对称化（使用指导逐字一致，仅保留"无章节路径"这一真实消融差异）；后续在线对照实验将以对称描述重新测量，E3 v2 现有数字应按此限定解读。

---

## 8. 核心复现命令参考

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

# 3. 导出并解盲计分 E2 v3 机制解绑三臂原话定位盲审包（228 行，配对统计 + 双裁判）
#    注：三臂导出需检出多样性机制删除前的提交 4bee15f；当前代码导出两臂
#    flat/labels 共 152 行，且与 v3 存档对应行逐字节一致（已实证校验）。
.venv/bin/python -m eval.run_evidence_audit \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --cells outputs/e2_v3/cells.json --output-dir outputs/e2_v3 \
  --export-human-subset outputs/e2_v3/human_subset_blind.csv --human-subset-pairs 30
.venv/bin/python -m eval.run_evidence_audit \
  --score outputs/e2_v3/blind_judged_codex.csv \
  --key outputs/e2_v3/key.json --paired-stats --output-dir outputs/e2_v3
.venv/bin/python eval/compare_e2_judges.py \
  --v3-dir outputs/e2_v3 --v2-dir outputs/e2_v2 --judge-a codex --judge-b claude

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

# 4b. 裁判侧全文回填精化：为摘要孤本候选补采 arXiv HTML 并以同一裁判重判（29/36 成功）
CITELODE_OPENALEX_MAILTO="your_email@example.edu" .venv/bin/python -m eval.backfill_e3_truth_fulltext \
  --pool-judgments outputs/e3_v2/pool_judgments.json \
  --snapshot-dir data/snapshots/e3_agentic_v2 \
  --output-snapshot-dir data/snapshots/e3_agentic_v2_jbf \
  --output-dir outputs/e3_v2_jbf --original-output-dir outputs/e3_v2
.venv/bin/python -m eval.run_e3_pool_audit \
  --agentic-summary outputs/e3_v2/agentic_summary.json \
  --tasks-file data/snapshots/e3_agentic_v2/tasks.jsonl \
  --snapshot-dir data/snapshots/e3_agentic_v2_jbf \
  --output-dir outputs/e3_v2_jbf --judge-driver codex --model gpt-6.1-terra --workers 4

# 5. 运行多源异构去重三变体受控压力消融
.venv/bin/python -m eval.run_dedup_eval --mode stress --output-dir outputs/dedup_eval
```
