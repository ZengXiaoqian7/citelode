# E4 预注册：自然任务端到端对照（冻结草案 v1）

**冻结日期**：2026-11-29  
**状态**：在任何 E4 宿主会话、推荐池审计或结果查看之前冻结。本文只承诺协议，不承诺 E4 已可立即全量运行；第 9 节列出了必须先完成的实施闸门。

**修正案 A1（2026-11-29，仍在任何 E4 宿主会话之前）**：预算政策确定为 unbounded agentic budget——不设置宿主 turn cap、token cap 或 harness wall-clock timeout；只运行该自由预算 regime，不再并行运行固定预算 regime。时间、turns 与 tokens 是结果变量而非设计约束。

## 1. 不可变 artifacts

| Artifact | SHA-256 / 说明 |
| :--- | :--- |
| `eval/e4_naturalistic_tasks.jsonl` | `78962f088bdf49f6b18630ab49ddbf7c547fc7c5d1e1f1b375283732bf76eec4` |
| `eval/e4_freeze_manifest.json` | 由 `.venv/bin/python -m eval.freeze_e4_tasks --check` 校验；包含逐行 canonical hash、上游行号、选择协议与系统提示 hash |
| `eval/e4_system_prompt.txt` | `a9a8aa8357c809208438fe75128fd11780c4664a26c7f8590f075ca123b15ace` |

任何改动都会产生新任务集版本（例如 `e4_naturalistic_v2`），不得原位覆盖 v1。若发现任务本身不可用，按第 8 节在执行前登记排除并冻结替代任务；执行后不得因结果不利而删题。

## 2. 目的与范围

E1–E3 的 8 道题被反复用于调试、裁判改造和工具改造，存在任务集过拟合与研究者自由度。E4 的主要目的不是重复“三条件交集陷阱题”，而是在更自然的文献查找请求上测试端到端工具面是否仍保持精度、完成率与成本优势。

本任务集是 **naturalistic lookup track**：多数问题寻找一个或少数目标论文/资源，覆盖 NLP/ML 及其交叉应用，不代表全部计算机科学文献调研。它不能单独证明广度、综述写作质量或大规模系统综述能力；这些需要后续独立 track。

## 3. 任务来源与选择协议

来源为公开 LitSearch query config（上游 GitHub 仓库 LICENSE 为 MIT；HF dataset card 未单独声明 license，使用时仍需保留上游归属）（上游 revision 记录在每行 `source.benchmark_version`）。纳入标准：

1. `quality=2` 且 `specificity=1`；
2. 四个上游分层 `manual_acl`、`manual_iclr`、`inline_acl`、`inline_nonacl` 各 4 题，共 16 题；
3. 用户可见 `prompt` 逐字保留，不把答案、gold ID 或裁判条件暴露给宿主；
4. 与 E3 八道旧题的 token Jaccard 相似度均不超过 0.35（由 freezer 校验）；
5. `conditions` 是评测侧判定辅助，不进入宿主 prompt；它们只从题面显性要求改写，不使用上游 gold 答案反向添加隐藏条件。

任务 ID 与上游行：

| 分层 | 行号（对应 `e4_n01`–`e4_n16` 顺序） |
| :--- | :--- |
| `manual_acl` | 493, 420, 489, 364 |
| `manual_iclr` | 512, 553, 533, 584 |
| `inline_acl` | 62, 13, 72, 97 |
| `inline_nonacl` | 214, 347, 256, 154 |

**新鲜性声明**：这些题目未参与 E1–E3 的在线测量循环，但项目历史归档分支曾清洗过 LitSearch 全量语料；因此它们是“对实验反馈循环新鲜”，不是从未被项目接触过的秘密任务。E4 报告必须保留这一限定。

## 4. 宿主、系统提示与臂定义

宿主：与 E3 相同的 Claude Code 系列宿主；正式运行前记录精确模型、CLI 版本、环境变量、并发度与预算政策。所有臂使用 `eval/e4_system_prompt.txt` 的**逐字节相同**文本，不注入 CiteLode 技能手册。

**预算政策已改定为 unbounded agentic budget**：不设置宿主 turn cap、token cap 或 harness wall-clock timeout；运行命令使用 `--max-turns 0 --timeout-sec 0`，运行清单应记录 `budget_policy="unbounded_agentic_budget"`、`max_turns=null`、`timeout_sec=null`。时间、turns 与 tokens 是要测量的结果变量，不是设计约束。该自由预算协议取代 E3 的固定 25 轮协议；不再跑第二个固定预算 regime。

内部对照臂沿用冻结配置：

1. `b0`：raw search/citations + raw fulltext；
2. `b1`：raw search/citations + flat BM25 quote tool；
3. `ours_no_sec_weight`：完整三工具但隐藏章节路径；
4. `ours_full`：完整三工具并显示章节路径。

`b0` 是成本/上下文压力参照，不再解释为公平现代 baseline；主要算法对照为 `b1` 对 `ours_no_sec_weight`。若外部 MCP baseline pilot 成功，它作为**产品级参照**单独报告，不与内部臂共享“同一算法变量”的因果解释。

## 5. 数据域与缓存政策

E3 的快照由任务查询和 gold 邻域构造，存在 oracle 取样偏差；E4 不得沿用这种方式而不声明。正式 E4 使用以下二者之一，且必须在运行前锁定：

1. **首选：隔离 live-cache 协议**。每次会话使用全新、互不可见的 SQLite cache；工具实时访问 OpenAlex/arXiv。会话结束后把 cache 与完整 API trace 归档为可审计快照。四臂任务顺序用固定种子随机化/Latin square 平衡。
2. **备选：任务盲快照协议**。快照必须由与臂无关、与裁判无关、事先冻结的规则构造；不得根据 gold 论文、实验输出或任一臂的推荐结果回补。构造脚本、种子、cutoff、纳入/排除日志全部归档。

不得让不同臂共享一个会因先跑臂而变暖的 cache。若工程上只能共享 cache，则该运行只能作为 pilot，不能作为确认性 E4。

## 6. 样本量与试验单元

- 16 个任务 × 4 个内部臂 × 2 次独立 repeat = **128 次宿主会话**。
- 推断单元是**任务**；repeat 只在任务内取均值/中位数，不作为 32 个独立样本。
- 主检验对 `n=16` 个任务级差值做精确配对 sign-flip 检验；理论最多 `2^16=65,536` 个符号配置，可精确枚举。
- 若正式运行前加入外部臂，外部臂不改变内部臂主检验；其比较单独描述，必要时使用同样任务级配对程序。

## 7. 终点层级与记账口径

### 主终点

**自由预算下的任务级 verified precision**：会话被允许运行到自然终止；若自然终止后仍未产出合法结构化推荐列表，或宿主/工具以错误状态结束，则该会话记为 0。先对同一任务的 repeats 取均值，再形成 16 个任务值。主对照为：

> `ours_no_sec_weight − b1`

由于不存在预算性饥饿，该主终点不再混杂“25 轮内能否完成”这一约束；剩余的未完结/空输出视为真实端到端失败。不得把它单独解释成纯推荐质量；非空推荐条件 precision 仍作为诊断性次要指标并列报告。

### 关键次要终点（均需同时报告）

1. **非空推荐条件 precision**：只在至少产出一个推荐的会话中计算，并显式报告有效会话数；
2. completion rate、natural-termination error rate 与 parse-failure/empty-output rate；
3. verified relevant yield（每任务 STRICT_VALID/TASK_VALID 数）；
4. `precision_at_5`、trap rate、wall-clock elapsed time、API token、tool payload token、CLI `num_turns`、MCP tool-call count、tokens per valid paper；
5. **relative pooled recall**：分母仅为各臂推荐并集池中的 verified valid 项。它不是全语料绝对召回率，标题与正文必须写成 relative pooled recall；若某任务池过小（少于 5 个 verified candidates）则不进入 inferential summary；
6. blind-spot/coupling-only recall 只在至少 8 个任务有定义时做 inferential 描述，否则只列个案。

## 8. 真值、裁判与人工校准

E3 的完全事后池化真值存在循环性，E4 采用三层证据：

1. **上游 gold 映射（辅助，不是唯一真值）**：运行前把 LitSearch `gold_corpusids` 尽量映射到 OpenAlex ID；映射脚本与失败清单冻结。该 gold 可用于 target-recall 敏感性分析，但不能惩罚“同样满足题意但不在上游 gold 中”的论文。
2. **池化全文盲审**：所有臂推荐并集去标识化、乱序，由至少两名独立裁判（至少一名跨模型裁判）按题面与冻结 conditions 判定 `VALID / MISATTRIBUTION_TRAP / PARTIAL_ONLY / UNVERIFIABLE`。
3. **人工校准子样本**：至少 20% 池化候选（按臂、判定类别、任务分层）由人工阅读全文复核。若任一主要类别在裁判与人工之间差异显著或 Cohen's κ < 0.6，则相关类别必须人工裁决后才能用于确认性结论。

排除规则只允许在执行前登记：题意本身错误、上游数据源不可用、快照/cutoff 使目标文献根本不可能存在、或系统故障非臂相关。排除与替代任务须写入新 manifest，并保留原 hash。

自由预算运行原则上不得因“耗时太长/花费太高”而中止某臂；那会把成本结果重新变成人为右删失。若因机器重启、网络中断等与臂无关的基础设施事故必须中止，记录为 infrastructure-censored，并在相同任务/臂下重跑一次；若操作者根据运行进度或成本选择中止，该 session 不得悄悄重跑或删除，必须在结果中作为协议偏离单独列出。

需要区分两类“上限”：模型固定上下文窗口被工具净荷撑爆是臂相关的端到端失败，应计入结果；provider rate limit、网络抖动或共享配额是基础设施噪声，不应解释为某臂质量差。正式运行应固定较低并发并用固定种子平衡臂顺序；若 rate-limit 错误在各臂间明显不对称，该批次只能作为 pilot，必须降低并发或错峰后重跑。

## 9. 全量运行前必须完成的工程闸门

以下项目在本文冻结时**尚未全部完成**；未完成前只能跑 pilot，不能声称 confirmatory E4：

1. 实现并测试每会话隔离 live-cache（或上述任务盲快照构建器）；
2. 修正宿主轮数统计口径：在 unbounded 协议下不再依赖 `max_turns` 终止，但必须明确 CLI `num_turns`、MCP tool-call count 与用户可见交互轮次之间的定义关系；
3. 把 `--system-prompt-file` 的 prompt hash、`max_turns=null`、`timeout_sec=null` 与 `budget_policy` 写入每次 `agentic_summary.json`（当前代码已加入这些字段，正式运行需验证）；
4. 外部 baseline pilot 冻结具体仓库、版本、工具面、数据域与缓存政策；若无法公平挂载，则明确降级为定性 product comparison；
5. 分析器输出 exact sign-flip p 值、主 precision 与非空条件 precision 诊断口径、wall-clock/token 成本分布，并预先实现 Holm 校正；
6. 人工裁判盲审流程与裁决表在运行前演练至少 10 个非正式候选。

## 10. 统计推断与多重性

- 主检验：16 个任务级差值的 exact paired sign-flip，双侧 α=0.05。
- 报告 paired bootstrap 95% CI 作为区间估计；CI 与 exact p 同时列出，不用 bootstrap 近似 p 替代精确检验。
- 次要终点按 families 做 Holm 校正：质量族（precision、P@5、trap rate）、效率族（tokens、turns、tokens/valid）、覆盖族（relative pooled recall、yield）。family 间不互相校正，但所有名义结果必须列出。
- 任务集只有 16 个单元；任何子集分析（manual/inline、query_set、domain）均为探索性，不做确认性断言。
- 若某臂某任务全 repeats 未产出结构化结果，主终点按 0 计；条件 precision 将其记为 missing，并在表中列出缺失数。不得静默选择 macro 或 micro 中更有利的一种。

## 11. 已知剩余威胁

1. LitSearch 主要是 NLP/ML 文献查找，领域覆盖不足；
2. 16 题功效仍有限，只能检测较大的效应；
3. 上游 gold 不等于完整真值，pooled recall 也不是绝对召回；
4. live 数据域会随时间变化，只能用归档 cache/trace 保证事后审计，不能保证字节级重跑；
5. LLM 裁判可能偏爱措辞更工具化的输出；人工校准是必要而非可选步骤；
6. 若宿主模型训练语料包含这些公开查询或答案，记忆会降低搜索需求。工具验证要求能缓解但不能消除该偏差。
