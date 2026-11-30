# E4 预注册：自然任务产品级对照（冻结协议 v1 + 修正案 A2）

**冻结日期**：2026-11-29  
**状态**：在任何 E4 宿主会话、推荐池审计或结果查看之前冻结/修正。Pilot 的目的仅是验证 harness、记账与工具面，不得用于事后修改主协议。

**修正案 A1**：预算政策为 unbounded agentic budget——不设置宿主 turn cap、token cap 或 harness wall-clock timeout；只运行自由预算 regime。

**修正案 A2（最终拍板）**：E4 改为 **2 臂产品级对比**，回答是否安装 CiteLode 插件的真实产品收益，不再进行内部单变量消融阶梯。`b0`、`b1`、`ours_no_sec_weight` 不进入 E4；它们的机制归因已由 E2/E3 的 pilot 证据承担。

**修正案 A3（全量启动前）**：首轮全量覆盖运行改为 16 题 × 2 臂 × **1 repeat**（32 次会话）。推断单元仍是任务；repeat-1 不产生任务内重复测量。若后续增加 repeat，必须作为新的预先登记批次，不得覆盖首轮原始记录。

## 1. 不可变 artifacts

| Artifact | SHA-256 / 说明 |
| :--- | :--- |
| `eval/e4_naturalistic_tasks.jsonl` | `78962f088bdf49f6b18630ab49ddbf7c547fc7c5d1e1f1b375283732bf76eec4` |
| `eval/e4_freeze_manifest.json` | 由 `.venv/bin/python -m eval.freeze_e4_tasks --check` 校验；包含逐行 canonical hash、上游行号、选择协议与系统提示 hash |
| `eval/e4_system_prompt.txt` | `8d7497a6b17c4b9ec1095a4350028330bc8f3fcf1590893c9fae0094493462d0` |
| `eval/run_e4_product.py` | E4 专用运行入口；Pilot 使用 `--pilot`，全量不使用该 flag |
| `skills/citelode/SKILL.md`（去 YAML frontmatter 后的产品操作手册） | `672dca5c5c67196b2b69c05ebab0b26e638ecb253cc859ed3f66aeb44e048e07` |

任务集改动必须生成新版本，不得原位覆盖 v1。两臂共享同一个通用 precision-first system prompt；它不命名、不暗示 CiteLode，只规定文献核验契约和结构化输出。`ours_full` 额外追加随产品分发的 CiteLode Skill 操作手册，因为本次比较的问题正是“安装完整插件 vs 不安装”。这不是 prompt-only 单变量对照。

## 2. 研究问题与范围

E4 回答：**在相同的自然文献查找任务、相同宿主模型、相同自由预算下，安装完整 CiteLode 插件相对于不安装插件，是否提高 verified precision，并以多少时间、token 与工具调用成本为代价？**

本任务集是 naturalistic lookup track：多数问题寻找一个或少数目标论文/资源，主要覆盖 NLP/ML 及其交叉应用。它不能单独证明全计算机科学领域、综述写作或系统综述场景的产品价值。

## 3. 任务来源与新鲜性

16 道题来自公开 LitSearch query config：`quality=2`、`specificity=1`，四个上游分层 `manual_acl`、`manual_iclr`、`inline_acl`、`inline_nonacl` 各 4 题；用户 prompt 逐字保留；与 E3 旧题 token Jaccard ≤ 0.35。上游 GitHub 仓库 LICENSE 为 MIT；HF dataset card 未单独声明 license。

这些题未参与 E1–E3 在线测量循环，但项目历史归档分支曾清洗过 LitSearch 语料；因此它们是“对实验反馈循环新鲜”，不是从未被项目接触过的秘密任务。

## 4. 两臂定义

宿主：Claude Code CLI；正式运行记录 CLI 版本、实际模型、环境变量与并发度。两臂使用同一个空临时目录、同一个 system prompt、相同的 unbounded 预算政策。

1. **`bare_agent`**：不挂载 CiteLode MCP，也不注入 CiteLode Skill；通过 `--disable-slash-commands --strict-mcp-config` 严格忽略用户机器上的其他 MCP/Skill/Slash 配置；只暴露宿主原生 `WebSearch` 与 `WebFetch`，禁用 shell/文件读写等本地工具。
2. **`ours_full`**：挂载最终版完整 CiteLode 三工具插件（`search_and_cluster`、`expand_by_coupling`、`locate_evidence`）并追加随产品分发的 CiteLode Skill 操作手册；同时保留同样的原生 `WebSearch`/`WebFetch` 能力，因为这对应真实“安装插件后的宿主”。

这不是单变量工具因果消融，而是明确的产品级比较；两臂的任务 prompt 与输出契约相同，但产品 arm 的操作手册不同。若 `ours_full` 同时调用原生 Web 与 MCP，全部工具调用都必须记录；不得事后把使用原生 Web 的会话剔除。

## 5. 数据域、缓存与仓库卫生

- `ours_full` 的 CiteLode 后端使用 live OpenAlex/arXiv 数据；`bare_agent` 使用宿主原生联网搜索/抓取。
- 每次 `ours_full` 会话使用独立的 per-session SQLite cache（`CITELODE_LIVE_CACHE_ISOLATION=per-session`），避免 repeat/任务顺序造成本地 cache 暖化偏差。原始全文与元数据缓存只保留在本地 `logs/e4_*/live_caches/` 或 `data/cache/`。
- `.gitignore` 必须忽略 E4 原始全文缓存；Git 只跟踪代码、冻结任务/manifest、系统提示、最终蒸馏评测结果与审计表。`outputs/e4_pilot/` 与 `outputs/e4_full/` 可入库，原始 session logs 与 cache 不入库。
- live 数据域随时间变化；审计可复现性依靠归档的 distilled outputs、运行清单、tool events 与本地 cache（需要时可打包传输），不承诺字节级重放。

## 6. Pilot 与全量样本量

1. **Pilot**：1 题 × 2 臂 × 1 repeat，默认任务 `e4_n01_singable_lyrics_melody`。只用于检查：命令可运行、原生工具流解析、MCP trace、cache 隔离、token/耗时记账、final JSON 解析。若 `ours_full` 完全未调用 MCP，则说明产品面/ Skill 注入失败，该 pilot 只能作为 harness debug，不能作为产品 pilot。Pilot 结果不作为效果证据。
2. **全量首轮**：16 题 × 2 臂 × 1 repeat = **32 次宿主会话**（修正案 A3）。原计划的第 2 repeat 只有另行登记后才运行。
3. 推断单元是任务；repeat 只在任务内取均值/中位数，不作为独立任务样本。

全量运行顺序使用固定种子随机化/Latin square 平衡；默认低并发，避免 provider rate limit 造成臂间不对称。

## 7. 终点层级

### 主终点

**自由预算下的任务级 verified precision**：会话允许自然终止；若自然终止后仍未产出合法结构化推荐列表，或宿主/工具以错误状态结束，该会话记为 0。先在任务内聚合 repeats，再形成 16 个任务值。

主对照：

> `ours_full − bare_agent`

### 必须并列报告的次要/诊断终点

1. 非空推荐条件 precision（仅至少推荐一篇的会话，列出缺失数）；
2. completion rate、natural-termination error rate、parse-failure/empty-output rate；
3. verified relevant yield、precision@5、trap rate；
4. wall-clock elapsed time；
5. provider API prompt/completion/total tokens、cached/reasoning tokens（若 CLI 提供）；
6. tool payload tokens（本地估计）、CLI `num_turns`、总 tool-call count、MCP tool-call count、native tool-call count；
7. native tool breakdown（至少 `WebSearch`/`WebFetch` 次数）与 MCP tool breakdown；
8. tokens per verified paper 与 elapsed time per verified paper；
9. relative pooled recall（只作探索性指标；它不是全语料绝对召回）。

## 8. 真值、裁判与人工校准

1. 运行前尽量把 LitSearch `gold_corpusids` 映射到 OpenAlex ID，作为 target-recall 敏感性分析；不得把它当作完整真值惩罚其他 valid papers。
2. 两臂推荐并集去标识化、乱序，由至少两名独立裁判（至少一名跨模型裁判）按题面与冻结 conditions 判定 `VALID / MISATTRIBUTION_TRAP / PARTIAL_ONLY / UNVERIFIABLE`。
3. 至少 20% 池化候选按臂、判定类别、任务分层人工复核；若裁判与人工差异显著或 Cohen's κ < 0.6，相关类别必须人工裁决后才能用于确认性结论。

## 9. 中断、删失与基础设施噪声

自由预算运行原则上不得因“耗时太长/花费太高”而中止某臂；那会把成本结果变成人为右删失。机器重启、网络中断等臂无关事故可标记为 infrastructure-censored 并重跑；根据进度/成本主动中止不得悄悄删除，必须作为协议偏离列出。

模型固定上下文窗口被工具净荷撑爆是臂相关端到端失败，应计入结果；provider rate limit、网络抖动或共享配额是基础设施噪声。若 rate-limit 错误在臂间明显不对称，该批次只能作为 pilot，必须降低并发或错峰后重跑。

## 10. 统计推断与多重性

- 主检验：16 个任务级差值的 exact paired sign-flip，双侧 α=0.05。
- paired bootstrap 95% CI 作为区间估计，与 exact p 同时列出。
- 次要终点按 families 做 Holm 校正：质量族、效率族、覆盖族。
- 子集分析（manual/inline、query_set、domain）均为探索性。
- 若某臂某任务全 repeats 未产出结构化结果，主终点按 0 计；条件 precision 记 missing 并列明缺失数。

## 11. 运行命令

Pilot：

```bash
.venv/bin/python -m eval.run_e4_product --pilot --repeats 1 --workers 1
```

全量（Pilot 审核通过后）：

```bash
.venv/bin/python -m eval.run_e4_product --repeats 1 --workers 1 --resume
```

## 12. 已知剩余威胁

1. LitSearch 领域覆盖以 NLP/ML 为主；
2. 16 题功效仍有限；
3. 上游 gold 不等于完整真值，pooled recall 不是绝对召回；
4. live 数据域随时间变化；
5. 宿主原生 WebSearch 的搜索索引与排序不可控，也不等同于 CiteLode 的 OpenAlex 数据域；这是产品级比较的一部分，但不能用于纯算法归因；
6. 宿主模型训练语料可能包含公开查询或答案；
7. LLM 裁判可能偏爱措辞更工具化的输出，人工校准是必要步骤。

## 修正案 A4：首轮池化盲审执行协议（全量裁判前冻结）

- 裁判：OpenAI Codex CLI，模型 `gpt-6.1-terra`，沿用 E3 的空气隔离空目录、禁用 MCP/联网/工具、read-only 沙箱方式；裁判规则在 E4 entity-type-aware 版本中显式适配 dataset/resource/survey/system/theoretical-result 请求，不机械套用“非算法论文即陷阱”。
- 证据：E4 不使用任务特化快照；由 `eval.run_e4_pool_audit` 通过 live OpenAlex/arXiv 为池化候选构建证据包。有 arXiv HTML 全文时给全文；否则明确标记 `abstract_only` / unavailable。证据 hash 写入每个 checkpoint。
- 并发：为控制上游压力，裁判 workers=2；不使用更高并发。
- 输出：`outputs/e4_full/adjudication_codex/` 中的 `pool_judgments.json`、逐候选 checkpoint、审计表、paired task-level 统计与至少 20% human-check subsample。原始全文仍只保存在本地 cache，不进 Git。
- 解释限制：首轮裁判是单一 Codex 模型；在人工校准子样本完成前，precision 只能视为预注册口径下的模型裁判估计，不能作为最终人工确认真值。

## 修正案 A5：web-native 候选的 PDF 证据回填（裁判重跑前冻结）

首轮 live 审计发现 `bare_agent` 的部分推荐以 ACL Anthology / CEUR web-native ID 或 URL 形式返回，OpenAlex live resolver 无法解析；若直接标记 unavailable，会把“评测器解析能力不足”误判为该臂质量差。为避免这一臂相关 adjudication bias，`eval.run_e4_pool_audit` 在正式采用裁判结果前增加受限 PDF 回填：仅对 `aclanthology.org` 与 `ceur-ws.org` 的既有候选 URL/ID 抓取 PDF，用本地 `pdftotext` 提取全文，证据包标记 `acl_pdf` / `ceur_pdf`。该 fallback 只服务于裁判侧证据获取，不改变被测系统的工具能力；证据 hash 变化会使旧 checkpoint 自动失效并重判。
