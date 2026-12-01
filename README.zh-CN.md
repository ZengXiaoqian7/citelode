<div align="center">

# CiteLode

**面向科研与编码 Agent 的轻量级文献探索、文献耦合扩图与原话章节定位 MCP 工具集。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![CI](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0070f3.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

</div>

<p align="center">
  <img src="docs/assets/hero/citelode-hero.zh-CN.svg" alt="CiteLode 在 Claude Code 中的真实录制会话：安装、检索分簇、耦合扩图与证据定位" width="880" />
</p>

---

## 设计背景

在 **Claude Code** 或 **Codex CLI** 中调研陌生方向的学术文献时，常见的「关键词检索 + 一跳引用 + 读取全文/切片」流程通常存在两个实际局限：

1. **容易遗漏平行工作**：关键词检索和一跳直接引用（`cites` / `cited_by`）往往集中在高被引论文周围。如果两篇同期或跨子方向的论文复用了相同的底层方法或理论基础，但彼此没有直接互引，仅靠一跳引用很难找到。
2. **全文上下文开销大，扁平切片易混淆归属**：一次读入多篇全文会迅速占用几十万到上百万 Token；而普通段落检索丢失了章节层级，Agent 容易把 `Preliminaries`、`Related Work` 或 `Baselines` 中介绍前人方案的句子误当成该论文自身的方法。

| 维度 | 常规检索 + 扁平切片 | CiteLode（三个无状态 MCP 工具） |
| :--- | :--- | :--- |
| **文献发现** | 关键词检索 + 一跳直接引用（集中在高引邻域，易漏无直接互引的平行工作） | `search_and_cluster` + `expand_by_coupling`（**度惩罚 Salton PPR**，主动标出共享基石的 `coupling_only` 候选） |
| **证据核验** | 读入多篇全文（百万级 Token）或无路径切片（易混淆 `Baselines` / `Related Work` 与本文方法） | `locate_evidence`（**完整 HTML 章节路径**，语境歧义陷阱率降低 `14.47` 个百分点（盲评），单篇有效论文 API Token 降低 `7.7×–9.6×`） |
| **控制边界** | 有状态会话管线或在工具内用脆弱启发式裁定“是否支持” | **完全无状态**（无 `graph_id`），语义归属裁决与 `paper_url` 单篇精读交还宿主大模型 |

### 示例：保留章节路径如何减少误归因

CiteLode 不在工具内部用启发式规则替大模型裁定“是否支持”，而是从 `arXiv` / `ar5iv` HTML 中提取完整的章节祖先路径，把原话与所在小节一并交给宿主模型判断：

| 查询条件：`Count-Sketch concentration bound with predictions`（`oa:W7133241065`） | 返回的原话片段 | 宿主模型判断 |
| :--- | :--- | :--- |
| **扁平 BM25（`B1`）** | `"These items predicted to be heavy-hitters are stored in a separate table which maintains their counts exactly..."` *（无章节路径）* | **误归因**——将文中复述 Hsu et al. 的已有学习型 Sketch 当成了本文提出的算法 |
| **CiteLode（`locate_evidence`）** | **`(1 Introduction > 1.1 Preliminaries > Learning-Augmented Sketches [ 36 ])`** `"These items predicted to be heavy-hitters..."` + 第二条命中 **`(3 Main Results)`** | **准确区分**——从标题路径看出该段是对文献 `[36]` 的预备知识介绍（盲评中陷阱率降低 **14.47 个百分点**） |

---

## 安装与接入

> **前置依赖**：方式一与方式二均通过 `uvx` 启动 MCP 服务，需预先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)（如 `brew install uv`）；如不使用 `uv`，可展开下方折叠栏按标准 `venv + pip` 本地安装。**无需任何 API 密钥**——OpenAlex 与 arXiv 均为免密钥接口（可选 OpenAlex 密钥仅用于提高配额）。

### 方式一：Claude Code 插件安装

在 Claude Code（`>= 2.1.275`）中直接运行以下命令，即可安装 MCP 服务与 `/citelode` 技能：

```text
/plugin install citelode --marketplace ZengXiaoqian7/citelode
```

*（旧版 Claude Code 可依次运行 `/plugin marketplace add ZengXiaoqian7/citelode` 与 `/plugin install citelode`。）*

### 方式二：`uvx` 命令行配置（支持 Claude Code 与 Codex CLI）

无需克隆仓库，`citelode setup` 会写入持久的 `uvx` 启动配置并安装 `/citelode`（`$citelode`）技能文件：

```bash
# 同时配置 Claude Code 与 OpenAI Codex CLI
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup all
```

也可单独指定目标宿主：

```bash
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup claude
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup codex
```

### 基本用法

在 **Claude Code** 中输入 `/citelode`，或在 **Codex CLI** 中输入 `$citelode`（也可在普通对话中直接提问）：

```text
/citelode 无需外部草稿模型且分布无损的 LLaMA 投机解码方法（包含实测墙钟加速比）
```

```text
$citelode arxiv:2306.14048 arxiv:2410.16179 查找共享基础方法但无直接引用的免训练 KV Cache 压缩论文
```

<details>
<summary><b>可选配置：提升 OpenAlex 配额与本地开发安装</b></summary>

- **配置 OpenAlex 礼貌池邮箱**：
  ```bash
  uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup all --mailto "you@university.edu"
  ```
- **更高日配额与深层游标分页**：在终端环境中设置 `OPENALEX_API_KEY`。CiteLode 仅在运行时从进程环境读取该变量，不会将其写入配置文件、SQLite 缓存或轨迹日志。
- **源码可编辑安装与自检**：
  ```bash
  git clone https://github.com/ZengXiaoqian7/citelode.git && cd citelode
  python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
  .venv/bin/citelode doctor --live
  ```
- **默认缓存目录**：通过 `uvx` / `pipx` 独立运行时，SQLite 缓存与 JSONL 调用日志默认保存在 `~/.cache/citelode/`（遵循 `XDG_CACHE_HOME`）。

</details>

---

## 工具说明

三个 MCP 工具均为无状态接口，不需要维护会话级 `graph_id`；当某篇候选论文需要深入阅读全文时，宿主可直接访问工具返回的 `paper_url`（`arxiv:...` / `doi:...`）：

| 工具 | 核心方法 | 输出组织与上下文控制 |
| :--- | :--- | :--- |
| **`search_and_cluster`** | 多查询 RRF 融合 → 64 维 MinHash-LSH + 版本/分卷/作者年份身份复核去重 → 混合图固定种子 Louvain 分簇与 Lift 短语提取 | 每篇合并后的论文仅输出一次；给出各簇的**中心性锚点**与**查询相关锚点**，并保留未分簇的相关预印本 |
| **`expand_by_coupling`** | 逐基石独立施引查询 → 度惩罚（$1/\ln(e+d)$）、Hub 剪枝与 Salton 余弦归一化的引文+文献耦合图 → 逐种子 PPR 与 $\ell_{1/2}$ 聚合 | 区分**与种子无直接引用关系（`coupling_only`）**的候选与直接邻居，列出共享参考文献标题，支持进程内快照翻页 |
| **`locate_evidence`** | 完整句窗口 Okapi BM25 + 4-shingle 去重 + `citelode-html-v2` 完整 HTML 章节标题栈（E2 v3 后已删除跨节多样性取样） | 每对 `(论文, 原子条件)` 返回至多 2 段非冗余原话及四态状态标记（`HIT` / `FT_MISS` / `ABS_MISS` / `NO_TEXT`） |

---

## 评测结果

各项评测基于防时间穿越与目标隔离的只读冻结快照（`SnapshotBackend`）以及跨模型盲审完成。详细实验设置、置信区间与复现命令见 [`docs/experimental_results.md`](docs/experimental_results.md)。

### 1. 产品级自然任务端到端评测（`E4`：16 道新鲜任务 × 2 臂）

16 道预注册 LitSearch naturalistic lookup 任务 × 2 种产品配置 × 1 次重复 = **32 次自由预算 Claude Code 会话**。`bare_agent` 仅使用宿主原生联网搜索/抓取；`ours_full` 额外挂载完整 CiteLode MCP 插件与产品 Skill。131 个池化 task–paper 候选由隔离 Codex（`gpt-6.1-terra`）在可获得全文时按全文盲审：

| 实验组 | 严格精确率 | 相对池化召回 | 单任务 verified yield | 单篇有效文献成本 |
| :--- | :--- | :--- | :--- | :--- |
| `bare_agent` | **0.804** | 0.695 | 2.94 | $0.1435 |
| `ours_full` | 0.708 | **0.865** | **4.06** | **$0.0866** |

> **当前的诚实解释：**E4 **不支持**“插件提高 precision”的说法（`Δ = −0.096`，sign-flip `p = 0.153`）。稳定收益在覆盖侧：verified yield `+1.125`、relative pooled recall `+0.170` 在族内 Holm 校正后仍显著。现阶段是 single repeat、单一 Codex 裁判且尚未人工校准的结果；完整表与限制见 [`docs/experimental_results.md`](docs/experimental_results.md)。

### 2. 探索性端到端评测（`E3 v2`：96 次独立 Claude Code 会话 × 跨模型全文盲审）

8 道三条件交集任务 $\times$ 4 组工具配置 $\times$ 3 次重复 = **96 次独立 Claude Code（`swe-2-max`）会话**（上限 25 轮，四组使用相同的中性系统提示词），104 个推荐候选并集由无工具隔离的 **OpenAI Codex（`gpt-6.1-terra`）** 对照完整 HTML 全文盲审：

| 实验组 | 25 轮完结率 | 宏平均严格精确率 (`Strict Precision`) | 非直连盲区召回率 (`Blind-Spot Recall`) | 单篇有效论文消耗 API Token |
| :--- | :--- | :--- | :--- | :--- |
| `B0` · 原始检索 + 引用 + 整篇全文 | `█████░░░░░` 45.8% | `██░░░░░░░░` 24.5% | `██░░░░░░░░` 24.3% | 937,994 (`1.0×`) |
| `B1` · 原始检索 + 引用 + 扁平 BM25 | `█████░░░░░` 54.2% | `███░░░░░░░` 32.5% | `██░░░░░░░░` 23.7% | 699,211 (`降低 1.3×`) |
| `CiteLode` *（关闭章节路径）* | `██████████` **95.8%** | `██████░░░░` **59.8%** | `████░░░░░░` **41.9%** | **98,097 (`降低 9.6×`)** |
| **`CiteLode (Full)`** | `██████████` **95.8%** | `██████░░░░` **60.7%** | `█████░░░░░` **46.3%** | **121,959 (`降低 7.7×`)** |

> 以上为探索性池化裁判结果而非确证证据：仅 8 道人工任务，任务级有效样本量很小；完成率/饥饿会话本身参与了精度差；`ours_full` 相对 `ours_no_sec_weight` 的端到端增益不显著。

### 3. 模块消融与去重测试（`E1`、`E2 v2` 与多源异构去重）

| 评测项 | 实验设置 | 主要结果 |
| :--- | :--- | :--- |
| **E1 · 参考文献补全** | 20 篇 2024–2026 目标论文，**75,502 节点**时间切片快照，2,000 次配对 Bootstrap | 非直连召回率相比一跳直接引用提升 **`20×`～`55×`**（`0.03% → 0.61%@20 / 1.67%@50`）；Salton 归一化 + Hub 剪枝使 `nDCG@20` 提升 **`+81%`** |
| **E2 v3 · 原话归属盲评** | **38 篇完整 HTML 论文**，每臂 76 个冻结单元，双独立盲审裁判 | 章节路径标签使陷阱率降低 **14.47 个百分点**（`26.32% → 11.84%`，95% CI `[-25.00%, -5.26%]`）；已删除的跨节多样性机制无可见收益 |
| **多源异构去重** | 30 组检索池 / 150 条记录，包含 `v1/v2`、`Part I/II`、`Llama 2/3` 及同名跨年样本 | **`100.0%` 合并精确率（`0` 误合并）**，成对召回率 `86.7%`（`F1 = 0.9286`）；无版本/身份守卫时误合并率为 `55.6%–66.7%` |

---

## 本地轨迹与子图查看器（`citelode inspector`）

零外部依赖的本地网页查看器，可按步回放引文与文献耦合子图生长过程，或在终端运行时实时跟踪新增调用：

<p align="center">
  <img src="docs/assets/inspector_overview.png" alt="CiteLode Inspector 界面：同题四臂 Token 对比、引文与文献耦合子图及带章节路径的原话矩阵" width="100%" />
</p>
<p align="center">
  <sub><b>CiteLode Inspector</b>：同题四臂净荷对比、局部引文与两跳文献耦合子图（紫色菱形表示与种子无直接引用的 <code>coupling_only</code> 候选节点），以及带完整 HTML 章节路径的原话矩阵。</sub>
</p>

```bash
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode inspector --port 8765
# 浏览器访问 http://127.0.0.1:8765
```

- **内置演示轨迹**：无本地日志时默认加载 `e3_q6` 与 `e3_q1` 的四臂对比轨迹。
- **实时跟随与键盘切换**：开启顶栏 `实时跟随` 可自动同步终端内最新的 Claude Code / Codex 工具调用，支持 `←` / `→` 切换步骤、`Space` 播放或暂停回放。

---

## 文档目录

- [`docs/architecture.md`](docs/architecture.md) — 分层架构、`CorpusBackend` 六方法同步契约与算法说明
- [`docs/decisions.md`](docs/decisions.md) — 架构设计决策记录（`D01`–`D14`）
- [`docs/live_backend.md`](docs/live_backend.md) — OpenAlex / arXiv / `citelode-html-v2` 解析、限速与缓存规则
- [`docs/evaluation.md`](docs/evaluation.md) & [`docs/experimental_results.md`](docs/experimental_results.md) — 评测协议与完整实验数据
- [`skills/citelode/SKILL.md`](skills/citelode/SKILL.md) & [`skills/README.md`](skills/README.md) — 宿主技能说明与手动配置模板

---

## 开源协议

本项目采用 [MIT License](LICENSE) 开源协议。
