<div align="center">

# CiteLode

**Lightweight literature discovery, bibliographic coupling, and section-aware quote localization for research & coding agents.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![CI](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0070f3.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

</div>

<p align="center">
  <img src="docs/assets/hero/citelode-hero.svg" alt="CiteLode in Claude Code: install, search_and_cluster, expand_by_coupling and locate_evidence — condensed from one real recorded session" width="880" />
</p>

---

## Motivation

When using **Claude Code** or **Codex CLI** to survey a research topic, a standard `keyword search + 1-hop citations + fulltext/chunk retrieval` workflow runs into two practical limitations:

1. **Missing parallel work**: Keyword queries and direct citation links (`cites` / `cited_by`) cluster around well-known papers. Concurrent or cross-subtopic papers that build on the same underlying methods without citing each other directly are rarely surfaced by 1-hop expansion.
2. **High token cost and section misattribution**: Reading multiple full papers in context quickly consumes hundreds of thousands of tokens, while flat chunk retrieval drops section hierarchy — making it easy for an agent to confuse prior work described in `Preliminaries`, `Related Work`, or `Baselines` with a paper's own method.

| Dimension | Standard Search + Flat RAG | CiteLode (3 Stateless MCP Tools) |
| :--- | :--- | :--- |
| **Discovery** | Keyword search + 1-hop direct citations (clusters around high-cite neighbors, misses non-adjacent work) | `search_and_cluster` + `expand_by_coupling` (**Salton PPR**, surfaces `coupling_only` papers sharing foundations) |
| **Verification** | Full-paper reads (1M+ tokens) or pathless chunks (confuses `Baselines` / `Related Work` with own method) | `locate_evidence` (**full HTML section paths**, `−14.47 pp` ambiguity-trap rate in blind audit, `7.7×–9.6×` lower API cost per valid paper) |
| **Control** | Stateful pipelines or brittle heuristic verdicts inside the tool | **Stateless** (no `graph_id`); leaves semantic judgment and `paper_url` deep reading to the host LLM |

### Example: Why Section Paths Matter

CiteLode does not use brittle heuristics to judge whether a claim holds. Instead, it extracts the full heading ancestor path from `arXiv` / `ar5iv` HTML and returns verbatim sentence windows alongside their exact section location, leaving semantic judgment to the host model:

| Query: `Count-Sketch concentration bound with predictions` (`oa:W7133241065`) | Returned Snippet | Host Interpretation |
| :--- | :--- | :--- |
| **Flat BM25 (`B1`)** | `"These items predicted to be heavy-hitters are stored in a separate table which maintains their counts exactly..."` *(no section path)* | **Misattributed** — treats Hsu et al.'s prior learned sketch as this paper's own algorithm |
| **CiteLode (`locate_evidence`)** | **`(1 Introduction > 1.1 Preliminaries > Learning-Augmented Sketches [ 36 ])`** `"These items predicted to be heavy-hitters..."` + second match from **`(3 Main Results)`** | **Resolved** — identifies background exposition of `[36]` from the heading path (`−14.47 pp` trap rate in blind audit) |

---

## Installation & Setup

> **Prerequisite**: Options 1 and 2 launch the MCP server via `uvx`. No API keys are required — OpenAlex and arXiv are keyless (an optional OpenAlex key only raises quota) (part of [uv](https://docs.astral.sh/uv/getting-started/installation/), e.g. `brew install uv`). Prefer no `uv`? Use the local `pip install -e .` flow below.

### Option 1 — Claude Code Plugin

In Claude Code (`>= 2.1.275`), install both the MCP server and the `/citelode` skill directly from GitHub:

```text
/plugin install citelode --marketplace ZengXiaoqian7/citelode
```

*(On earlier Claude Code versions, run `/plugin marketplace add ZengXiaoqian7/citelode` and then `/plugin install citelode`.)*

### Option 2 — `uvx` Setup (Claude Code & Codex CLI)

Without cloning the repository, `citelode setup` writes a persistent `uvx` MCP entry and installs the `/citelode` (`$citelode`) skill:

```bash
# Configure both Claude Code and OpenAI Codex CLI
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup all
```

Or configure a single host:

```bash
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup claude
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup codex
```

### Usage

Invoke `/citelode` in **Claude Code** or `$citelode` in **Codex CLI** (or ask naturally in chat):

```text
/citelode lossless draftless speculative decoding on LLaMA with wall-clock speedups
```

```text
$citelode arxiv:2306.14048 arxiv:2410.16179 — find parallel training-free KV cache eviction papers
```

<details>
<summary><b>Optional: Higher OpenAlex Rate Limits &amp; Local Development Install</b></summary>

- **OpenAlex Polite Pool**:
  ```bash
  uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode setup all --mailto "you@university.edu"
  ```
- **API Key for Higher Quota & Deep Cursor Paging**: export `OPENALEX_API_KEY` in your shell environment. CiteLode reads it from the process environment at runtime and never writes secrets into config files, SQLite caches, or logs.
- **Editable Source Install & Diagnostics**:
  ```bash
  git clone https://github.com/ZengXiaoqian7/citelode.git && cd citelode
  python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
  .venv/bin/citelode doctor --live
  ```
- **Default Cache Location**: standalone runs (`uvx` / `pipx`) store the SQLite cache and JSONL traces under `~/.cache/citelode/` (`$XDG_CACHE_HOME/citelode`).

</details>

---

## Tools

All three MCP tools are stateless (no session `graph_id` to manage). When a candidate paper warrants full reading, CiteLode returns its `paper_url` (`arxiv:...` / `doi:...`) so the host agent can inspect it directly.

| Tool | Method | Output & Context Control |
| :--- | :--- | :--- |
| **`search_and_cluster`** | Multi-query RRF fusion → 64-dim MinHash-LSH + version/part/author-verified deduplication → hybrid citation-lexical Louvain clustering & Lift phrase extraction | Lists each canonical work once, highlights **Centrality + Query-Top anchors** per cluster, and keeps unclustered relevant preprints |
| **`expand_by_coupling`** | Per-foundation citing lookup → degree-penalized ($1/\ln(e+d)$), hub-pruned, Salton-normalized citation + bibliographic coupling graph → seed-wise PPR with $\ell_{1/2}$ aggregation | Separates **`no direct citation link` (`coupling_only`)** candidates from direct neighbors, lists shared foundation titles, and supports in-memory `offset` paging |
| **`locate_evidence`** | Complete-sentence Okapi BM25 + 4-shingle deduplication + `citelode-html-v2` HTML heading stack | Returns $\le 2$ non-redundant sentence windows per `(paper, condition)` with 4-state coverage (`HIT` / `FT_MISS` / `ABS_MISS` / `NO_TEXT`) |

---

## Evaluation

Evaluations run over leak-free frozen SQLite snapshots (`SnapshotBackend`) and isolated cross-model blind audits. Full protocols, confidence intervals, and reproduction commands are documented in [`docs/experimental_results.md`](docs/experimental_results.md).

### 1. Product-Level Naturalistic Benchmark (`E4`: 16 Fresh Tasks × 2 Arms)

16 preregistered LitSearch naturalistic lookup tasks × 2 product configurations × 1 repeat = **32 unbounded-budget Claude Code sessions**. `bare_agent` uses only native web search/fetch; `ours_full` adds the complete CiteLode MCP plugin and product skill. All 131 pooled task–paper candidates were adjudicated blind by isolated Codex (`gpt-6.1-terra`) using full text when available:

| Arm | Strict Precision | Relative Pooled Recall | Verified Yield / Task | Cost / Valid Paper |
| :--- | :--- | :--- | :--- | :--- |
| `bare_agent` | **0.804** | 0.695 | 2.94 | $0.1435 |
| `ours_full` | 0.708 | **0.865** | **4.06** | **$0.0866** |

> **Current honest reading:** E4 does **not** support a precision improvement claim (`Δ = −0.096`, sign-flip `p = 0.153`). The robust benefit is coverage: verified yield `+1.125` and relative pooled recall `+0.170` remain significant after within-family Holm correction. These are single-repeat, single-Codex-judge results pending human calibration; see [`docs/experimental_results.md`](docs/experimental_results.md).

### 2. Exploratory End-to-End Benchmark (`E3 v2`: 96 Isolated Claude Code Sessions)

8 three-condition tasks $\times$ 4 tool configurations $\times$ 3 repeats = **96 isolated Claude Code (`swe-2-max`) sessions** (25-turn limit, identical neutral system prompt across all arms), with all 104 pooled candidate pairs audited blind over full HTML text by an isolated **OpenAI Codex (`gpt-6.1-terra`)** judge:

| Arm | 25-Turn Completion | Macro Strict Precision | Non-Adjacent Blind-Spot Recall | API Tokens / Valid Paper |
| :--- | :--- | :--- | :--- | :--- |
| `B0` · Raw Search + Citations + Fulltext | `█████░░░░░` 45.8% | `██░░░░░░░░` 24.5% | `██░░░░░░░░` 24.3% | 937,994 (`1.0×`) |
| `B1` · Raw Search + Citations + Flat BM25 | `█████░░░░░` 54.2% | `███░░░░░░░` 32.5% | `██░░░░░░░░` 23.7% | 699,211 (`1.3× lower`) |
| `CiteLode` *(No Section Path)* | `██████████` **95.8%** | `██████░░░░` **59.8%** | `████░░░░░░` **41.9%** | **98,097 (`9.6× lower`)** |
| **`CiteLode (Full)`** | `██████████` **95.8%** | `██████░░░░` **60.7%** | `█████░░░░░` **46.3%** | **121,959 (`7.7× lower`)** |

> These are exploratory pooled-judge results, not confirmatory evidence: only 8 synthetic tasks, task-level effective sample sizes are small, completion/starvation is part of the precision contrast, and `ours_full` vs. `ours_no_sec_weight` is not statistically significant end-to-end.

### 3. Component Ablations (`E1`, `E2 v2`, and Multi-Source Deduplication)

| Benchmark | Setup | Summary |
| :--- | :--- | :--- |
| **E1 · Reference Completion** | 20 target papers (2024–2026), **75,502-node** temporal snapshot, 2,000-sample paired bootstrap | **`20×`–`55×` non-adjacent recall** over 1-hop citations (`0.03% → 0.61%@20 / 1.67%@50`); Salton normalization + hub pruning improves `nDCG@20` by **`+81%`** |
| **E2 v3 · Quote Attribution** | **38 full-HTML papers**, 76 frozen units per arm, dual independent blind judges | Section-path labels reduce trap rate by **14.47 percentage points** (`26.32% → 11.84%`, 95% CI `[-25.00%, -5.26%]`); the retired cross-section diversity mechanism had no measurable benefit |
| **Multi-Source Deduplication** | 30 pools / 150 records with `v1/v2`, `Part I/II`, `Llama 2/3`, and cross-year title traps | **`100.0%` merge precision (`0` false merges)** at `86.7%` pair recall (`F1 = 0.9286`), compared with `55.6%–66.7%` false merges without version/identity guards |

---

## Trace & Subgraph Inspector (`citelode inspector`)

A local, zero-CDN web viewer for inspecting MCP tool traces, replaying citation/coupling graph growth step by step, or following live sessions:

<p align="center">
  <img src="docs/assets/inspector_overview.png" alt="CiteLode Inspector — Multi-Arm Token Comparison, Bibliographic Coupling Graph, and Section-Aware Quote Matrix" width="100%" />
</p>
<p align="center">
  <sub><b>CiteLode Inspector</b>: 4-arm payload comparison, local citation and bibliographic coupling graph (purple diamonds denote <code>coupling_only</code> candidates with no direct citation link to seeds), and section-labeled quote matrix.</sub>
</p>

```bash
uvx --from git+https://github.com/ZengXiaoqian7/citelode citelode inspector --port 8765
# Open http://127.0.0.1:8765
```

- **Built-in Demo Traces**: includes matched 4-arm traces for `e3_q6` and `e3_q1` when opened without local logs.
- **Live Follow & Keyboard Navigation**: toggle `Live Follow` in the top bar to track active Claude Code / Codex calls, or step through calls with `←` / `→` and `Space`.

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — Architecture, 6-method `CorpusBackend` contract, and tool algorithms
- [`docs/decisions.md`](docs/decisions.md) — Architectural Decision Records (`D01`–`D14`)
- [`docs/live_backend.md`](docs/live_backend.md) — OpenAlex / arXiv / `citelode-html-v2` parsing, rate pacing, and caching rules
- [`docs/evaluation.md`](docs/evaluation.md) & [`docs/experimental_results.md`](docs/experimental_results.md) — Evaluation protocols and full experimental tables
- [`skills/citelode/SKILL.md`](skills/citelode/SKILL.md) & [`skills/README.md`](skills/README.md) — Skill definition and manual host configuration templates

---

## License

Released under the [MIT License](LICENSE).
