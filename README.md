<div align="center">

# CiteLode

**Lightweight literature discovery, bibliographic coupling, and section-aware quote localization for research & coding agents.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![CI](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengXiaoqian7/citelode/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0070f3.svg)](pyproject.toml)
[![MCP Stateless Suite](https://img.shields.io/badge/MCP-3_stateless_tools-171717.svg)](src/servers/ours_mcp.py)
[![Zero API Key Required](https://img.shields.io/badge/OpenAlex_%2B_arXiv-zero_key_required-7928ca.svg)](docs/live_backend.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

</div>

---

## Motivation

When using **Claude Code** or **Codex CLI** to survey a research topic, a standard `keyword search + 1-hop citations + fulltext/chunk retrieval` workflow runs into two practical limitations:

1. **Missing parallel work**: Keyword queries and direct citation links (`cites` / `cited_by`) cluster around well-known papers. Concurrent or cross-subtopic papers that build on the same underlying methods without citing each other directly are rarely surfaced by 1-hop expansion.
2. **High token cost and section misattribution**: Reading multiple full papers in context quickly consumes hundreds of thousands of tokens, while flat chunk retrieval drops section hierarchy — making it easy for an agent to confuse prior work described in `Preliminaries`, `Related Work`, or `Baselines` with a paper's own method.

| Dimension | Standard Search + Flat RAG | CiteLode (3 Stateless MCP Tools) |
| :--- | :--- | :--- |
| **Discovery** | Keyword search + 1-hop direct citations (clusters around high-cite neighbors, misses non-adjacent work) | `search_and_cluster` + `expand_by_coupling` (**Salton PPR**, surfaces `coupling_only` papers sharing foundations) |
| **Verification** | Full-paper reads (1M+ tokens) or pathless chunks (confuses `Baselines` / `Related Work` with own method) | `locate_evidence` (**full HTML section paths**, `-63.6%` ambiguity traps, `17.3×–21.9×` lower API cost per valid paper) |
| **Control** | Stateful pipelines or brittle heuristic verdicts inside the tool | **Stateless** (no `graph_id`); leaves semantic judgment and `paper_url` deep reading to the host LLM |

### Example: Why Section Paths Matter

CiteLode does not use brittle heuristics to judge whether a claim holds. Instead, it extracts the full heading ancestor path from `arXiv` / `ar5iv` HTML and returns verbatim sentence windows alongside their exact section location, leaving semantic judgment to the host model:

| Query: `Count-Sketch concentration bound with predictions` (`oa:W7133241065`) | Returned Snippet | Host Interpretation |
| :--- | :--- | :--- |
| **Flat BM25 (`B1`)** | `"These items predicted to be heavy-hitters are stored in a separate table which maintains their counts exactly..."` *(no section path)* | **Misattributed** — treats Hsu et al.'s prior learned sketch as this paper's own algorithm |
| **CiteLode (`locate_evidence`)** | **`(1 Introduction > 1.1 Preliminaries > Learning-Augmented Sketches [ 36 ])`** `"These items predicted to be heavy-hitters..."` + second match from **`(3 Main Results)`** | **Resolved** — identifies background exposition of `[36]` from the heading path (`-63.6%` ambiguity traps in blind audit) |

<p align="center">
  <img src="docs/assets/inspector_overview.png" alt="CiteLode Inspector — Multi-Arm Token Comparison, Bibliographic Coupling Graph, and Section-Aware Quote Matrix" width="100%" />
</p>
<p align="center">
  <sub><b>CiteLode Inspector</b>: 4-arm payload comparison, local citation and bibliographic coupling graph (purple diamonds denote <code>coupling_only</code> candidates with no direct citation link to seeds), and section-diversified quote matrix.</sub>
</p>

---

## Installation & Setup

> **Prerequisite**: Options 1 and 2 launch the MCP server via `uvx` (part of [uv](https://docs.astral.sh/uv/getting-started/installation/), e.g. `brew install uv`). Prefer no `uv`? Use the local `pip install -e .` flow below.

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
| **`locate_evidence`** | Complete-sentence Okapi BM25 + 4-shingle deduplication + `citelode-html-v2` HTML heading stack + cross-top-section diversity sampling | Returns $\le 2$ non-redundant sentence windows per `(paper, condition)` with 4-state coverage (`HIT` / `FT_MISS` / `ABS_MISS` / `NO_TEXT`) |

---

## Evaluation

Evaluations run over leak-free frozen SQLite snapshots (`SnapshotBackend`) and isolated cross-model blind audits. Full protocols, confidence intervals, and reproduction commands are documented in [`docs/experimental_results.md`](docs/experimental_results.md).

### 1. End-to-End Agentic Benchmark (`E3 v2`: 96 Isolated Claude Code Sessions)

8 three-condition tasks $\times$ 4 tool configurations $\times$ 3 repeats = **96 isolated Claude Code (`swe-2-max`) sessions** (25-turn limit, identical neutral system prompt across all arms), with all 104 pooled candidate pairs audited blind over full HTML text by an isolated **OpenAI Codex (`gpt-6.1-terra`)** judge:

| Arm | 25-Turn Completion | Macro Strict Precision | Non-Adjacent Blind-Spot Recall | API Tokens / Valid Paper |
| :--- | :--- | :--- | :--- | :--- |
| `B0` · Raw Search + Citations + Fulltext | `█████░░░░░` 45.8% | `███░░░░░░░` 14.8% | `███░░░░░░░` 16.7% | 2,371,825 (`1.0×`) |
| `B1` · Raw Search + Citations + Flat BM25 | `█████░░░░░` 54.2% | `█████░░░░░` 27.3% | `██████░░░░` 29.6% | 870,485 (`2.7× lower`) |
| `CiteLode` *(No Section Path)* | `██████████` **95.8%** | `██████████` **55.3%** | `██████████` **59.3%** | **108,072 (`21.9× lower`)** |
| **`CiteLode (Full)`** | `██████████` **95.8%** | `██████████` **54.6%** *(9.4× lower F1 σ)* | `█████████░` **51.9%** | **136,729 (`17.3× lower`)** |

> Enabling `citelode-html-v2` hierarchical section paths (`CiteLode Full` vs. `NoSecWeight`) reduces full-text misjudgments (`MISATTRIBUTION_TRAP + PARTIAL_ONLY`) by **16%** (`50 → 42`) and reduces cross-repeat `Strict F1` standard deviation by **9.4×** (`0.095 → 0.010`).

### 2. Component Ablations (`E1`, `E2 v2`, and Multi-Source Deduplication)

| Benchmark | Setup | Summary |
| :--- | :--- | :--- |
| **E1 · Reference Completion** | 20 target papers (2024–2026), **75,502-node** temporal snapshot, 2,000-sample paired bootstrap | **`20×`–`55×` non-adjacent recall** over 1-hop citations (`0.03% → 0.61%@20 / 1.67%@50`); Salton normalization + hub pruning improves `nDCG@20` by **`+81%`** |
| **E2 v2 · Quote Attribution** | **38 full-HTML papers** (6 surveys + 32 method papers), 152 shuffled rows, blind Codex judge | **`-63.6%` Context Ambiguity Trap Rate** (`14.47% → 5.26%`, 95% CI `[-17.1%, -1.3%]`); survey trap rate drops from **`30.0%` to `0.0%`** |
| **Multi-Source Deduplication** | 30 pools / 150 records with `v1/v2`, `Part I/II`, `Llama 2/3`, and cross-year title traps | **`100.0%` merge precision (`0` false merges)** at `86.7%` pair recall (`F1 = 0.9286`), compared with `55.6%–66.7%` false merges without version/identity guards |

---

## Trace & Subgraph Inspector (`citelode inspector`)

A local, zero-CDN web viewer for inspecting MCP tool traces, replaying citation/coupling graph growth step by step, or following live sessions:

```bash
citelode inspector --port 8765
# Open http://127.0.0.1:8765
```

- **Built-in Demo Traces**: includes matched 4-arm traces for `e3_q6` and `e3_q1` when opened without local logs.
- **Live Follow & Keyboard Navigation**: toggle `Live Follow` in the top bar to track active Claude Code / Codex calls, or step through calls with `←` / `→` and `Space`.

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — Architecture, 6-method `CorpusBackend` contract, and tool algorithms
- [`docs/decisions.md`](docs/decisions.md) — Architectural Decision Records (`D01`–`D10`)
- [`docs/live_backend.md`](docs/live_backend.md) — OpenAlex / arXiv / `citelode-html-v2` parsing, rate pacing, and caching rules
- [`docs/evaluation.md`](docs/evaluation.md) & [`docs/experimental_results.md`](docs/experimental_results.md) — Evaluation protocols and full experimental tables
- [`skills/citelode/SKILL.md`](skills/citelode/SKILL.md) & [`skills/README.md`](skills/README.md) — Skill definition and manual host configuration templates

---

## License

Released under the [MIT License](LICENSE).
