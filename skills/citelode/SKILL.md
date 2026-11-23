---
name: citelode
description: Low-overhead scholarly literature exploration, two-hop citation coupling expansion, and horizontal condition evidence verification using CiteLode stateless MCP tools (`search_and_cluster`, `expand_by_coupling`, `locate_evidence`). Use when discovering research papers, mapping technical lineages, finding non-obvious or recent zero-citation works, or checking experimental/methodological claims across candidate papers.
---

# CiteLode Stateless Literature Exploration & Verification Workflow

CiteLode provides three stateless MCP tools designed to map a research neighborhood and verify multi-condition claims without dumping full papers into context or passing stateful `graph_id` tokens:

1. `search_and_cluster(queries: list[str], top_n_per_cluster: int = 5)`
2. `expand_by_coupling(seeds: list[str], exclude_ids: list[str] = [], limit: int = 12, offset: int = 0)`
3. `locate_evidence(paper_ids: list[str], conditions: list[str])`

---

## Standard 4-Stage Orchestration Strategy

### Stage 1 — Multi-Query Retrieval & Lineage Mapping (`search_and_cluster`)
- Decompose the user's research question into **2 to 4 complementary search queries** covering terminology synonyms, sub-mechanisms, or alternative formulations (do not issue a single narrow keyword string when multiple aspects exist).
- Inspect **both** output channels:
  - **Top Direct Hits**: High-consensus candidates ranked by multi-query RRF so obvious targets are never buried inside clusters.
  - **Clustered Research Lineages**: Deterministic Louvain communities with `Lift Phrases`, `Centrality Anchor`, and `Query-Top Anchor` IDs (`[oa:...]`, `[s2:...]`, `[doris:...]`, `[arxiv:...]`).

### Stage 2 — Two-Hop Coupling & Multi-Seed PPR Expansion (`expand_by_coupling`)
- Select **2 to 3 diverse `seeds`** (combining top direct hits and distinct cluster anchors from Stage 1) to bridge across sub-communities and uncover recent or zero-citation papers (`s -> r* <- u`) that share niche foundations without citing each other yet.
- Pass already-inspected non-seed candidate IDs in `exclude_ids` so the output page surfaces **new** candidates (excluding an ID only filters the output list and never blocks graph random walks).
- If `remaining > 0` and top candidates warrant deeper recall, paginate with `offset=limit` using the same `seeds` and `exclude_ids` within the active session.
- Treat `Observation note:` / `Pagination/Truncation Note:` lines as honest scope boundaries: upstream citation APIs may cap union pages, so absence from a truncated neighborhood is not proof a paper does not exist.

### Stage 3 — Horizontal Condition Verification (`locate_evidence`)
- Batch your shortlisted candidate `paper_ids` (typically 4 to 10 papers combining direct hits, anchors, and coupled bridges) together with concise, atomic `conditions` (e.g., `["training-free without fine-tuning", "wall-clock decoding throughput"]`).
- Apply **strict three-state + availability interpretation** to every `(paper_id, condition)` entry:
  1. **`MATCH_FOUND`**: Inspect the 1–2 verbatim snippets, section title, `role=...`, and any `! CAUTION:` note.
     - **Anti-Misattribution Rule (`Related Work` vs Own Contribution)**: A lexical match inside `Related Work` (`role=related_work`) frequently describes a **prior baseline** rather than the candidate paper's own method or experiments. Likewise, check for explicit negation (`is not training-free`, `left to future work`). Only endorse a paper when its own contribution satisfies all required conditions.
  2. **`NO_MATCH_IN_FULLTEXT`**: Full text was searched without meeting lexical coverage; the concept may be absent or phrased with different terminology.
  3. **`ABSTRACT_ONLY_NO_MATCH`**: Full text was unavailable and **only the abstract** was checked. **Never** claim the paper lacks a condition solely from `ABSTRACT_ONLY_NO_MATCH`.
  4. **`UNAVAILABLE_PAPERS` (`TEXT_UNAVAILABLE` / `BACKEND_ERROR`)**: Listed separately at the bottom when neither full text nor abstract could be retrieved. Treat these papers as **unverified due to missing text**, never as negative evidence.

### Stage 4 — Single-Paper Deep Reading Handoff (`paper_url`)
- CiteLode intentionally omits a "read full paper / dump full section" MCP tool to prevent context bloat during multi-paper screening.
- Once Stage 3 narrows candidates to the verified winners, include their canonical IDs (`oa:...` / `arxiv:...` / `s2:...`), supporting evidence snippets, and `paper_url` links so the user (or downstream single-document reader) can inspect equations, proofs, or full tables directly.
