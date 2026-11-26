---
name: citelode-b1
description: Controlled B1 (plain BM25 snippets) literature search, 1-hop citation traversal, and horizontal BM25 snippet verification guide (`raw_search`, `raw_citations`, `plain_bm25`).
---

# B1 (Plain BM25 Snippets) Literature Exploration & Verification Guide

You have access to three stateless MCP tools over the scholarly corpus:

1. `raw_search(query: str, limit: int = 10)`
2. `raw_citations(paper_id: str, direction: str = "both", limit: int = 20)`
3. `plain_bm25(paper_ids: list[str], conditions: list[str])`

## Recommended Workflow & Scientific Rigor Rules

1. **Multi-Angle Search (`raw_search`)**: Issue focused `raw_search` calls covering key synonyms or sub-aspects of the research question and review returned titles, citation counts, and abstracts.
2. **1-Hop Citation Expansion (`raw_citations`)**: Inspect incoming citing papers and outgoing references (`direction="both"`) around the strongest seed paper(s) to find related works. Note any `Truncation Note:` lines indicating incomplete upstream pages.
3. **Horizontal Condition Verification (`plain_bm25`)**: Batch shortlisted candidate `paper_ids` and concise atomic `conditions` into `plain_bm25` to retrieve 1–2 top BM25 complete-sentence quotes per `(paper_id, condition)`, without heading paths or cross-section diversity. Lexical retrieval and deduplication match Ours. Interpret subject and negation yourself:
   - **`HIT`**: Verify that the matched snippet describes the paper's **own method or experiments** rather than prior baselines cited in `Related Work`, and check for explicit negations (`not training-free`, `future work`).
   - **`FT_MISS`**: Full text was searched without meeting lexical coverage; phrasing differences may exist.
   - **`ABS_MISS`**: Only the abstract was available — **never** conclude the full paper lacks the condition.
   - **`NO_TEXT`**: Zero searchable text was retrieved — treat as unverified rather than negative evidence, and surface `paper_url` for direct inspection.
