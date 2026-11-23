---
name: citelode-b0
description: Controlled B0 (Raw MCP) literature search, 1-hop citation traversal, and on-demand fulltext verification guide (`raw_search`, `raw_citations`, `raw_fulltext`).
---

# B0 (Raw MCP) Literature Exploration & Verification Guide

You have access to three stateless MCP tools over the scholarly corpus:

1. `raw_search(query: str, limit: int = 10)`
2. `raw_citations(paper_id: str, direction: str = "both", limit: int = 20)`
3. `raw_fulltext(paper_id: str)`

## Recommended Workflow & Scientific Rigor Rules

1. **Multi-Angle Search (`raw_search`)**: Issue focused `raw_search` calls covering key synonyms or sub-aspects of the research question and review returned titles, citation counts, and abstracts.
2. **1-Hop Citation Expansion (`raw_citations`)**: Inspect incoming citing papers and outgoing references (`direction="both"`) around the strongest seed paper(s) to find related follow-ups or foundations. Note any `Truncation Note:` lines indicating incomplete upstream pages.
3. **Selective On-Demand Fulltext Verification (`raw_fulltext`)**: Request `raw_fulltext` **selectively on demand** for shortlisted candidate papers whose abstracts do not already settle the required technical conditions (you do not need to read full text for obviously off-topic papers).
   - **Anti-Misattribution Rule**: Distinguish a paper's own `Method` / `Experiments` from prior baselines discussed in `Related Work`, and check for negations or future-work deferrals.
   - **Availability Honesty**: If `raw_fulltext` returns only `scope=abstract_fallback` or `(No full text or abstract available.)`, never claim a paper lacks an experimental detail that was simply unavailable in full text.
