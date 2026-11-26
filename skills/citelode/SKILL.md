---
name: citelode
description: Explore an unfamiliar research topic with low context cost using CiteLode MCP tools (search_and_cluster, expand_by_coupling, locate_evidence). Use when you need the core papers of a topic, papers that share foundations with known papers but do not cite them directly, or a quick check of whether specific conditions hold across several papers without reading them in full.
---

# CiteLode: literature exploration and condition checking

Three stateless tools. Every call is independent; you keep the exploration context.

| Tool | Call it when | Input |
|---|---|---|
| `search_and_cluster` | Starting on a topic | 1–4 short keyword queries (synonyms or sub-aspects) |
| `expand_by_coupling` | You have 2–3 good papers and want related work keyword search misses | `seeds`: paper IDs, DOIs, arXiv IDs or exact titles |
| `locate_evidence` | You need to know which papers satisfy specific conditions | `paper_ids` (≤ ~10) and short keyword `conditions` |

## Workflow

1. **Map the topic.** Run `search_and_cluster` with 2–4 complementary queries. Each paper appears once with its ID, title, year, citations and compact original-paper identifier. Read the cluster labels to see the sub-directions. Papers under "Unclustered but relevant" are often recent or niche; do not ignore them.
2. **Find same-foundation papers.** Pick 2–3 seeds from *different* clusters and call `expand_by_coupling`. Results are labelled:
   - **no direct citation link**: shares foundations with the seeds but neither cites nor is cited by them. This is the main value of the tool.
   - **direct neighbour**: cites or is cited by a seed.

   Each result lists the shared foundation titles; use them to judge whether the link is substantive. Use `relation_filter="coupling_only"` to see only non-adjacent papers. If the output says `More: ... offset=X`, call again with that offset and the same seeds.
3. **Locate quotes.** Call `locate_evidence` with your shortlist and atomic keyword conditions, e.g. `["training-free | no fine-tuning", "wall-clock speedup"]`. For each paper and condition it returns at most two nonredundant complete-sentence windows, preferring different top-level sections when the second scores at least 40% of the first. It preserves the complete backend heading path, e.g. `4 Experiments > 4.1 Baselines`.
   - `HIT`: lexical match in the stated text scope. Read the quote and path to decide whether it supports the condition, whether it is negated, and whether it describes this paper, a baseline, or a survey entry. The tool makes none of these judgments.
   - `FT_MISS`: no lexical match in available fulltext.
   - `ABS_MISS`: no lexical match in the abstract only.
   - `NO_TEXT`: no searchable text; conditions were not evaluated.
4. **Hand off deep reading.** For final candidates, cite paper IDs, quotes with section paths, and `paper_url`. Tools 1 and 2 also provide a compact `arxiv:...`, `doi:...` or URL so you can open a paper directly.

## Honesty rules

- Lexical matches are not scientific support. A baseline described in Experiments and a method listed in a survey remain about other work.
- Lexical misses are not proof of absence; report abstract-only, unavailable or truncated coverage explicitly.
- Truncation notes mean the upstream sources were incomplete; absence from results is not evidence of non-existence.
- Coupling ranking uses scores with no default coupling-only quota. Page grouping highlights relations; it does not imply group order is global score order.
