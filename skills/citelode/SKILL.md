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

1. **Map the topic.** Run `search_and_cluster` with 2–4 complementary queries. Each paper appears once as `[paper_id] Title (year, cited by K)`. Read the cluster labels to see the sub-directions. Papers under "Unclustered but relevant" are often recent or niche; do not ignore them.
2. **Find same-foundation papers.** Pick 2–3 seeds from *different* clusters and call `expand_by_coupling`. Results are labelled:
   - **no direct citation link**: shares foundations with the seeds but neither cites nor is cited by them. This is the main value of the tool.
   - **direct neighbour**: cites or is cited by a seed.

   Each result lists the shared foundation titles; use them to judge whether the link is substantive. Use `relation_filter="coupling_only"` to see only non-adjacent papers. If the output says `More: ... offset=X`, call again with that offset and the same seeds.
3. **Check conditions.** Call `locate_evidence` with your shortlist and atomic conditions, e.g. `["training-free | no fine-tuning", "wall-clock speedup"]`. Conditions are labelled C1, C2, ... in the order given. Read the matrix:
   - `✓` matched in the paper's own sections (method, experiments, results). Still lexical evidence, so read the quote.
   - `⚠` only mentioned in Related Work / Introduction. Usually describes *prior* work: **do not attribute it to this paper**.
   - `✗` matched but negated (e.g. "is not training-free").
   - `?` matched in a section whose role is unclear. Read the quote before counting it.
   - `·` no lexical match. Wording may differ, so this is not proof of absence. If only the abstract was available, say so.
   - `∅` no text available. The paper is unverified, not negative.
4. **Hand off deep reading.** For final candidates, cite the paper IDs, the supporting quotes with their section paths, and `paper_url` for the user or your own reader.

## Honesty rules

- Never claim a paper lacks a property because of `·` on abstract-only text or `∅`.
- Never present a `⚠` quote as the paper's own contribution.
- Truncation notes mean the upstream sources were incomplete; absence from results is not evidence of non-existence.
