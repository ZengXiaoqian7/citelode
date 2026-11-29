# CiteLode Deduplication Evaluation (`mode=stress`)

| Variant | LSH Pair Recall | Merge Decision Precision | Pairwise Precision | Pairwise Recall | False Merge Rate (per decision) | Impure Entity Clusters | Dup Elimination | Over-merged Records | Synthetic IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_lsh_union` | 100.0% | 33.3% | 31.2% | 100.0% | 66.7% | 41.7% | 100.0% | 48 | 0 |
| `lsh_plus_4shingle_no_guard` | 100.0% | 44.4% | 44.4% | 80.0% | 55.6% | 31.2% | 80.0% | 30 | 0 |
| `citelode_full_verified` | 100.0% | 100.0% | 100.0% | 86.7% | 0.0% | 0.0% | 86.7% | 0 | 0 |

- Pairwise precision/recall are computed on the transitive closure of merges (record pairs placed in the same entity vs. ground-truth same-work pairs).
- Dup Elimination = redundant copies collapsed into a sibling of the same work / all redundant copies (bounded in [0, 1]); over-merging is reported separately.
