# E4 paired joint statistics

Contrast: `ours_full - bare_agent`; negative efficiency deltas favor ours_full.

## quality

| metric | bare | ours | Δ mean | CI95 | signflip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| primary strict precision | 0.8039 | 0.7083 | -0.0957 | [-0.2160, 0.0190] | 0.1533 | 0.4600 |
| precision@5 | 0.8604 | 0.8104 | -0.0500 | [-0.1438, 0.0396] | 0.3906 | 0.7812 |
| trap rate | 0.0356 | 0.0380 | 0.0024 | [-0.0620, 0.0686] | 0.9375 | 0.9375 |

## coverage

| metric | bare | ours | Δ mean | CI95 | signflip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| verified yield | 2.9375 | 4.0625 | 1.1250 | [0.3750, 2.0000] | 0.0273 | 0.0352 |
| relative pooled recall | 0.6950 | 0.8653 | 0.1703 | [0.0601, 0.2871] | 0.0176 | 0.0352 |
| recommended count | 4.2500 | 6.5000 | 2.2500 | [1.0000, 3.6250] | 0.0073 | 0.0220 |

## efficiency

| metric | bare | ours | Δ mean | CI95 | signflip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| elapsed ms | 157990.6781 | 132410.3813 | -25580.2969 | [-153568.4969, 51332.7481] | 0.9936 | 1.0000 |
| API cost USD | 0.4214 | 0.3517 | -0.0698 | [-0.1650, 0.0250] | 0.1835 | 0.7339 |
| API total tokens | 94518.9375 | 115778.1250 | 21259.1875 | [-34347.8750, 87448.5000] | 0.5850 | 1.0000 |
| tool calls | 8.0625 | 6.3750 | -1.6875 | [-4.4375, 1.1250] | 0.2782 | 0.8346 |

## Micro efficiency

| arm | valid/recs | micro precision | cost/valid | minutes/valid |
|---|---:|---:|---:|---:|
| bare_agent | 47/68 | 0.6912 | $0.1435 | 0.896 |
| ours_full | 65/104 | 0.6250 | $0.0866 | 0.543 |

Caveats: single repeat per task; inference is task-level only; relative pooled recall is not absolute corpus recall; Codex judgments require human calibration before strong confirmatory claims.
