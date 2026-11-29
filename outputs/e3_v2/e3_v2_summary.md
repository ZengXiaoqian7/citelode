# E3 v2 Four-Arm Pooled Blind Full-Text Evaluation Summary (`Mean ± Std` across repeats)

## 1. Accuracy, Anti-Misattribution & Blind-Spot Discovery

| Arm | Strict Precision | Precision@5 | Misattribution Trap Rate | Pooled Recall | Strict F1 | Blind-Spot Valid / Repeat | Blind-Spot Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0` | 14.8% ± 10.7% | 16.7% ± 12.2% | 0.8% ± 1.4% | 14.5% ± 6.5% | 0.139 ± 0.088 | 1.33 ± 1.53 | 16.7% ± 16.7% |
| `b1` | 27.3% ± 16.7% | 29.3% ± 19.3% | 1.7% ± 1.5% | 39.9% ± 20.1% | 0.301 ± 0.169 | 2.33 ± 2.08 | 29.6% ± 28.0% |
| `ours_no_sec_weight` | 55.3% ± 6.5% | 61.1% ± 5.9% | 6.7% ± 3.6% | 74.0% ± 15.1% | 0.597 ± 0.095 | 4.67 ± 1.15 | 59.3% ± 16.0% |
| `ours_full` | 54.6% ± 4.9% | 55.4% ± 4.4% | 6.5% ± 2.0% | 72.1% ± 5.1% | 0.587 ± 0.010 | 4.67 ± 1.53 | 51.8% ± 17.0% |

## 2. Completion & Token Efficiency

| Arm | Completion (25t) | Avg Turns | Payload Tokens | API Conversation Tokens | API Tokens / Valid Paper |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `b0` | 45.8% ± 14.4% | 39.3 ± 7.8 | 243499 ± 46543 | 1169752 ± 86602 | 2371825 ± 2352523 |
| `b1` | 54.2% ± 31.5% | 31.6 ± 5.1 | 83125 ± 19625 | 1181578 ± 128629 | 870485 ± 564350 |
| `ours_no_sec_weight` | 95.8% ± 7.2% | 15.1 ± 1.0 | 30796 ± 1220 | 423828 ± 25773 | 108072 ± 15313 |
| `ours_full` | 95.8% ± 7.2% | 16.2 ± 0.8 | 35796 ± 1838 | 528410 ± 29892 | 136729 ± 5821 |

## 3. Paired Task-Level Ablation Deltas (Right minus Left, 2000-sample Bootstrap 95% CI)

| Ablation Step | Metric | Mean Delta | 95% CI | Tasks |
| :--- | :--- | ---: | :--- | ---: |
| `b0 -> b1` | `strict_precision` | +0.1257 | [+0.0517, +0.1942] | 8 |
| `b0 -> b1` | `precision_at_5` | +0.1264 | [+0.0417, +0.2139] | 8 |
| `b0 -> b1` | `misattribution_trap_rate` | +0.0085 | [-0.0220, +0.0417] | 8 |
| `b0 -> b1` | `pooled_recall` | +0.2542 | [+0.1351, +0.3917] | 8 |
| `b0 -> b1` | `strict_f1` | +0.1621 | [+0.0835, +0.2437] | 8 |
| `b0 -> b1` | `blind_spot_recall` | +0.1296 | [+0.0000, +0.2222] | 3 |
| `b1 -> ours_no_sec_weight` | `strict_precision` | +0.2794 | [+0.1508, +0.3933] | 8 |
| `b1 -> ours_no_sec_weight` | `precision_at_5` | +0.3181 | [+0.1757, +0.4521] | 8 |
| `b1 -> ours_no_sec_weight` | `misattribution_trap_rate` | +0.0497 | [-0.0111, +0.1009] | 8 |
| `b1 -> ours_no_sec_weight` | `pooled_recall` | +0.3409 | [+0.2178, +0.4528] | 8 |
| `b1 -> ours_no_sec_weight` | `strict_f1` | +0.2959 | [+0.1692, +0.4069] | 8 |
| `b1 -> ours_no_sec_weight` | `blind_spot_recall` | +0.2963 | [+0.1111, +0.4444] | 3 |
| `ours_no_sec_weight -> ours_full` | `strict_precision` | -0.0066 | [-0.0837, +0.0648] | 8 |
| `ours_no_sec_weight -> ours_full` | `precision_at_5` | -0.0569 | [-0.1403, +0.0271] | 8 |
| `ours_no_sec_weight -> ours_full` | `misattribution_trap_rate` | -0.0019 | [-0.0567, +0.0507] | 8 |
| `ours_no_sec_weight -> ours_full` | `pooled_recall` | -0.0184 | [-0.2024, +0.1285] | 8 |
| `ours_no_sec_weight -> ours_full` | `strict_f1` | -0.0099 | [-0.1135, +0.0784] | 8 |
| `ours_no_sec_weight -> ours_full` | `blind_spot_recall` | -0.0741 | [-0.6667, +0.3334] | 3 |
| `b1 -> ours_full` | `strict_precision` | +0.2728 | [+0.1356, +0.3959] | 8 |
| `b1 -> ours_full` | `precision_at_5` | +0.2611 | [+0.1188, +0.4021] | 8 |
| `b1 -> ours_full` | `misattribution_trap_rate` | +0.0478 | [-0.0194, +0.1316] | 8 |
| `b1 -> ours_full` | `pooled_recall` | +0.3225 | [+0.1324, +0.4679] | 8 |
| `b1 -> ours_full` | `strict_f1` | +0.2860 | [+0.1400, +0.4130] | 8 |
| `b1 -> ours_full` | `blind_spot_recall` | +0.2222 | [-0.3333, +0.5555] | 3 |
| `b0 -> ours_full` | `strict_precision` | +0.3985 | [+0.2417, +0.5324] | 8 |
| `b0 -> ours_full` | `precision_at_5` | +0.3875 | [+0.2375, +0.5146] | 8 |
| `b0 -> ours_full` | `misattribution_trap_rate` | +0.0563 | [-0.0125, +0.1420] | 8 |
| `b0 -> ours_full` | `pooled_recall` | +0.5767 | [+0.3797, +0.7521] | 8 |
| `b0 -> ours_full` | `strict_f1` | +0.4481 | [+0.2817, +0.5789] | 8 |
| `b0 -> ours_full` | `blind_spot_recall` | +0.3519 | [-0.1667, +0.7778] | 3 |
