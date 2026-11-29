# E3 v2 Four-Arm Pooled Blind Full-Text Evaluation Summary (`Mean ± Std` across repeats)

## 1. Accuracy, Anti-Misattribution & Blind-Spot Discovery

| Arm | Strict Precision | Precision@5 | Misattribution Trap Rate | Pooled Recall | Strict F1 | Blind-Spot Valid / Repeat | Blind-Spot Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0` | 24.5% ± 10.3% | 27.3% ± 13.4% | 0.8% ± 1.4% | 19.7% ± 6.1% | 0.210 ± 0.075 | 3.00 ± 1.73 | 24.3% ± 13.2% |
| `b1` | 32.5% ± 20.0% | 33.5% ± 22.1% | 2.6% ± 2.9% | 37.9% ± 22.1% | 0.328 ± 0.194 | 3.00 ± 2.65 | 23.7% ± 20.7% |
| `ours_no_sec_weight` | 59.8% ± 4.2% | 63.6% ± 4.9% | 6.7% ± 3.6% | 61.8% ± 11.3% | 0.570 ± 0.067 | 5.33 ± 1.15 | 41.9% ± 11.7% |
| `ours_full` | 60.7% ± 7.4% | 60.4% ± 6.9% | 7.7% ± 2.4% | 64.2% ± 4.3% | 0.584 ± 0.025 | 5.67 ± 1.53 | 46.3% ± 15.7% |

## 2. Completion & Token Efficiency

| Arm | Completion (25t) | Avg Turns | Payload Tokens | API Conversation Tokens | API Tokens / Valid Paper |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `b0` | 45.8% ± 14.4% | 39.3 ± 7.8 | 243499 ± 46543 | 1169752 ± 86602 | 937994 ± 419829 |
| `b1` | 54.2% ± 31.5% | 31.6 ± 5.1 | 83125 ± 19625 | 1181578 ± 128629 | 699211 ± 437255 |
| `ours_no_sec_weight` | 95.8% ± 7.2% | 15.1 ± 1.0 | 30796 ± 1220 | 423828 ± 25773 | 98097 ± 7638 |
| `ours_full` | 95.8% ± 7.2% | 16.2 ± 0.8 | 35796 ± 1838 | 528410 ± 29892 | 121959 ± 1125 |

## 3. Paired Task-Level Ablation Deltas (Right minus Left, 2000-sample Bootstrap 95% CI)

| Ablation Step | Metric | Mean Delta | 95% CI | Tasks |
| :--- | :--- | ---: | :--- | ---: |
| `b0 -> b1` | `strict_precision` | +0.0799 | [-0.0314, +0.1711] | 8 |
| `b0 -> b1` | `precision_at_5` | +0.0618 | [-0.0507, +0.1715] | 8 |
| `b0 -> b1` | `misattribution_trap_rate` | +0.0175 | [-0.0167, +0.0536] | 8 |
| `b0 -> b1` | `pooled_recall` | +0.1822 | [+0.0623, +0.3482] | 8 |
| `b0 -> b1` | `strict_f1` | +0.1177 | [+0.0236, +0.2200] | 8 |
| `b0 -> b1` | `blind_spot_recall` | -0.0056 | [-0.0833, +0.0667] | 3 |
| `b1 -> ours_no_sec_weight` | `strict_precision` | +0.2729 | [+0.1455, +0.3950] | 8 |
| `b1 -> ours_no_sec_weight` | `precision_at_5` | +0.3014 | [+0.1562, +0.4458] | 8 |
| `b1 -> ours_no_sec_weight` | `misattribution_trap_rate` | +0.0407 | [-0.0123, +0.0875] | 8 |
| `b1 -> ours_no_sec_weight` | `pooled_recall` | +0.2385 | [+0.1331, +0.3400] | 8 |
| `b1 -> ours_no_sec_weight` | `strict_f1` | +0.2419 | [+0.1300, +0.3496] | 8 |
| `b1 -> ours_no_sec_weight` | `blind_spot_recall` | +0.1815 | [+0.1111, +0.2667] | 3 |
| `ours_no_sec_weight -> ours_full` | `strict_precision` | +0.0089 | [-0.0715, +0.0839] | 8 |
| `ours_no_sec_weight -> ours_full` | `precision_at_5` | -0.0319 | [-0.0917, +0.0417] | 8 |
| `ours_no_sec_weight -> ours_full` | `misattribution_trap_rate` | +0.0103 | [-0.0534, +0.0733] | 8 |
| `ours_no_sec_weight -> ours_full` | `pooled_recall` | +0.0249 | [-0.1094, +0.1395] | 8 |
| `ours_no_sec_weight -> ours_full` | `strict_f1` | +0.0142 | [-0.0837, +0.0981] | 8 |
| `ours_no_sec_weight -> ours_full` | `blind_spot_recall` | +0.0445 | [-0.3333, +0.3334] | 3 |
| `b1 -> ours_full` | `strict_precision` | +0.2819 | [+0.1410, +0.4111] | 8 |
| `b1 -> ours_full` | `precision_at_5` | +0.2694 | [+0.1368, +0.4104] | 8 |
| `b1 -> ours_full` | `misattribution_trap_rate` | +0.0510 | [-0.0194, +0.1413] | 8 |
| `b1 -> ours_full` | `pooled_recall` | +0.2634 | [+0.1245, +0.3810] | 8 |
| `b1 -> ours_full` | `strict_f1` | +0.2561 | [+0.1240, +0.3756] | 8 |
| `b1 -> ours_full` | `blind_spot_recall` | +0.2259 | [-0.1667, +0.4445] | 3 |
| `b0 -> ours_full` | `strict_precision` | +0.3618 | [+0.1327, +0.5333] | 8 |
| `b0 -> ours_full` | `precision_at_5` | +0.3313 | [+0.1271, +0.4917] | 8 |
| `b0 -> ours_full` | `misattribution_trap_rate` | +0.0685 | [-0.0125, +0.1698] | 8 |
| `b0 -> ours_full` | `pooled_recall` | +0.4456 | [+0.2303, +0.6354] | 8 |
| `b0 -> ours_full` | `strict_f1` | +0.3738 | [+0.1694, +0.5184] | 8 |
| `b0 -> ours_full` | `blind_spot_recall` | +0.2204 | [-0.2500, +0.4667] | 3 |
