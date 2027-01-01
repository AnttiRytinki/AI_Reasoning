# Comprehensive Qwen3:1.7B reasoning comparison

## Experimental conditions

The completed experiment contains 60 held-out problems, nine algorithms and two compute tiers, for 1,080 paired problem/algorithm/budget runs. There are 20 problems each in arithmetic, logical deduction and bounded integer linear optimization, generated with seeds 101 and 102. An additional 27 smoke-test runs used seed 999 and are excluded from these results. Python independently calculates the expected answers, and the original problem constraints are used to verify formal optimization assignments.

Qwen3:1.7B Q4_K_M was fixed for every method. Ollama reported the entire loaded model and 8,192-token context in GPU memory (2.24 GB). The small tier permits 16 calls and 1,024 generated tokens, and the large tier permits 48 calls and 4,096 generated tokens. Ordinary requests have a 512-token cap. Native chain-of-thought can spend the entire tier allowance in one call. All judge and formulation calls count toward the LLM budget. ScoutsD_3 also has a separately recorded cap of 512 deterministic point evaluations. Model-loading time is excluded from per-run elapsed time. The primary metric uses a frozen conservative parser for explicit numeric final-answer claims. Strict final-line compliance is a separate metric.

## Overall results

| Algorithm | Small accuracy | Large accuracy | Large strict accuracy | Large improvement (pp, 95% paired CI) | Large mean LLM calls | Large mean output tokens | Large mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 40.0% | 40.0% | 26.7% | +0.0 [0.0, 0.0] | 1.0 | 356 | 1.40 |
| Native CoT | 30.0% | 33.3% | 33.3% | -6.7 [-15.0, 1.7] | 1.0 | 2,153 | 8.48 |
| Sequential | 30.0% | 33.3% | 31.7% | -6.7 [-15.0, 1.7] | 29.3 | 2,577 | 10.07 |
| Self-consistency | 46.7% | 53.3% | 26.7% | +13.3 [5.0, 21.7] | 19.9 | 3,676 | 13.69 |
| Beam search | 41.7% | 41.7% | 28.3% | +1.7 [0.0, 5.0] | 25.4 | 3,990 | 16.58 |
| Evolutionary | 40.0% | 41.7% | 28.3% | +1.7 [0.0, 5.0] | 26.6 | 3,643 | 14.86 |
| ScoutsD | 40.0% | 43.3% | 30.0% | +3.3 [0.0, 8.3] | 22.4 | 4,089 | 17.00 |
| ScoutsD_2 | 38.3% | 40.0% | 33.3% | +0.0 [-8.3, 8.3] | 15.5 | 3,178 | 12.78 |
| ScoutsD_3 | 65.0% | 71.7% | 65.0% | +31.7 [23.3, 40.0] | 13.4 | 2,467 | 10.00 |

![Accuracy and strict-format compliance](accuracy_comparison.png)

Paired improvement is relative to direct answering on the same problems. Intervals come from 5,000 stratified paired bootstrap resamples. Exact McNemar p-values and Wilson accuracy intervals are available in the CSV outputs. These are exploratory, unadjusted comparisons on a finite generated problem set.

## Accuracy by problem family

| Algorithm | Arithmetic small / large | Logic small / large | Optimization small / large |
|---|---:|---:|---:|
| Direct | 90% / 90% | 30% / 30% | 0% / 0% |
| Native CoT | 90% / 100% | 0% / 0% | 0% / 0% |
| Sequential | 80% / 85% | 10% / 15% | 0% / 0% |
| Self-consistency | 85% / 90% | 55% / 70% | 0% / 0% |
| Beam search | 90% / 90% | 35% / 35% | 0% / 0% |
| Evolutionary | 90% / 95% | 30% / 30% | 0% / 0% |
| ScoutsD | 90% / 90% | 30% / 40% | 0% / 0% |
| ScoutsD_2 | 95% / 95% | 20% / 25% | 0% / 0% |
| ScoutsD_3 | 90% / 90% | 5% / 25% | 100% / 100% |

![Accuracy by family](family_accuracy.png)

## ScoutsD variant diagnostics

| Large-budget algorithm | Correct candidate discovered (of 60) | Returned correct (of 60) | Missed correct candidate | Ridge crossings | Restarts |
|---|---:|---:|---:|---:|---:|
| ScoutsD | 37 | 26 | 11 | 1 | 3 |
| ScoutsD_2 | 32 | 24 | 8 | 5 | 40 |
| ScoutsD_3 | 46 | 43 | 3 | 30 | 74 |

## Interpretation

- ScoutsD_3 leads on both tiers. At 4,096 generated tokens it solves 43 out of 60 problems, compared with 24 for direct answering. Its large-budget paired gain is 31.7 percentage points (95% bootstrap interval 23.3–40.0).
- Formal optimization is the principal differentiator. ScoutsD_3 solves all 20 optimization problems under both budgets, and all 40 returned assignments are independently verified feasible and globally optimal for the original problems. Each run uses three LLM requests and averages 383 generated tokens, 70.45 numerical point evaluations and approximately 1.7 seconds. Every other method produces zero extractable correct final numeric claims on this family. Their final optimization responses are unparseable under the predeclared grammar, often because of truncation. This is evidence about the tested systems, output allocation and task set.
- Self-consistency is strongest on large-budget logical deduction at 70% versus 30% for direct answering. Native thinking scores 100% on large-budget arithmetic, but 0% on logic and optimization in this protocol.
- ScoutsD_2 discovers usable semantic coordinate spaces in 47 of 60 problems at each tier, and obtains 95% arithmetic accuracy at both tiers. Original ScoutsD obtains 90% arithmetic and 40% large-budget logical accuracy. Larger external search budgets still leave correct-candidate selection errors, including 11 misses with original ScoutsD and eight with ScoutsD_2 at the large tier.
- ScoutsD_3 accepts formal models on 24 of 60 problems at each tier, including the 20 optimization tasks and four tasks outside that family. The other 36 use its semantic fallback. Its stronger score and efficiency are concentrated in explicitly formalizable problems. Since no formal-search ablation against another exact numerical solver was included, these results establish the value of the formal reasoning architecture on the suite and leave the individual contribution of ridge crossing to future controlled comparison.

![Accuracy versus tokens, time and generation](accuracy_progress.png)

## Validation and recovery

All 12 cohorts and 1,080 final runs have been validated against independently computed ground truth, the common problems and seeds, and the recorded computational budgets. The source hashes match the frozen protocol. The automated test suite passes 45 tests. The recorded final runs total 11,924 LLM requests, 2,032,283 charged generated tokens and 3,124 numerical point evaluations. All 60 direct baseline responses match byte for byte between the two budget tiers.

A server-side token-repeat limit aborted a deterministic evolutionary judge request during the large-budget optimization cohort for seed 101. Recovery preserved 40 completed runs from that cohort and completed the remaining 50. For one final run, the aborted request was treated as an invalid response and charged its entire requested 128-token output allocation. Ollama supplied no actual input or output count for that request, so input totals contain only the reported counts and generated-token totals contain the conservative charge. Aborted full attempts are excluded from completed-run measurements and recorded in the recovery metadata. This handling maintains the configured upper limits. The recovered run finished with an incorrect result, and all 1,080 final runs are present.

## Data and reproducibility

- [Frozen protocol](protocol.json)
- [All run results](run_results.csv)
- [Comparison summary by budget, family and difficulty](comparison_summary.csv)
- [All pairwise method comparisons](pairwise_comparison.csv)
- [Paired effect of increasing the budget](budget_comparison.csv)
- [Scout-specific summary](scout_diagnostics.csv)
- [Scout per-run details](scout_run_diagnostics.csv)
- [All generation checkpoints](all_checkpoints.csv)
- [Accuracy progression data](accuracy_progress.csv)
