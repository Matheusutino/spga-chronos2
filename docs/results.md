# Results

All numbers are on the 25 TFB datasets (`docs/protocol.md`). E / E_MV is a method's test MAE
divided by Chronos-2 MV's; below 1 (or a negative percentage) is better. The files are in
`results/analysis/`.

## Hyperparameters (validation)

Validation MAE vs. Chronos-2 MV (%), mean over datasets (the selection criterion):

| θ | Mix GA (α) | SPGA-L (β) | SPGA-U (γ) |
|---|---|---|---|
| 0.0 | 0 | −0.536 | −0.536 |
| **0.1** | −0.026 | **−0.548** | **−0.541** |
| 0.2 | −0.050 | −0.531 | −0.541 |
| 0.5 | −0.119 | −0.366 | −0.493 |
| **1.0** | **−0.267** | 0 | −0.267 |

Selected: α\* = 1 (Mix GA = Uniform GA), β\* = 0.1, γ\* = 0.1. θ = 0 (no cross-series mixing in
block 0) is almost as good (−0.536%). Figure: `hyperparameters/hyperparameter_search.pdf`.

## Main comparison (test)

| Method | Avg rank | #1st | Median E/E_MV | Mean E/E_MV | Wins vs MV | p (Holm) vs MV |
|---|---|---|---|---|---|---|
| SPGA-L (β=0.1) | **2.64** | 3 | **0.9948** | 0.9971 | 14 | 1.00 |
| SPGA-U (γ=0.1) | 2.92 | 3 | 0.9950 | 0.9972 | 14 | 1.00 |
| Chronos-2 MV | 3.24 | 11 | 1 | 1 | — | — |
| Uniform GA | 3.32 | 1 | 1.0003 | 0.9993 | 12 | 1.00 |
| Chronos-2 UV | 3.76 | 5 | 1.0065 | 1.0094 | 11 | 1.00 |
| Ridge (univariate) | 6.36 | 0 | 1.2268 | 1.8003 | 2 | < 0.001 |
| Ridge (multivariate) | 7.48 | 0 | 1.3697 | 3.5926 | 0 | < 0.001 |
| Seasonal Naive | 7.56 | 1 | 1.3558 | 1.5558 | 1 | < 0.001 |
| Moving Average | 7.72 | 1 | 1.5960 | 2.0300 | 2 | < 0.001 |

* Friedman p = 1.7 × 10⁻²⁴, Nemenyi CD = 2.40 (k = 9, N = 25). All Chronos-2 variants lie within
  one CD of each other; every baseline is significantly worse than every Chronos-2 variant.
* SPGA-L vs MV: Wilcoxon p = 0.16 before and 1.00 after the Holm correction.
* Secondary metrics, median E / E_MV of SPGA-L: RMSE 0.996, MASE 0.997, MAPE 1.002.

Figures: `main/all/cd_nemenyi.pdf`, `main/all/cd_wilcoxon_holm.pdf`. Tables: `main/all/ranking.csv`,
`main/all/errors.csv` (test MAE per dataset), `main/point_metrics_summary.csv`.

## Probabilistic quality (test)

| Method | SQL (median, vs MV) | Coverage of the 80% interval | Width (median, vs MV) |
|---|---|---|---|
| Chronos-2 UV | 1.0058 | 0.748 | 0.975 |
| Chronos-2 MV | 1 | 0.771 | 1 |
| Uniform GA | 0.9972 | 0.783 | 1.003 |
| SPGA-L (β=0.1) | 0.9963 | 0.790 | 1.001 |
| SPGA-U (γ=0.1) | 0.9972 | 0.788 | 1.001 |

SPGA moves the coverage closer to the nominal 0.8 with almost the same interval width.
Files: `probabilistic/`.

## When does SPGA help?

Over the 25 datasets, the test gain of SPGA-L over MV follows the gain of Chronos-2 UV over MV
(Spearman ρ = 0.84). SPGA-L corrects MV where cross-series information hurts and costs a little
where it helps. Both quantities are measured on the same test origins, so this explains the
results but does not predict them. Figure: `gains/uv_vs_spga_gain.pdf`.

## Layer ablation (test)

| Blocks | SPGA-L median E/E_MV | mean | wins | SPGA-U median | mean | wins |
|---|---|---|---|---|---|---|
| First [0] | **0.9948** | 0.9971 | 14 | **0.9950** | 0.9972 | 14 |
| First 3 [0–2] | 0.9994 | 0.9964 | 13 | 0.9997 | 0.9970 | 13 |
| Last [11] | 1.0010 | 0.9945 | 8 | 1.0009 | 0.9946 | 8 |
| Last 3 [9–11] | 1.0106 | 1.0124 | 5 | 1.0108 | 1.0123 | 5 |
| All [0–11] | 1.0045 | 1.0091 | 11 | 1.0049 | 1.0095 | 11 |

The first block is best by median and by wins. The mean of "Last" is pulled by a single dataset
(about 17%). Figure: `ablation/layer_ablation.pdf`.

## Distractors (test, context ≤ 1024)

Median MAE vs. **clean** Chronos-2 MV with the same context (%). UV does not see distractors:
+2.31% in every row.

| Distractors | MV | Uniform GA | SPGA-L | SPGA-U |
|---|---|---|---|---|
| none | 0 | −0.41 | **−0.53** | −0.37 |
| random walk, r = 0.5 | +0.37 | **−0.35** | −0.29 | −0.34 |
| random walk, r = 1 | +0.72 | −0.23 | **−0.50** | −0.35 |
| random walk, r = 2 | +0.95 | +0.45 | **−0.36** | −0.33 |
| white noise, r = 0.5 | −0.34 | **−1.00** | −0.92 | −0.75 |
| white noise, r = 1 | −0.40 | **−0.75** | **−0.75** | −0.64 |
| white noise, r = 2 | −0.38 | −0.33 | **−0.41** | −0.38 |

* With random-walk distractors MV degrades steadily (up to +0.95% at r = 2). SPGA-L and SPGA-U stay
  within 0.1% of their own clean error and beat MV on 17–19 of the 25 datasets.
* With white-noise distractors MV does not degrade, and SPGA has no robustness advantage.
* **No difference from MV survives the Holm correction** (24 tests). The smallest p is
  0.054 (Uniform GA, random walk, r = 1); for SPGA-L, 0.24 (random walk, r = 2).
* The degradation of each method relative to its own clean error is not significantly different
  from MV's in any setting.
* The row "none" uses context ≤ 1024 and differs from the main comparison (≤ 8192); see
  `docs/protocol.md`.

Figures: `robustness/distractor_robustness.pdf` (level), `robustness/distractor_degradation.pdf`
(relative to each method's own clean error), `robustness/distractor_tests.pdf` and
`robustness/distractor_degradation_tests.pdf` (Wilcoxon–Holm).

## Attention statistics

The statistics of the learned group attention of Chronos-2 MV (every block, every dataset) are in
`results/raw/pipeline/attention/`. They have not been analysed yet.

## What the results support

| Claim | Supported? |
|---|---|
| SPGA-L has the best average rank among all methods | yes |
| SPGA-L lowers the median test MAE by about 0.5% | yes, descriptively (14/25 wins) |
| SPGA-L is significantly better than Chronos-2 MV | no (p = 1.00 after Holm) |
| SPGA keeps the error stable under random-walk distractors, while MV degrades | yes, as a trend in the median (17–19/25 wins); not significant |
| SPGA improves robustness to white-noise distractors | no |
| Block 0 is the right place to intervene | yes, by median and wins |
| Chronos-2 and its variants beat the simple baselines | yes (p < 0.001); the baselines use a shorter context |
