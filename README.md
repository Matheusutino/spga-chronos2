# Self-Preserving Group Attention for Robust Multivariate Forecasting with Chronos-2

Chronos-2 forecasts several related time series together. A *group attention* layer decides how
much each series borrows from the others. We ask whether a simple change made **at inference
time**, with the model frozen and no training, can make these forecasts better or more robust.

We keep `amazon/chronos-2` frozen and change only the weights of its group attention in the first
encoder block, after the softmax and before they are applied to the values.
**Self-Preserving Group Attention (SPGA)** anchors each series on itself and keeps only part of the
mixing with the others:

| Method | Group attention in block 0 | Idea |
|---|---|---|
| Chronos-2 UV | — (each series forecast alone) | no cross-series information |
| Chronos-2 MV | `A` (learned, unchanged) | the original model, the reference |
| Uniform GA | `A' = U` | every series weighs all series equally |
| Mix GA (α) | `A' = (1−α)A + αU` | blend learned and uniform |
| **SPGA-L (β)** | `A' = (1−β)I + βA` | anchor on itself, keep part of the learned mixing |
| **SPGA-U (γ)** | `A' = (1−γ)I + γU` | anchor on itself, mix the rest uniformly |

`I` is attention to the series itself and `U` is uniform attention over the group. Each parameter is
chosen once, globally, on validation data: α\* = 1 (so Mix GA = Uniform GA), β\* = 0.1, γ\* = 0.1.

## Setup in short

* 25 multivariate TFB datasets, official splits, 25 validation and 25 test origins each.
* Chronos-2 sees up to 8192 points of history (1024 in the distractor experiment).
* Metric: MAE normalised by the training-split std, reported as the median of E / E(Chronos-2 MV).
* Baselines: Seasonal Naive, Moving Average, univariate and multivariate Ridge.
* Friedman / Nemenyi, Wilcoxon with Holm correction.

Details: [docs/protocol.md](docs/protocol.md).

## Main results (test)

| Method | Avg rank | Median MAE vs MV | Wins vs MV | p (Holm) |
|---|---|---|---|---|
| SPGA-L (β=0.1) | **2.64** | **−0.52%** | 14/25 | 1.00 |
| SPGA-U (γ=0.1) | 2.92 | −0.50% | 14/25 | 1.00 |
| Chronos-2 MV | 3.24 | 0 | — | — |
| Uniform GA | 3.32 | +0.03% | 12/25 | 1.00 |
| Chronos-2 UV | 3.76 | +0.65% | 11/25 | 1.00 |
| Best baseline (univariate Ridge) | 6.36 | +22.7% | 2/25 | < 0.001 |

* **SPGA-L has the best average rank** and the lowest median error, but the difference from
  Chronos-2 MV is not statistically significant.
* **SPGA helps where cross-series mixing hurts:** its gain follows the gain of UV over MV
  (Spearman ρ = 0.84).
* **The first block is the place to intervene;** modifying the last blocks or all blocks hurts.
* **With unrelated random-walk series in the input**, MV degrades by up to 0.95% while SPGA stays
  within 0.1% of its clean error (17–19/25 wins). This is a trend, not significant after Holm
  correction. With white-noise distractors there is no advantage.

All tables, figures and caveats: [docs/results.md](docs/results.md).

## Repository

```
spga/          library
  attention.py       the intervention (exact, removable, chunked for large groups)
  interventions.py   θ grid, ablation blocks, configuration keys
  data.py            TFB loading, official splits, origins
  benchmarks.py      protocol: origins, contexts, vectorised metrics
  forecasting.py     batched Chronos-2 inference
  baselines.py       Seasonal Naive, Moving Average, Ridge (uni/multivariate)
  attention_stats.py statistics of the learned group attention
  metrics.py, stats.py, naming.py, paths.py
experiments/   pipeline.py (inference stages), pipeline_analysis.py (tables, figures), dataset_table.py
scripts/       run_pipeline.sh (everything, resumable)
tests/         unit tests of the intervention
docs/          protocol, results, reproduction
results/       analysis/ (tables and figures); raw/ (inference, not versioned)
```

Reproducing: [docs/reproducing.md](docs/reproducing.md).

## Notes

* The intervention only shadows the attention method of the patched module; removing it restores
  the original model bit-for-bit (unit tests).
* The public datasets may be part of Chronos-2's pre-training corpus. Comparisons between methods
  remain fair, because every method uses the same frozen model.
