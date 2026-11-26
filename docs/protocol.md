# Evaluation protocol

Everything below is implemented in `spga/data.py`, `spga/benchmarks.py`, `spga/metrics.py` and
`experiments/pipeline.py`.

## Datasets

The 25 multivariate datasets of [TFB](https://github.com/decisionintelligence/TFB), with TFB's
official chronological splits. ETTh\*, ETTm\*, PEMS04, PEMS08, AQShunyi, AQWan and Solar use
60/20/20 (train/validation/test); the others use 70/10/20.

| Dataset | Freq. | C | L | H | Dataset | Freq. | C | L | H |
|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 1 h | 7 | 320 | 96 | AQWan | 1 h | 11 | 320 | 96 |
| ETTh2 | 1 h | 7 | 320 | 96 | CzeLan | 30 min | 11 | 320 | 96 |
| ETTm1 | 15 min | 7 | 320 | 96 | ZafNoo | 30 min | 11 | 320 | 96 |
| ETTm2 | 15 min | 7 | 320 | 96 | PEMS04 | 5 min | 307 | 320 | 96 |
| Exchange | 1 day | 8 | 320 | 96 | PEMS08 | 5 min | 170 | 320 | 96 |
| Weather | 10 min | 21 | 320 | 96 | PEMS-BAY | 5 min | 325 | 320 | 96 |
| Electricity | 1 h | 321 | 320 | 96 | METR-LA | 5 min | 207 | 320 | 96 |
| Traffic | 1 h | 862 | 320 | 96 | ILI | 1 week | 7 | 104 | 24 |
| Solar | 10 min | 137 | 320 | 96 | Covid-19 | 1 day | 948 | 104 | 24 |
| Wind | 15 min | 7 | 320 | 96 | FRED-MD | 1 month | 107 | 104 | 24 |
| AQShunyi | 1 h | 11 | 320 | 96 | NASDAQ | 1 day† | 5 | 104 | 24 |
| NN5 | 1 day | 111 | 104 | 24 | NYSE | 1 day† | 5 | 104 | 24 |
| Wike2000 | 1 day | 2000 | 104 | 24 | | | | | |

C = channels, L = TFB's context length, H = horizon. † trading days (the TFB files carry no
timestamps). The LaTeX version is `results/analysis/datasets/datasets_table.tex`.

## Forecast origins

* An origin `t` of a split satisfies `lo ≤ t`, `t + H ≤ hi` and `t ≥ L`.
* **25 validation and 25 test origins per dataset**, spread evenly over each split
  (`spga/data.py:select_origins`). Every dataset has more than 25 possible origins in both splits.
  This gives 625 validation and 625 test forecasts.
* Each origin forecasts all C channels jointly (one Chronos-2 group).

## Context

| Who | Context before each origin |
|---|---|
| Chronos-2 methods: grid, selection, test, ablation, attention | whole history, up to 8192 points |
| Chronos-2 methods: distractor experiment (including its clean reference) | whole history, up to 1024 points |
| Baselines | TFB's `L` (320 or 104) |

With the 8192 cap, 18 datasets use 8192 points at every origin. The others are capped by their
history: Exchange 5311–7492, Covid-19 973–1368, NASDAQ/NYSE 869–1220, ILI 675–942,
NN5/Wike2000 553–768 and FRED-MD 509–704 (validation and test together).

The distractor experiment uses a shorter context for cost (Wike2000 with K = 2C groups 6000
series). Its clean reference (K = 0) is therefore **not** the main test result. Chronos-2 MV is
worse with 1024 points on 18 of the 25 datasets (PEMS08 +101%, PEMS04 +45%, PEMS-BAY +40%), and
the mean gain of SPGA-L over MV is −0.64% there, against −0.29% with 8192. The median gain is
nearly the same (−0.53% vs −0.52%). On ILI, FRED-MD, NN5 and Wike2000 the history never exceeds
1024 points and both experiments give identical numbers.

## Metric

* **Main metric:** MAE of the median forecast, divided per channel by the std of that channel in
  the training split (TFB's StandardScaler convention; 1 if constant). Averaged over horizon,
  channels and origins.
* **Secondary point metrics** (tables only): RMSE on the same scale, MASE (seasonal scale: samples
  per day for sub-daily data, 1 otherwise) and MAPE.
* **Probabilistic metrics:** scaled quantile loss (SQL) on q ∈ {0.1, 0.5, 0.9}; coverage and
  width of the 80% interval [q0.1, q0.9].

## Hyperparameter selection

* Grid θ ∈ {0, 0.1, …, 1} for α (Mix GA), β (SPGA-L) and γ (SPGA-U), intervention in block 0.
* θ\* minimises the **arithmetic mean over the 25 datasets** of validation MAE / validation MAE of
  Chronos-2 MV. Ties go to the value closest to 0.5.
* Result: α\* = 1.0, β\* = 0.1, γ\* = 0.1 (`results/analysis/hyperparameters/`).
* Test origins are never used for selection. The same θ\* is used in every experiment, including
  the layer ablation and the distractors.

## Baselines

Seasonal Naive, Moving Average, univariate Ridge and multivariate Ridge (direct VAR,
q·C ≤ 4096 features), on z-scored data, fitted on the training split. Their hyperparameters (k,
lags, λ) are selected on the same 25 validation origins with the same metric (`spga/baselines.py`).
The seasonal naive uses the calendar period if a full period fits in `L`, otherwise m = 1.

## Aggregation and statistics

* Per dataset, each method's error is divided by Chronos-2 MV's: E / E_MV.
* Results report the median of E / E_MV, with the arithmetic mean alongside in the tables.
* Friedman test (Iman–Davenport), Nemenyi critical difference, pairwise Wilcoxon signed-rank tests
  with Holm correction and critical-difference diagrams (`spga/stats.py`).

## Experiments

| Experiment | What changes | Configurations |
|---|---|---|
| Main comparison | — | UV, MV, Uniform GA, SPGA-L, SPGA-U + 4 baselines |
| Layer ablation | blocks with the intervention: first, first 3, last, last 3, all | SPGA-L, SPGA-U |
| Distractors | K = r·C unrelated series added to every group, r ∈ {0.5, 1, 2}; white noise N(0, 1) or its cumulative sum (random walk) | MV, Uniform GA, SPGA-L, SPGA-U; UV never sees distractors |
| Attention statistics | learned group attention of MV, every block | entropy, self-attention ratio, effective number of series, distance to uniform |

The intervention only shadows the attention method of the patched module. The unit tests check that
removing it restores the original model bit-for-bit and that it touches only the group attention.
