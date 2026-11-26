# Reproducing the results

## Setup

```bash
uv venv && uv pip install -e ".[dev]"     # or: pip install -e ".[dev]"
source .venv/bin/activate
python -m spga.data --download             # the 25 TFB datasets -> data/
pytest                                    # the intervention is exact and fully removable
```

## Running everything

```bash
nohup setsid scripts/run_pipeline.sh > results/raw/pipeline/logs/pipeline.log 2>&1 &
```

The script runs the baselines on the CPU in parallel, then these GPU stages, then the analysis:

| Stage | Command | What it does |
|---|---|---|
| grid | `python experiments/pipeline.py grid` | validation: MV and every θ of Mix GA, SPGA-L, SPGA-U in block 0 |
| select | `python experiments/pipeline.py select` | θ\* from the validation grid |
| test | `python experiments/pipeline.py test` | UV, MV, Uniform GA, Mix GA(α\*), SPGA-L(β\*), SPGA-U(γ\*) |
| ablation | `python experiments/pipeline.py ablation` | SPGA-L and SPGA-U in other blocks |
| attn | `python experiments/pipeline.py attn` | statistics of MV's learned group attention |
| noise | `python experiments/pipeline.py noise` | distractor experiment (context ≤ 1024) |
| baselines | `python experiments/pipeline.py baselines --device cpu` | the four baselines |
| analysis | `python experiments/pipeline_analysis.py [part ...]` | tables and figures (parts: hparam main metrics prob ablation noise gains) |
| datasets | `python experiments/dataset_table.py` | table of the datasets |

Every stage skips what is already saved, so an interrupted run resumes where it stopped. The whole
chain takes about a day on one 32 GB GPU. Most of it is the distractor stage on the datasets with
many channels (Wike2000 alone about 13 h, then Traffic and Covid-19). Very large groups use a
chunked, exact attention (`spga/attention.py`) to fit in memory.

## Outputs

```
results/
  raw/pipeline/                  inference (not versioned, ~4 GB)
    metrics.csv                  validation grid: one row per dataset × configuration
    metrics_{test,ablation,baselines,noise}.csv
    predictions/<dataset>/       quantile forecasts (0.1, 0.5, 0.9) when small enough
    attention/<dataset>.npz      attention statistics per block, token and head
    baselines_selected.json      hyperparameters chosen for each baseline
    logs/                        logs of the last run
  analysis/
    hyperparameters/             validation grid, selected θ, hyperparameter_search.pdf
    main/                        ranking, per-dataset test MAE, Wilcoxon–Holm pairs, CD diagrams
    probabilistic/               quantile loss, coverage, width
    ablation/                    layer ablation
    robustness/                  distractor experiment
    gains/                       SPGA gain vs UV gain per dataset
    datasets/                    table of the datasets (csv and LaTeX)
```

Configuration tags in the raw files: `original` = Chronos-2 MV, `univariate` = Chronos-2 UV,
`uniform_b0` = Uniform GA, `self_learned_β_b…` = SPGA-L, `self_uniform_γ_b…` = SPGA-U,
`mix_uniform_α_b0` = Mix GA, `identity_b0` = θ = 0; `_b…` lists the modified blocks.
In `metrics_noise.csv`, `noise` is `clean`, `white` or `randomwalk`, `r` = K / C and `K` the number
of distractor series.
