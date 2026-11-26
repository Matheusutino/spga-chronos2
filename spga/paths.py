"""Where every script reads and writes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
DATA_DIR = ROOT / "data"                      # TFB csv files (python -m spga.data --download)
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"                         # inference outputs (experiments/pipeline.py)
ANALYSIS = RESULTS / "analysis"               # tables and figures (experiments/pipeline_analysis.py)
HPARAM = ANALYSIS / "hyperparameters"         # validation grid search and selected θ
SELECTED = HPARAM / "selected_hyperparameters.json"
