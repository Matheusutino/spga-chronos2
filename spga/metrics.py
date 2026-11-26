"""Forecast metrics (vectorised version over origins: spga/benchmarks.py:score).

Main metric (selection, evaluation, figures and statistical tests): **MAE normalised by the std of the
training split** of each series (TFB's StandardScaler convention),

    MAE = mean over origins of  mean_{h,d} |y − ŷ| / σ_d,

where ŷ is the median forecast and σ_d is the std of channel d in the training split (1 if constant).
The same σ is used for validation and test origins.

Secondary metrics (tables only):
    RMSE  = mean_d sqrt(mean_h ((y − ŷ) / σ_d)²)
    MASE  = mean_d safemean_h |y − ŷ| / s_d,  s_d = mean |x_t − x_{t−m}| over the full past
            (m = samples per day for sub-daily data, 1 otherwise)
    MAPE  = mean_d safemean_h |y − ŷ| / |y|
Probabilistic: SQL = scaled quantile loss on q ∈ {0.1, 0.5, 0.9}, coverage and width of [q0.1, q0.9].
``safemean`` ignores NaN and ±inf.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np


PROB_LEVELS = (0.1, 0.5, 0.9)

# calendar period of the sampling frequency (baselines' seasonal naive, dataset characteristics)
SEASONAL_PERIOD = {
    "ETTh1": 24, "ETTh2": 24, "Electricity": 24, "Traffic": 24, "AQShunyi": 24, "AQWan": 24,
    "ETTm1": 96, "ETTm2": 96, "Wind": 96, "Weather": 144, "Solar": 144,
    "PEMS04": 288, "PEMS08": 288, "PEMS-BAY": 288, "METR-LA": 288, "CzeLan": 48, "ZafNoo": 48,
    "Covid-19": 7, "NN5": 7, "Wike2000": 7, "ILI": 52, "FRED-MD": 12,
    "Exchange": None, "NASDAQ": None, "NYSE": None,
}
# MASE seasonality: samples per day for sub-daily data, otherwise 1
MASE_SEASONALITY = {d: (m if m in (24, 48, 96, 144, 288) else 1) for d, m in SEASONAL_PERIOD.items()}


@contextmanager
def _quiet():
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def seasonal_error(past: np.ndarray, m: int) -> np.ndarray:
    """past [T, D] -> mean |x_t − x_{t−m}| [D] (NaN when undefined)."""
    past = past.astype(np.float64)
    if len(past) <= m:
        return np.full(past.shape[1], np.nan)
    with _quiet():
        return np.nanmean(np.abs(past[m:] - past[:-m]), axis=0)
