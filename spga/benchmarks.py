"""Data layer of the study: the 25 multivariate TFB datasets under one protocol.

Each dataset is one multivariate series (one Chronos-2 group) with TFB's official chronological splits
(spga/data.py). Origins t of a split satisfy lo <= t, t + H <= hi and t >= L; up to N_ORIGINS (25) origins
are spread evenly over each split (spga/data.py:select_origins). Rows of a split are origins:

    X  [n, C, L]    context of length L (TFB's L), the input of the baselines
    Y  [n, C, H]    ground truth
    std [n, C]      std of the training split (TFB's StandardScaler; 1 if constant)
    seasonal [n, C] MASE scale: mean |x_t − x_{t−m}| over the full past

Chronos-2 sees the whole history before each origin, up to CONTEXT = 8192 points (``contexts``);
the distractor experiment uses 1024 (experiments/pipeline.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
import pandas as pd

from spga import data as ds
from spga import metrics as PM

N_ORIGINS = 25  # per split (up to; fewer when the split is too short)
CONTEXT = 8192  # Chronos-2 context: the whole history before the origin, up to its maximum context length
# TFB datasets without a period in spga/metrics.py: Exchange (calendar days), NASDAQ/NYSE (trading days)
_TFB_PERIOD_FALLBACK = {"Exchange": 7, "NASDAQ": 5, "NYSE": 5}


@dataclass(frozen=True)
class Spec:
    name: str
    bench: str
    L: int
    H: int
    period: int      # calendar period: samples per day (sub-daily), 7 daily, 5 business days, 52 weekly, 12 monthly;
    #                  the seasonal naive uses it when a full period fits in the context, else m = 1
    mase_m: int      # MASE seasonality


def slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


@cache
def registry() -> dict[str, Spec]:
    reg = {}
    for name, (L, H) in ds.DATASETS.items():
        m = PM.SEASONAL_PERIOD[name] or _TFB_PERIOD_FALLBACK[name]
        reg[name] = Spec(name, "TFB", L, H, m, PM.MASE_SEASONALITY[name])
    return reg


def datasets(bench: str | None = None) -> list[str]:
    return [n for n, s in registry().items() if bench is None or s.bench == bench]


@lru_cache(maxsize=2)
def load(name: str, n_origins: int = N_ORIGINS) -> dict:
    spec = registry()[name]
    out = {"spec": spec, "name": name, "L": spec.L, "H": spec.H}
    d = ds.load(name, n_origins)
    out.update(columns=d["columns"], train=(d["splits"], d["mean"], d["std"]))
    values = [ds.read_tfb_csv(ds.DATA_DIR / f"{name}.csv").to_numpy()]
    for split in ("val", "test"):
        o = d[split]["origins"]
        out[split] = {"X": d[split]["X"], "Y": d[split]["Y"].astype(np.float64), "origins": o,
                      "item": np.zeros(len(o), int), "std": np.repeat(d["std"][None], len(o), 0),
                      "seasonal": np.stack([PM.seasonal_error(values[0][:t], spec.mase_m) for t in o])}
    out["items"] = {"values": values, "filled": values, "train_end": [d["splits"].train_end]}
    return out


def contexts(d: dict, split: str, length: int = CONTEXT) -> list:
    """Model input of every row: the (interpolated) history before the origin, at most ``length`` points, (C, L_i)."""
    f, sp = d["items"]["filled"], d[split]
    return [np.ascontiguousarray(f[i][max(0, t - length): t].T, dtype=np.float32) for i, t in zip(sp["item"], sp["origins"])]


def summary() -> pd.DataFrame:
    rows = []
    for name, s in registry().items():
        d = load(name)
        rows.append({"dataset": name, "benchmark": s.bench, "items": len(d["items"]["values"]),
                     "C": d["test"]["X"].shape[1], "L": s.L, "H": s.H, "period": s.period, "mase_m": s.mase_m,
                     "val_rows": len(d["val"]["origins"]), "test_rows": len(d["test"]["origins"])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(summary().to_string(index=False))


# ----------------------------------------------------------------------------- metrics (vectorised over rows)
def _safemean(a, axis):
    import warnings
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.where(np.isfinite(a), a, np.nan), axis=axis)


def score(split: dict, q: np.ndarray, prob: bool = True) -> dict:
    """Metrics of spga/metrics.py, computed per row (origin) and averaged over rows;
    q [n, C, Q, H] at QUANTILES_SAVED (raw scale)."""
    import warnings

    from spga.forecasting import QUANTILES_SAVED
    Y, std, seas = split["Y"].astype(np.float64), split["std"], split["seasonal"]
    med = q[:, :, QUANTILES_SAVED.index(0.5)].astype(np.float64)
    e = Y - med
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        z = e / std[:, :, None]
        rows = {"MAE": np.nanmean(np.abs(z), axis=(1, 2)),
                "RMSE": np.nanmean(np.sqrt(np.nanmean(z ** 2, axis=2)), axis=1),
                "MASE": np.nanmean(_safemean(np.abs(e) / seas[:, :, None], axis=2), axis=1),
                "MAPE": np.nanmean(_safemean(np.abs(e) / np.abs(Y), axis=2), axis=1)}
        out = {k: float(np.nanmean(v)) for k, v in rows.items()}
        if prob:
            lev = np.asarray(PM.PROB_LEVELS)
            qq = q[:, :, [QUANTILES_SAVED.index(x) for x in PM.PROB_LEVELS]].astype(np.float64)  # [n,C,3,H]
            yy = Y[:, :, None, :]
            ql = 2 * np.abs((yy - qq) * ((yy <= qq) - lev[None, None, :, None])) / seas[:, :, None, None]
            sql = np.nanmean(_safemean(ql, axis=3), axis=1).mean(axis=1)  # row: mean_levels nanmean_C safemean_H
            lo, hi = qq[:, :, 0], qq[:, :, 2]
            cov = np.nanmean(np.where(np.isnan(Y), np.nan, (Y >= lo) & (Y <= hi)), axis=(1, 2))
            wid = np.nanmean(_safemean((hi - lo) / seas[:, :, None], axis=2), axis=1)
            out.update(SQL=float(np.nanmean(sql)), coverage80=float(np.nanmean(cov)), width80=float(np.nanmean(wid)))
    out["rows_MAE"] = rows["MAE"]
    return out
