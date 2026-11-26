"""TFB dataset loading, official splits and multivariate rolling windows.

Splits follow TFB's ``rolling_forecast_config.json``:
    train+val = int(tv_ratio * N), tv_ratio = 0.8
    train     = int(train_ratio_in_tv * (train+val))
    train_ratio_in_tv = 0.75 for ETTh1/ETTh2 and 0.875 otherwise
i.e. 60/20/20 for ETTh* and 70/10/20 for Exchange, Weather and ILI.

A forecast origin ``t`` uses context ``x[t-L:t]`` and target ``x[t:t+H]``.
Validation origins satisfy ``train <= t`` and ``t + H <= train+val`` and
test origins ``train+val <= t`` and ``t + H <= N`` (TFB rolling evaluation).
The context only contains observations strictly before the origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spga.paths import DATA_DIR  # noqa: E402

LONG = (320, 96)  # (context_length, prediction_length) for long-horizon TFB datasets
SHORT = (104, 24)  # for TFB datasets evaluated with horizons 24-60 (ILI-like)

# The 25 multivariate datasets of TFB (scripts/multivariate_forecast)
DATASETS = {
    "ETTh1": LONG, "ETTh2": LONG, "Exchange": LONG, "Weather": LONG, "ILI": SHORT,
    "ETTm1": LONG, "ETTm2": LONG, "Electricity": LONG, "Traffic": LONG, "Solar": LONG,
    "Wind": LONG, "AQShunyi": LONG, "AQWan": LONG, "CzeLan": LONG, "ZafNoo": LONG,
    "PEMS04": LONG, "PEMS08": LONG, "PEMS-BAY": LONG, "METR-LA": LONG,
    "Covid-19": SHORT, "FRED-MD": SHORT, "NASDAQ": SHORT, "NN5": SHORT, "NYSE": SHORT, "Wike2000": SHORT,
}

TV_RATIO = 0.8
# rolling_forecast_config.json -> train_ratio_in_tv (others use the default)
TRAIN_RATIO_IN_TV = {
    n: 0.75 for n in ["ETTm1", "ETTm2", "PEMS04", "PEMS08", "PEMS03", "PEMS07", "AQShunyi", "AQWan", "ETTh1", "ETTh2", "Solar"]
}
DEFAULT_TRAIN_RATIO_IN_TV = 0.875


def read_tfb_csv(path: Path) -> pd.DataFrame:
    """Read a TFB long-format csv (date, data, cols) into a wide (T, C) frame.

    Mirrors ``ts_benchmark.data.utils.read_data`` (channel order = first appearance).
    """
    raw = pd.read_csv(path)
    cols = raw["cols"].unique()
    n_points = raw["cols"].value_counts().max()
    assert n_points * len(cols) == len(raw), "unexpected TFB layout"
    wide = pd.DataFrame(
        {c: raw["data"].iloc[j * n_points : (j + 1) * n_points].to_numpy() for j, c in enumerate(cols)},
        index=pd.to_datetime(raw["date"].iloc[:n_points].to_numpy()),
    )
    assert (raw["cols"].iloc[:n_points] == cols[0]).all()
    assert wide.index.is_monotonic_increasing, "time order must be preserved"
    return wide.astype(np.float64)


@dataclass
class Splits:
    n: int
    train_end: int  # exclusive
    val_end: int  # exclusive (= train+val length)


def tfb_splits(name: str, n: int) -> Splits:
    tv = int(TV_RATIO * n)
    train = int(tv * TRAIN_RATIO_IN_TV.get(name, DEFAULT_TRAIN_RATIO_IN_TV))
    return Splits(n=n, train_end=train, val_end=tv)


def all_origins(name: str, split: str, n: int, L: int, H: int) -> np.ndarray:
    s = tfb_splits(name, n)
    if split == "val":
        lo, hi = s.train_end, s.val_end - H
    elif split == "test":
        lo, hi = s.val_end, s.n - H
    else:
        raise ValueError(split)
    lo = max(lo, L)  # require a full context window
    return np.arange(lo, hi + 1)


def select_origins(origins: np.ndarray, k: int = 25) -> np.ndarray:
    """Up to ``k`` origins spread evenly (chronologically) over the split."""
    if len(origins) <= k:
        return origins.copy()
    idx = np.unique(np.round(np.linspace(0, len(origins) - 1, k)).astype(int))
    return origins[idx]


def make_windows(values: np.ndarray, origins: np.ndarray, L: int, H: int):
    """values: (T, C) -> contexts (N, C, L), targets (N, C, H)."""
    X = np.stack([values[t - L : t].T for t in origins])
    Y = np.stack([values[t : t + H].T for t in origins])
    return X.astype(np.float32), Y.astype(np.float32)


def load(name: str, n_origins: int = 25):
    """Return the dataset and its validation/test windows."""
    L, H = DATASETS[name]
    df = read_tfb_csv(DATA_DIR / f"{name}.csv")
    values = df.to_numpy()
    assert not np.isnan(values).any(), f"{name} contains NaNs"
    s = tfb_splits(name, len(values))
    # TFB normalises metrics with a StandardScaler fit on the training part only
    mean = values[: s.train_end].mean(axis=0)
    std = values[: s.train_end].std(axis=0)
    std = np.where(std == 0, 1.0, std)

    out = {"name": name, "L": L, "H": H, "columns": list(df.columns), "splits": s, "mean": mean, "std": std}
    for split in ("val", "test"):
        avail = all_origins(name, split, len(values), L, H)
        origins = select_origins(avail, n_origins)
        X, Y = make_windows(values, origins, L, H)
        out[split] = {"origins": origins, "n_available": len(avail), "X": X, "Y": Y}
    return out


TFB_ARCHIVE_URL = (  # official TFB "forecasting" archive (link from the TFB README)
    "https://drive.usercontent.google.com/download?id=1vgpOmAygokoUt235piWKUjfwao6KwLv7&export=download&confirm=t"
)


def download(data_dir: Path = DATA_DIR) -> None:
    import tempfile
    import urllib.request
    import zipfile

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "tfb.zip"
        print("downloading TFB archive (~380 MB) ...")
        urllib.request.urlretrieve(TFB_ARCHIVE_URL, archive)
        with zipfile.ZipFile(archive) as z:
            for name in DATASETS:
                (data_dir / f"{name}.csv").write_bytes(z.read(f"forecasting/{name}.csv"))
    print(f"saved {list(DATASETS)} to {data_dir}")


if __name__ == "__main__":
    import sys

    if "--download" in sys.argv:
        download()
    for name in DATASETS:
        d = load(name)
        s = d["splits"]
        print(
            f"{name:9s} T={s.n:6d} C={len(d['columns']):3d} train<{s.train_end} val<{s.val_end} "
            f"val={len(d['val']['origins'])}/{d['val']['n_available']} test={len(d['test']['origins'])}/{d['test']['n_available']} "
            f"X={d['test']['X'].shape} Y={d['test']['Y'].shape}"
        )
