"""Supplementary table: the 25 TFB datasets and their protocol (spga/benchmarks.py).

    python experiments/dataset_table.py

Writes results/analysis/datasets/{datasets.csv, datasets_table.tex}. No inference.
"""

from __future__ import annotations

import pandas as pd

from spga import benchmarks as BM
from spga import data as ds
from spga.paths import ANALYSIS

OUT = ANALYSIS / "datasets"
NO_TIMESTAMPS = {"NASDAQ": "1 day$^\\dagger$", "NYSE": "1 day$^\\dagger$"}  # integer index in the TFB csv; trading days


def freq_label(index: pd.DatetimeIndex) -> str:
    mins = pd.Series(index).diff().median().total_seconds() / 60
    if mins < 60:
        return f"{int(round(mins))} min"
    if mins < 24 * 60:
        return f"{int(round(mins / 60))} h"
    days = mins / (24 * 60)
    return "1 day" if days < 2 else "1 week" if days < 8 else "1 month" if days < 40 else "1 quarter"


def frequency(name: str) -> str:
    return NO_TIMESTAMPS.get(name) or freq_label(ds.read_tfb_csv(ds.DATA_DIR / f"{name}.csv").index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = BM.summary()
    s.insert(2, "frequency", [frequency(n) for n in s.dataset])
    s.to_csv(OUT / "datasets.csv", index=False, float_format="%.2f")
    esc = lambda x: str(x).replace("_", r"\_")  # noqa: E731
    lines = [r"\begin{table*}[htbp]", r"  \centering", r"  \scriptsize",
             r"  \caption{The " + str(len(s)) + r" multivariate TFB datasets. Official chronological splits, up to "
             + str(BM.N_ORIGINS) + r" evenly spread origins in the validation and in the test split, TFB's context $L$ "
             r"(baselines) and horizon $H$; Chronos-2 sees the whole history before each origin, up to "
             + str(BM.CONTEXT) + r" points. "
             r"$^\dagger$Trading days; the TFB files carry no timestamps.}",
             r"  \label{tab:datasets}", r"  \begin{tabular}{lrrrrrr}", r"    \toprule",
             r"    Dataset & Freq. & $C$ & $L$ & $H$ & Val rows & Test rows \\", r"    \midrule"]
    for r in s.itertuples(index=False):
        lines.append(f"    {esc(r.dataset)} & {r.frequency} & {r.C} & {r.L} & {r.H} & {r.val_rows} & {r.test_rows} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]
    (OUT / "datasets_table.tex").write_text("\n".join(lines) + "\n")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
