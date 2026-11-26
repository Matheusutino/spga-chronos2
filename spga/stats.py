"""Statistical comparison of forecasting methods over datasets (Demšar 2006; Benavoli et al. 2016).

Friedman test with the Iman-Davenport correction, Nemenyi critical difference, pairwise Wilcoxon
signed-rank tests with Holm correction, and critical-difference (CD) diagrams.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def friedman_nemenyi(errors: pd.DataFrame, alpha: float = 0.05) -> dict:
    """errors: (datasets x methods). Returns ranks, Friedman/Iman-Davenport stats and CD."""
    N, k = errors.shape
    ranks = errors.rank(axis=1, method="average")
    R = ranks.mean()
    chi2 = 12 * N / (k * (k + 1)) * ((R**2).sum() - k * (k + 1) ** 2 / 4)
    p_chi2 = stats.chi2.sf(chi2, k - 1)
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2)  # Iman-Davenport correction
    p_ff = stats.f.sf(ff, k - 1, (k - 1) * (N - 1))
    # sanity check against scipy (identical when there are no ties)
    scipy_chi2, _ = stats.friedmanchisquare(*[errors[c].to_numpy() for c in errors.columns])
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, math.inf) / math.sqrt(2)
    cd = q_alpha * math.sqrt(k * (k + 1) / (6 * N))
    return {"N": N, "k": k, "ranks": ranks, "avg_rank": R.sort_values(), "chi2": chi2, "p_chi2": p_chi2,
            "scipy_chi2": scipy_chi2, "FF": ff, "p_FF": p_ff, "q_alpha": q_alpha, "CD": cd, "alpha": alpha}


def cliques(avg_rank: pd.Series, cd: float) -> list[tuple[int, int]]:
    """Maximal runs of consecutive methods (sorted by rank) whose rank span is <= CD."""
    r = avg_rank.to_numpy()
    out = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in out):
            out.append((i, j))
    return out


def draw_cd(ax, res: dict, groups=None, labels: dict | None = None):
    """groups: list of (first, last) index runs over methods sorted by rank; None -> Nemenyi CD cliques."""
    R = res["avg_rank"]
    names = [(labels or {}).get(m, m) for m in R.index]
    vals = R.to_numpy()
    k, cd = res["k"], res["CD"]
    lo, hi = 1, k

    ax.set_xlim(-0.5, k + 1.5)
    n_left = math.ceil(k / 2)
    ax.set_ylim(-(max(n_left, k - n_left) + 0.6), 2.2)
    ax.axis("off")

    # rank axis
    y0 = 0.0
    ax.plot([lo, hi], [y0, y0], color="black", lw=1.2)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y0, y0 + 0.18], color="black", lw=1.2)
        ax.text(t, y0 + 0.35, str(t), ha="center", va="bottom", fontsize=10)
    for t in np.arange(lo + 0.5, hi, 1.0):
        ax.plot([t, t], [y0, y0 + 0.09], color="black", lw=0.8)

    # CD bar (Nemenyi only)
    yc = 1.55
    if groups is not None:
        cd = None
    if cd is not None:
        ax.plot([lo, lo + cd], [yc, yc], color="black", lw=1.6)
        for x in (lo, lo + cd):
            ax.plot([x, x], [yc - 0.1, yc + 0.1], color="black", lw=1.6)
        ax.text(lo + cd / 2, yc + 0.15, f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=10)

    # direction: rank 1 is the best
    xa = hi - 0.2
    ax.annotate("", xy=(xa - 2.0, yc), xytext=(xa, yc),
                arrowprops=dict(arrowstyle="-|>", color="dimgray", lw=1.4, mutation_scale=14))
    ax.text(xa - 1.0, yc + 0.15, "lower is better", ha="center", va="bottom", fontsize=10, color="dimgray")

    # method labels: best half to the left, worst half to the right
    for i, (name, v) in enumerate(zip(names, vals)):
        if i < n_left:
            yl = -(i + 1.2)
            x_end, ha = lo - 0.3, "right"
        else:
            yl = -(k - i + 0.2)
            x_end, ha = hi + 0.3, "left"
        ax.plot([v, v, x_end], [y0, yl, yl], color="black", lw=0.9)
        ax.text(x_end + (-0.05 if ha == "right" else 0.05), yl, f"{name}  ({v:.2f})" if ha == "left" else f"({v:.2f})  {name}",
                ha=ha, va="center", fontsize=9.5)

    # cliques (not significantly different groups)
    for n, (a, b) in enumerate(cliques(R, cd) if groups is None else groups):
        yb = -0.35 - 0.22 * n
        ax.plot([vals[a] - 0.04, vals[b] + 0.04], [yb, yb], color="#c0392b", lw=3.2, solid_capstyle="round")

    # no title: test details (Friedman, CD, Holm family) are in the JSON/CSV outputs and the caption
    return


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def wilcoxon_holm(errors: pd.DataFrame, avg_rank: pd.Series, alpha: float = 0.05):
    """Pairwise two-sided Wilcoxon signed-rank tests over datasets, Holm-corrected.

    Returns the pair table and the groups (runs of consecutive methods, sorted by
    average rank, in which no pair differs significantly) for the CD diagram.
    """
    ms = list(avg_rank.index)
    rows = []
    for i, a in enumerate(ms):
        for b in ms[i + 1 :]:
            identical = bool(np.allclose(errors[a], errors[b], rtol=0, atol=0))
            if identical:  # e.g. M3 with alpha*=1 == M2: test undefined, never different
                stat, p = np.nan, 1.0
            else:
                stat, p = stats.wilcoxon(errors[a], errors[b], alternative="two-sided")
            rows.append({"method_a": a, "method_b": b, "rank_a": avg_rank[a], "rank_b": avg_rank[b],
                         "median_err_diff": float(np.median(errors[a] - errors[b])),
                         "a_better_on": int((errors[a] < errors[b]).sum()), "W": stat, "p_raw": p,
                         "identical": identical})
    pw = pd.DataFrame(rows)
    # Holm over the non-trivial comparisons only
    pw["p_holm"] = 1.0
    nt = ~pw.identical
    pw.loc[nt, "p_holm"] = holm(pw.loc[nt, "p_raw"].to_numpy())
    pw["significant"] = pw.p_holm < alpha
    sig = {frozenset((a, b)) for a, b, s in zip(pw.method_a, pw.method_b, pw.significant) if s}

    groups = []
    for i in range(len(ms)):
        j = i
        while j + 1 < len(ms) and all(frozenset((ms[x], ms[j + 1])) not in sig for x in range(i, j + 1)):
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    return pw, groups
