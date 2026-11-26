"""Analysis of the pipeline (experiments/pipeline.py) on the 25 TFB datasets.

    python experiments/pipeline_analysis.py [part ...]     # parts: hparam main metrics prob ablation noise gains

Reads results/raw/pipeline/metrics*.csv and writes results/analysis/. Main metric: test MAE normalised by the
training-split std; datasets are pooled through E / E(Chronos-2 MV) and summarised by the median (the arithmetic
mean is kept in the tables; θ is selected by the arithmetic mean on validation, experiments/pipeline.py).
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline as PL
from scipy import stats

from spga import benchmarks as BM
from spga import interventions as EX
from spga.baselines import BASELINES
from spga.naming import (
    COLORS,
    FAMILY,
    MARKERS,
    MV,
    PARAM_SYMBOL,
    UNIFORM,
    UV,
    family,
    label,
)
from spga.paths import ANALYSIS, HPARAM
from spga.stats import draw_cd, friedman_nemenyi, holm, wilcoxon_holm

OUT = ANALYSIS
BENCH_LABEL = {"all": "TFB"}


def savefig(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def better_arrow(ax, x=-0.25, up=False):
    y0, y1 = (0.55, 0.28) if not up else (0.28, 0.55)
    ax.annotate("better", xy=(x, y1), xytext=(x, y0), xycoords="axes fraction", rotation=90, ha="center",
                va="bottom" if not up else "top", fontsize=9, color="dimgray",
                arrowprops=dict(arrowstyle="-|>", color="dimgray", lw=1.2))


def names_map(sel) -> dict:
    """config tag -> display name of the main methods."""
    m = {"univariate": UV, "original": MV, "uniform_b0": UNIFORM}
    for k in ("M3", "M4", "M5"):
        t = PL.tag(EX.canonical(k, sel[k], [0]))
        m.setdefault(t, label(k, sel[k]))
    return m


def load():
    m = PL.read_metrics()
    sel = PL.load_sel()
    return m, sel, names_map(sel)


def test_matrix(m, nm, metric="MAE", configs=None, noise="none", r=0.0):
    t = m[(m.split == "test") & (m.noise == noise) & np.isclose(m.r.astype(float), r)]
    piv = t.pivot(index="dataset", columns="config", values=metric)
    cols = configs or [c for c in nm if c in piv.columns] + [b for b in BASELINES if b in piv.columns]
    piv = piv[cols].rename(columns=nm)
    order = [n for n in BM.datasets() if n in piv.index]
    return piv.loc[order]


def settings(err):
    return [("all", err)]


# ----------------------------------------------------------------------------- 1. hyperparameters
def hparam(m, sel, nm):
    agg = pd.read_csv(HPARAM / "hyperparameter_search_all.csv")
    selj = json.loads((HPARAM / "selected_hyperparameters.json").read_text())["selected"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for k, g in agg.groupby("method"):
        g = g.sort_values("theta")
        sym = PARAM_SYMBOL[k]
        ax.plot(g.theta, 100 * (g.mean_rel_MAE - 1), "-", marker=MARKERS[FAMILY[k]], ms=5, color=COLORS[FAMILY[k]],
                label=f"{FAMILY[k]} ({sym})")
        s = selj[k]["value"]
        y = 100 * (g[np.isclose(g.theta, s)].mean_rel_MAE.iloc[0] - 1)
        ax.plot([s], [y], marker="*", ms=16, color=COLORS[FAMILY[k]], markeredgecolor="black", zorder=5)
        ax.annotate(f"{sym}*={s:.1f}", (s, y), textcoords="offset points", fontsize=9, annotation_clip=False,
                    xytext={"M4": (-8, -21), "M5": (10, 13)}.get(k, (0, -20)), ha="center",
                    color=COLORS[FAMILY[k]])
    ax.axhline(0, color="gray", lw=1, ls="--", label=MV)
    ax.set_xlabel("Hyperparameter value")
    ax.set_ylabel("Validation MAE vs. Chronos-2 (%)")
    better_arrow(ax, x=-0.185)
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.grid(alpha=0.3)
    ax.margins(y=0.12)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    savefig(fig, OUT / "hyperparameters", "hyperparameter_search")
    t = agg.set_index(["method", "theta"])[["mean_rel_MAE", "median_rel_MAE"]].sub(1).mul(100).round(3)
    t.to_csv(OUT / "hyperparameters" / "hyperparameter_search_pct.csv")
    print(t.unstack(0)["mean_rel_MAE"].to_string())


# ----------------------------------------------------------------------------- 2. main results
def main_results(m, sel, nm):
    err = test_matrix(m, nm)
    assert err.notna().all().all(), err[err.isna().any(axis=1)]
    rows, out = [], OUT / "main"
    for key, e in settings(err):
        rel = e.div(e[MV], axis=0)
        res = friedman_nemenyi(rel)
        pw, groups = wilcoxon_holm(rel, res["avg_rank"])
        d = out / key
        d.mkdir(parents=True, exist_ok=True)
        e.to_csv(d / "errors.csv", float_format="%.6f")
        pw.to_csv(d / "wilcoxon_holm_pairs.csv", index=False, float_format="%.6g")
        s = pd.DataFrame({"Avg rank": res["avg_rank"], "#1st": (res["ranks"] == 1).sum(), "Mean E/E_MV": rel.mean(),
                          "Median improvement (%)": 100 * (1 - rel.median()),
                          "Median E/E_MV": rel.median(), "Wins vs Chronos-2 MV": (rel < 1).sum()}).sort_values("Avg rank")
        s.loc[MV, "Wins vs Chronos-2 MV"] = np.nan
        for meth in s.index:
            if meth != MV:
                p = pw[((pw.method_a == meth) & (pw.method_b == MV)) | ((pw.method_b == meth) & (pw.method_a == MV))]
                s.loc[meth, "p_Holm vs MV"] = float(p.p_holm.iloc[0])
        s.to_csv(d / "ranking.csv", float_format="%.4f")
        (d / "friedman.json").write_text(json.dumps({k: res[k] for k in ("N", "k", "chi2", "p_chi2", "p_FF", "CD")}, default=float))
        rows.append(s.reset_index(names="Method").assign(Setting=f"{BENCH_LABEL[key]} (N={len(e)})"))
        for kind in ("nemenyi", "wilcoxon_holm"):
            fig, ax = plt.subplots(figsize=(11, 4.4))
            draw_cd(ax, res, groups=None if kind == "nemenyi" else groups)
            fig.tight_layout()
            savefig(fig, d, f"cd_{kind}")
        print(f"\n=== {BENCH_LABEL[key]} N={len(e)} (Friedman p={res['p_chi2']:.1e}, CD={res['CD']:.3f})")
        print(s.round(4).to_string())
    pd.concat(rows).to_csv(out / "ranking_all_settings.csv", index=False, float_format="%.4f")


def metrics_summary(m, sel, nm):
    rows = []
    for metric in ("MAE", "RMSE", "MASE", "MAPE"):
        err = test_matrix(m, nm, metric)
        for key, e in settings(err):
            rel = e.div(e[MV], axis=0)
            rk = rel.rank(axis=1)
            for meth in e.columns:
                rows.append({"Setting": BENCH_LABEL[key], "N": len(e), "Metric": metric, "Method": meth,
                             "Avg rank": rk[meth].mean(), "Mean E/E_MV": rel[meth].mean(), "Median E/E_MV": rel[meth].median(),
                             "Wins vs Chronos-2 MV": np.nan if meth == MV else int((rel[meth] < 1).sum())})
    s = pd.DataFrame(rows)
    (OUT / "main").mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "main" / "point_metrics_summary.csv", index=False, float_format="%.4f")
    print(s[s.Setting == BENCH_LABEL["all"]].pivot_table(index="Method", columns="Metric", values="Median E/E_MV").round(4).to_string())


def prob(m, sel, nm):
    chron = [c for c in nm if c in set(m.config)]
    rows = []
    for metric in ("SQL", "coverage80", "width80"):
        e = test_matrix(m, nm, metric, configs=chron)
        for key, x in settings(e):
            for meth in x.columns:
                v = x[meth] if metric == "coverage80" else x[meth] / x[MV]
                rows.append({"Setting": BENCH_LABEL[key], "Metric": metric, "Method": meth,
                             "Mean": v.mean(), "Median": v.median(), "|cov-0.8|": (x[meth] - 0.8).abs().mean() if metric == "coverage80" else np.nan})
    s = pd.DataFrame(rows)
    (OUT / "probabilistic").mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "probabilistic" / "summary.csv", index=False, float_format="%.4f")
    e = test_matrix(m, nm, "SQL", configs=chron)
    for key, x in settings(e):
        rel = x.div(x[MV], axis=0)
        res = friedman_nemenyi(rel)
        pw, groups = wilcoxon_holm(rel, res["avg_rank"])
        pw.to_csv(OUT / "probabilistic" / f"{key}_SQL_wilcoxon_holm_pairs.csv", index=False, float_format="%.6g")
        fig, ax = plt.subplots(figsize=(11, 3.8))
        draw_cd(ax, res, groups=groups)
        fig.tight_layout()
        savefig(fig, OUT / "probabilistic", f"{key}_SQL_cd_wilcoxon_holm")
    print(s[s.Setting == BENCH_LABEL["all"]].pivot_table(index="Method", columns="Metric", values="Median").round(4).to_string())


# ----------------------------------------------------------------------------- 3. layer ablation
def ablation(m, sel, nm):
    t = m[(m.split == "test") & (m.noise == "none")]
    piv = t.pivot(index="dataset", columns="config", values="MAE")
    mv = piv["original"]
    rows, data = [], {}
    for k in ("M4", "M5"):
        for cname, blocks in EX.ABLATION.items():
            c = PL.tag(EX.canonical(k, sel[k], blocks))
            rel = (piv[c] / mv).dropna()
            data[(k, cname)] = rel
            for key, x in settings(rel.to_frame("rel")):
                rows.append({"Setting": BENCH_LABEL[key], "Method": FAMILY[k], "Blocks": cname, "N": len(x),
                             "Mean E/E_MV": x.rel.mean(), "Median E/E_MV": x.rel.median(), "Wins vs MV": int((x.rel < 1).sum())})
    s = pd.DataFrame(rows)
    (OUT / "ablation").mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "ablation" / "layer_ablation_summary.csv", index=False, float_format="%.4f")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, k in zip(axes, ("M4", "M5")):
        dd = [100 * (1 - data[(k, c)].to_numpy()) for c in EX.ABLATION]
        lo = min(np.percentile(x, 2) for x in dd)
        ax.boxplot(dd, showfliers=False, widths=0.55, medianprops={"color": COLORS[FAMILY[k]], "lw": 2})
        for i, x in enumerate(dd, 1):
            jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(x))
            ax.scatter(i + jit, np.clip(x, lo - 5, None), s=8, alpha=0.5, color=COLORS[FAMILY[k]])
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_xticks(range(1, len(EX.ABLATION) + 1),
                      [f"{c}\n{b if len(b) < 4 else '[0..11]'}\nmedian {np.median(x):+.2f}%"
                       for (c, b), x in zip(EX.ABLATION.items(), dd)], fontsize=8.5)
        ax.text(0.02, 0.97, label(k, sel[k]), transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.8"))
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Test MAE improvement vs Chronos-2 MV (%)")
    fig.tight_layout()
    savefig(fig, OUT / "ablation", "layer_ablation")
    print(s[s.Setting == BENCH_LABEL["all"]].round(4).to_string(index=False))


# ----------------------------------------------------------------------------- 4. distractors
def noise(m, sel, nm):
    keys = {PL.tag(k): nm.get(PL.tag(k), PL.tag(k)) for k in PL.noise_keys(sel)}
    t = m[(m.split == "test")]
    # clean reference with the same (shorter) context as the distractor runs
    clean = t[t.noise == "clean"].pivot(index="dataset", columns="config", values="MAE")
    noisy = t[t.noise.isin(PL.NOISE_TYPES)]
    names = sorted(set(noisy.dataset) & set(clean.index), key=BM.datasets().index)
    out = OUT / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    summ, tests = [], []
    for kind in PL.NOISE_TYPES:
        for r in (0.0, *PL.RATIOS):
            if r == 0:
                cur = clean.loc[names]
            else:
                cur = noisy[(noisy.noise == kind) & np.isclose(noisy.r, r)].pivot(index="dataset", columns="config", values="MAE")
                cur = cur.reindex(names)
            for key, idx in settings(pd.DataFrame(index=names, data={"x": 0})):
                ix = idx.index
                mv0 = clean.loc[ix, "original"]
                for c, disp in [("univariate", UV), *keys.items()]:
                    if c == "univariate":
                        e = clean.loc[ix, c]
                    else:
                        if c not in cur.columns:
                            continue
                        e = cur.loc[ix, c]
                    own0 = clean.loc[ix, c]
                    summ.append({"setting": key, "noise": kind, "r": r, "method": disp, "N": int(e.notna().sum()),
                                 "vs_clean_MV_pct": 100 * ((e / mv0).median() - 1),
                                 "vs_own_clean_pct": 100 * ((e / own0).median() - 1),
                                 "mean_vs_clean_MV_pct": 100 * ((e / mv0).mean() - 1),
                                 "mean_vs_own_clean_pct": 100 * ((e / own0).mean() - 1)})
                    if r > 0 and c != "original":
                        mvr = cur.loc[ix, "original"]
                        ok = e.notna() & mvr.notna()
                        for ref, a_, b_ in (("level", (e / mv0)[ok], (mvr / mv0)[ok]),
                                            ("degradation", (e / own0)[ok], (mvr / mv0)[ok])):
                            p = stats.wilcoxon(a_, b_).pvalue if (a_ != b_).any() else 1.0
                            tests.append({"setting": key, "kind": ref, "noise": kind, "r": r, "method": disp,
                                          "wins": int((a_ < b_).sum()), "N": int(ok.sum()), "p_raw": p})
    summ, tests = pd.DataFrame(summ), pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby(["setting", "kind"]).p_raw.transform(lambda x: holm(x.to_numpy()))
    summ.to_csv(out / "distractor_summary.csv", index=False, float_format="%.4f")
    tests.to_csv(out / "distractor_wilcoxon_vs_MV.csv", index=False, float_format="%.6g")
    order = [UV, MV, UNIFORM] + [x for x in summ.method.unique() if family(x) in ("Mix GA", "SPGA-L", "SPGA-U")]
    order = list(dict.fromkeys(order))
    for col, ylab, base in (("vs_clean_MV_pct", "Median MAE vs.\nclean Chronos-2 MV (%)", "distractor_robustness"),
                            ("vs_own_clean_pct", "Median MAE increase relative\nto no distractors (%)", "distractor_degradation")):
        for suffix, sets in (("", ["all"]),):
            fig, axes = plt.subplots(len(sets), 2, figsize=(10, 3.4 * len(sets) + 0.4), sharey="row", squeeze=False)
            for i, st in enumerate(sets):
                for j, kind in enumerate(PL.NOISE_TYPES):
                    ax = axes[i, j]
                    s = summ[(summ.setting == st) & (summ.noise == kind)]
                    for meth in order:
                        g = s[s.method == meth].sort_values("r")
                        if g.empty:
                            continue
                        ax.plot(g.r, g[col], marker=MARKERS[family(meth)], ms=5, color=COLORS[family(meth)], label=meth,
                                ls="--" if meth == UV else "-")
                    ax.set_xticks((0.0, *PL.RATIOS))
                    ax.grid(alpha=0.3)
                    ax.axhline(0, color="gray", lw=0.6)
                    if i == 0:
                        ax.set_title("White noise" if kind == "white" else "Random walk", fontsize=11)
                    if len(sets) > 1:
                        ax.text(0.02, 0.97, BENCH_LABEL[st], transform=ax.transAxes, va="top", fontsize=9,
                                bbox=dict(boxstyle="round", fc="white", ec="0.8"))
                    if i == len(sets) - 1:
                        ax.set_xlabel("Distractors per real channel (K / C)")
                    if j == 0:
                        ax.set_ylabel(ylab)
                        better_arrow(ax)
            fig.tight_layout(rect=(0, 0.08 / len(sets), 1, 1))
            h, lab = axes[0, 0].get_legend_handles_labels()
            fig.legend(h, lab, fontsize=9, loc="lower center", ncol=len(lab), frameon=False)
            savefig(fig, out, f"{base}{suffix}")
    for kind_ in ("level", "degradation"):
        test_grid(tests[(tests.setting == "all") & (tests.kind == kind_)], out,
                  "distractor_tests" if kind_ == "level" else "distractor_degradation_tests", order)
    print(summ[(summ.setting == "all") & (summ.noise == "randomwalk")].pivot_table(index="r", columns="method",
          values="vs_own_clean_pct").round(2).to_string())
    print(tests[(tests.setting == "all")].pivot_table(index=["kind", "noise", "r"], columns="method", values="p_holm").round(4).to_string())


def test_grid(t, out, name, order):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    methods = [x for x in order if x in set(t.method)]
    cols = [(k, r) for k in PL.NOISE_TYPES for r in PL.RATIOS]
    get = lambda mm, k, r, f: t[(t.method == mm) & (t.noise == k) & np.isclose(t.r, r)][f].iloc[0]
    P = np.array([[get(mm, k, r, "p_holm") for k, r in cols] for mm in methods])
    W = np.array([[get(mm, k, r, "wins") for k, r in cols] for mm in methods])
    N = int(t.N.max())
    score = np.select([P < 0.01, P < 0.05], [2, 1], 0)
    cmap = ListedColormap(["#ffffff", "#c6dbef", "#6baed6"])
    fig, ax = plt.subplots(figsize=(8.6, 0.6 + 0.7 * len(methods) + 1.6))
    im = ax.imshow(score, cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), aspect="auto")
    for i in range(len(methods)):
        for j in range(len(cols)):
            ptxt = "p < 0.001" if P[i, j] < 0.001 else f"p = {P[i, j]:.2g}" if P[i, j] < 0.995 else "p = 1"
            ax.text(j, i, f"{W[i, j]}/{N}\n{ptxt}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if P[i, j] < 0.05 else "normal")
    ax.set_xticks(range(len(cols)), [f"r = {r:g}" for _, r in cols])
    ax.set_yticks(range(len(methods)), methods)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(methods)), minor=True)
    ax.grid(which="minor", color="#d9d9d9", lw=1)
    ax.tick_params(which="both", length=0)
    ax.axvline(len(PL.RATIOS) - 0.5, color="black", lw=1.5)
    for j0, k in ((0, "White noise"), (len(PL.RATIOS), "Random walk")):
        ax.text(j0 + (len(PL.RATIOS) - 1) / 2, -0.75, k, ha="center", va="bottom", fontsize=11)
    ax.set_xlabel("Distractors per real channel (K / C)")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.2, aspect=40)
    cb.set_ticks([0, 1, 2], labels=["p ≥ 0.05 (n.s.)", "p < 0.05", "p < 0.01"])
    cb.set_label("Holm-corrected p (Wilcoxon vs Chronos-2 MV)", fontsize=9)
    fig.tight_layout()
    savefig(fig, out, name)


# ----------------------------------------------------------------------------- 5. where does SPGA help?
def gains(m, sel, nm):
    err = test_matrix(m, nm)
    imp = 100 * (1 - err.div(err[MV], axis=0))
    spga = label("M4", sel["M4"])
    rows = []
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.scatter(imp[UV], imp[spga], s=22, color=COLORS[family(spga)], alpha=0.8)
    for key, x in settings(imp):
        rho = stats.spearmanr(x[UV], x[spga])
        rows.append({"Setting": BENCH_LABEL[key], "N": len(x), "Spearman rho": rho.statistic, "p": rho.pvalue})
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Chronos-2 UV vs MV: MAE improvement (%)")
    ax.set_ylabel(f"{spga} vs MV: MAE improvement (%)")
    ax.margins(0.08)
    ax.grid(alpha=0.3)
    savefig(fig, OUT / "gains", "uv_vs_spga_gain")
    pd.DataFrame(rows).to_csv(OUT / "gains" / "spearman_uv_vs_spga.csv", index=False, float_format="%.4f")
    imp.to_csv(OUT / "gains" / "improvement_vs_MV_pct.csv", float_format="%.4f")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


PARTS = {"hparam": hparam, "main": main_results, "metrics": metrics_summary, "prob": prob, "ablation": ablation,
         "noise": noise, "gains": gains}


def run():
    m, sel, nm = load()
    for p in sys.argv[1:] or PARTS:
        print(f"\n##### {p}")
        PARTS[p](m, sel, nm)


if __name__ == "__main__":
    run()
