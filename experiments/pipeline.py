"""Full pipeline on the 25 TFB datasets (spga/benchmarks.py). Resumable: every stage skips what is done.

    python experiments/pipeline.py grid        # validation: θ grid of Mix GA / SPGA-L / SPGA-U + Chronos-2 MV
    python experiments/pipeline.py select      # θ* = argmin of the mean val MAE / val MAE(MV) over the datasets
    python experiments/pipeline.py test        # test: UV, MV, Uniform GA, Mix GA(α*), SPGA-L(β*), SPGA-U(γ*)
    python experiments/pipeline.py ablation    # test: SPGA-L / SPGA-U in other blocks
    python experiments/pipeline.py baselines   # Seasonal Naive, Moving Average, Ridge (uni/multivariate)
    python experiments/pipeline.py noise       # test: distractor series (white noise / random walk), context 1024
    python experiments/pipeline.py attn        # test: statistics of the learned group attention of Chronos-2 MV

Scores go to results/raw/pipeline/metrics.csv (grid) and metrics_{stage}.csv (one row per dataset × split ×
config × distractor setting). Predictions are saved when they are small enough (results/raw/pipeline/predictions/).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import json
import time

import numpy as np
import pandas as pd
import torch

from spga import attention as att
from spga import benchmarks as BM
from spga import interventions as EX
from spga.forecasting import QUANTILES_SAVED, forecast_list
from spga.naming import FAMILY
from spga.paths import HPARAM, RAW, SELECTED

OUT = RAW / "pipeline"
PRED = OUT / "predictions"
METRICS = OUT / "metrics.csv"
MAX_SAVE = 20_000_000  # floats; larger predictions keep only their scores
UV_KEY = ("univariate",)
KEYCOLS = ["dataset", "split", "config", "noise", "r"]


def tag(key) -> str:
    return "univariate" if key == UV_KEY else EX.key_tag(key)


# ----------------------------------------------------------------------------- bookkeeping
def metric_files():
    return sorted(OUT.glob("metrics*.csv"))


def read_metrics() -> pd.DataFrame:
    """All stages (each writes its own file, so stages can run in parallel); last record wins."""
    m = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in metric_files()], ignore_index=True)
    m["noise"] = m.noise.fillna("none")
    return m.drop_duplicates(["dataset", "split", "config", "noise", "r"], keep="last")


def done() -> set:
    if not metric_files():
        return set()
    d = read_metrics()[KEYCOLS]
    return set(map(tuple, d.astype(str).values))


COLUMNS = ["dataset", "benchmark", "split", "config", "noise", "r", "K", "stage", "rows", "MAE", "RMSE", "MASE", "MAPE",
           "SQL", "coverage80", "width80"]


def record(name, split, config, s: dict, noise="none", r=0.0, K=0, stage="", rows=0):
    row = {"dataset": name, "benchmark": BM.registry()[name].bench, "split": split, "config": config,
           "noise": noise, "r": float(r), "K": K, "stage": stage, "rows": rows, **s}
    row = {c: row.get(c, np.nan) for c in COLUMNS}
    OUT.mkdir(parents=True, exist_ok=True)
    f = METRICS if stage == "grid" else OUT / f"metrics_{stage}.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


def save_pred(name, split, config, q, origins, items, suffix=""):
    if q.size > MAX_SAVE:
        return
    d = PRED / BM.slug(name)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{split}_{BM.slug(config)}{suffix}.npz", quantiles=q.astype(np.float32),
                        origins=origins, item=items)


# ----------------------------------------------------------------------------- inference
EXPLICIT_ABOVE = 2**28  # group-attention elements (tokens x heads x C^2) above which SDPA would not fit in memory


@contextmanager
def attention(pipe, method, kw, blocks, C, length, H):
    """Intervention on ``blocks``. For large groups every block uses the explicit-weights attention, computed in
    chunks of time tokens (exact: tokens are independent in group attention); untouched blocks get A' = A."""
    n_tokens = -(-length // 16) + -(-H // 16) + 1
    if n_tokens * 12 * C * C <= EXPLICIT_ABOVE:
        with att.group_attention_intervention_blocks(pipe, method, blocks, **kw):
            yield
        return
    try:
        for b in range(len(pipe.model.encoder.block)):
            if method is not None and b in blocks:
                att.install(pipe, method, block_idx=b, **kw)
            else:
                att.install(pipe, "mix_uniform", alpha=0.0, block_idx=b)
        yield
    finally:
        att.remove_all(pipe)


class Runner:
    def __init__(self, device):
        from chronos import Chronos2Pipeline
        self.pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
        self.pipe.model.eval()
        for p in self.pipe.model.parameters():
            p.requires_grad_(False)
        self.ref = {k: v.detach().clone() for k, v in self.pipe.model.state_dict().items()}

    def predict(self, ctx: list, H, key, length=BM.CONTEXT):
        """ctx: list of (C, L_i) windows (spga/benchmarks.py:contexts)."""
        bs = max(256, ctx[0].shape[0])
        att.remove_all(self.pipe)
        if key == UV_KEY:
            q = forecast_list(self.pipe, ctx, H, "univariate", 256, length)  # groups of 1: batch size only bounds memory
        else:
            method, kw, blocks = EX.key_to_intervention(key)
            L = min(length, max(c.shape[1] for c in ctx))
            with attention(self.pipe, method, kw, blocks, ctx[0].shape[0], L, H):
                q = forecast_list(self.pipe, ctx, H, "multivariate", bs, length)
        assert np.isfinite(q).all()
        return q


class LazyRunner:
    def __init__(self, device):
        self.device, self.r = device, None

    def __getattr__(self, k):
        if self.r is None:
            self.r = Runner(self.device)
        return getattr(self.r, k)


def run_keys(r, names, split, keys, stage):
    have = done()
    for name in names:
        todo = [k for k in keys if (name, split, tag(k), "none", "0.0") not in have]
        if not todo:
            continue
        d = BM.load(name)
        sp = d[split]
        if sp is None:
            continue
        ctx = BM.contexts(d, split)
        for key in todo:
            t0 = time.time()
            q = r.predict(ctx, d["H"], key)
            save_pred(name, split, tag(key), q, sp["origins"], sp["item"])
            s = BM.score(sp, q)
            record(name, split, tag(key), s, stage=stage, rows=len(sp["origins"]))
            print(f"[{stage}] {name:34s} {split:4s} {tag(key):24s} MAE={s['MAE']:.4f} ({time.time() - t0:.1f}s)", flush=True)
        torch.cuda.empty_cache()


def grid_keys():
    keys = [("original",)]
    for m in ("M3", "M4", "M5"):
        for th in EX.GRID:
            keys.append(EX.canonical(m, th, [0]))
    return list(dict.fromkeys(keys))


def load_sel() -> dict:
    return {m: v["value"] for m, v in json.loads(SELECTED.read_text())["selected"].items()}


def test_keys(sel):
    keys = [UV_KEY, ("original",), ("uniform", (0,))] + [EX.canonical(m, sel[m], [0]) for m in ("M3", "M4", "M5")]
    return list(dict.fromkeys(keys))


# ----------------------------------------------------------------------------- stages
def grid(a):
    names = a.datasets or BM.datasets()
    run_keys(LazyRunner(a.device), names, "val", grid_keys(), "grid")


def select(a):
    m = read_metrics()
    v = m[(m.split == "val") & (m.noise == "none")]
    piv = v.pivot(index="dataset", columns="config", values="MAE")
    names = BM.datasets()
    missing = [n for n in names if n not in piv.index]
    assert not missing, f"validation grid incomplete: {missing}"
    piv = piv.loc[names]
    rows = []
    for mth in ("M3", "M4", "M5"):
        for th in EX.GRID:
            c = tag(EX.canonical(mth, th, [0]))
            rel = piv[c] / piv["original"]
            rows += [{"dataset": n, "benchmark": BM.registry()[n].bench, "method": mth, "theta": th, "rel_MAE": x}
                     for n, x in rel.items()]
    per = pd.DataFrame(rows)
    HPARAM.mkdir(parents=True, exist_ok=True)
    assert per.groupby(["method", "theta"]).rel_MAE.count().eq(len(names)).all(), "NaN in the grid"
    per.to_csv(HPARAM / "hyperparameter_search_all_per_dataset.csv", index=False, float_format="%.6f")
    agg = per.groupby(["method", "theta"]).rel_MAE.agg(mean_rel_MAE_datasets="mean", median_rel_MAE="median").reset_index()
    agg["mean_rel_MAE"] = agg.mean_rel_MAE_datasets
    sel = {}
    param = {"M3": "alpha", "M4": "beta", "M5": "gamma"}
    for mth, g in agg.groupby("method"):
        cand = g[np.isclose(g.mean_rel_MAE, g.mean_rel_MAE.min(), rtol=0, atol=1e-12)]
        th = float(cand.iloc[(cand.theta - 0.5).abs().argmin()].theta)
        r = g[np.isclose(g.theta, th)].iloc[0]
        sel[mth] = {"name": FAMILY[mth], "param": param[mth], "value": th, "mean_rel_val_MAE": float(r.mean_rel_MAE),
                    "median_rel_val_MAE": float(r.median_rel_MAE)}
    agg["selected"] = [sel[mm]["value"] == th for mm, th in zip(agg.method, agg.theta)]
    agg.to_csv(HPARAM / "hyperparameter_search_all.csv", index=False, float_format="%.6f")
    counts = per.drop_duplicates("dataset").benchmark.value_counts().to_dict()
    SELECTED.write_text(json.dumps({
        "criterion": f"argmin_theta of the arithmetic mean over the datasets ({counts}) of val MAE / val MAE of Chronos-2 MV; MAE normalised by the training-part std; "
                     f"up to {BM.N_ORIGINS} validation origins per item; Chronos-2 context up to {BM.CONTEXT}; ties -> closest to 0.5",
        "selected_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selected": sel}, indent=1, ensure_ascii=False))
    print((100 * (agg.pivot(index="theta", columns="method", values="mean_rel_MAE") - 1)).round(3).to_string())
    print(json.dumps(sel, indent=1, ensure_ascii=False))


def test(a):
    names = a.datasets or BM.datasets()
    run_keys(LazyRunner(a.device), names, "test", test_keys(load_sel()), "test")


def ablation(a):
    sel = load_sel()
    keys = [EX.canonical(m, sel[m], blocks) for m in ("M4", "M5") for blocks in EX.ABLATION.values()]
    run_keys(LazyRunner(a.device), a.datasets or BM.datasets(), "test", keys, "ablation")


def _row_filled(d, split):
    """Ground truth from the interpolated series (for the baselines' own selection only)."""
    sp, f = d[split], d["items"]["filled"]
    return np.stack([f[i][t: t + d["H"]].T for i, t in zip(sp["item"], sp["origins"])])


def baselines(a):
    from spga import baselines as B
    names = a.datasets or BM.datasets()
    have = done()
    sel_file = OUT / "baselines_selected.json"
    chosen_all = json.loads(sel_file.read_text()) if sel_file.exists() else {}
    for name in names:
        if all((name, "test", b, "none", "0.0") in have for b in B.BASELINES):
            continue
        t0 = time.time()
        d = BM.load(name)
        spec = BM.registry()[name]
        # z-score per item with its training part; fit on the concatenated training parts
        f, te = d["items"]["filled"], d["items"]["train_end"]
        mu = [x[:e].mean(0) for x, e in zip(f, te)]
        sd = [np.where(x[:e].std(0) > 0, x[:e].std(0), 1.0) for x, e in zip(f, te)]
        Z = np.concatenate([(x[:e] - m_) / s_ for x, e, m_, s_ in zip(f, te, mu, sd)])
        z = lambda A, it: (A - np.stack(mu)[it][:, :, None]) / np.stack(sd)[it][:, :, None]
        val, tst = d["val"], d["test"]
        ctx_v = z(val["X"].astype(np.float64), val["item"])
        y_v = z(_row_filled(d, "val"), val["item"])
        m = spec.period if spec.period <= d["L"] else 1  # a full seasonal period must fit in the context
        preds, chosen = B.select_and_predict(Z, ctx_v, y_v, [z(tst["X"].astype(np.float64), tst["item"])], d["H"],
                                             m, d["L"])
        M, S = np.stack(mu)[tst["item"]][:, :, None], np.stack(sd)[tst["item"]][:, :, None]
        for b, (pt,) in preds.items():
            raw = pt * S + M
            q = np.repeat(raw[:, :, None, :], len(QUANTILES_SAVED), axis=2)
            save_pred(name, "test", b, q, tst["origins"], tst["item"])
            record(name, "test", b, BM.score(tst, q, prob=False), stage="baselines", rows=len(q))
        chosen_all[name] = chosen
        sel_file.write_text(json.dumps(chosen_all, indent=1, default=float))
        print(f"[baselines] {name:34s} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


NOISE_TYPES, RATIOS = ("white", "randomwalk"), (0.5, 1.0, 2.0)


def noise_keys(sel):
    keys = [("original",), ("uniform", (0,))] + [EX.canonical(m, sel[m], [0]) for m in ("M3", "M4", "M5")]
    return list(dict.fromkeys(keys))


NOISE_CONTEXT = 1024  # shorter context in the distractor experiment (cost); its clean reference uses the same


def noise_contexts(d, kind, K, seed):
    """Clean windows (C, L_i), L_i <= NOISE_CONTEXT, plus K distractor series of the same length per window.
    Distractors: N(0, 1) (white) or its cumulative sum (random walk); one generator per row (seed + row index)."""
    out = []
    for i, c in enumerate(BM.contexts(d, "test", NOISE_CONTEXT)):
        e = np.random.default_rng([*seed, i]).standard_normal((K, NOISE_CONTEXT)).astype(np.float32)
        e = (e if kind == "white" else np.cumsum(e, axis=-1))[:, NOISE_CONTEXT - c.shape[1]:]
        out.append(np.concatenate([c, e]))
    return out


def noise(a):
    sel = load_sel()
    keys = noise_keys(sel)
    names = a.datasets or BM.datasets()
    have = done()
    r = LazyRunner(a.device)
    for di, name in enumerate(BM.datasets()):
        if name not in names:
            continue
        d = None
        # clean reference with the same (shorter) context, incl. Chronos-2 UV (which never sees distractors)
        todo = [k for k in [UV_KEY, *keys] if (name, "test", tag(k), "clean", "0.0") not in have]
        if todo:
            d = BM.load(name)
            ctx = BM.contexts(d, "test", NOISE_CONTEXT)
            for key in todo:
                t0 = time.time()
                q = r.predict(ctx, d["H"], key, NOISE_CONTEXT)
                record(name, "test", tag(key), BM.score(d["test"], q, prob=False), noise="clean", stage="noise",
                       rows=len(q))
                print(f"[noise] {name:34s} clean      {tag(key):22s} ({time.time() - t0:.1f}s)", flush=True)
        for ki, kind in enumerate(NOISE_TYPES):
            for ratio in RATIOS:
                todo = [k for k in keys if (name, "test", tag(k), kind, str(ratio)) not in have]
                if not todo:
                    continue
                d = d or BM.load(name)
                C = d["test"]["X"].shape[1]
                K = max(1, int(round(ratio * C)))
                ctx = noise_contexts(d, kind, K, [di, ki, int(10 * ratio)])
                for key in todo:
                    t0 = time.time()
                    method, kw, blocks = EX.key_to_intervention(key)
                    att.remove_all(r.pipe)
                    bs = max(256, C + K)
                    with attention(r.pipe, method, kw, blocks, C + K, NOISE_CONTEXT, d["H"]):
                        q = forecast_list(r.pipe, ctx, d["H"], "multivariate", bs, NOISE_CONTEXT)
                    q = q[:, :C]
                    assert np.isfinite(q).all()
                    record(name, "test", tag(key), BM.score(d["test"], q, prob=False), noise=kind, r=ratio, K=K,
                           stage="noise", rows=len(q))
                    print(f"[noise] {name:34s} {kind:10s} r={ratio:.1f} K={K:5d} {tag(key):22s} ({time.time() - t0:.1f}s)",
                          flush=True)
                    torch.cuda.empty_cache()


def attn(a):
    from spga import attention_stats as EA
    out = OUT / "attention"
    out.mkdir(parents=True, exist_ok=True)
    r = None
    for name in a.datasets or BM.datasets():
        f = out / f"{BM.slug(name)}.npz"
        if f.exists():
            continue
        r = r or Runner(a.device)
        d = BM.load(name)
        ctx = BM.contexts(d, "test")
        st = EA.AttnStats()
        att.remove_all(r.pipe)
        EA.install_capture(r.pipe, st)
        t0 = time.time()
        with torch.no_grad():
            forecast_list(r.pipe, ctx, d["H"], "multivariate", max(256, ctx[0].shape[0]), BM.CONTEXT)
        att.remove_all(r.pipe)
        sums = torch.stack([st.sums[b] for b in range(len(st.sums))]).cpu().numpy()
        counts = torch.stack([st.counts[b] for b in range(len(st.counts))]).cpu().numpy()
        np.savez_compressed(f, sums=sums, counts=counts, metrics=np.array(EA.METRICS_ATTN), H=d["H"], C=ctx[0].shape[0])
        print(f"[attn] {name:34s} C={ctx[0].shape[0]} ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["grid", "select", "test", "ablation", "baselines", "noise", "attn"])
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"grid": grid, "select": select, "test": test, "ablation": ablation, "baselines": baselines,
     "noise": noise, "attn": attn}[a.stage](a)


if __name__ == "__main__":
    main()
