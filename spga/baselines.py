"""Simple reference baselines: Seasonal Naive, Moving Average, univariate Ridge, multivariate Ridge.

Models (all on z-scored data, point forecasts; experiments/pipeline.py baselines):
  * Seasonal Naive  y[t+h] = y[t+h-m·ceil(h/m)]   m = calendar period if a full period fits in L, else 1
  * Moving Average  y[t+h] = mean(y[t-k:t])        k selected on validation
  * Ridge (univ.)   one ridge per channel, last p values of that channel -> next H values
  * Ridge (MV)      one joint ridge, last q values of ALL channels -> next H values of all channels
                    (direct VAR(q) with ridge); q·C <= 4096 features
Ridge models: intercept (centering), penalty λ·n·||W||², λ and the number of lags selected on the validation
origins (normalised MAE). Fitted on the training split only; the context never exceeds TFB's L.
"""

from __future__ import annotations

import numpy as np
import torch

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
MAX_FEATURES_MV = 4096
MAX_TRAIN_WINDOWS = 20000
BASELINES = ["Seasonal Naive", "Moving Average", "Ridge (univariate)", "Ridge (multivariate)"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- models
def seasonal_naive(ctx: np.ndarray, H: int, m: int) -> np.ndarray:
    """ctx (N, C, L) -> (N, C, H)."""
    m = max(1, min(m, ctx.shape[-1]))
    last = ctx[..., -m:]
    return last[..., np.arange(H) % m]


def moving_average(ctx: np.ndarray, H: int, k: int) -> np.ndarray:
    return np.repeat(ctx[..., -k:].mean(-1, keepdims=True), H, axis=-1)


def train_origins(T: int, p: int, H: int) -> np.ndarray:
    """Origins t (targets Z[t:t+H], inputs Z[t-p:t]) fully inside a length-T series, evenly thinned."""
    o = np.arange(p, T - H + 1)
    if len(o) > MAX_TRAIN_WINDOWS:
        o = o[np.unique(np.round(np.linspace(0, len(o) - 1, MAX_TRAIN_WINDOWS)).astype(int))]
    return o


def _solve(G, B, n, lam):
    """Ridge solution (G + λ n I)^-1 B (G: (..., F, F), B: (..., F, O))."""
    A = G + (lam * n) * torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
    L, info = torch.linalg.cholesky_ex(A)
    if bool((info != 0).any()):
        return torch.linalg.solve(A, B)
    return torch.cholesky_solve(B, L)


def _solve_all(G, B, n, lams):
    return {lam: _solve(G, B, n, lam) for lam in lams}


def fit_ridge_uni(Z: np.ndarray, p: int, H: int, lams) -> dict:
    """Per-channel ridge. Z (T, C) z-scored fit series. Returns {λ: (W (C,p,H), mx (C,p), my (C,H))}."""
    T, C = Z.shape
    o = torch.as_tensor(train_origins(T, p, H), device=DEV)
    Zt = torch.as_tensor(Z.T, dtype=torch.float64, device=DEV)  # (C, T)
    idx = o[:, None] + torch.arange(-p, H, device=DEV)[None]  # (n, p+H)
    n = len(o)
    chunk = max(1, int(1.5e9 // (n * (p + H) * 8)))
    res = {lam: ([], [], []) for lam in lams}
    for c0 in range(0, C, chunk):
        w = Zt[c0:c0 + chunk][:, idx]  # (c, n, p+H)
        X, Y = w[..., :p], w[..., p:]
        mx, my = X.mean(1), Y.mean(1)
        Xc, Yc = X - mx[:, None], Y - my[:, None]
        G = Xc.transpose(1, 2) @ Xc
        B = Xc.transpose(1, 2) @ Yc
        for lam, W in _solve_all(G, B, n, lams).items():
            res[lam][0].append(W)
            res[lam][1].append(mx)
            res[lam][2].append(my)
        del w, X, Y, Xc, Yc, G, B
    return {lam: tuple(torch.cat(v) for v in vals) for lam, vals in res.items()}


def predict_ridge_uni(model, ctx: np.ndarray) -> np.ndarray:
    W, mx, my = model
    p = W.shape[1]
    X = torch.as_tensor(ctx[..., -p:], dtype=torch.float64, device=DEV)  # (N, C, p)
    Y = torch.einsum("ncp,cph->nch", X - mx[None], W) + my[None]
    return Y.cpu().numpy()


def ridge_mv_stats(Z: np.ndarray, q: int, H: int) -> dict:
    """Sufficient statistics of the joint ridge on the last q values of all C channels -> next H values of all channels."""
    T, C = Z.shape
    F, O = q * C, H * C
    o = torch.as_tensor(train_origins(T, q, H), device=DEV)
    n = len(o)
    Zt = torch.as_tensor(Z, dtype=torch.float64, device=DEV)  # (T, C)
    G = torch.zeros(F, F, dtype=torch.float64, device=DEV)
    B = torch.zeros(F, O, dtype=torch.float64, device=DEV)
    sx = torch.zeros(F, dtype=torch.float64, device=DEV)
    sy = torch.zeros(O, dtype=torch.float64, device=DEV)
    ax, ay = torch.arange(-q, 0, device=DEV), torch.arange(0, H, device=DEV)
    chunk = max(1, int(5e8 // ((F + O) * 8)))
    for s in range(0, n, chunk):
        oo = o[s:s + chunk]
        X = Zt[oo[:, None] + ax[None]].reshape(len(oo), F)  # (b, q*C), lag-major
        Y = Zt[oo[:, None] + ay[None]].reshape(len(oo), O)  # (b, H*C), horizon-major
        G += X.T @ X
        B += X.T @ Y
        sx += X.sum(0)
        sy += Y.sum(0)
    mx, my = sx / n, sy / n
    G -= n * torch.outer(mx, mx)
    B -= n * torch.outer(mx, my)
    return {"G": G, "B": B, "n": n, "mx": mx, "my": my, "q": q, "H": H, "C": C}


def ridge_mv_solve(st: dict, lam: float):
    """One λ at a time: W is (q·C, H·C), which is GBs for large C."""
    return (_solve(st["G"], st["B"], st["n"], lam), st["mx"], st["my"], st["q"], st["H"], st["C"])


def predict_ridge_mv(model, ctx: np.ndarray) -> np.ndarray:
    W, mx, my, q, H, C = model
    X = torch.as_tensor(ctx[..., -q:], dtype=torch.float64, device=DEV).transpose(1, 2).reshape(len(ctx), q * C)
    Y = (X - mx) @ W + my  # (N, H*C)
    return Y.reshape(len(ctx), H, C).transpose(1, 2).cpu().numpy()


def mae(a, b):
    return float(np.abs(a - b).mean())


def select_and_predict(Z_fit, ctx_val, y_val, ctx_eval_list, H, m, max_ctx, log=None):
    """Select each baseline's hyperparameters on (ctx_val, y_val) (z-scale) and predict every ctx in
    ctx_eval_list. Models with parameters are fitted on Z_fit. Returns (preds {name: [arrays]}, chosen)."""
    T, C = Z_fit.shape
    preds, chosen = {}, {}

    preds["Seasonal Naive"] = [seasonal_naive(c, H, m) for c in ctx_eval_list]
    chosen["Seasonal Naive"] = {"m": int(min(m, max_ctx)), "val_MAE": mae(seasonal_naive(ctx_val, H, m), y_val)}

    ks = sorted({k for k in [2 ** i for i in range(1, 13)] + [m, max_ctx] if 2 <= k <= max_ctx})
    sc = {k: mae(moving_average(ctx_val, H, k), y_val) for k in ks}
    k = min(sc, key=sc.get)
    preds["Moving Average"] = [moving_average(c, H, k) for c in ctx_eval_list]
    chosen["Moving Average"] = {"k": k, "val_MAE": sc[k]}

    cap_p = min(max_ctx, max(2, (T - H) // 3))
    ps = sorted({min(x, cap_p) for x in (max_ctx // 8, max_ctx // 4, max_ctx // 2, max_ctx, H, 2 * H, m, 2 * m)
                 if x >= 2})
    best = (np.inf, None, None, None)
    for p in ps:
        models = fit_ridge_uni(Z_fit, p, H, LAMBDAS)
        for lam, mdl in models.items():
            s = mae(predict_ridge_uni(mdl, ctx_val), y_val)
            if s < best[0]:
                best = (s, p, lam, mdl)
        del models
    preds["Ridge (univariate)"] = [predict_ridge_uni(best[3], c) for c in ctx_eval_list]
    chosen["Ridge (univariate)"] = {"p": best[1], "lambda": best[2], "val_MAE": best[0]}

    qmax = min(cap_p, MAX_FEATURES_MV // C)
    qs = sorted({min(x, qmax) for x in [2 ** i for i in range(0, 12)] + [max_ctx] if x >= 1}) if qmax >= 1 else [1]
    best = (np.inf, None, None, None)
    for q in qs:
        st = ridge_mv_stats(Z_fit, q, H)
        for lam in LAMBDAS:
            mdl = ridge_mv_solve(st, lam)
            s = mae(predict_ridge_mv(mdl, ctx_val), y_val)
            if s < best[0]:
                best = (s, q, lam, mdl)
            del mdl
        del st
        torch.cuda.empty_cache()
    preds["Ridge (multivariate)"] = [predict_ridge_mv(best[3], c) for c in ctx_eval_list]
    chosen["Ridge (multivariate)"] = {"q": best[1], "lambda": best[2], "features": best[1] * C, "val_MAE": best[0]}
    if log:
        log(chosen)
    return preds, chosen
