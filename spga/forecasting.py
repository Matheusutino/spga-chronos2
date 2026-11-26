"""Forecasting with a frozen Chronos-2 pipeline on (N, C, L) context windows."""

from __future__ import annotations

import numpy as np
import torch

QUANTILES_SAVED = (0.1, 0.5, 0.9)


def forecast_list(pipe, contexts: list, H: int, mode: str, batch_size: int, context_length: int,
                  chunk_series: int = 50_000) -> np.ndarray:
    """Quantile forecasts for windows with different context lengths: contexts[i] is (C, L_i).

    Windows are sorted by length so that each batch is padded only to its own longest window (the pipeline
    left-pads with NaN = missing), processed in chunks of about ``chunk_series`` series, and returned in the
    input order with shape (N, C, n_quantiles, H)."""
    q_idx = [pipe.quantiles.index(q) for q in QUANTILES_SAVED]
    N, C = len(contexts), contexts[0].shape[0]
    order = np.argsort([c.shape[1] for c in contexts], kind="stable")
    out = np.empty((N, C, len(QUANTILES_SAVED), H), dtype=np.float32)
    step = max(1, chunk_series // C)
    for s in range(0, N, step):
        idx = order[s: s + step]
        if mode == "univariate":
            items = [torch.from_numpy(np.ascontiguousarray(contexts[i][c])) for i in idx for c in range(C)]
            preds = pipe.predict(items, prediction_length=H, batch_size=batch_size, context_length=context_length,
                                 cross_learning=False)
            q = torch.stack([p[0] for p in preds]).reshape(len(idx), C, -1, H)
        else:
            items = [torch.from_numpy(np.ascontiguousarray(contexts[i])) for i in idx]
            preds = pipe.predict(items, prediction_length=H, batch_size=batch_size, context_length=context_length,
                                 cross_learning=False)
            q = torch.stack(preds)
        out[idx] = q[:, :, q_idx].numpy()
    return out
