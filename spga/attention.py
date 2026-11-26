"""Inference-time modulation of Chronos-2 Group Attention.

The intervention is applied to the MHA module of the *group* self-attention of a
chosen encoder block (``model.encoder.block[i].layer[1].self_attention``) by
shadowing its ``_eager_attention`` / ``_sdpa_attention`` methods with an
instance attribute. Nothing in the installed library is modified, and removing
the instance attributes restores the original class methods exactly.

The patched path always computes explicit attention weights (eager), even when
the model is configured to use SDPA, so that the weights can be modified:

    A  = softmax(Q K^T + M)          (no 1/sqrt(d_k), as in Chronos-2)
    A' = f(A, U, I)                  (intervention, after softmax)
    Y  = A' V                        (W_O is applied by the caller, unchanged)

Methods (``U`` = uniform over valid keys, ``I`` = attention to itself only):
    "uniform"        A' = U
    "mix_uniform"    A' = (1 - alpha) A + alpha U
    "self_learned"   A' = (1 - gamma) I + gamma A
    "self_uniform"   A' = (1 - gamma) I + gamma U

Edge cases (never hit with fully observed inputs, but handled for safety):
    * a query row with no valid key keeps the original A row;
    * if the query's own token is masked, I is not a valid distribution, so the
      self-anchored methods fall back to the non-anchor term (A or U).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

METHODS = ("uniform", "mix_uniform", "self_learned", "self_uniform")


def valid_from_additive_mask(mask: torch.Tensor) -> torch.Tensor:
    """Chronos-2 masks are additive: 0 for valid, finfo.min for invalid."""
    return mask > torch.finfo(mask.dtype).min / 2


def uniform_attention(valid: torch.Tensor) -> torch.Tensor:
    """Row-normalised uniform distribution over valid keys (zero rows if none)."""
    v = valid.to(torch.float32)
    return v / v.sum(dim=-1, keepdim=True).clamp_min(1.0)


def identity_attention(valid: torch.Tensor) -> torch.Tensor:
    """Attention to itself only, restricted to positions where self is a valid key."""
    q, k = valid.shape[-2:]
    assert q == k, "self-attention requires square attention matrices"
    eye = torch.eye(q, dtype=torch.bool, device=valid.device)
    return (valid & eye).to(torch.float32)


def modulate_attention(
    attn: torch.Tensor,
    valid: torch.Tensor,
    method: str,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> torch.Tensor:
    """Apply an intervention to post-softmax attention weights.

    attn:  (..., q, k) row-stochastic attention weights.
    valid: boolean tensor broadcastable to ``attn`` (True = key may be attended).
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if not 0.0 <= alpha <= 1.0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("alpha and gamma must lie in [0, 1]")

    dtype = attn.dtype
    A = attn.float()
    valid = valid.expand_as(A) if valid.shape != A.shape else valid
    U = uniform_attention(valid)
    row_has_valid = valid.any(dim=-1, keepdim=True)

    if method == "uniform":
        out = U
    elif method == "mix_uniform":
        out = (1.0 - alpha) * A + alpha * U
    else:
        other = A if method == "self_learned" else U
        I = identity_attention(valid)
        self_valid = I.sum(dim=-1, keepdim=True) > 0
        anchor = torch.where(self_valid, I, other)
        out = (1.0 - gamma) * anchor + gamma * other

    out = torch.where(row_has_valid, out, A)
    return out.to(dtype)


MAX_CHUNK_ELEMENTS = 2**27  # bound on attention-matrix elements processed at once


def _make_patched_attention(mha: nn.Module, method: str, alpha: float, gamma: float, store: dict | None):
    def attend(query_states, key_states, value_states, mask):
        # identical to MHA._eager_attention up to the intervention
        scores = torch.matmul(query_states, key_states.transpose(3, 2))
        scores = scores + mask
        attn = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn = modulate_attention(attn, valid_from_additive_mask(mask), method, alpha, gamma)
        attn = nn.functional.dropout(attn, p=mha.dropout, training=mha.training)
        return torch.matmul(attn, value_states), attn

    def patched(query_states, key_states, value_states, mask):
        # In group attention dim 0 indexes time tokens, which are independent of each
        # other, so processing them in chunks is exact and bounds memory for large C.
        b, h, q, _ = query_states.shape
        k = key_states.shape[2]
        chunk = max(1, MAX_CHUNK_ELEMENTS // (h * q * k))
        if h * q * k > MAX_CHUNK_ELEMENTS:
            # one token does not fit: heads are independent too (A' is computed per head), so split them as well
            hc = max(1, MAX_CHUNK_ELEMENTS // (q * k))
            mask = mask.expand(b, *mask.shape[1:])
            out = torch.cat([
                torch.cat([
                    attend(query_states[i : i + 1, j : j + hc], key_states[i : i + 1, j : j + hc],
                           value_states[i : i + 1, j : j + hc],
                           mask[i : i + 1] if mask.shape[1] == 1 else mask[i : i + 1, j : j + hc])[0]
                    for j in range(0, h, hc)
                ], dim=1)
                for i in range(b)
            ])
            attn = None
        elif chunk >= b:
            out, attn = attend(query_states, key_states, value_states, mask)
        else:
            mask = mask.expand(b, *mask.shape[1:])
            outs = [
                attend(query_states[i : i + chunk], key_states[i : i + chunk], value_states[i : i + chunk], mask[i : i + chunk])[0]
                for i in range(0, b, chunk)
            ]
            out, attn = torch.cat(outs), None
        if store is not None:
            store["attn"] = None if attn is None else attn.detach()
            store["mask"] = mask.detach()
        return out, attn

    return patched


def group_attention_module(model: nn.Module, block_idx: int) -> nn.Module:
    """Return the MHA of the group self-attention of encoder block ``block_idx``."""
    core = getattr(model, "model", model)  # accept pipeline or Chronos2Model
    group_layer = core.encoder.block[block_idx].layer[1]
    assert type(group_layer).__name__ == "GroupSelfAttention", type(group_layer)
    return group_layer.self_attention


def install(model, method: str, alpha: float = 0.5, gamma: float = 0.5, block_idx: int = 0, store=None):
    """Activate the intervention on one block. Returns the patched MHA module."""
    mha = group_attention_module(model, block_idx)
    if "_eager_attention" in vars(mha) or "_sdpa_attention" in vars(mha):
        raise RuntimeError(f"block {block_idx} already has an active intervention")
    fn = _make_patched_attention(mha, method, alpha, gamma, store)
    # Both dispatch targets point to the explicit-weights implementation.
    mha._eager_attention = fn
    mha._sdpa_attention = fn
    return mha


def remove(model, block_idx: int = 0) -> None:
    """Deactivate the intervention, restoring the original class methods."""
    mha = group_attention_module(model, block_idx)
    vars(mha).pop("_eager_attention", None)
    vars(mha).pop("_sdpa_attention", None)


def remove_all(model) -> None:
    core = getattr(model, "model", model)
    for i in range(len(core.encoder.block)):
        remove(model, i)


@contextmanager
def group_attention_intervention(model, method: str | None, alpha=0.5, gamma=0.5, block_idx=0, store=None):
    """Context manager; ``method=None`` means no intervention (original model)."""
    if method is None:
        yield None
        return
    mha = install(model, method, alpha=alpha, gamma=gamma, block_idx=block_idx, store=store)
    try:
        yield mha
    finally:
        remove(model, block_idx)


@contextmanager
def group_attention_intervention_blocks(model, method: str | None, blocks, alpha=0.5, gamma=0.5):
    """Apply the same intervention to the group attention of several encoder blocks."""
    blocks = sorted(set(int(b) for b in blocks))
    if method is None or not blocks:
        yield []
        return
    installed = []
    try:
        for b in blocks:
            install(model, method, alpha=alpha, gamma=gamma, block_idx=b)
            installed.append(b)
        yield installed
    finally:
        for b in installed:
            remove(model, b)
