"""Interventions on the group attention: hyperparameter grid, layer-ablation blocks and canonical keys.

Each (method, θ, blocks) is mapped to a canonical key, so equivalent configurations share one tag
(e.g. SPGA-L with β = 1 is the original model, Mix GA with α = 1 is Uniform GA). Internal method keys:
M3 = Mix GA (α), M4 = SPGA-L (β), M5 = SPGA-U (γ); spga/attention.py calls the self-anchoring weight ``gamma``.
"""

from __future__ import annotations

GRID = [round(0.1 * i, 1) for i in range(11)]
ABLATION = {"First": [0], "First 3": [0, 1, 2], "Last": [11], "Last 3": [9, 10, 11], "All": list(range(12))}

def canonical(method: str, theta: float, blocks) -> tuple:
    """Map (M3/M4/M5, theta, blocks) to a canonical intervention key."""
    theta, blocks = round(float(theta), 1), tuple(sorted(blocks))
    if method == "M3":
        if theta == 0.0:
            return ("original",)
        if theta == 1.0:
            return ("uniform", blocks)
        return ("mix_uniform", theta, blocks)
    if method == "M4":
        if theta == 1.0:
            return ("original",)
        if theta == 0.0:
            return ("identity", blocks)
        return ("self_learned", theta, blocks)
    if method == "M5":
        if theta == 0.0:
            return ("identity", blocks)
        if theta == 1.0:
            return ("uniform", blocks)
        return ("self_uniform", theta, blocks)
    raise ValueError(method)


def key_tag(key: tuple) -> str:
    kind = key[0]
    if kind == "original":
        return "original"
    blocks = "-".join(map(str, key[-1]))
    if kind in ("uniform", "identity"):
        return f"{kind}_b{blocks}"
    return f"{kind}_{key[1]:.1f}_b{blocks}"


def key_to_intervention(key: tuple):
    """-> (attention method, kwargs, blocks) for att.group_attention_intervention_blocks."""
    kind = key[0]
    if kind == "original":
        return None, {}, []
    if kind == "uniform":
        return "uniform", {}, list(key[1])
    if kind == "identity":  # (1-g) I + g U with g = 0
        return "self_uniform", {"gamma": 0.0}, list(key[1])
    theta, blocks = key[1], list(key[2])
    if kind == "mix_uniform":
        return kind, {"alpha": theta}, blocks
    return kind, {"gamma": theta}, blocks
