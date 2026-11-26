"""Display names of the methods (single source of truth for every table and figure).

Chronos-2 baselines and the inference-time interventions on the group attention of block 0.
SPGA (Self-Preserving Group Attention) interpolates the identity distribution I with either the
learned (L) or the uniform (U) attention:

    Chronos-2 UV    each channel alone (univariate mode)                     internal key M0
    Chronos-2 MV    original multivariate model, no intervention             internal key M1
    Uniform GA      A' = U                                                   internal key M2
    Mix GA (α)      A' = (1-α) A + α U   (α* = 1 ⇒ identical to Uniform GA)  internal key M3
    SPGA-L (β)      A' = (1-β) I + β A   (self-preserving, learned)          internal key M4
    SPGA-U (γ)      A' = (1-γ) I + γ U   (self-preserving, uniform)          internal key M5

The internal keys M0–M5 are still used for file names, hyperparameter keys and kwargs
(attention.py calls every self-anchoring weight ``gamma``). Mix GA is reported only in the
hyperparameter search: with the selected α* = 1 it is the same computation as Uniform GA.
"""


UV, MV, UNIFORM = "Chronos-2 UV", "Chronos-2 MV", "Uniform GA"
FAMILY = {"M0": UV, "M1": MV, "M2": UNIFORM, "M3": "Mix GA", "M4": "SPGA-L", "M5": "SPGA-U"}
PARAM_SYMBOL = {"M3": "α", "M4": "β", "M5": "γ"}
COLORS = {UV: "#7f7f7f", MV: "#000000", UNIFORM: "#1f77b4", "Mix GA": "#9467bd", "SPGA-L": "#d62728", "SPGA-U": "#2ca02c"}
MARKERS = {UV: "D", MV: "o", UNIFORM: "s", "Mix GA": "P", "SPGA-L": "^", "SPGA-U": "v"}


def label(key: str, theta: float | None = None) -> str:
    """'M4', 0.3 -> 'SPGA-L (β=0.3)'; methods without a parameter ignore theta."""
    if key in PARAM_SYMBOL:
        return f"{FAMILY[key]} ({PARAM_SYMBOL[key]}={theta:.1f})"
    return FAMILY[key]


def family(name: str) -> str:
    """'SPGA-L (β=0.3)' -> 'SPGA-L'."""
    return name.split(" (")[0]
