"""Statistics of the learned group attention of Chronos-2 MV, per encoder block (experiments/pipeline.py attn).

For every query series: normalised entropy, self-attention ratio (A_ii · n), effective number of series
relative to n, and total-variation distance to uniform; summed per block, time token and head.
"""

from __future__ import annotations

import torch
from torch import nn

from spga import attention as att

METRICS_ATTN = ("entropy_norm", "self_ratio", "eff_ratio", "tv_uniform")


class AttnStats:
    def __init__(self):
        self.sums = {}  # block -> tensor (n_metrics, T, h)
        self.counts = {}  # block -> tensor (T,)

    def add(self, block, t0, A, valid, T_total):
        # A (b, h, q, k) float32, valid (b, 1, q, k) bool; b indexes time tokens t0..t0+b-1 of a call with
        # T_total tokens. Tokens are stored by distance from the END (future patches are always last), so
        # calls with different context lengths are aligned on the forecast tokens.
        n = valid.sum(-1).float()                                   # (b,1,q)
        selfv = torch.diagonal(valid, dim1=-2, dim2=-1)             # (b,1,q)
        keep = ((n >= 2) & selfv).float()
        logn = torch.log(n.clamp_min(2))
        ent = -(A * torch.log(A.clamp_min(1e-30))).sum(-1) / logn  # (b,h,q)
        sw = torch.diagonal(A, dim1=-2, dim2=-1) * n
        eff = 1.0 / (n * (A * A).sum(-1)).clamp_min(1e-12)
        U = valid.float() / n.clamp_min(1)[..., None]
        tv = 0.5 * (A - U).abs().sum(-1)
        m = torch.stack([(x * keep).sum(-1) for x in (ent, sw, eff, tv)]).double()  # (4,b,h)
        c = keep.sum(-1)[:, 0].double()                                               # (b,)
        idx = torch.arange(T_total - 1 - t0, T_total - 1 - t0 - A.shape[0], -1, device=A.device)
        if block not in self.sums:
            self.sums[block] = torch.zeros(4, T_total, A.shape[1], dtype=torch.float64, device=A.device)
            self.counts[block] = torch.zeros(T_total, dtype=torch.float64, device=A.device)
        if self.sums[block].shape[1] < T_total:
            pad = T_total - self.sums[block].shape[1]
            self.sums[block] = nn.functional.pad(self.sums[block], (0, 0, 0, pad))
            self.counts[block] = nn.functional.pad(self.counts[block], (0, pad))
        self.sums[block].index_add_(1, idx, m)
        self.counts[block].index_add_(0, idx, c)


def install_capture(pipe, st: AttnStats):
    core = pipe.model
    for bi, blk in enumerate(core.encoder.block):
        mha = blk.layer[1].self_attention

        def patched(q, k, v, mask, _bi=bi, _mha=mha):
            b, h, nq, _ = q.shape
            nk = k.shape[2]
            chunk = max(1, att.MAX_CHUNK_ELEMENTS // (h * nq * nk))
            mask = mask.expand(b, *mask.shape[1:])
            outs = []
            for i in range(0, b, chunk):
                sc = torch.matmul(q[i:i + chunk], k[i:i + chunk].transpose(3, 2)) + mask[i:i + chunk]
                A = nn.functional.softmax(sc.float(), dim=-1).type_as(sc)
                st.add(_bi, i, A.float(), att.valid_from_additive_mask(mask[i:i + chunk]), b)
                outs.append(torch.matmul(A, v[i:i + chunk]))
            return torch.cat(outs), None

        mha._eager_attention = patched
        mha._sdpa_attention = patched
