import pytest
import torch

from spga import attention as att

MIN = torch.finfo(torch.float32).min


def synthetic(seed=0, T=5, n_heads=3, B=6):
    """Random attention + Chronos-style group/time mask (shape: T, 1, q, k)."""
    g = torch.Generator().manual_seed(seed)
    group_ids = torch.tensor([0, 0, 0, 1, 1, 2])[:B]
    time_valid = torch.rand(B, T, generator=g) > 0.25  # some masked tokens
    time_valid[:, 0] = True
    group_mask = group_ids[:, None] == group_ids[None, :]
    gt = torch.einsum("qb,bt->qbt", group_mask.float(), time_valid.float())
    mask = ((1.0 - gt.permute(2, 0, 1)[:, None]) * MIN)  # (T,1,q,k)
    scores = torch.randn(T, n_heads, B, B, generator=g) * 3
    A = torch.softmax(scores + mask, dim=-1)
    valid = att.valid_from_additive_mask(mask).expand_as(A)
    return A, valid


def rows_with_valid(valid):
    return valid.any(-1)


ALL = [("uniform", {}), ("mix_uniform", {"alpha": 0.5}), ("self_learned", {"gamma": 0.5}), ("self_uniform", {"gamma": 0.5})]


@pytest.mark.parametrize("method,kw", ALL)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_normalisation_and_mask(method, kw, seed):
    A, valid = synthetic(seed)
    out = att.modulate_attention(A, valid, method, **kw)
    r = rows_with_valid(valid)
    torch.testing.assert_close(out.sum(-1)[r], torch.ones_like(out.sum(-1)[r]))
    assert (out >= 0).all()
    # no attention to masked keys (other groups or unobserved tokens), for every
    # query row that has at least one valid key
    assert (out[~valid & r[..., None]] == 0).all()
    # rows with no valid key at all keep the original weights
    torch.testing.assert_close(out[~r], A[~r])


def test_original_softmax_respects_mask():
    A, valid = synthetic()
    r = rows_with_valid(valid)
    assert (~r).any(), "synthetic data should include fully masked rows"
    assert A[~valid & r[..., None]].max() == 0


@pytest.mark.parametrize("seed", [0, 1])
def test_limit_cases(seed):
    A, valid = synthetic(seed)
    U = att.uniform_attention(valid)
    I = att.identity_attention(valid)
    m = lambda meth, **kw: att.modulate_attention(A, valid, meth, **kw)  # noqa: E731
    torch.testing.assert_close(m("mix_uniform", alpha=0.0), A)
    r = rows_with_valid(valid)
    torch.testing.assert_close(m("mix_uniform", alpha=1.0)[r], U[r])
    torch.testing.assert_close(m("uniform")[r], U[r])
    self_valid = I.sum(-1) > 0
    torch.testing.assert_close(m("self_learned", gamma=0.0)[self_valid], I[self_valid])
    torch.testing.assert_close(m("self_uniform", gamma=0.0)[self_valid], I[self_valid])
    torch.testing.assert_close(m("self_learned", gamma=1.0), A)
    torch.testing.assert_close(m("self_uniform", gamma=1.0)[r], U[r])


def test_uniform_is_uniform_within_group():
    A, valid = synthetic()
    U = att.uniform_attention(valid)
    for idx in torch.nonzero(valid.any(-1)):
        row, v = U[tuple(idx)], valid[tuple(idx)]
        torch.testing.assert_close(row[v], torch.full_like(row[v], 1.0 / v.sum()))


def test_self_masked_falls_back():
    # query 0 has its own token masked: anchored methods must remain normalised
    valid = torch.tensor([[False, True, True], [False, True, True], [False, True, True]])
    A = torch.softmax(torch.randn(3, 3).masked_fill(~valid, MIN), -1)
    out = att.modulate_attention(A, valid, "self_learned", gamma=0.5)
    torch.testing.assert_close(out[0], A[0])
    torch.testing.assert_close(out.sum(-1), torch.ones(3))
    out = att.modulate_attention(A, valid, "self_uniform", gamma=0.5)
    torch.testing.assert_close(out[0], att.uniform_attention(valid)[0])


def test_invalid_args():
    A, valid = synthetic()
    with pytest.raises(ValueError):
        att.modulate_attention(A, valid, "nope")
    with pytest.raises(ValueError):
        att.modulate_attention(A, valid, "mix_uniform", alpha=1.5)


# ---------------------------------------------------------------- model-level
@pytest.fixture(scope="module")
def pipeline():
    chronos = pytest.importorskip("chronos")
    try:
        p = chronos.Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    except Exception as e:  # pragma: no cover - offline
        pytest.skip(f"cannot load amazon/chronos-2: {e}")
    return p


def _inputs():
    g = torch.Generator().manual_seed(0)
    t = torch.arange(200, dtype=torch.float32)
    base = torch.sin(t / 8)
    X = torch.stack([base + 0.3 * torch.randn(200, generator=g) * (i + 1) + i for i in range(4)])
    return X[None]  # (1, C=4, L=200)


def _predict(p, X):
    return p.predict(X, prediction_length=32, cross_learning=False)[0]


def test_patch_targets_only_group_attention_of_block0(pipeline):
    mha = att.group_attention_module(pipeline, 0)
    assert mha is pipeline.model.encoder.block[0].layer[1].self_attention
    with att.group_attention_intervention(pipeline, "uniform"):
        patched = [
            (i, j) for i, b in enumerate(pipeline.model.encoder.block) for j, l in enumerate(b.layer)
            if hasattr(l, "self_attention") and "_sdpa_attention" in vars(l.self_attention)
        ]
        assert patched == [(0, 1)]
    assert "_sdpa_attention" not in vars(mha) and "_eager_attention" not in vars(mha)


def test_restoration_and_no_op(pipeline):
    X = _inputs()
    ref = _predict(pipeline, X)
    # alpha=0 / gamma=1 go through the explicit-weights path but must be no-ops
    with att.group_attention_intervention(pipeline, "mix_uniform", alpha=0.0):
        noop = _predict(pipeline, X)
    with att.group_attention_intervention(pipeline, "self_learned", gamma=1.0):
        noop2 = _predict(pipeline, X)
    torch.testing.assert_close(noop, ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(noop2, ref, atol=1e-4, rtol=1e-4)
    # an actual intervention changes the output ...
    with att.group_attention_intervention(pipeline, "uniform"):
        mod = _predict(pipeline, X)
    assert not torch.allclose(mod, ref, atol=1e-4)
    # ... and is fully reverted afterwards (bitwise identical)
    after = _predict(pipeline, X)
    assert torch.equal(after, ref)


def test_patched_weights_in_model(pipeline):
    X = _inputs()
    store = {}
    with att.group_attention_intervention(pipeline, "self_uniform", gamma=0.5, store=store):
        _predict(pipeline, X)
    A, mask = store["attn"], store["mask"]
    valid = att.valid_from_additive_mask(mask).expand_as(A)
    torch.testing.assert_close(A.sum(-1), torch.ones_like(A.sum(-1)))
    assert (A[~valid] == 0).all()


def test_intervention_isolated_to_group(pipeline):
    """Univariate items are their own group: U = I = A = 1, so outputs are unchanged."""
    X = _inputs()[0]
    items = [X[i] for i in range(X.shape[0])]
    ref = pipeline.predict(items, prediction_length=32)
    with att.group_attention_intervention(pipeline, "uniform"):
        mod = pipeline.predict(items, prediction_length=32)
    for a, b in zip(ref, mod):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_chunked_attention_is_exact(pipeline, monkeypatch):
    X = _inputs()
    with att.group_attention_intervention(pipeline, "self_uniform", gamma=0.5):
        full = _predict(pipeline, X)
    monkeypatch.setattr(att, "MAX_CHUNK_ELEMENTS", 1)  # force one time token per chunk
    with att.group_attention_intervention(pipeline, "self_uniform", gamma=0.5):
        chunked = _predict(pipeline, X)
    torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)


def test_multi_block_patch_and_restore(pipeline):
    X = _inputs()
    ref = _predict(pipeline, X)
    blocks = [0, 1, 2, 11]
    with att.group_attention_intervention_blocks(pipeline, "self_learned", blocks, gamma=0.5):
        patched = [
            i for i, b in enumerate(pipeline.model.encoder.block)
            if "_sdpa_attention" in vars(b.layer[1].self_attention)
        ]
        assert patched == blocks
        assert all("_sdpa_attention" not in vars(b.layer[0].self_attention) for b in pipeline.model.encoder.block)
        mod = _predict(pipeline, X)
    assert not torch.allclose(mod, ref, atol=1e-4)
    assert torch.equal(_predict(pipeline, X), ref)
    # gamma = 1 on every block is a no-op
    with att.group_attention_intervention_blocks(pipeline, "self_learned", range(12), gamma=1.0):
        torch.testing.assert_close(_predict(pipeline, X), ref, atol=1e-4, rtol=1e-4)
