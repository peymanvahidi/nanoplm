"""Huginn sandwich block: `recycling_sandwich_norm` (arm A4).

Huginn's layers are `x = n2(x + attn(n1(x)))`, then `x = n4(x + mlp(n3(x)))`
(arXiv 2502.05171 §3.2). Ours are pre-norm (n1, n3) only. The flag adds n2 and
n4 as post-residual norms to the recurrent layers ("recurrent") or to every
layer ("all"), in every `_forward_once` branch: plain, attention- and
MLP-checkpointed, and the fused Canon LN paths.
"""

import pytest
import torch
import torch.nn as nn

from nanoplm.pretraining import optim
from nanoplm.pretraining.config import PretrainingConfig
from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

V, H = 32, 64


def _model(**kw):
    base = dict(
        vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, wo_init="kaiming", no_mlp_on_first_layer=False,
        use_huginn_looping=True, recycling_loop_count=2, recycling_num_prelude_layers=1,
        recycling_num_coda_layers=1, recycling_s0_noise_sigma=0.0,
    )
    base.update(kw)
    torch.manual_seed(0)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**base))


def _batch():
    ids = torch.randint(4, V, (2, 10), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, 7:] = 0
    return ids, mask


def _is_layernormed(t):
    t = t.float()
    return (torch.allclose(t.mean(-1), torch.zeros(()), atol=1e-4)
            and torch.allclose(t.var(-1, unbiased=False), torch.ones(()), atol=1e-2))


def _post_norms(model):
    return [(l.attn_post_norm, l.mlp_post_norm) for l in model.model.layers]


def test_default_layers_are_plain_pre_norm():
    model = _model()
    assert all(a is None and m is None for a, m in _post_norms(model))
    assert not any("post_norm" in k for k in model.state_dict())


def test_recurrent_mode_covers_the_recurrent_layers_only():
    model = _model(recycling_sandwich_norm="recurrent")
    recurrent = {id(l) for l in model.model.recurrent_layers}
    for layer in model.model.layers:
        has = layer.attn_post_norm is not None
        assert has == (id(layer) in recurrent)
        assert (layer.mlp_post_norm is not None) == has


def test_all_mode_covers_every_layer_and_skips_n4_without_an_mlp():
    model = _model(recycling_sandwich_norm="all", no_mlp_on_first_layer=True)
    layers = model.model.layers
    assert all(l.attn_post_norm is not None for l in layers)
    assert layers[0].mlp is None and layers[0].mlp_post_norm is None
    assert all(l.mlp_post_norm is not None for l in layers[1:])


def test_post_norms_follow_norm_type():
    model = _model(recycling_sandwich_norm="all", norm_type="rmsnorm")
    assert all(isinstance(a, nn.RMSNorm) for a, _ in _post_norms(model))


def test_the_sandwich_draws_no_rng_and_leaves_every_other_init_unchanged():
    base = _model().state_dict()
    sw = _model(recycling_sandwich_norm="all").state_dict()
    assert all(torch.equal(v, sw[k]) for k, v in base.items())
    assert all("post_norm" in k for k in set(sw) - set(base))


def test_a_layer_computes_the_huginn_sandwich():
    model = _model(recycling_sandwich_norm="recurrent").eval()
    layer = model.model.recurrent_layers[0]
    rec = {}
    hooks = [
        layer.register_forward_pre_hook(lambda _m, a: rec.setdefault("x", a[0])),
        layer.register_forward_hook(lambda _m, _a, out: rec.setdefault("out", out)),
        layer.attn.register_forward_hook(lambda _m, _a, out: rec.setdefault("attn_out", out)),
        layer.attn.register_forward_pre_hook(lambda _m, a: rec.setdefault("attn_in", a[0])),
        layer.mlp.register_forward_pre_hook(lambda _m, a: rec.setdefault("mlp_in", a[0])),
        layer.mlp.register_forward_hook(lambda _m, _a, out: rec.setdefault("mlp_out", out)),
    ]
    ids, mask = _batch()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    for h in hooks:
        h.remove()
    x = rec["x"]
    assert torch.equal(rec["attn_in"], layer.attn_norm(x))                       # n1
    x_hat = layer.attn_post_norm(x + rec["attn_out"])                              # n2
    assert torch.equal(rec["mlp_in"], layer.mlp_norm(x_hat))                       # n3
    assert torch.equal(rec["out"], layer.mlp_post_norm(x_hat + rec["mlp_out"]))    # n4
    assert _is_layernormed(rec["out"])


@pytest.mark.parametrize("mode", ["attn", "attn+mlp", "layer"])
def test_activation_checkpointing_gives_the_same_loss_and_grads(mode):
    ids, mask = _batch()

    def run(**kw):
        model = _model(recycling_sandwich_norm="all", **kw).train()
        out = model(input_ids=ids, attention_mask=mask, labels=ids.clone())
        out.loss.backward()
        return out.loss.detach(), {k: p.grad for k, p in model.named_parameters()
                                   if p.grad is not None}

    ref_loss, ref_grads = run()
    loss, grads = run(activation_checkpointing=True, activation_checkpointing_mode=mode)
    assert torch.equal(loss, ref_loss)
    assert set(grads) == set(ref_grads)
    assert any("post_norm" in k for k in grads)
    for k, g in ref_grads.items():
        torch.testing.assert_close(grads[k], g, rtol=1e-5, atol=1e-7, msg=k)


class _StubAttention(nn.Module):
    """Flash-free stand-in so the varlen layer path runs on CPU."""

    def forward(self, x, **_kwargs):
        return 0.5 * x + 1.0


@pytest.mark.parametrize("sandwich", ["none", "recurrent"])
def test_fused_canon_path_applies_the_sandwich(sandwich, monkeypatch):
    # With cu_seqlens and a LayerNorm pre-norm, Canon A and C fuse n1 / n3 into
    # their input. A single sequence takes Canon's plain-torch fused fallback.
    model = _model(recycling_sandwich_norm=sandwich, use_canon_layers=True,
                   canon_layers_mode="ac").eval()
    layer = model.model.recurrent_layers[0]
    layer.attn = _StubAttention()
    fused_calls = []
    for canon in (layer.canon_a, layer.canon_c):
        orig = canon._forward_varlen_fused_ln

        def spy(*a, _orig=orig, **k):
            fused_calls.append(1)
            return _orig(*a, **k)

        monkeypatch.setattr(canon, "_forward_varlen_fused_ln", spy)
    T = 9
    x = torch.randn(T, H) * 3 + 2
    with torch.no_grad():
        out = layer(x, cu_seqlens=torch.tensor([0, T], dtype=torch.int32), max_seqlen=T,
                    position_ids=torch.arange(T), window_size=(-1, -1))
    assert len(fused_calls) == 2, "both Canon sites should take the fused LN path"
    assert _is_layernormed(out) == (sandwich != "none")


@pytest.mark.parametrize("bad", ["post", "both", ""])
def test_unknown_values_are_rejected(bad):
    with pytest.raises(ValueError, match="recycling_sandwich_norm"):
        _model(recycling_sandwich_norm=bad)


@pytest.mark.parametrize("mode", ["recurrent", "all"])
def test_sandwich_without_recycling_is_rejected(mode):
    with pytest.raises(ValueError, match="recycling_sandwich_norm"):
        _model(use_huginn_looping=False, recycling_loop_count=1, recycling_num_prelude_layers=0,
               recycling_num_coda_layers=0, recycling_sandwich_norm=mode)


def test_mhc_layers_never_meet_the_sandwich():
    # mHC's sublayer wrappers bypass `_forward_once`; recycling rejects mHC, and
    # the sandwich requires recycling, so the combination cannot be built.
    with pytest.raises(ValueError, match="use_mhc_lite"):
        _model(recycling_sandwich_norm="all", use_mhc_lite=True)


def test_post_norms_join_the_other_norms_in_the_optimizer(monkeypatch):
    from nanoplm.pretraining.pure_pipeline import _create_optimizer

    model = _model(recycling_sandwich_norm="all")
    post = [p for n, p in model.named_parameters() if "post_norm" in n]
    ref = model.model.layers[1].mlp_norm.weight
    captured = {}
    monkeypatch.setattr(optim, "build_optimizer", lambda **kw: captured.update(kw) or captured)
    optim.build_muon_optimizer(model, PretrainingConfig(dataset_dir="unused"))
    adamw = {id(p) for p in captured["adamw_params"]}
    assert all(id(p) in adamw for p in post + [ref])
    opt = _create_optimizer(model, PretrainingConfig(dataset_dir="unused", optimizer="adamw"))
    no_decay = {id(p) for p in opt.param_groups[1]["params"]}
    assert all(id(p) in no_decay for p in post + [ref])


def test_sandwich_compiles_once_for_every_loop_count(make_counting_backend):
    import torch._dynamo

    model = _model(recycling_sandwich_norm="recurrent", recycling_loop_count=3).train()
    backend, n = make_counting_backend()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=backend, dynamic=False)
    ids, mask = _batch()

    def step(r):
        out = compiled(input_ids=ids, attention_mask=mask, labels=ids.clone(),
                       loop_count=torch.tensor(r), recycling_bptt=torch.tensor(2))
        out.loss.backward()

    step(2), step(3)
    warm = n[0]
    for r in (4, 5, 6):
        step(r)
    assert n[0] == warm, f"{n[0] - warm} recompiles for new loop counts"
