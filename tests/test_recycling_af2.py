"""recycling_injection='af2': the recurrent block reads u = e + W norm(s).

W is bias-free and zero-init and norm(0) = 0, so with s_0 = 0 the first
iteration is the plain network, and at init so is every iteration. CPU only.
wo_init='kaiming' keeps the residual branches live, so the plain-network
equalities cannot pass trivially. The varlen path runs through the static
packed entry with a CPU stand-in for the flash kernel.
"""

import json
from dataclasses import asdict

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F
import torch.nn as nn

from nanoplm.eval.checkpoint import _model_config_from_dict
from nanoplm.pretraining import optim
from nanoplm.pretraining.config import PretrainingConfig
from nanoplm.pretraining.models.modern_bert import modeling
from nanoplm.pretraining.models.modern_bert.config import ModernBertConfig
from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLM, ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

SEED = 1234
BASE = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=5,
    num_attention_heads=4,
    vocab_size=32,
    wo_init="kaiming",
    no_mlp_on_first_layer=False,
)
CONCAT = dict(
    use_huginn_looping=True,
    recycling_loop_count=3,
    recycling_num_prelude_layers=1,
    recycling_num_coda_layers=1,
    recycling_use_takase_init=False,
)
AF2 = dict(CONCAT, recycling_injection="af2", recycling_s0_noise_sigma=0.0)


def _cfg(**kw):
    return ProtModernBertMLMConfig(**{**BASE, **kw})


def _build(**kw):
    torch.manual_seed(SEED)
    return PureProtModernBertMLM(_cfg(**kw))


def _ref_varlen(q, k, v, *, cu_seqlens_q, softmax_scale, **_):
    """CPU stand-in for flash varlen: full attention within each packed sequence."""
    cu = cu_seqlens_q.tolist()
    outs = []
    for a, b in zip(cu[:-1], cu[1:]):
        qs, ks, vs = (t[a:b].transpose(0, 1) for t in (q, k, v))
        o = F.scaled_dot_product_attention(qs, ks, vs, scale=softmax_scale)
        outs.append(o.transpose(0, 1))
    return torch.cat(outs, 0)


def _sdpa_inputs():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(4, 32, (2, 16), generator=g)
    mask = torch.ones_like(ids)
    mask[1, 11:] = 0
    return dict(input_ids=ids, attention_mask=mask)


def _packed_inputs():
    lens = [7, 12, 5]
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(4, 32, (sum(lens),), generator=g)
    cu = torch.tensor([0, 7, 19, 24], dtype=torch.int32)
    pos = torch.cat([torch.arange(n) for n in lens])
    return dict(input_ids=ids, cu_seqlens=cu, max_seqlen=max(lens), position_ids=pos)


@pytest.fixture(params=["sdpa", "varlen"])
def inputs(request, monkeypatch):
    """Model inputs for one recurrence path (SDPA, or packed varlen)."""
    if request.param == "varlen":
        monkeypatch.setattr(modeling, "_flash_varlen_fn", _ref_varlen)
        monkeypatch.setattr(modeling, "_HAS_FLASH_VARLEN", True)
        return _packed_inputs()
    return _sdpa_inputs()


def _logits(model, inputs, r=None):
    kw = {} if r is None else dict(loop_count=r, recycling_bptt=8)
    model.eval()
    with torch.no_grad():
        return model(**inputs, **kw).logits


def _backward(model, inputs, r):
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(**inputs, labels=inputs["input_ids"].clone(), loop_count=r, recycling_bptt=8)
    out.loss.backward()


def _zero_W(model):
    with torch.no_grad():
        model.model.recycle_proj.weight.zero_()


def _randomize_W(model, seed=7):
    with torch.no_grad():
        w = model.model.recycle_proj.weight
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(seed)) * 0.05)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_default_is_concat():
    assert ModernBertConfig(vocab_size=32).recycling_injection == "concat"
    assert ProtModernBertMLMConfig(64, 128, 4, 4).recycling_injection == "concat"


def test_af2_config_validates():
    cfg = ModernBertConfig(**{**BASE, **AF2})
    assert cfg.recycling_injection == "af2"


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(recycling_injection="adapter"), "must be 'concat' or 'af2'"),
        (
            dict(use_huginn_looping=False, recycling_loop_count=1,
                 recycling_num_prelude_layers=0, recycling_num_coda_layers=0),
            "no effect when use_huginn_looping=false",
        ),
        (dict(recycling_adapter_bias=True), "recycling_adapter_bias=true has no effect"),
        (dict(recycling_s0_noise_sigma=0.6324555320336759), "recycling_s0_noise_sigma: 0.0"),
    ],
)
def test_af2_config_rejects(overrides, match):
    with pytest.raises(ValueError, match=match):
        ModernBertConfig(**{**BASE, **AF2, **overrides})


def test_hf_path_rejects_af2():
    with pytest.raises(ValueError, match="pure-torch path"):
        ProtModernBertMLM(_cfg(recycling_injection="af2"))


@pytest.mark.parametrize(
    "norm_type, norm_bias, cls",
    [("layernorm", True, nn.LayerNorm), ("layernorm", False, nn.LayerNorm),
     ("rmsnorm", False, nn.RMSNorm)],
)
def test_recycle_norm_follows_norm_type_and_has_no_bias(norm_type, norm_bias, cls):
    # norm_bias=true on the other norms must not give the recycle norm a bias:
    # once trained, that bias would make norm(s_0 = 0) nonzero.
    cfg = ModernBertConfig(**{**BASE, **AF2}, norm_type=norm_type, norm_bias=norm_bias)
    inner = modeling.ModernBertModel(cfg)
    assert type(inner.recycle_norm) is cls
    assert getattr(inner.recycle_norm, "bias", None) is None
    zero = torch.zeros(3, BASE["hidden_size"])
    assert torch.equal(inner.recycle_norm(zero), zero)


# --------------------------------------------------------------------------
# Construction and init
# --------------------------------------------------------------------------


def test_concat_path_keeps_the_adapter():
    inner = _build(**CONCAT).model
    h = BASE["hidden_size"]
    assert tuple(inner.adapter.weight.shape) == (h, 2 * h)
    assert inner.recycle_norm is None and inner.recycle_proj is None
    assert not any(k.startswith("recycle_") for k in inner.state_dict())
    e, s = torch.randn(2, 5, h), torch.randn(2, 5, h)
    with torch.no_grad():
        assert torch.equal(inner._inject(e, s), inner.adapter(torch.cat([s, e], dim=-1)))


def test_af2_construction_is_rng_neutral_and_zero_init():
    plain = _build()
    af2 = _build(**AF2)
    inner = af2.model
    assert inner.adapter is None
    assert inner.recycle_proj.bias is None
    assert torch.count_nonzero(inner.recycle_proj.weight) == 0
    assert torch.equal(inner.recycle_norm.weight, torch.ones_like(inner.recycle_norm.weight))

    p_sd, a_sd = plain.state_dict(), af2.state_dict()
    assert set(a_sd) - set(p_sd) == {"model.recycle_norm.weight", "model.recycle_proj.weight"}
    assert set(p_sd) <= set(a_sd)
    for k, v in p_sd.items():
        assert torch.equal(v, a_sd[k]), f"{k} differs: af2 construction consumed RNG"


def test_takase_leaves_W_zero():
    model = _build(**{**AF2, "recycling_use_takase_init": True})
    assert torch.count_nonzero(model.model.recycle_proj.weight) == 0
    # Takase did run on the recurrent block.
    plain_init = _build(**AF2)
    rec = model.model.recurrent_layers[0].attn.Wo.weight
    assert not torch.equal(rec, plain_init.model.recurrent_layers[0].attn.Wo.weight)


# --------------------------------------------------------------------------
# At init the model is the plain network, on both recurrence paths
# --------------------------------------------------------------------------


def test_af2_at_init_equals_the_plain_network(inputs):
    ref = _logits(_build(), inputs)
    af2 = _build(**AF2)
    for r in (1, 2, 4, None):  # None = config.recycling_loop_count (3)
        assert torch.equal(_logits(af2, inputs, r), ref), f"r={r}"


def test_af2_with_takase_is_r_invariant_at_init(inputs):
    af2 = _build(**{**AF2, "recycling_use_takase_init": True})
    r1 = _logits(af2, inputs, 1)
    for r in (2, 4):
        assert torch.equal(_logits(af2, inputs, r), r1), f"r={r}"


# --------------------------------------------------------------------------
# Gradients
# --------------------------------------------------------------------------


def test_W_gets_a_gradient_at_r2(inputs):
    model = _build(**AF2)
    _backward(model, inputs, 2)
    g = model.model.recycle_proj.weight.grad
    assert g is not None and torch.count_nonzero(g) > 0
    # W = 0 blocks the path to the norm gain: d(W norm(s))/d gamma = W^T (...) = 0.
    gn = model.model.recycle_norm.weight.grad
    assert gn is not None and torch.count_nonzero(gn) == 0


def test_W_gradient_is_zero_but_present_at_r1(inputs):
    model = _build(**AF2)
    _backward(model, inputs, 1)
    # r = 1: W only sees norm(s_0 = 0) = 0. It stays in the graph, so the grad
    # exists (FSDP2 reduce-scatters it like any other) and is exactly zero.
    g = model.model.recycle_proj.weight.grad
    assert g is not None and torch.count_nonzero(g) == 0


def test_after_one_step_r_matters_and_r1_still_ignores_W(inputs):
    model = _build(**AF2)
    _backward(model, inputs, 2)
    w = model.model.recycle_proj.weight
    with torch.no_grad():
        w -= 0.1 * w.grad / w.grad.norm()
    assert torch.count_nonzero(w) > 0
    r1, r2 = _logits(model, inputs, 1), _logits(model, inputs, 2)
    assert not torch.equal(r1, r2)
    _zero_W(model)
    assert torch.equal(_logits(model, inputs, 1), r1)


def test_nonzero_W_long_recurrence_is_finite(inputs):
    model = _build(**AF2)
    _randomize_W(model)
    assert torch.isfinite(_logits(model, inputs, 8)).all()


# --------------------------------------------------------------------------
# Optimizer groups: W where the adapter goes (matrix optimizer), norm on AdamW
# --------------------------------------------------------------------------


def _muon_groups(model, monkeypatch):
    captured = {}
    monkeypatch.setattr(optim, "build_optimizer", lambda **kw: captured.update(kw) or captured)
    optim.build_muon_optimizer(model, PretrainingConfig(dataset_dir="unused"))
    return (
        {id(p) for p in captured["muon_params"]},
        {id(p) for p in captured["adamw_params"]},
    )


def test_af2_params_use_the_adapter_optimizer_groups(monkeypatch):
    from nanoplm.pretraining.pure_pipeline import _use_weight_decay

    concat = _build(**CONCAT)
    muon, adamw = _muon_groups(concat, monkeypatch)
    assert id(concat.model.adapter.weight) in muon

    af2 = _build(**AF2)
    muon, adamw = _muon_groups(af2, monkeypatch)
    assert id(af2.model.recycle_proj.weight) in muon
    assert id(af2.model.recycle_norm.weight) in adamw

    # AdamW-only runs: W decays like the adapter, the norm gain does not.
    named = dict(af2.named_parameters())
    assert _use_weight_decay("model.adapter.weight", concat.model.adapter.weight)
    assert _use_weight_decay("model.recycle_proj.weight", named["model.recycle_proj.weight"])
    assert not _use_weight_decay("model.recycle_norm.weight", named["model.recycle_norm.weight"])


# --------------------------------------------------------------------------
# Checkpoint config round-trip
# --------------------------------------------------------------------------


def test_roundtrip_through_model_config_from_dict():
    cfg = _cfg(**AF2)
    model = _build(**AF2)
    _randomize_W(model, seed=3)
    loaded = _model_config_from_dict(json.loads(json.dumps(asdict(cfg))))
    assert loaded.recycling_injection == "af2"
    rebuilt = PureProtModernBertMLM(loaded)
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    inp = _sdpa_inputs()
    assert torch.equal(_logits(model, inp, 4), _logits(rebuilt, inp, 4))


def test_old_config_without_the_field_loads_as_concat():
    d = asdict(_cfg(**CONCAT))
    d.pop("recycling_injection")
    loaded = _model_config_from_dict(d)
    assert loaded.recycling_injection == "concat"
    inner = PureProtModernBertMLM(loaded).model
    assert inner.adapter is not None and inner.recycle_proj is None


# --------------------------------------------------------------------------
# Compile: varying r reuses the warm cache, as on the concat path
# --------------------------------------------------------------------------


def test_af2_compile_bounded_for_varying_loop_count(make_counting_backend):
    model = _build(**AF2)
    _randomize_W(model)
    model.eval()
    inp = _sdpa_inputs()
    backend, n_compiles = make_counting_backend()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=backend, dynamic=False)
    K_t = torch.tensor(1, dtype=torch.int64)
    with torch.no_grad():
        compiled(**inp, loop_count=torch.tensor(2, dtype=torch.int64), recycling_bptt=K_t)
        warm = n_compiles[0]
        assert warm > 0
        for r in (3, 4, 5, 6):
            out = compiled(**inp, loop_count=torch.tensor(r, dtype=torch.int64), recycling_bptt=K_t)
        assert n_compiles[0] == warm, f"{n_compiles[0] - warm} recompiles across new r values"
        eager = model(**inp, loop_count=6, recycling_bptt=1).logits
    torch.testing.assert_close(out.logits, eager)
