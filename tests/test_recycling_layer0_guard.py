"""Huginn recycling with no prelude (P = 0): layer 0 opens the recurrent block.

Layer 0 normally skips attn_norm because it reads the normed embedding. At
P = 0 it reads the raw injection on every iteration, so it gets a real norm,
and no_mlp_on_first_layer=true (which would drop its MLP from every
iteration) is rejected. P >= 1 and recycling-off models are unchanged.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoplm.pretraining.models.modern_bert import modeling
from nanoplm.pretraining.models.modern_bert.config import ModernBertConfig
from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

SEED = 1234
BASE = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    vocab_size=32,
    wo_init="kaiming",
)
P0 = dict(
    use_huginn_looping=True,
    recycling_loop_count=2,
    recycling_num_prelude_layers=0,
    recycling_num_coda_layers=0,
    recycling_use_takase_init=False,
    no_mlp_on_first_layer=False,
)
AF2_P0 = dict(P0, recycling_injection="af2", recycling_s0_noise_sigma=0.0)


def _build(**kw):
    torch.manual_seed(SEED)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**{**BASE, **kw}))


def _ref_varlen(q, k, v, *, cu_seqlens_q, softmax_scale, **_):
    cu = cu_seqlens_q.tolist()
    outs = []
    for a, b in zip(cu[:-1], cu[1:]):
        qs, ks, vs = (t[a:b].transpose(0, 1) for t in (q, k, v))
        o = F.scaled_dot_product_attention(qs, ks, vs, scale=softmax_scale)
        outs.append(o.transpose(0, 1))
    return torch.cat(outs, 0)


@pytest.fixture(params=["sdpa", "varlen"])
def inputs(request, monkeypatch):
    """Model inputs for one recurrence path (SDPA, or packed varlen)."""
    if request.param == "varlen":
        monkeypatch.setattr(modeling, "_flash_varlen_fn", _ref_varlen)
        monkeypatch.setattr(modeling, "_HAS_FLASH_VARLEN", True)
        lens = [7, 12, 5]
        ids = torch.randint(4, 32, (sum(lens),), generator=torch.Generator().manual_seed(1))
        cu = torch.tensor([0, 7, 19, 24], dtype=torch.int32)
        pos = torch.cat([torch.arange(n) for n in lens])
        return dict(input_ids=ids, cu_seqlens=cu, max_seqlen=max(lens), position_ids=pos)
    ids = torch.randint(4, 32, (2, 16), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    mask[1, 11:] = 0
    return dict(input_ids=ids, attention_mask=mask)


def _logits(model, inputs, r):
    model.eval()
    with torch.no_grad():
        return model(**inputs, loop_count=r, recycling_bptt=8).logits


@pytest.mark.parametrize("cfg_cls", [ModernBertConfig, ProtModernBertMLMConfig])
def test_p0_rejects_no_mlp_on_first_layer(cfg_cls):
    kw = {**BASE, **P0, "no_mlp_on_first_layer": True}
    with pytest.raises(ValueError, match="no_mlp_on_first_layer: false"):
        cfg = cfg_cls(**kw)
        if cfg_cls is ProtModernBertMLMConfig:
            PureProtModernBertMLM(cfg)


def test_p0_rejects_the_dataclass_default():
    # no_mlp_on_first_layer defaults to True, so a bare P = 0 config must fail loudly.
    kw = {k: v for k, v in {**BASE, **P0}.items() if k != "no_mlp_on_first_layer"}
    with pytest.raises(ValueError, match="recycling_num_prelude_layers=0"):
        ModernBertConfig(**kw)


@pytest.mark.parametrize("injection", [P0, AF2_P0], ids=["concat", "af2"])
@pytest.mark.parametrize("norm_type, cls", [("layernorm", nn.LayerNorm), ("rmsnorm", nn.RMSNorm)])
def test_p0_layer0_gets_a_real_attn_norm(injection, norm_type, cls):
    layers = _build(**injection, norm_type=norm_type).model.layers
    for layer in layers:
        assert type(layer.attn_norm) is cls
    assert layers[0].has_mlp


@pytest.mark.parametrize(
    "kw",
    [
        dict(use_huginn_looping=True, recycling_loop_count=2,
             recycling_num_prelude_layers=1, recycling_num_coda_layers=0,
             recycling_use_takase_init=False),
        dict(),  # recycling off: no_mlp_on_first_layer=true stays allowed
    ],
    ids=["P1", "off"],
)
def test_layer0_unchanged_with_prelude_or_without_recycling(kw):
    layers = _build(**kw).model.layers
    assert isinstance(layers[0].attn_norm, nn.Identity)
    assert not layers[0].has_mlp  # dataclass default no_mlp_on_first_layer=True
    assert not isinstance(layers[1].attn_norm, nn.Identity)


@pytest.mark.parametrize("injection", [P0, AF2_P0], ids=["concat", "af2"])
def test_p0_layer0_norm_trains(injection, inputs):
    model = _build(**injection)
    model.train()
    out = model(**inputs, labels=inputs["input_ids"].clone(), loop_count=2, recycling_bptt=8)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    g = model.model.layers[0].attn_norm.weight.grad
    assert g is not None and torch.count_nonzero(g) > 0


def test_af2_p0_is_r_invariant_at_init(inputs):
    # The A5 shape (whole-trunk recycle). W = 0, so r does not matter at init;
    # the layer-0 norm means this is no longer bit-equal to the plain network.
    model = _build(**AF2_P0)
    r1 = _logits(model, inputs, 1)
    for r in (2, 3):
        assert torch.equal(_logits(model, inputs, r), r1), f"r={r}"
