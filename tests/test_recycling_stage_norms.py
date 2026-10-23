"""Huginn stage norms: `recycling_norm_e` and `recycling_norm_state` (arm H1).

`recycling_norm_e` norms the prelude output e once before injection;
`recycling_norm_state` norms the recurrent block's output after every
iteration, which also makes the coda's input normed (Huginn's n_c). Both are
off by default and then add no module, no state_dict key and no RNG draw.
"""

import pytest
import torch
import torch.nn as nn

from nanoplm.pretraining import optim
from nanoplm.pretraining.config import PretrainingConfig
from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.modeling import ModernBertConfig, ModernBertForMaskedLM
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

V, H = 32, 64
_NEW_KEYS = {"model.recycle_e_norm.weight", "model.recycle_state_norm.weight"}


def _cfg(**kw):
    base = dict(
        vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, wo_init="kaiming", use_huginn_looping=True,
        recycling_loop_count=3, recycling_num_prelude_layers=1, recycling_num_coda_layers=1,
        recycling_s0_noise_sigma=0.0,
    )
    base.update(kw)
    return ProtModernBertMLMConfig(**base)


def _model(**kw):
    torch.manual_seed(0)
    return PureProtModernBertMLM(_cfg(**kw))


def _is_layernormed(t: torch.Tensor) -> bool:
    t = t.float()
    return (
        torch.allclose(t.mean(-1), torch.zeros(()), atol=1e-4)
        and torch.allclose(t.var(-1, unbiased=False), torch.ones(()), atol=1e-2)
    )


def _adapter_inputs(model):
    """Collect (s_prev, e) for every adapter call."""
    seen = []
    handle = model.model.adapter.register_forward_hook(
        lambda _m, inp, _out: seen.append(inp[0].detach().split(H, dim=-1))
    )
    return seen, handle


def test_defaults_build_no_norm_and_no_state_dict_key():
    model = _model()
    assert model.model.recycle_e_norm is None and model.model.recycle_state_norm is None
    assert not _NEW_KEYS & set(model.state_dict())


def test_flags_add_only_their_norms_and_leave_every_other_init_unchanged():
    base = _model().state_dict()
    normed = _model(recycling_norm_e=True, recycling_norm_state=True).state_dict()
    assert set(normed) - set(base) == _NEW_KEYS
    for k, v in base.items():
        assert torch.equal(v, normed[k]), k
    for k in _NEW_KEYS:
        assert torch.equal(normed[k], torch.ones(H))


def _bare_model(**kw):
    """ModernBertForMaskedLM straight from ModernBertConfig, which carries the
    norm_eps / norm_bias knobs the run config leaves at their defaults."""
    base = dict(
        vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, use_huginn_looping=True, recycling_loop_count=3,
        recycling_num_prelude_layers=1, recycling_num_coda_layers=1,
        recycling_norm_e=True, recycling_norm_state=True,
    )
    base.update(kw)
    return ModernBertForMaskedLM(ModernBertConfig(**base))


@pytest.mark.parametrize("norm_type,cls", [("layernorm", nn.LayerNorm), ("rmsnorm", nn.RMSNorm)])
def test_norms_follow_the_configured_norm(norm_type, cls):
    enc = _bare_model(norm_type=norm_type, norm_eps=1e-6).model
    for norm in (enc.recycle_e_norm, enc.recycle_state_norm):
        assert type(norm) is cls and norm.eps == 1e-6


@pytest.mark.parametrize("norm_bias", [False, True])
def test_layernorm_bias_follows_norm_bias(norm_bias):
    enc = _bare_model(norm_bias=norm_bias).model
    for norm in (enc.recycle_e_norm, enc.recycle_state_norm):
        assert (norm.bias is not None) == norm_bias


@pytest.mark.parametrize("flag", ["recycling_norm_e", "recycling_norm_state"])
def test_flags_without_recycling_are_rejected(flag):
    with pytest.raises(ValueError, match=flag):
        _model(use_huginn_looping=False, recycling_loop_count=1, recycling_num_prelude_layers=0,
               recycling_num_coda_layers=0, **{flag: True})


@pytest.mark.parametrize("norm_e,norm_state", [(False, False), (True, False), (False, True), (True, True)])
def test_sdpa_path_norms_e_the_carried_state_and_the_coda_input(norm_e, norm_state):
    model = _model(recycling_norm_e=norm_e, recycling_norm_state=norm_state).eval()
    seen, handle = _adapter_inputs(model)
    coda_in = []
    h2 = model.model.coda_layers[0].register_forward_pre_hook(
        lambda _m, args: coda_in.append(args[0].detach())
    )
    ids = torch.randint(4, V, (2, 10))
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
    handle.remove(), h2.remove()

    assert len(seen) == 3
    assert all(_is_layernormed(e) == norm_e for _, e in seen)
    # Iteration 1 sees s0 = 0; iterations 2..r see the previous output.
    assert all(_is_layernormed(s) == norm_state for s, _ in seen[1:])
    assert _is_layernormed(coda_in[0]) == norm_state


class _StubLayer(nn.Module):
    """An affine stand-in for an encoder layer, so the varlen path runs on CPU
    without flash attention. Its output is never normed."""

    attention_type = "full_attention"

    def __init__(self):
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def forward(self, x, **_kwargs):
        self.inputs.append(x.detach().clone())
        return 3.0 * x + 2.0


@pytest.mark.parametrize("norm_e,norm_state", [(False, False), (True, True)])
def test_varlen_path_norms_e_the_carried_state_and_the_coda_input(norm_e, norm_state):
    model = _model(recycling_norm_e=norm_e, recycling_norm_state=norm_state).eval()
    enc = model.model
    enc.prelude_layers = [_StubLayer()]
    enc.recurrent_layers = [_StubLayer(), _StubLayer()]
    coda = _StubLayer()
    enc.coda_layers = [coda]
    seen, handle = _adapter_inputs(model)
    ids = torch.randint(4, V, (11,))
    cu = torch.tensor([0, 7, 11], dtype=torch.int32)
    pos = torch.cat([torch.arange(7), torch.arange(4)])
    with torch.no_grad():
        enc(ids, _cu_seqlens=cu, _max_seqlen=7, _position_ids=pos)
    handle.remove()

    assert len(seen) == 3
    assert all(_is_layernormed(e) == norm_e for _, e in seen)
    assert all(_is_layernormed(s) == norm_state for s, _ in seen[1:])
    assert _is_layernormed(coda.inputs[0]) == norm_state


def test_stage_norms_receive_gradients():
    model = _model(recycling_norm_e=True, recycling_norm_state=True,
                   recycling_s0_noise_sigma=0.63).train()
    ids = torch.randint(4, V, (2, 10))
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone())
    out.loss.backward()
    for norm in (model.model.recycle_e_norm, model.model.recycle_state_norm):
        assert norm.weight.grad is not None and norm.weight.grad.abs().sum() > 0


def test_muon_side_puts_stage_norms_with_the_other_norms(monkeypatch):
    captured = {}
    monkeypatch.setattr(optim, "build_optimizer", lambda **kw: captured.update(kw) or captured)
    model = _model(recycling_norm_e=True, recycling_norm_state=True)
    optim.build_muon_optimizer(model, PretrainingConfig(dataset_dir="unused"))
    adamw = {id(p) for p in captured["adamw_params"]}
    muon = {id(p) for p in captured["muon_params"]}
    enc = model.model
    for p in (enc.recycle_e_norm.weight, enc.recycle_state_norm.weight, enc.final_norm.weight):
        assert id(p) in adamw and id(p) not in muon


def test_adamw_side_puts_stage_norms_in_the_no_decay_group():
    from nanoplm.pretraining.pure_pipeline import _create_optimizer

    model = _model(recycling_norm_e=True, recycling_norm_state=True)
    opt = _create_optimizer(model, PretrainingConfig(dataset_dir="unused", optimizer="adamw"))
    decay, no_decay = ({id(p) for p in g["params"]} for g in opt.param_groups[:2])
    enc = model.model
    for p in (enc.recycle_e_norm.weight, enc.recycle_state_norm.weight, enc.final_norm.weight):
        assert id(p) in no_decay and id(p) not in decay


def _compiled_training_graphs(make_counting_backend, model, rs=(2, 3, 4)):
    import torch._dynamo

    backend, n = make_counting_backend()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=backend, dynamic=False)
    ids = torch.randint(4, V, (2, 8), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)

    def step(r):
        out = compiled(input_ids=ids, attention_mask=mask, labels=ids.clone(),
                       loop_count=torch.tensor(r), recycling_bptt=torch.tensor(2))
        out.loss.backward()

    for r in rs:
        step(r)
    return n, step


def test_stage_norms_compile_into_as_many_graphs_as_without(make_counting_backend):
    counts = {}
    for on in (False, True):
        model = _model(recycling_norm_e=on, recycling_norm_state=on,
                       recycling_s0_noise_sigma=0.63).train()
        n, _ = _compiled_training_graphs(make_counting_backend, model)
        counts[on] = n[0]
    assert counts[True] == counts[False], counts


def test_an_eval_pass_with_state_stats_leaves_the_training_graphs_valid(make_counting_backend):
    from nanoplm.pretraining.models.modern_bert.modeling import STATE_STATS_ROWS

    model = _model(recycling_norm_e=True, recycling_norm_state=True,
                   recycling_s0_noise_sigma=0.63).train()
    n, step = _compiled_training_graphs(make_counting_backend, model)
    before = n[0]
    # The pipeline's eval: eager model, accumulator installed, then removed.
    model.eval()
    model.model.state_stats = torch.zeros(len(STATE_STATS_ROWS), 3)
    ids = torch.randint(4, V, (2, 8))
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), loop_count=3)
    model.model.state_stats = None
    model.train()
    step(3)
    assert n[0] == before, f"{n[0] - before} recompiles after the eval pass"
