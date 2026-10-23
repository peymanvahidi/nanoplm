"""recycling_injection='af2' combined with the other v8 recycling changes.

Each test pins one combination: the stage norms (norm_e, norm_state), the
eval-pass state diagnostics, the sandwich norm, eval s0 seeding, MoE aux under
truncated BPTT, uniform jitter and the loop-count cap, and the P = 0 layer-0
rules. CPU only; the varlen path runs with a CPU stand-in for the flash kernel.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoplm.pretraining.config import PretrainingConfig
from nanoplm.pretraining.models.modern_bert import modeling
from nanoplm.pretraining.models.modern_bert.config import ModernBertConfig
from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.modeling import STATE_STATS_ROWS
from nanoplm.pretraining.models.modern_bert.moe import MoELayer
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM
from nanoplm.pretraining.recycling.logging import state_diagnostics_payload
from nanoplm.pretraining.recycling.scheduler import RecyclingScheduler

V, H, R = 32, 64, 3
ROW = {name: i for i, name in enumerate(STATE_STATS_ROWS)}
BASE = dict(
    vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=5,
    num_attention_heads=4, wo_init="kaiming", no_mlp_on_first_layer=False,
)
AF2 = dict(
    use_huginn_looping=True, recycling_loop_count=R, recycling_num_prelude_layers=1,
    recycling_num_coda_layers=1, recycling_use_takase_init=False,
    recycling_injection="af2", recycling_s0_noise_sigma=0.0,
)


def _build(**kw):
    torch.manual_seed(1234)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**{**BASE, **AF2, **kw}))


def _randomize_W(model, seed=7):
    with torch.no_grad():
        w = model.model.recycle_proj.weight
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(seed)) * 0.05)


def _ref_varlen(q, k, v, *, cu_seqlens_q, softmax_scale, **_):
    cu = cu_seqlens_q.tolist()
    outs = []
    for a, b in zip(cu[:-1], cu[1:]):
        qs, ks, vs = (t[a:b].transpose(0, 1) for t in (q, k, v))
        o = F.scaled_dot_product_attention(qs, ks, vs, scale=softmax_scale)
        outs.append(o.transpose(0, 1))
    return torch.cat(outs, 0)


def _sdpa_inputs():
    ids = torch.randint(4, V, (2, 16), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    mask[1, 11:] = 0
    return dict(input_ids=ids, attention_mask=mask)


@pytest.fixture(params=["sdpa", "varlen"])
def inputs(request, monkeypatch):
    """Model inputs for one recurrence path (SDPA, or packed varlen)."""
    if request.param == "varlen":
        monkeypatch.setattr(modeling, "_flash_varlen_fn", _ref_varlen)
        monkeypatch.setattr(modeling, "_HAS_FLASH_VARLEN", True)
        lens = [7, 12, 5]
        ids = torch.randint(4, V, (sum(lens),), generator=torch.Generator().manual_seed(1))
        cu = torch.tensor([0, 7, 19, 24], dtype=torch.int32)
        pos = torch.cat([torch.arange(n) for n in lens])
        return dict(input_ids=ids, cu_seqlens=cu, max_seqlen=max(lens), position_ids=pos)
    return _sdpa_inputs()


def _logits(model, inputs, r):
    model.eval()
    with torch.no_grad():
        return model(**inputs, loop_count=r, recycling_bptt=8).logits


def _record_inject(enc):
    """Wrap ``enc._inject`` to record every (e, s_prev, u) it sees."""
    calls = []
    orig = enc._inject

    def wrapped(e, s_prev):
        u = orig(e, s_prev)
        calls.append((e, s_prev, u))
        return u

    enc._inject = wrapped
    return calls


def _assert_r_invariant(model, inputs, rs=(1, 2, 4)):
    ref = _logits(model, inputs, rs[0])
    for r in rs[1:]:
        assert torch.equal(_logits(model, inputs, r), ref), f"r={r}"


# --------------------------------------------------------------------------
# af2 + stage norms
# --------------------------------------------------------------------------


def test_norm_e_is_the_e_af2_injects(inputs):
    model = _build(recycling_norm_e=True)
    enc = model.model
    prelude_out = []
    hook = enc.prelude_layers[-1].register_forward_hook(lambda _m, _a, o: prelude_out.append(o))
    calls = _record_inject(enc)
    _logits(model, inputs, R)
    hook.remove()
    e_normed = enc.recycle_e_norm(prelude_out[0])
    assert len(calls) == R
    # W = 0: every iteration reads the normed e exactly.
    for e, _s, u in calls:
        assert torch.equal(e, e_normed)
        assert torch.equal(u, e_normed)
    _assert_r_invariant(model, inputs)

    _randomize_W(model)
    calls.clear()
    _logits(model, inputs, R)
    for k, (e, s_prev, u) in enumerate(calls):
        assert torch.equal(e, e_normed)
        torch.testing.assert_close(u, e_normed + enc.recycle_proj(enc.recycle_norm(s_prev)))
        if k > 0:
            assert not torch.equal(u, e_normed)


def test_norm_state_is_normed_again_inside_af2(inputs):
    # Deliberate double norm: recycle_state_norm ends each iteration, then af2's
    # own bias-free recycle_norm runs on that state inside the next injection.
    model = _build(recycling_norm_state=True, recycling_norm_e=True)
    enc = model.model
    _randomize_W(model)
    state_out, recycle_in = [], []
    h1 = enc.recycle_state_norm.register_forward_hook(lambda _m, _a, o: state_out.append(o))
    h2 = enc.recycle_norm.register_forward_pre_hook(lambda _m, a: recycle_in.append(a[0]))
    _logits(model, inputs, R)
    h1.remove(), h2.remove()
    assert len(state_out) == R and len(recycle_in) == R
    assert torch.count_nonzero(recycle_in[0]) == 0  # s_0 = 0
    for k in range(1, R):
        assert torch.equal(recycle_in[k], state_out[k - 1])


@pytest.mark.parametrize("norm_e, norm_state", [(True, False), (False, True), (True, True)])
def test_stage_norms_keep_af2_r_invariant_at_init(inputs, norm_e, norm_state):
    model = _build(recycling_norm_e=norm_e, recycling_norm_state=norm_state)
    _assert_r_invariant(model, inputs)
    _randomize_W(model)
    assert not torch.equal(_logits(model, inputs, 1), _logits(model, inputs, 2))


# --------------------------------------------------------------------------
# af2 + eval-pass state diagnostics
# --------------------------------------------------------------------------


def _collect(model, inputs, r=R, n_cols=R):
    enc = model.model
    model.eval()
    enc.state_stats = torch.zeros(len(STATE_STATS_ROWS), n_cols)
    try:
        with torch.no_grad():
            model(**inputs, loop_count=r, recycling_bptt=8)
        return enc.state_stats
    finally:
        enc.state_stats = None


def test_af2_state_ratio_is_zero_at_init(inputs):
    model = _build()
    stats = _collect(model, inputs)
    assert torch.equal(stats[ROW["count"]], torch.ones(R))
    # W = 0, so the state's term W norm(s_k) is exactly 0: this row is the
    # signal that W has grown away from its init.
    assert torch.equal(stats[ROW["state_ratio"]], torch.zeros(R))
    assert (stats[ROW["s_rms"]] > 0).all()
    assert torch.isclose(stats[ROW["delta_rel"], 0], torch.tensor(1.0))  # s_0 = 0


@pytest.mark.parametrize("norm_e, norm_state", [(False, False), (True, False), (False, True), (True, True)])
def test_af2_state_ratio_matches_a_recomputation(norm_e, norm_state):
    # ||W norm(s_k)|| / ||e|| over real tokens, with e the injected (normed when
    # norm_e is on) prelude output and s_k the carried state.
    model = _build(recycling_norm_e=norm_e, recycling_norm_state=norm_state)
    _randomize_W(model)
    enc = model.model
    inputs = _sdpa_inputs()
    keep = inputs["attention_mask"].bool()
    calls = _record_inject(enc)
    coda_in = []
    hook = enc.coda_layers[0].register_forward_pre_hook(lambda _m, a: coda_in.append(a[0]))
    stats = _collect(model, inputs)
    hook.remove()
    states = [s for _e, s, _u in calls] + [coda_in[0]]  # s_0 .. s_r
    e = calls[0][0][keep]
    with torch.no_grad():
        for k in range(1, R + 1):
            s_k = states[k][keep]
            expected = enc.recycle_proj(enc.recycle_norm(s_k)).norm() / e.norm()
            torch.testing.assert_close(stats[ROW["state_ratio"], k - 1], expected.float(),
                                       rtol=1e-5, atol=1e-7)
    assert (stats[ROW["state_ratio"]] > 0).all()


class _StubLayer(nn.Module):
    attention_type = "full_attention"

    def forward(self, x, **_kwargs):
        return 0.5 * x + 1.0


def test_af2_varlen_path_fills_the_state_ratio():
    # Affine stand-in layers let the flash-only varlen recurrence run on CPU.
    model = _build().eval()
    enc = model.model
    enc.prelude_layers = [_StubLayer()]
    enc.recurrent_layers = [_StubLayer(), _StubLayer()]
    enc.coda_layers = [_StubLayer()]
    ids = torch.randint(4, V, (11,))
    kw = dict(_cu_seqlens=torch.tensor([0, 7, 11], dtype=torch.int32), _max_seqlen=7,
              _position_ids=torch.cat([torch.arange(7), torch.arange(4)]), loop_count=R)
    for randomize in (False, True):
        if randomize:
            _randomize_W(model)
        enc.state_stats = torch.zeros(len(STATE_STATS_ROWS), R)
        with torch.no_grad():
            enc(ids, **kw)
        stats, enc.state_stats = enc.state_stats, None
        assert torch.equal(stats[ROW["count"]], torch.ones(R))
        if randomize:
            assert (stats[ROW["state_ratio"]] > 0).all()
        else:
            assert torch.equal(stats[ROW["state_ratio"]], torch.zeros(R))


def test_af2_pipeline_payload_logs_the_ratio_under_the_shared_key():
    from nanoplm.pretraining.pure_pipeline import _evaluate, _evaluate_with_state_stats

    model = _build(recycling_norm_state=True)
    inp = _sdpa_inputs()
    loader = [dict(**inp, labels=inp["input_ids"].clone())] * 2
    enc = model.model

    def run_eval():
        return _evaluate(model, loader, torch.device("cpu"), False, None,
                         loop_count=R, recycling_bptt=8)

    d = "recycling/diagnostics/"
    for randomize in (False, True):
        if randomize:
            _randomize_W(model)
        _loss, stats = _evaluate_with_state_stats(enc, R, run_eval, device=torch.device("cpu"),
                                                  distributed=False)
        p = state_diagnostics_payload(stats, STATE_STATS_ROWS,
                                      with_prenorm=enc.recycle_state_norm is not None)
        ratios = [p[f"{d}adapter_state_ratio_iter{k}"] for k in range(1, R + 1)]
        assert all(r > 0 for r in ratios) if randomize else ratios == [0.0] * R
        assert f"{d}s_prenorm_rms_iter{R}" in p and f"{d}s_convergence_at_r" in p
    assert enc.state_stats is None


def test_concat_ratio_is_unchanged_by_the_af2_branch():
    # The concat definition still reads the adapter's two weight halves.
    torch.manual_seed(0)
    model = PureProtModernBertMLM(ProtModernBertMLMConfig(
        **{**BASE, **AF2, "recycling_injection": "concat", "recycling_s0_noise_sigma": 0.0}
    ))
    enc = model.model
    inputs = _sdpa_inputs()
    keep = inputs["attention_mask"].bool()
    calls = _record_inject(enc)
    stats = _collect(model, inputs)
    w = enc.adapter.weight
    e = calls[0][0][keep]
    s1 = calls[1][1][keep]
    expected = (s1 @ w[:, :H].T).norm() / (e @ w[:, H:].T).norm()
    torch.testing.assert_close(stats[ROW["state_ratio"], 0], expected.float(), rtol=1e-5, atol=1e-7)


# --------------------------------------------------------------------------
# af2 + sandwich norm
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["recurrent", "all"])
def test_af2_with_sandwich_is_r_invariant_at_init_and_trains(inputs, mode):
    model = _build(recycling_sandwich_norm=mode)
    for layer in model.model.recurrent_layers:
        assert layer.attn_post_norm is not None and layer.mlp_post_norm is not None
    _assert_r_invariant(model, inputs)

    model.train()
    model.zero_grad(set_to_none=True)
    out = model(**inputs, labels=inputs["input_ids"].clone(), loop_count=2, recycling_bptt=8)
    out.loss.backward()
    g = model.model.recycle_proj.weight.grad
    assert g is not None and torch.count_nonzero(g) > 0

    _randomize_W(model)
    assert not torch.equal(_logits(model, inputs, 1), _logits(model, inputs, 2))


# --------------------------------------------------------------------------
# af2 + eval s0 seeding (af2 forces sigma = 0, so s0 = 0 in eval and training)
# --------------------------------------------------------------------------


def test_af2_eval_s0_is_zero_and_builds_no_noise_table(inputs):
    model = _build()
    _randomize_W(model)
    enc = model.model
    calls = _record_inject(enc)
    a = _logits(model, inputs, R)
    torch.manual_seed(99)  # eval must not read the global RNG
    b = _logits(model, inputs, R)
    assert torch.equal(a, b)
    assert torch.count_nonzero(calls[0][1]) == 0
    assert "_eval_s0_tables" not in enc.__dict__

    # Training: s0 = randn * 0 = 0 too, so with no dropout a train-mode forward
    # gives the eval logits (up to kernel choice), and the backward runs.
    model.train()
    calls.clear()
    model.zero_grad(set_to_none=True)
    out = model(**inputs, labels=inputs["input_ids"].clone(), loop_count=R, recycling_bptt=8)
    assert torch.count_nonzero(calls[0][1]) == 0
    torch.testing.assert_close(out.logits.detach(), a, rtol=1e-5, atol=1e-6)
    out.loss.backward()
    assert torch.count_nonzero(model.model.recycle_proj.weight.grad) > 0


# --------------------------------------------------------------------------
# af2 + MoE aux under truncated BPTT
# --------------------------------------------------------------------------


def _moe_model(**kw):
    base = dict(
        vocab_size=V, hidden_size=64, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_kv_heads=4, attn_layer_pattern="F", wo_init="kaiming",
        no_mlp_on_first_layer=False, mlp_activation="swiglu", use_moe=True,
        moe_num_experts=4, moe_top_k=2, moe_leading_dense_layers=0,
        moe_kernel_backend="cutlass", use_huginn_looping=True, recycling_loop_count=4,
        recycling_num_prelude_layers=1, recycling_num_coda_layers=1,
        recycling_injection="af2", recycling_s0_noise_sigma=0.0,
    )
    base.update(kw)
    torch.manual_seed(0)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**base))


def test_af2_moe_aux_averages_over_grad_enabled_iterations():
    model = _moe_model().train()
    moe = next(m for m in model.model.recurrent_layers[0].modules() if isinstance(m, MoELayer))
    graded = []
    hook = moe.router.register_forward_hook(lambda *_: graded.append(torch.is_grad_enabled()))
    ids = torch.randint(4, V, (2, 12), generator=torch.Generator().manual_seed(5))
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone(),
                loop_count=4, recycling_bptt=2)
    hook.remove()
    assert graded == [False, False, True, True]
    assert moe.last_aux_count.item() == 4 and moe.last_aux_count_nograd.item() == 2
    aux, z = moe.aux_loss_terms()
    torch.testing.assert_close(aux, (moe.last_aux_loss - moe.last_aux_loss_nograd) / 2)
    torch.testing.assert_close(z, (moe.last_z_loss - moe.last_z_loss_nograd) / 2)
    (out.loss + model._moe_aux_loss()).backward()
    assert torch.count_nonzero(moe.router.gate.weight.grad) > 0
    assert torch.count_nonzero(model.model.recycle_proj.weight.grad) > 0


# --------------------------------------------------------------------------
# af2 + uniform jitter and the loop-count cap
# --------------------------------------------------------------------------


def _scheduler(**kw):
    cfg = PretrainingConfig(dataset_dir="unused", recycling_loop_count_curriculum="none")
    args = dict(target_loop_count=3, total_training_steps=100, curriculum_complete=True)
    args.update(kw)
    return RecyclingScheduler(cfg, **args)


def test_af2_trains_at_every_uniform_capped_loop_count(inputs):
    sched = _scheduler(sampling="uniform", jitter=2, loop_count_max=4)
    gen = torch.Generator().manual_seed(999)
    rs = {sched.sample(step, torch.device("cpu"), gen) for step in range(200)}
    assert rs == {1, 2, 3, 4}  # U{1..5} clamped at 4
    model = _build()
    model.train()
    for r in sorted(rs):
        model.zero_grad(set_to_none=True)
        out = model(**inputs, labels=inputs["input_ids"].clone(), loop_count=r, recycling_bptt=1)
        out.loss.backward()
        g = model.model.recycle_proj.weight.grad
        # r = 1: W stays in the graph with an exactly zero grad (it only sees s_0 = 0).
        assert g is not None
        assert (torch.count_nonzero(g) > 0) == (r > 1), f"r={r}"


# --------------------------------------------------------------------------
# P = 0: the layer-0 attn-norm guard and the sandwich's layer-0 rule agree
# --------------------------------------------------------------------------


P0 = dict(recycling_num_prelude_layers=0, recycling_num_coda_layers=0, recycling_loop_count=2)


@pytest.mark.parametrize("injection", ["concat", "af2"])
@pytest.mark.parametrize("mode", ["recurrent", "all"])
def test_p0_layer0_gets_n1_n2_and_n4_under_the_sandwich(inputs, injection, mode):
    # The sandwich gives a layer n2 only when it has no MLP. At P = 0 layer 0
    # always has its MLP (no_mlp_on_first_layer is rejected there), so it gets
    # the full sandwich on top of the real pre-norm the P = 0 guard adds.
    extra = {} if injection == "af2" else dict(recycling_injection="concat",
                                               recycling_s0_noise_sigma=0.1)
    model = _build(**P0, **extra, recycling_sandwich_norm=mode)
    layer0 = model.model.layers[0]
    assert layer0 is model.model.recurrent_layers[0]
    assert isinstance(layer0.attn_norm, nn.LayerNorm)
    assert layer0.mlp is not None
    assert isinstance(layer0.attn_post_norm, nn.LayerNorm)
    assert isinstance(layer0.mlp_post_norm, nn.LayerNorm)
    if injection == "af2":
        _assert_r_invariant(model, inputs)
    else:
        assert torch.isfinite(_logits(model, inputs, 2)).all()


@pytest.mark.parametrize("mode", ["recurrent", "all"])
def test_p0_sandwich_cannot_reach_the_n2_only_layer0(mode):
    with pytest.raises(ValueError, match="no_mlp_on_first_layer: false"):
        ModernBertConfig(**{**BASE, **AF2, **P0, "recycling_sandwich_norm": mode,
                            "no_mlp_on_first_layer": True})
