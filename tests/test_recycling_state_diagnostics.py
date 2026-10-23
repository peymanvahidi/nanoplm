"""Per-iteration recurrent-state stats from the in-loop eval pass.

`recycling/logging.py` promised `s_convergence_at_r` and `s_norm_final`, but
nothing computed them. `ModernBertModel._accum_state_stats` now fills a plain
`state_stats` accumulator from the eager recurrence driver, in eval only, and
the pipeline installs it around one eval pass (`_evaluate_with_state_stats`).
"""

import pytest
import torch
import torch.nn as nn

from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.modeling import STATE_STATS_ROWS
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM
from nanoplm.pretraining.recycling.logging import state_diagnostics_payload

V, H, R = 32, 64, 3
ROW = {name: i for i, name in enumerate(STATE_STATS_ROWS)}


def _model(**kw):
    base = dict(
        vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, wo_init="kaiming", use_huginn_looping=True,
        recycling_loop_count=R, recycling_num_prelude_layers=1, recycling_num_coda_layers=1,
    )
    base.update(kw)
    torch.manual_seed(0)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**base))


def _batch():
    ids = torch.randint(4, V, (2, 10), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0  # padding must not enter the stats
    return ids, mask


def _expected_stats(model, ids, mask, r=R):
    """Recompute the stats from hooks: the adapter's (s_prev, e) inputs and the coda input."""
    enc = model.model
    adapter_in, coda_in = [], []
    h1 = enc.adapter.register_forward_hook(lambda _m, i, _o: adapter_in.append(i[0].split(H, -1)))
    h2 = enc.coda_layers[0].register_forward_pre_hook(lambda _m, a: coda_in.append(a[0]))
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask, loop_count=r)
    h1.remove(), h2.remove()
    keep = mask.bool()
    states = [s for s, _ in adapter_in] + [coda_in[0]]  # s_0 .. s_r
    e = adapter_in[0][1][keep]
    w = enc.adapter.weight
    w_e_e = (e @ w[:, H:].T).norm()
    out = []
    for k in range(1, r + 1):
        new, prev = states[k][keep], states[k - 1][keep]
        out.append(dict(
            s_rms=new.pow(2).mean().sqrt(),
            delta_rel=(new - prev).norm() / new.norm(),
            state_ratio=(new @ w[:, :H].T).norm() / w_e_e,
        ))
    return out


def _collect(model, ids, mask, r=R, n_cols=R):
    enc = model.model
    enc.state_stats = torch.zeros(len(STATE_STATS_ROWS), n_cols)
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask, loop_count=r)
    stats, enc.state_stats = enc.state_stats, None
    return stats


def test_eval_stats_match_a_recomputation_over_real_tokens():
    model = _model().eval()
    ids, mask = _batch()
    stats = _collect(model, ids, mask)
    expected = _expected_stats(model, ids, mask)
    assert torch.equal(stats[ROW["count"]], torch.ones(R))
    for k, exp in enumerate(expected):
        for name, value in exp.items():
            torch.testing.assert_close(stats[ROW[name], k], value.float(), rtol=1e-5, atol=1e-6)
    # Without the state norm the pre-norm RMS is the state's RMS.
    assert torch.equal(stats[ROW["s_prenorm_rms"]], stats[ROW["s_rms"]])
    assert (stats[ROW["state_ratio"]] > 0).all()


def test_zero_s0_makes_the_first_change_the_whole_state():
    model = _model(recycling_s0_noise_sigma=0.0).eval()
    stats = _collect(model, *_batch())
    assert torch.isclose(stats[ROW["delta_rel"], 0], torch.tensor(1.0))
    # The ratio is taken on s_k, so even the first column is informative.
    assert (stats[ROW["state_ratio"]] > 0).all()


def test_state_norm_splits_the_carried_and_the_prenorm_rms():
    model = _model(recycling_norm_state=True).eval()
    stats = _collect(model, *_batch())
    # LayerNorm with unit weight: the carried state has RMS ~1.
    torch.testing.assert_close(stats[ROW["s_rms"]], torch.ones(R), atol=1e-3, rtol=0)
    assert not torch.allclose(stats[ROW["s_prenorm_rms"]], stats[ROW["s_rms"]])
    assert model.model._state_prenorm is None


def test_sums_accumulate_over_batches_and_extra_columns_stay_empty():
    model = _model().eval()
    ids, mask = _batch()
    enc = model.model
    enc.state_stats = torch.zeros(len(STATE_STATS_ROWS), R + 2)
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask, loop_count=R)
        model(input_ids=ids, attention_mask=mask, loop_count=R)
    stats, enc.state_stats = enc.state_stats, None
    assert torch.equal(stats[ROW["count"]], torch.tensor([2.0, 2.0, 2.0, 0.0, 0.0]))


def test_training_forwards_leave_the_accumulator_alone():
    model = _model().train()
    ids, mask = _batch()
    model.model.state_stats = torch.zeros(len(STATE_STATS_ROWS), R)
    out = model(input_ids=ids, attention_mask=mask, labels=ids.clone(), loop_count=R)
    out.loss.backward()
    assert torch.equal(model.model.state_stats, torch.zeros(len(STATE_STATS_ROWS), R))


def test_stats_do_not_change_the_eval_output():
    model = _model(recycling_norm_state=True).eval()
    ids, mask = _batch()
    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=mask).logits
    model.model.state_stats = torch.zeros(len(STATE_STATS_ROWS), R)
    with torch.no_grad():
        tracked = model(input_ids=ids, attention_mask=mask).logits
    model.model.state_stats = None
    assert torch.equal(plain, tracked)


class _StubLayer(nn.Module):
    attention_type = "full_attention"

    def forward(self, x, **_kwargs):
        return 3.0 * x + 2.0


def test_varlen_path_fills_the_stats():
    # Affine stand-in layers let the flash-only varlen recurrence run on CPU.
    model = _model().eval()
    enc = model.model
    enc.prelude_layers = [_StubLayer()]
    enc.recurrent_layers = [_StubLayer(), _StubLayer()]
    enc.coda_layers = [_StubLayer()]
    enc.state_stats = torch.zeros(len(STATE_STATS_ROWS), R)
    ids = torch.randint(4, V, (11,))
    with torch.no_grad():
        enc(ids, _cu_seqlens=torch.tensor([0, 7, 11], dtype=torch.int32), _max_seqlen=7,
            _position_ids=torch.cat([torch.arange(7), torch.arange(4)]), loop_count=R)
    stats, enc.state_stats = enc.state_stats, None
    assert torch.equal(stats[ROW["count"]], torch.ones(R))
    # Two stub layers scale each iteration by 9, so here the state grows every pass.
    assert (stats[ROW["s_rms"]].diff() > 0).all()


def test_payload_divides_by_count_and_fills_the_dashboard_keys():
    stats = torch.zeros(len(STATE_STATS_ROWS), 4)
    stats[ROW["s_rms"]] = torch.tensor([2.0, 4.0, 6.0, 0.0])
    stats[ROW["s_prenorm_rms"]] = torch.tensor([4.0, 8.0, 12.0, 0.0])
    stats[ROW["delta_rel"]] = torch.tensor([2.0, 1.0, 0.5, 0.0])
    stats[ROW["state_ratio"]] = torch.tensor([0.0, 0.4, 0.6, 0.0])
    stats[ROW["count"]] = torch.tensor([2.0, 2.0, 2.0, 0.0])
    p = state_diagnostics_payload(stats, STATE_STATS_ROWS, with_prenorm=False)
    d = "recycling/diagnostics/"
    assert p[f"{d}s_rms_iter1"] == 1.0 and p[f"{d}s_rms_iter3"] == 3.0
    assert p[f"{d}s_delta_rel_iter2"] == 0.5
    assert p[f"{d}adapter_state_ratio_iter3"] == pytest.approx(0.3)
    assert p[f"{d}s_convergence_at_r"] == 0.25 and p[f"{d}s_norm_final"] == 3.0
    assert f"{d}s_rms_iter4" not in p
    assert not any("prenorm" in k for k in p)
    p = state_diagnostics_payload(stats, STATE_STATS_ROWS, with_prenorm=True)
    assert p[f"{d}s_prenorm_rms_iter2"] == 4.0


def test_pipeline_helper_installs_and_removes_the_accumulator_around_evaluate():
    from nanoplm.pretraining.pure_pipeline import _evaluate, _evaluate_with_state_stats

    model = _model(recycling_norm_state=True)
    ids, mask = _batch()
    loader = [dict(input_ids=ids, attention_mask=mask, labels=ids.clone())] * 2
    enc = model.model

    def run_eval():
        return _evaluate(model, loader, torch.device("cpu"), False, None,
                         loop_count=R, recycling_bptt=8)

    loss, stats = _evaluate_with_state_stats(enc, R, run_eval,
                                             device=torch.device("cpu"), distributed=False)
    assert enc.state_stats is None and model.training
    assert torch.equal(stats[ROW["count"]], torch.full((R,), 2.0))
    assert loss == pytest.approx(run_eval())

    def failing_eval():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        _evaluate_with_state_stats(enc, R, failing_eval, device=torch.device("cpu"),
                                   distributed=False)
    assert enc.state_stats is None
