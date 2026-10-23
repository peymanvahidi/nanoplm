"""MoE aux and z-loss under truncated BPTT average over grad-enabled executions.

Under Huginn `recycling_bptt` K < r (or `loopie_bptt` < R) the first executions
of a looped MoE layer run under no_grad. Their aux terms carry value but no
gradient, so the old all-execution mean scaled the router's only balance
gradient by K / r. In training the loss now averages over the grad-enabled
executions; at K >= r, and in eval, nothing changes.

CPU, SDPA path, cutlass backend (it has CPU fallbacks). The SDPA path does not
fold aux into `out.loss` (only the flash-only packed path does), so these tests
read `MoELayer.aux_loss_terms` and `ModernBertForMaskedLM._moe_aux_loss`, the
two readers the packed path and the pipeline's logging use.
"""

import pytest
import torch

from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.moe import MoELayer
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

V, E, TOP_K = 32, 4, 2


def _model(**kw):
    base = dict(
        vocab_size=V, hidden_size=64, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_kv_heads=4, attn_layer_pattern="F",
        wo_init="kaiming", no_mlp_on_first_layer=False, mlp_activation="swiglu",
        use_moe=True, moe_num_experts=E, moe_top_k=TOP_K, moe_leading_dense_layers=0,
        moe_kernel_backend="cutlass",
    )
    base.update(kw)
    torch.manual_seed(0)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**base))


_HUGINN = dict(use_huginn_looping=True, recycling_loop_count=4,
               recycling_num_prelude_layers=1, recycling_num_coda_layers=1)


def _forward(model, **fwd):
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(4, V, (2, 12), generator=g)
    torch.manual_seed(1)
    return model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone(), **fwd)


def _record_executions(moe):
    """Per-execution (grad_enabled, aux) of `moe`, recomputed from its router."""
    seen = []

    def hook(_mod, _inp, out):
        router_scores, z_loss = out[3], out[2]
        mass = router_scores / router_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        mean_mass = mass.mean(dim=0)
        aux = moe.aux_loss_coef * ((mean_mass - 1.0 / E) ** 2).sum() * E
        aux = aux + moe.z_loss_coef * z_loss
        seen.append((torch.is_grad_enabled(), aux.squeeze()))

    return seen, moe.router.register_forward_hook(hook)


def _recurrent_moe(model):
    return next(m for m in model.model.recurrent_layers[0].modules() if isinstance(m, MoELayer))


def test_truncated_bptt_averages_aux_over_grad_enabled_iterations():
    model = _model(**_HUGINN).train()
    moe = _recurrent_moe(model)
    seen, handle = _record_executions(moe)
    _forward(model, loop_count=4, recycling_bptt=2)
    handle.remove()

    assert [g for g, _ in seen] == [False, False, True, True]
    assert moe.last_aux_count.item() == 4
    assert moe.last_aux_count_nograd.item() == 2
    aux, z = moe.aux_loss_terms()
    expected = torch.stack([a for g, a in seen if g]).mean()
    torch.testing.assert_close(aux, expected)
    torch.testing.assert_close(z, (moe.last_z_loss - moe.last_z_loss_nograd) / 2)
    assert aux.requires_grad


def test_router_balance_gradient_is_not_diluted_by_truncation():
    # K = 1 of r = 4: the balance gradient is the last execution's own, not 1/4 of it.
    model = _model(**_HUGINN).train()
    moe = _recurrent_moe(model)
    seen, handle = _record_executions(moe)
    _forward(model, loop_count=4, recycling_bptt=1)
    handle.remove()

    gate = moe.router.gate.weight
    (expected,) = torch.autograd.grad(seen[-1][1], gate, retain_graph=True)
    (actual,) = torch.autograd.grad(moe.aux_loss_terms()[0], gate)
    assert expected.abs().sum() > 0
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("arch,fwd", [
    ("huginn_full_bptt", dict(loop_count=3, recycling_bptt=8)),
    ("huginn_k_equals_r", dict(loop_count=3, recycling_bptt=3)),
    ("plain", {}),
    ("loopie_full", {}),
])
def test_without_truncation_the_fold_is_bitwise_the_all_execution_mean(arch, fwd):
    kw = {
        "huginn_full_bptt": _HUGINN, "huginn_k_equals_r": _HUGINN, "plain": {},
        "loopie_full": dict(num_hidden_layers=2, use_loopie=True, loopie_loop_count=2),
    }[arch]
    model = _model(**kw).train()
    _forward(model, **fwd)
    moes = [m for m in model.modules() if isinstance(m, MoELayer)]
    old_fold = sum(m.last_aux_loss / m.last_aux_count for m in moes) / len(moes)
    new_fold = model._moe_aux_loss()
    assert torch.equal(new_fold, old_fold)
    for m in moes:
        assert m.last_aux_count_nograd is None
        assert torch.equal(m.aux_loss_terms()[1], m.last_z_loss / m.last_aux_count)
    gates = [m.router.gate.weight for m in moes]
    old_g = torch.autograd.grad(old_fold, gates, retain_graph=True)
    new_g = torch.autograd.grad(new_fold, gates)
    for a, b in zip(old_g, new_g):
        assert torch.equal(a, b)


def test_loopie_truncation_averages_over_the_graded_repeat():
    model = _model(num_hidden_layers=2, use_loopie=True, loopie_loop_count=2,
                   loopie_bptt=1).train()
    _forward(model)
    for m in model.modules():
        if isinstance(m, MoELayer):
            assert m.last_aux_count.item() == 2
            assert m.last_aux_count_nograd.item() == 1
            torch.testing.assert_close(
                m.aux_loss_terms()[0], m.last_aux_loss - m.last_aux_loss_nograd
            )


def test_eval_keeps_the_all_execution_mean():
    model = _model(**_HUGINN).eval()
    with torch.no_grad():
        _forward(model, loop_count=4, recycling_bptt=2)
    moe = _recurrent_moe(model)
    assert moe.last_aux_count_nograd is None  # eval never sums apart
    aux, z = moe.aux_loss_terms()
    assert torch.equal(aux, moe.last_aux_loss / moe.last_aux_count)
    assert torch.equal(z, moe.last_z_loss / moe.last_aux_count)


def test_train_mode_forward_without_grad_falls_back_to_all_executions():
    model = _model(**_HUGINN).train()
    with torch.no_grad():
        _forward(model, loop_count=4, recycling_bptt=2)
    moe = _recurrent_moe(model)
    assert moe.last_aux_count_nograd.item() == 4
    aux, _ = moe.aux_loss_terms()
    assert torch.equal(aux, moe.last_aux_loss / moe.last_aux_count)


@pytest.mark.parametrize("arch,fwd", [
    ("huginn_full_bptt", dict(loop_count=3, recycling_bptt=8)),
    ("huginn_k_equals_r", dict(loop_count=3, recycling_bptt=3)),
    ("loopie_full", {}),
])
def test_fully_graded_forward_keeps_a_single_differentiable_aux_chain(arch, fwd):
    # Regression for the v8 Huginn smoke crash (experiments/loop-imp-v8-huginn/NOTES.md,
    # "Smoke crash debug"). d59d027 kept a second grad-carrying running sum of
    # aux next to `last_aux_loss`, so every MoE layer of the compiled recurrent
    # step returned one more differentiable output. On GPU under torch.compile
    # that corrupted the MoE input gradient of the recurrent step: NaN or 5-115x
    # grad norms from step 1, then a router index assert on the NaN weights.
    # Eager and CPU-compiled runs were clean, so the CPU-checkable invariant is
    # structural: when every execution has grad, the bookkeeping is exactly the
    # single chain master compiled (one grad-carrying tensor, nothing summed
    # apart). GPU repro: 1 GPU, grad_accum 4 (global_batch_tokens 262144) on
    # smoke_v8_h0.yaml, debug/dbg_h0_ga4.yaml, job 2478070.
    kw = dict(_HUGINN) if arch.startswith("huginn") else dict(
        num_hidden_layers=2, use_loopie=True, loopie_loop_count=2)
    model = _model(**kw).train()
    _forward(model, **fwd)
    moes = [m for m in model.modules() if isinstance(m, MoELayer)]
    assert moes
    for m in moes:
        with_grad = sorted(
            n for n, v in vars(m).items() if torch.is_tensor(v) and v.requires_grad
        )
        assert with_grad == ["last_aux_loss"], with_grad
        assert m.last_aux_loss_nograd is None
        assert m.last_z_loss_nograd is None
        assert m.last_aux_count_nograd is None
        assert torch.equal(m.aux_loss_terms()[0], m.last_aux_loss / m.last_aux_count)


def test_expert_counts_still_sum_over_every_execution():
    # The bias correction reads these; truncation must not change them.
    model = _model(**_HUGINN).train()
    _forward(model, loop_count=4, recycling_bptt=1)
    moe = _recurrent_moe(model)
    assert moe.last_expert_counts.sum().item() == 4 * 2 * 12 * TOP_K
