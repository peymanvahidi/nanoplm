"""Tests for RecyclingScheduler (log-normal Poisson sampler + curriculum)."""

import math
import statistics
import pytest
import torch

from nanoplm.pretraining.recycling.scheduler import RecyclingScheduler


class _MockPretrainCfg:
    def __init__(self, **kwargs):
        defaults = dict(
            recycling_loop_count_sampling="lognormal_poisson",
            recycling_loop_count_sigma=0.5,
            recycling_loop_count_curriculum="1_sqrt",
            recycling_loop_count_curriculum_steps=-1,
        )
        defaults.update(kwargs)
        for k, v in defaults.items():
            setattr(self, k, v)


def test_curriculum_none_yields_target_mean_immediately():
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_curriculum="none"),
        target_loop_count=8, total_training_steps=1000,
    )
    assert sched.current_mean(0) == 8
    assert sched.current_mean(500) == 8


def test_curriculum_linear_boundary_conditions():
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_curriculum="linear",
                         recycling_loop_count_curriculum_steps=100),
        target_loop_count=8, total_training_steps=1000,
    )
    assert sched.current_mean(0) == 1  # max(1, ceil(0))
    assert sched.current_mean(100) == 8  # at end of curriculum
    assert sched.current_mean(500) == 8  # post-curriculum
    prev = 0
    for t in range(0, 100, 5):
        m = sched.current_mean(t)
        assert m >= prev
        prev = m


def test_curriculum_1_sqrt_boundary_conditions():
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_curriculum="1_sqrt",
                         recycling_loop_count_curriculum_steps=100),
        target_loop_count=8, total_training_steps=1000,
    )
    assert sched.current_mean(0) == 1
    assert sched.current_mean(100) == 8
    assert sched.current_mean(25) >= 2


def test_curriculum_auto_resolves_to_25pct_of_total():
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_curriculum_steps=-1),
        target_loop_count=8, total_training_steps=1000,
    )
    assert sched.curriculum_steps == 250


def test_fixed_sampling_always_returns_target():
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_sampling="fixed",
                         recycling_loop_count_curriculum="none"),
        target_loop_count=8, total_training_steps=1000,
    )
    g = torch.Generator().manual_seed(7)
    for t in range(0, 1000, 100):
        assert sched.sample(t, device=torch.device("cpu"), generator=g) == 8


def test_lognormal_poisson_sampler_matches_huginn_statistics():
    sched = RecyclingScheduler(
        _MockPretrainCfg(
            recycling_loop_count_sampling="lognormal_poisson",
            recycling_loop_count_sigma=0.5,
            recycling_loop_count_curriculum="none",
        ),
        target_loop_count=8, total_training_steps=1000,
    )
    g = torch.Generator().manual_seed(42)
    samples = [sched.sample(500, device=torch.device("cpu"), generator=g) for _ in range(10000)]
    sample_mean = statistics.mean(samples)
    assert 7.2 <= sample_mean <= 8.8, f"got mean {sample_mean}, expected ~8"
    assert min(samples) >= 1


def test_sample_with_curriculum_uses_current_mean():
    sched = RecyclingScheduler(
        _MockPretrainCfg(
            recycling_loop_count_sampling="lognormal_poisson",
            recycling_loop_count_curriculum="linear",
            recycling_loop_count_curriculum_steps=1000,
            recycling_loop_count_sigma=0.1,
        ),
        target_loop_count=20, total_training_steps=5000,
    )
    g = torch.Generator().manual_seed(0)
    early_samples = [sched.sample(0, device=torch.device("cpu"), generator=g) for _ in range(200)]
    assert statistics.mean(early_samples) < 3
    late_samples = [sched.sample(5000, device=torch.device("cpu"), generator=g) for _ in range(200)]
    assert statistics.mean(late_samples) > 15


def _uniform_sched(target, jitter):
    """Loopie's construction: bounded uniform, no curriculum."""
    return RecyclingScheduler(
        _MockPretrainCfg(), target_loop_count=target, total_training_steps=1000,
        curriculum_complete=True, sampling="uniform", jitter=jitter,
    )


def test_uniform_mode_is_opt_in_and_leaves_huginn_callers_alone():
    sched = RecyclingScheduler(
        _MockPretrainCfg(), target_loop_count=8, total_training_steps=1000,
    )
    assert sched.sampling == "lognormal_poisson"
    assert sched.jitter == 0


@pytest.mark.parametrize("target,jitter", [(2, 1), (4, 2), (8, 7)])
def test_uniform_sampling_covers_its_support_with_the_target_as_mean(target, jitter):
    sched = _uniform_sched(target, jitter)
    g = torch.Generator().manual_seed(11)
    samples = [sched.sample(0, device=torch.device("cpu"), generator=g)
               for _ in range(20000)]
    assert set(samples) == set(range(target - jitter, target + jitter + 1))
    assert abs(statistics.mean(samples) - target) < 0.1 * (jitter + 1)


@pytest.mark.parametrize("jitter", [0, 4, 5])
def test_uniform_sampling_rejects_a_support_that_would_clip_at_one(jitter):
    # jitter <= target - 1 is what makes the mean exactly the target; jitter 0
    # is fixed depth, which is the "fixed" mode, not this one.
    with pytest.raises(ValueError, match="jitter"):
        _uniform_sched(target=4, jitter=jitter)


def _old_lognormal_draw(sched, step, generator):
    """The sampler as it was before k_t == 1 meant a single pass."""
    k_t = sched.current_mean(step)
    r_bar = max(1, k_t - 1)
    log_lambda = (
        torch.randn(1, generator=generator).item() * sched.sigma
        + math.log(r_bar) - 0.5 * sched.sigma * sched.sigma
    )
    return int(torch.poisson(torch.tensor([math.exp(log_lambda)]), generator=generator).item()) + 1


@pytest.mark.parametrize("target", [2, 3, 4])
def test_curriculum_mean_of_one_is_a_single_pass_and_later_draws_are_unchanged(target):
    # Before the fix, r_bar = max(1, k_t - 1) gave k_t = 1 and k_t = 2 the same
    # E[r] = 2, so the curriculum did nothing at target 2.
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_curriculum="1_sqrt",
                         recycling_loop_count_curriculum_steps=60),
        target_loop_count=target, total_training_steps=1000,
    )
    g_new, g_old = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    seen_k1 = seen_k2 = False
    for step in range(120):
        k_t = sched.current_mean(step)
        new, old = sched.sample(step, torch.device("cpu"), g_new), _old_lognormal_draw(sched, step, g_old)
        if k_t == 1:
            seen_k1 = True
            assert new == 1
        else:
            seen_k2 = True
            assert new == old, f"step {step} (k_t={k_t}): {new} != {old}"
        # The k_t == 1 branch still consumes the draws, so the streams stay aligned.
        assert torch.equal(g_new.get_state(), g_old.get_state())
    assert seen_k1 and seen_k2


def test_loop_count_max_clamps_every_sample():
    cfg = _MockPretrainCfg(recycling_loop_count_curriculum="none")
    capped = RecyclingScheduler(cfg, target_loop_count=4, total_training_steps=1000,
                                loop_count_max=5)
    free = RecyclingScheduler(cfg, target_loop_count=4, total_training_steps=1000)
    g_c, g_f = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    capped_s = [capped.sample(0, torch.device("cpu"), g_c) for _ in range(5000)]
    free_s = [free.sample(0, torch.device("cpu"), g_f) for _ in range(5000)]
    assert max(free_s) > 5, "the uncapped tail should exceed the cap in 5000 draws"
    assert capped_s == [min(r, 5) for r in free_s]


def test_loop_count_max_none_is_the_uncapped_sampler():
    cfg = _MockPretrainCfg(recycling_loop_count_curriculum="none")
    a = RecyclingScheduler(cfg, target_loop_count=4, total_training_steps=1000, loop_count_max=None)
    b = RecyclingScheduler(cfg, target_loop_count=4, total_training_steps=1000)
    g_a, g_b = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    assert ([a.sample(0, torch.device("cpu"), g_a) for _ in range(500)]
            == [b.sample(0, torch.device("cpu"), g_b) for _ in range(500)])


@pytest.mark.parametrize("bad", [3, 0, True, 4.5])
def test_loop_count_max_below_target_or_not_an_int_is_rejected(bad):
    with pytest.raises(ValueError, match="recycling_loop_count_max"):
        RecyclingScheduler(_MockPretrainCfg(), target_loop_count=4,
                           total_training_steps=1000, loop_count_max=bad)


def test_huginn_uniform_sampling_with_jitter_from_the_config():
    # Huginn reads "uniform" from the config (no sampling override) and gets the
    # half-width from the shared loopie_loop_count_jitter field.
    sched = RecyclingScheduler(
        _MockPretrainCfg(recycling_loop_count_sampling="uniform",
                         recycling_loop_count_curriculum="none"),
        target_loop_count=3, total_training_steps=1000, jitter=2, loop_count_max=4,
    )
    g = torch.Generator().manual_seed(2)
    samples = {sched.sample(0, torch.device("cpu"), g) for _ in range(2000)}
    assert samples == {1, 2, 3, 4}  # U{1..5} clamped at 4


def test_huginn_uniform_sampling_rejects_a_live_curriculum():
    with pytest.raises(ValueError, match="curriculum"):
        RecyclingScheduler(
            _MockPretrainCfg(recycling_loop_count_sampling="uniform"),  # 1_sqrt default
            target_loop_count=3, total_training_steps=1000, jitter=1,
        )


@pytest.mark.parametrize("sampling", ["fixed", "lognormal_poisson"])
def test_jitter_is_rejected_outside_uniform_sampling(sampling):
    with pytest.raises(ValueError, match="jitter"):
        RecyclingScheduler(
            _MockPretrainCfg(recycling_loop_count_sampling=sampling),
            target_loop_count=3, total_training_steps=1000, jitter=1,
        )


# A wall-clock-limited run sets train_tokens: 300e9 (~293k steps here), so a -1
# ramp would end long after max_wallclock_hours stops the run.
_WALLCLOCK_HORIZON = 293_000


def _wallclock_cfg(**kw):
    from nanoplm.pretraining.config import PretrainingConfig
    return PretrainingConfig(**{"dataset_dir": "unused", "max_wallclock_hours": 5.5, **kw})


@pytest.mark.parametrize("curriculum", ["linear", "1_sqrt"])
@pytest.mark.parametrize("sampling", ["fixed", "lognormal_poisson"])
def test_auto_curriculum_steps_under_a_wallclock_stop_is_rejected(curriculum, sampling):
    cfg = _wallclock_cfg(recycling_loop_count_curriculum=curriculum,
                         recycling_loop_count_sampling=sampling)
    with pytest.raises(ValueError, match="recycling_loop_count_curriculum_steps.*max_wallclock_hours"):
        RecyclingScheduler(cfg, target_loop_count=4, total_training_steps=_WALLCLOCK_HORIZON)


@pytest.mark.parametrize("kw", [
    dict(recycling_loop_count_curriculum_steps=2000),
    dict(recycling_loop_count_curriculum="none"),
    dict(max_wallclock_hours=None),
    dict(max_wallclock_hours=0),  # 0 disables the stop, as in _resolve_stop_policy
])
def test_wallclock_check_allows_explicit_steps_no_curriculum_or_no_stop(kw):
    sched = RecyclingScheduler(_wallclock_cfg(**kw), target_loop_count=4,
                               total_training_steps=_WALLCLOCK_HORIZON)
    if kw.get("recycling_loop_count_curriculum_steps") == 2000:
        assert sched.current_mean(2000) == 4


def test_wallclock_check_skips_a_finished_curriculum():
    # A decay resume pins the mean at the target, so there is no ramp to miss.
    sched = RecyclingScheduler(_wallclock_cfg(), target_loop_count=4,
                               total_training_steps=_WALLCLOCK_HORIZON, curriculum_complete=True)
    assert sched.current_mean(0) == 4


def test_wallclock_check_skips_loopie_stochastic_depth():
    # The pipeline builds Loopie's scheduler with curriculum_complete=True under the
    # default 1_sqrt curriculum, so a wall-clock Loopie run must still start.
    sched = RecyclingScheduler(_wallclock_cfg(), target_loop_count=2,
                               total_training_steps=_WALLCLOCK_HORIZON,
                               curriculum_complete=True, sampling="uniform", jitter=1)
    g = torch.Generator().manual_seed(0)
    assert {sched.sample(0, torch.device("cpu"), g) for _ in range(200)} == {1, 2, 3}
