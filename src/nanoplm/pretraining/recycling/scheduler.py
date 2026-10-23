"""Per-step loop count sampler + curriculum for Huginn-style recycling.

See docs/superpowers/specs/2026-05-24-huggin-style-recycling-design.md §4.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


class RecyclingScheduler:
    """Samples per-step loop count r with a curriculum on the mean.

    Parameters
    ----------
    pretraining_config :
        Object exposing recycling_loop_count_sampling, _sigma, _curriculum,
        and _curriculum_steps attributes.
    target_loop_count :
        The model's recycling_loop_count (target mean for sampling).
    total_training_steps :
        Used to resolve `curriculum_steps == -1` to 25% of total.
    curriculum_complete :
        When True, the curriculum is treated as already finished and
        `current_mean` pins the loop-count mean at `target` from step 0.
        Used by `decay` resumes that anneal a trunk which already ran the
        full curriculum.
    sampling :
        Overrides `recycling_loop_count_sampling`. Loopie stochastic depth
        passes "uniform"; Huginn callers pass nothing and read the config.
    jitter :
        Half-width of the "uniform" support, {target - jitter, ..., target + jitter}.
        Must stay 0 for the other sampling modes, which have no use for it.
    loop_count_max :
        Upper clamp on every sampled r (None = no cap). The log-normal Poisson
        tail is long (max 42 in 1M draws at target 4), and one such step costs
        about 4x a typical one. Must be >= target.
    """

    def __init__(self, pretraining_config, target_loop_count: int,
                 total_training_steps: int, *, curriculum_complete: bool = False,
                 sampling: Optional[str] = None, jitter: int = 0,
                 loop_count_max: Optional[int] = None):
        self.sampling = sampling or pretraining_config.recycling_loop_count_sampling
        self.sigma = pretraining_config.recycling_loop_count_sigma
        self.curriculum = pretraining_config.recycling_loop_count_curriculum
        self.target = max(1, int(target_loop_count))
        self.curriculum_complete = bool(curriculum_complete)
        self.jitter = int(jitter)
        self.loop_count_max = loop_count_max

        cs = pretraining_config.recycling_loop_count_curriculum_steps
        if cs == -1:
            self.curriculum_steps = max(1, int(0.25 * total_training_steps))
        else:
            self.curriculum_steps = max(1, int(cs))

        if self.sampling not in {"fixed", "lognormal_poisson", "uniform"}:
            raise ValueError(
                f"loop count sampling must be 'fixed', 'lognormal_poisson' or "
                f"'uniform', got {self.sampling!r}"
            )
        # jitter <= target - 1 keeps the support inside [1, ...], so it never
        # clips at 1 and drags the mean above the target.
        if self.sampling == "uniform" and not 1 <= self.jitter <= self.target - 1:
            raise ValueError(
                f"uniform sampling needs 1 <= jitter <= target - 1 "
                f"(target={self.target}), got jitter={self.jitter}"
            )
        if self.sampling != "uniform" and self.jitter != 0:
            raise ValueError(
                f"loop count jitter only applies to 'uniform' sampling, got "
                f"jitter={self.jitter} with sampling={self.sampling!r}"
            )
        if self.curriculum not in {"none", "linear", "1_sqrt"}:
            raise ValueError(
                f"recycling_loop_count_curriculum must be 'none', 'linear', or '1_sqrt', "
                f"got {self.curriculum!r}"
            )
        # A live curriculum starts current_mean at 1, where U{k-j..k+j} would draw r <= 0.
        if (self.sampling == "uniform" and self.curriculum != "none"
                and not self.curriculum_complete):
            raise ValueError(
                f"uniform loop count sampling needs recycling_loop_count_curriculum: none "
                f"(the default is '1_sqrt'), got {self.curriculum!r}"
            )
        # -1 resolves against the token-budget horizon, which a wall-clock stop can
        # cut short (train_tokens: 300e9 is ~293k steps), so the ramp never ends and,
        # while its mean is 1, every step is a single pass.
        hours = getattr(pretraining_config, "max_wallclock_hours", None)
        if (cs == -1 and self.curriculum != "none" and not self.curriculum_complete
                and hours is not None and float(hours) > 0):
            raise ValueError(
                f"recycling_loop_count_curriculum_steps: -1 puts the end of the "
                f"{self.curriculum!r} loop-count ramp at 25% of the token budget "
                f"(step {self.curriculum_steps} of {total_training_steps}), but "
                f"max_wallclock_hours: {hours} can stop the run before then, leaving it "
                f"below the target loop count {self.target}. Set "
                f"recycling_loop_count_curriculum_steps to a step count, or use "
                f"recycling_loop_count_curriculum: none."
            )
        if loop_count_max is not None and (
            isinstance(loop_count_max, bool)
            or not isinstance(loop_count_max, int)
            or loop_count_max < self.target
        ):
            raise ValueError(
                f"recycling_loop_count_max must be None or an int >= the target loop "
                f"count ({self.target}), got {loop_count_max!r}"
            )

    def current_mean(self, step: int) -> int:
        """Curriculum-scaled target mean k_t at the given step."""
        if self.curriculum_complete or self.curriculum == "none":
            return self.target
        T_c = self.curriculum_steps
        if step >= T_c:
            return self.target
        if self.curriculum == "linear":
            k = math.ceil(self.target * step / T_c)
        else:  # "1_sqrt"
            k = math.ceil(self.target * (1.0 - math.sqrt(1.0 - step / T_c)))
        return max(1, int(k))

    def sample(self, step: int, device: torch.device, generator: torch.Generator) -> int:
        """Sample r ~ Poisson(exp(N(log(r_bar) - 0.5 σ², σ))) + 1, or r ~ U{k ± jitter}.

        The result is clamped to ``loop_count_max`` when one is set.
        """
        r = self._sample_uncapped(step, device, generator)
        if self.loop_count_max is not None:
            r = min(r, self.loop_count_max)
        return r

    def _sample_uncapped(self, step: int, device: torch.device,
                         generator: torch.Generator) -> int:
        k_t = self.current_mean(step)
        if self.sampling == "fixed":
            return k_t
        if self.sampling == "uniform":
            return int(torch.randint(
                k_t - self.jitter, k_t + self.jitter + 1, (1,),
                device=device, generator=generator,
            ).item())
        r_bar = max(1, k_t - 1)
        sigma = self.sigma
        log_lambda = (
            torch.randn(1, device=device, generator=generator).item() * sigma
            + math.log(r_bar)
            - 0.5 * sigma * sigma
        )
        lam = math.exp(log_lambda)
        r_minus_1 = int(torch.poisson(
            torch.tensor([lam], device=device), generator=generator
        ).item())
        if k_t == 1:
            # A curriculum mean of 1 means a single pass. r_bar clamps to 1 here,
            # so the formula above would give E[r] = 2, the same as k_t = 2. The
            # draws still run so that every later step sees the same generator
            # state, and hence the same r, as before this rule existed.
            return 1
        return r_minus_1 + 1
