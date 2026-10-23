---
title: Recycling
description: Huginn-style latent recurrence loops a weight-tied block to buy effective depth without extra parameters. Turn it on with recycling_loop_count, and know what it refuses to run alongside.
---

Recycling buys depth without buying parameters.

The layer stack is cut into three pieces: a **prelude** that runs once, a **recurrent block** whose weights are shared and which is looped several times, and a **coda** that runs once. A 12-layer model with a 2-layer prelude, an 8-layer recurrent block looped 4 times, and a 2-layer coda does the work of a 36-layer forward pass while holding 12 layers' worth of weights.

You pay for it in compute, not memory: a loop count of `r` costs roughly `r` times the recurrent block's FLOPs. Gradients are truncated to the last few iterations, so activation memory stays bounded no matter how deep the loop goes.

## Turn recycling on

Recycling activates when [`model.recycling_loop_count`](/nanoplm/reference/pretrain/#pretrain-model-recycling_loop_count) is greater than `1`. The default is `1`, which is off.

```yaml title="pretrain.yaml"
model:
  num_hidden_layers: 12
  recycling_loop_count: 4            # target mean loops through the recurrent block (1 = off)
  recycling_num_prelude_layers: 2    # P: first 2 layers run once
  recycling_num_coda_layers: 2       # C: last 2 layers run once
                                     # recurrent block = L - P - C = 8 weight-tied layers
```

It is **pure-torch only** (the stock template already selects pure-torch):

```bash
nanoplm pretrain from-yaml
```

```
Using pure-torch model and training loop
Total Trainable Parameters: 62893760
Flash attention available: True
# ...
```

## Split the stack

Three `model:` keys define the shape.

| Key | Default | Meaning |
| --- | --- | --- |
| [`recycling_loop_count`](/nanoplm/reference/pretrain/#pretrain-model-recycling_loop_count) | `1` | Target **mean** number of times the recurrent block runs. `1` disables recycling entirely. |
| [`recycling_num_prelude_layers`](/nanoplm/reference/pretrain/#pretrain-model-recycling_num_prelude_layers) | `0` | P: the first P layers run once, before the loop. |
| [`recycling_num_coda_layers`](/nanoplm/reference/pretrain/#pretrain-model-recycling_num_coda_layers) | `0` | C: the last C layers run once, after the loop. |

The recurrent block is whatever is left: `num_hidden_layers - P - C` layers, weight-tied and looped. With `P = C = 0` the entire stack becomes the recurrent block.

With `P = 0`, layer 0 opens the recurrent block and reads the injected state on every iteration. It then gets the attention norm that layer 0 otherwise skips, and the config must set `no_mlp_on_first_layer: false`.

Two more knobs follow the Huginn paper and are fine at their defaults: `recycling_adapter_bias` (`false`), `recycling_s0_noise_sigma`, and `recycling_use_takase_init` (`true`).

The initial state `s_0` is noise of scale `recycling_s0_noise_sigma`, drawn fresh on every training step. Outside training (eval, zero-shot scoring) it is not redrawn: it comes from one noise table seeded by [`recycling_eval_s0_seed`](/nanoplm/reference/pretrain/#pretrain-model-recycling_eval_s0_seed) (default `0`) and indexed by token position. Repeated eval passes therefore agree, and a sequence gets the same `s_0` whatever batch it lands in. `torch.manual_seed` has no effect on this table, so a tool that averages a score over several eval `s_0` draws has to vary `recycling_eval_s0_seed` instead: set it on the loaded model's `model.config` between forwards. `recycling_s0_noise_sigma: 0` starts from `s_0 = 0` instead.

Two off-by-default flags add Huginn's stage-level norms, using the model's `norm_type`, `norm_eps` and `norm_bias`:

| Key | Default | What it norms |
| --- | --- | --- |
| [`recycling_norm_e`](/nanoplm/reference/pretrain/#pretrain-model-recycling_norm_e) | `false` | The prelude output `e`, once, before it is injected into every iteration. |
| [`recycling_norm_state`](/nanoplm/reference/pretrain/#pretrain-model-recycling_norm_state) | `false` | The recurrent block's output after every iteration. The adapter then sees a normed state, and the last one is the coda's input (Huginn's `n_c`). |

Without them, the adapter concatenates the raw prelude residual and the raw recurrent residual, which need not share a scale with each other or with `s_0`.

[`recycling_sandwich_norm`](/nanoplm/reference/pretrain/#pretrain-model-recycling_sandwich_norm) (default `none`) turns layers into Huginn's sandwich block. Each one keeps its pre-norms and adds a norm on each residual sum: `x = n2(x + attn(n1(x)))`, then `x = n4(x + mlp(n3(x)))`. `recurrent` does this for the recurrent block's layers only, and `all` for every layer. It adds two norms per layer application, so it costs step time.

## Choose the recycle injection

[`recycling_injection`](/nanoplm/reference/pretrain/#pretrain-model-recycling_injection) sets how each iteration combines the carried state `s` with the prelude output `e`.

| Value | Input to the recurrent block | Notes |
| --- | --- | --- |
| `concat` (default) | `Linear(2h, h)` applied to `[s, e]` | The Huginn adapter. Takase init covers it, and `recycling_adapter_bias` sets its bias. |
| `af2` | `e + W · norm(s)` | The AlphaFold 2 and RFD4-Proteina recycle embedder. `norm` follows `norm_type` and has no bias. `W` is a bias-free `h × h` linear, initialised to zero. |

With `af2` and `s_0 = 0`, `norm(s_0)` is zero, so the first iteration sees `e` exactly. Because `W` starts at zero, every iteration of a new model sees `e`, so the model gives the same output at every loop count. Without the stage or sandwich norms, that is the output of the stack run once. `af2` requires `recycling_s0_noise_sigma: 0.0` and rejects `recycling_adapter_bias: true`. `W` trains with the matrix optimizer (Muon, NorMuon or NorDion2), as the adapter does.

With `recycling_norm_e`, the `e` in `e + W · norm(s)` is the normed prelude output. `recycling_norm_state` norms the state after every iteration, and `af2` then norms it again inside the injection. The double norm is deliberate. It matches Proteina's recycle embedder, and it keeps `norm(s_0) = 0` whatever `norm_bias` says.

```yaml title="pretrain.yaml"
model:
  use_huginn_looping: true
  recycling_loop_count: 2
  recycling_num_prelude_layers: 4
  recycling_num_coda_layers: 4
  recycling_injection: "af2"
  recycling_s0_noise_sigma: 0.0   # af2 needs s_0 = 0
```

## Tune the training side

These live under `pretraining:` and do nothing unless `recycling_loop_count > 1`.

```yaml title="pretrain.yaml"
pretraining:
  recycling_bptt: 8                                   # only the last 8 iterations get gradients
  recycling_loop_count_sampling: "lognormal_poisson"  # fixed | lognormal_poisson | uniform
  recycling_loop_count_sigma: 0.5                     # spread of the sampled loop count
  recycling_loop_count_curriculum: "1_sqrt"           # none | linear | 1_sqrt
  recycling_loop_count_curriculum_steps: -1           # -1 = auto (25% of total training steps)
  recycling_loop_count_max: null                      # null = no cap on the sampled loop count
  recycling_pretraining_eval_loop_counts: null        # null = eval at the target mean only
```

| Key | Default | What it controls |
| --- | --- | --- |
| [`recycling_bptt`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_bptt) | `8` | Truncated-BPTT depth. Only the last K iterations keep gradients, which is what keeps memory flat as the loop count rises. |
| [`recycling_loop_count_sampling`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_loop_count_sampling) | `lognormal_poisson` | `fixed` uses `recycling_loop_count` every step. `lognormal_poisson` samples a loop count per step around that mean, so the model learns to be useful at any depth. `uniform` draws it from `recycling_loop_count ± loopie_loop_count_jitter` and needs the curriculum set to `none`. |
| [`recycling_loop_count_sigma`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_loop_count_sigma) | `0.5` | Width of that distribution. Ignored when sampling is `fixed`. |
| [`recycling_loop_count_curriculum`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_loop_count_curriculum) | `1_sqrt` | Ramps the mean loop count up over training instead of starting deep. `none` disables the ramp. While the ramp's mean is 1, every step runs a single iteration. |
| [`recycling_loop_count_curriculum_steps`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_loop_count_curriculum_steps) | `-1` | Length of that ramp in optimizer steps. `-1` means 25% of the token budget (`train_tokens` or `max_steps`). A run that `max_wallclock_hours` stops first may never get there, so a live curriculum with `-1` and `max_wallclock_hours` set is rejected at startup: give a step count, or use curriculum `none`. |
| [`recycling_loop_count_max`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_loop_count_max) | `null` | Clamps every sampled loop count. The log-normal Poisson tail is long: at a mean of 4, the 99th percentile is 12 and the largest of a million draws was 42. Must be at least `recycling_loop_count`. |
| [`loopie_loop_count_jitter`](/nanoplm/reference/pretrain/#pretrain-pretraining-loopie_loop_count_jitter) | `0` | Half-width of the `uniform` support, between 1 and `recycling_loop_count - 1`. Must stay `0` for the other sampling modes. Shared with Loopie, where it sets the stochastic depth. |
| [`recycling_pretraining_eval_loop_counts`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_pretraining_eval_loop_counts) | `null` | A list, e.g. `[1, 4]`, evaluates at several depths each eval step: the cheapest way to see whether extra loops are actually buying accuracy. |
| [`recycling_eval_state_diagnostics`](/nanoplm/reference/pretrain/#pretrain-pretraining-recycling_eval_state_diagnostics) | `false` | Logs per-iteration stats of the recurrent state from one eval pass per eval step (at the trained loop count, or the largest swept one). See below. |

### Watch the recurrent state

With `recycling_eval_state_diagnostics: true`, every eval step logs, for each iteration `k` of the eval pass, under `recycling/diagnostics/`:

| Key | What it measures | What to look for |
| --- | --- | --- |
| `s_rms_iter{k}` | RMS of the state after iteration `k` | Growth across iterations means the carried state has no scale bound. |
| `s_prenorm_rms_iter{k}` | RMS of the block output before `recycling_norm_state` (only when that norm is on) | The same growth signal, which the norm would otherwise hide. |
| `s_delta_rel_iter{k}` | `‖s_k − s_{k−1}‖ / ‖s_k‖` | Shrinking toward 0 means the iteration converges. |
| `adapter_state_ratio_iter{k}` | `‖W_s s_k‖ / ‖W_e e‖` under `concat`, `‖W · norm(s_k)‖ / ‖e‖` under `af2`. Both are the state's term over the `e` term of the next iteration's input, with `e` normed when `recycling_norm_e` is on. | Falling toward 0 means the model is learning to ignore its state. Under `af2` it is exactly 0 while `W` is at its zero init, so its rise tracks `W`'s growth. |

`s_convergence_at_r` and `s_norm_final` repeat the last iteration's `s_delta_rel` and `s_rms`. Padding tokens are excluded. Training steps compute none of this.

## Check compatibility before you run

Recycling's compatibility rules are enforced at config load, not written down as advice. Three model flags are **rejected**:

| Rejected flag | Why |
| --- | --- |
| `use_x0_lambdas` | `x0` is captured once before the loop; re-applying the blend every iteration has unvalidated semantics. |
| `use_resid_lambdas` | Per-layer residual scaling re-applied every iteration interacts with the adapter and the `s_0` noise in untested ways. |
| `use_mhc_lite` | mHC-lite's stability guarantees have not been tested against a recycled residual stream. |

The error names the flag: `recycling: incompatible model flag 'use_x0_lambdas=True'. ...`

Four are **allowed with a warning**:

- `use_moe`: supported. Each MoE layer's aux loss and expert counts accumulate across the recurrent iterations instead of being overwritten — the loss takes the per-execution mean (so the aux term keeps the same scale as an unlooped run), and the expert-bias correction sees counts summed over iterations, which it is invariant to because its update is relative and zero-meaned. Aux gradients reach the router gate only through the last `recycling_bptt` iterations, so in training the mean runs over those iterations only: truncation does not shrink the router's balance gradient. Eval averages over every iteration.
- `use_repo`: RePO re-predicts head positions on every iteration. Set `repo_after_n_layers` so RePO lands in the coda.
- `fp8`: FP8 combined with truncated BPTT is not validated for gradient correctness.
- `use_compile_max_autotune`: compiles the recurrent *step* rather than the unrolled loop, and triggers an extra smoke test at startup.

:::caution
`fp8_cpu_activation_offload` is not "warn", it is a hard stop: `fp8_cpu_activation_offload is not supported with recycling_loop_count > 1.`
:::

The full matrix is on the [compatibility reference](/nanoplm/reference/compatibility/).

## A worked config

A 12-layer model turned into an effective 36 layers, with per-step depth sampling and a curriculum:

```yaml title="pretrain.yaml"
model:
  hidden_size: 768
  intermediate_size: 1536
  num_hidden_layers: 12
  num_attention_heads: 8
  # 2 prelude + (8 recurrent x 4 loops) + 2 coda = 36 effective layers, 12 layers of weights
  recycling_num_prelude_layers: 2
  recycling_num_coda_layers: 2
  recycling_loop_count: 4
  use_moe: false          # allowed (warns); set true to combine MoE with recycling
  use_resid_lambdas: false  # rejected under recycling
  use_x0_lambdas: false     # rejected under recycling
  use_mhc_lite: false       # rejected under recycling

pretraining:
  dataset_dir: "output/data/pretrain_data"
  micro_batch_seqs: 64
  global_batch_tokens: 256000
  lr_schedule: "wsd"
  warmup_steps: 1000
  stable_tokens: 9000000
  decay_tokens: 1000000
  recycling_bptt: 8                                   # gradients on the last 8 of 4+ iterations
  recycling_loop_count_sampling: "lognormal_poisson"  # train at varying depth, eval at any
  recycling_loop_count_curriculum: "1_sqrt"           # start shallow, deepen over the first 25%
  recycling_pretraining_eval_loop_counts: [1, 4]      # is depth 4 actually beating depth 1?
# ...

pure_torch: true
```

```bash
nanoplm pretrain from-yaml
```

```
Starting pure-torch training: total_steps=39 (token-budget driven), warmup_steps=39, global_batch_warmup_steps=0, grad_accum=8, achieved_global_batch_tokens=262,144 tokens
# ...
[step 10] in-loop eval r=1: 3.1204, r=4: 2.8871
```

If the two eval losses stay close, the extra loops are not earning their compute: lower `recycling_loop_count`.

## Where to go next

- [Compatibility matrix](/nanoplm/reference/compatibility/): every flag recycling rejects or warns on.
- [pretrain.yaml reference](/nanoplm/reference/pretrain/): every `recycling_*` key, with defaults.
