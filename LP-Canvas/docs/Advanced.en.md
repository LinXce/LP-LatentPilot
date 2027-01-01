# LP-LatentPilot · Advanced training and validation

[简体中文](../../LP-Trainer/docs/15-精细化训练与验证.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

This guide uses MOSS examples. Start with a copy of `LP-Trainer/examples/config.precision.toml`. Existing configurations can keep their original settings.

## A six-update exercise

Save the example as `run.local.toml`. Replace model, data, cache and output paths. The example uses a local Base pipeline, an INT8 DiT and GPTQ text encoder. For a complete pipeline, remove separate overrides only if all required components are available in it. `offline = true` prevents automatic downloads. Provide at least two different images and matching UTF-8 `.txt` captions.

Run from LP-Trainer. The first command checks inputs without writing training results. Inspect model, projections, batches and available VRAM. **The second command trains.**

```powershell
.\.venv\Scripts\lp-trainer.exe check --config .\run.local.toml
.\.venv\Scripts\lp-trainer.exe run --config .\run.local.toml
```

Look at layer gradients and norm changes on updates 2, 4 and 6. At 3 and 6 the example evaluates the same held-out images with fixed noise and timesteps and saves full state. Inspect `result.json`, `events.jsonl`, `checkpoints/` and the regular and EMA weights in `exports/`.

## Select layers

MOSS has 42 blocks numbered 0–41. `blocks = []` selects all. The canvas accepts `0-5,12,20-41`. TOML needs a list of integers. Separate groups can own different projections on the same layer. Assign each projection only once. Unselected projections remain frozen.

| Target | MOSS projections |
| --- | --- |
| `qv` | Query and value only |
| `attention` | Q, K, V and output |
| `ffn` | `ffn_up_gate` and `ffn_down` |
| `all` | All six |
| `custom` | The names supplied in `projections` |

```toml
[lora]
rank = 16
alpha = 32
blocks = [10, 11, 12]
targets = "custom"
projections = ["q", "v", "ffn_down"]
```

A positive `mod_rank` adds shared time modulation layers. When `mod_alpha = 0`, their alpha is main alpha times `sqrt(mod_rank / rank)`. A standard LoRA projection adds `rank × (input width + output width)` parameters. Preflight reads the actual dimensions. Account for weights, gradients, optimizer state, device EMA, base, activations and temporary allocations.

## Assign rank by layer

`lora.block_ranks` is indexed from zero. Entries may be zero to inherit, or integers from 1 to 256 that fit the projection. The list cannot exceed the model’s layer count. Missing trailing entries inherit. Here only layers 0 and 2 train, at ranks 8 and 24 respectively.

```toml
[lora]
rank = 16
alpha = 16
blocks = [0, 2]
block_ranks = [8, 0, 24]
```

With groups, an explicit group rank takes precedence over the per-layer table, then the main rank.

```toml
[lora]
rank = 16
alpha = 16
block_ranks = [8, 0, 24]

[[lora.groups]]
blocks = [0]
targets = "ffn"

[[lora.groups]]
blocks = [2]
targets = "attention"
rank = 12
```

Unused layer entries create no matrices. [Budget allocation](Node-Reference.en.md#allocate-rank-by-budget) writes the table without changing alpha or LR. Check the effective alpha-to-rank ratio. The table stays fixed for the run and full resume. Start a new job to change scope or rank. LoKr uses its own factor and rank controls.

## Initialization and optimization

LoRA starts with `kaiming` by default. `weight_svd` chooses right singular vectors of the base weights for Down. Up starts at zero. `weight_svd_nodc` also excludes the mean calibration direction.

- `svd_solver = "auto"` uses exact decomposition when the shorter side is at most 512 and a seeded approximate solver otherwise. Forcing exact decomposition costs time and memory.
- With `svd_slice_count = 0`, take consecutive directions starting at `svd_slice × rank`. Otherwise start at `svd_slice` and use `svd_slice_count` as the stride. The starting index must be smaller than the stride.
- `svd_drop_loud` excludes the highest mean-absolute input channels at initialization. Training can still change the columns. Recording gradients does not alter weights.
- Calibration caches depend on model, targets, samples, seed, precision, compute mode, device type and kernels. Changing validation membership can change the training examples used for calibration.

## Optimizers and learning rates

MOSS Base and SFT default to `muon`. Anima and Krea 2 use `adamw`. In `[training]`, for instance, set `optimizer = "adamw8bit"`. The parser normalizes case and the earlier `adaw8bit` spelling. LoRA and LoKr use the same choices.

| Optimizer | State | Defaults |
| --- | --- | --- |
| `adamw` and `adamw8bit` | First and second moments | β1 0.9, β2 0.999, ε 1e−8 |
| `lion` and `lion8bit` | One momentum | β1 0.9, β2 0.99, no ε |
| `muon` | Momentum matrix | ε 1e−7, see below |
| `adafactor` | Row and column second moments and RMS | Clip threshold 1, ε 1e−30. No built-in relative stepping, parameter scaling or first momentum. |
| `prodigy` | Moments, starting parameters, direction accumulator and a global estimate | β1 0.9, β2 0.999, ε 1e−8, starting D 1e−6, D coefficient 1. Bias correction and warmup safeguard enabled. |

`beta2 = -1` and `eps = 0` select optimizer-specific defaults. Adafactor update clipping follows any global gradient clipping. In AdamW8bit and Lion8bit tensors under 4096 elements retain FP32. Larger ones use a byte per element with an FP32 scale per 256 elements.

Prodigy treats `learning_rate` as a multiplier, normally 1. Groups share a D estimate with their own multipliers. LoRA+ still scales Up. Curves show the scheduled value before D and bias correction. The checkpoint stores the estimate and accumulated state.

### Muon momentum and orthogonalization

This example compresses only momentum between updates. The defaults are FP32 momentum and BF16 orthogonalization.

```toml
[training]
optimizer = "muon"
muon_momentum_precision = "int8"           # fp32 or int8
muon_orthogonalization_precision = "bf16"  # bf16 or fp32
```

INT8 uses 32-element blocks per matrix. Each update mixes the gradient in FP32, uses the uncompressed result to compute the current direction and stores compressed momentum for the next update. Orthogonalization controls normalization and Newton–Schulz iteration independently. FP32 disables mixed precision and TF32 for this part. See [Optimizer kernels](Node-Reference.en.md#optimizer-kernels).

For `resume.state` unspecified choices come from the checkpoint. Older states use their original defaults. Incompatible explicit overrides fail preflight. To change precision use `resume.weights` for a new run.

## Batch and cache costs

`data.max_tokens` limits one caption including its chat template. Zero adds no limit. `training.max_batch_tokens` budgets each microbatch. Count image rows as width divided by 16 times height divided by 16 after bucketing. With caption dropout, include the longer of the real and empty prompts.

A 1024-square image costs 4096 image tokens. With a 120-token caption a budget of 5000 fits one. At 512 square the same budget fits four, capped by `batch_size`. Accumulation counts microbatches. A partial final group still updates. `drop_last` applies per bucket. Review actual exposures and updates. A token budget is an input limit, not a memory guarantee.

[Encoding cache](Node-Reference.en.md#encoding-cache) batches images and text independently. Offline planning recognizes verified pipeline and ComfyUI templates and simple pass-through text. For unsupported custom templates keep the original, turn off text bucketing, dynamic batching and token budgets and use a text batch of 1. Preflight avoids executing arbitrary templates to infer lengths.

## Validation and gradients

Choose either a fractional split or separate folders.

1. Set `validation_split` between 0 and 1 in `[data]`. The engine uses distinct file content and `validation_seed`. Keep at least one unique image on each side. Identical copies, repeats and flips stay together. Check similar re-encoded images separately.
2. Replace the data table with two authorized folders as below. Preflight rejects matching file content across sets.

```toml
[data]
caption_format = "text"
resolution = 1040
validation_every = 3
validation_limit = 2

[[data.subsets]]
directory = "D:/LP-Demo/datasets/training"

[[data.subsets]]
directory = "D:/LP-Demo/datasets/validation"
validation_only = true
```

Validation images never affect updates or channel calibration. Evaluation uses current regular weights, fixed random draws, no training dropout and the configured masks and loss. Each distinct original has equal weight. A zero limit evaluates all. A zero interval evaluates only on normal completion. The best observed validation step has a corresponding artifact only if one was saved at that step.

[Gradient monitoring](Node-Reference.en.md#gradient-monitor) reports pre-clipping gradients and post-update norms. Compare against sample images generated under matching conditions.

## Check actual throughput

From LP-Trainer use `python -B tools/measure_speed.py RUN_DIRECTORY`. You can supply several directories containing `result.json` and `events.jsonl`. The tool checks identity, steps, elapsed update time and sample counts.

- `update_it_s` includes the first update. `steady_it_s` skips it by default. Use `--warmup 0` to include all. Compare `images_s` when batch sizes differ.
- `train_stage_it_s` includes loading, initialization, saving, validation and sampling within training. Earlier model checks and encoding are separate. See `validation_seconds` and `preview_seconds`.
- `microbatch_counts` reports actual sizes after resume, or `null` if absent in older events. Two batches of two and two of three process ten samples. Accumulation can make microbatch count exceed update count.

## Resume and compare

`resume.state` restores optimizer, cursor, random state and EMA with compatible settings and the same target. It reuses trained matrices without rereading calibration or rerunning SVD. Changed inputs, base or strategy can prevent resume. `resume.weights` starts a new schedule from compatible adapter weights.

Compare runs using submitted snapshots. Check model, data, initialization, validation identity and seed. Keep alpha proportional to rank for a fixed scale comparison. When testing optimizers, keep other settings fixed. Equal step counts with different batches may expose the model to different numbers of samples.
