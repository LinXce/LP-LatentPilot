# LP-LatentPilot · Train on MOSS-Image

[简体中文](../../LP-Trainer/docs/05-MOSS训练指南.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

Use the MOSS-Image Base or SFT starter workflow. For native training see [the command line](Trainer.en.md), [grouped LoRA training](Advanced.en.md) and [LoKr](LoKr.en.md). The settings below describe the engine and call out differences in canvas templates. Merge examples into the existing TOML sections. Do not repeat a table header in the same file.

## Identify the files that will be used

Run `lp-trainer plan --config run.local.toml` or check the model on the canvas. Review selected paths, missing components, source decisions and remaining download size before fetching or running.

| Local setup | What to do |
| --- | --- |
| Complete Base or SFT pipeline | Point `model.root` to the pipeline. The matching VAE in the same folder takes precedence. |
| Several copies | Pin `model.transformer`, `model.text_encoder`, `model.tokenizer` or `model.vae` to the intended copies. |
| ComfyUI components | Use `ComfyUI/models`. Common names in `diffusion_models`, `unet`, `text_encoders`, `clip`, `vae` and one subfolder are recognized. Resolve ambiguous matches explicitly. |
| Original DiT or Qwen shards without an index | Keep a complete, originally named set in one component directory. Pinned shards can be verified individually during fetch or preparation without downloading missing architecture or index files. |
| Several disks | Supply authorized locations in `model.search_dirs`. Confirm the selected components in the plan. |
| Cached files only | Check the local Hugging Face snapshot, ModelScope folder and engine cache. A complete match avoids a network request. |
| Switching Base and SFT | The pinned variants share the encoder, tokenizer, VAE and structural configuration. Their three DiT shards are distinct. Do not mix explicit variants. |
| No local weights | With offline mode disabled, the engine can fetch missing training files. `model.max_download_gib` caps the total. Zero adds no cap. |

The resolver can check neighboring `MOSS-Image-Base` and `MOSS-Image-SFT` folders. If the official tokenizer is incomplete and no explicit path is pinned, a matching `comfy/text_encoders/qwen35_tokenizer` can be used after checking its vocabulary, merges and template configuration.

For quantized or custom files, point directly to the file. The resolver does not scan every disk. Matching shape and naming cannot identify the training origin of a custom weight. Review the plan.

- Any of `model.offline = true`, `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` prevents remote completion. Encoding, training and sampling workers operate offline.
- Missing bytes and disk space are checked first. Partial files use `.part`. Range requests resume when supported. Otherwise that download restarts. The engine verifies size and digest before publishing to the cache. Existing bad files are reported without overwriting the originals.
- Use `Ctrl + C` during a CLI download to keep partial data and repeat the command to resume. The downloader uses pinned public files. It does not run Python code from a model repository.

## Data and caching

Use one `data.directory` or multiple `[[data.subsets]]` entries, never both. Each dataset can have its own directory, caption format and extension, fixed caption, prefix, suffix, recursion, repeats, weight, alpha mask, flip and validation-only choice. Shared settings live under `[data]`.

| Caption format | Input |
| --- | --- |
| `text` | UTF-8 file with the same stem, normally `.txt`. |
| `tags` | Comma- or newline-separated tags. A local `tag_csv` can supply categories. |
| `layout_json` | A layout containing `summary` or tags plus a local CSV with `name,category`. Omit prefix, suffix and horizontal flip. |
| `fixed` | One nonempty `fixed_caption` for every image. |

Set either `resolution = 1024` or `megapixels = 1.0`. Resolution squares the reference side to set a limit of 1,048,576 pixels. One MP gives exactly one million. The default buckets preserve aspect ratio and align down to multiples of 16. Small originals stay small. Disabling buckets crops to square. Inspect [actual preprocessing](Node-Reference.en.md#preview-preprocessing) before training.

- Repeats change exposure counts. Weight changes the dataset's loss contribution.
- Qwen3.5 applies its chat template. `data.max_tokens` includes the template. Exceeding a positive cap is an error. A historical `4096` limit remains active until removed or set to zero. Model context, RAM and VRAM still constrain long inputs.
- Image and text encodings are independent. `runtime.cache_dir` can share verified results across jobs. Changes to LR or adapter rank usually reuse both. Changing an image, crop, VAE or tiling invalidates the corresponding latent. Caption, tokenizer, encoder or text template changes can invalidate text conditioning.

## Training choices

| Goal | Settings |
| --- | --- |
| Choose scope | Use `all`, `attention`, `qv`, `ffn` or custom projections in `lora.targets` and zero-based `blocks`. See [layer selection](Advanced.en.md#select-layers). |
| Scale the adapter | Native LoRA rank and alpha default to 16. The multiplier is alpha divided by rank. The initial delta is zero. Master parameters stay FP32. |
| Set duration | The native default is `max_steps = 100`. For epochs omit explicit steps and use a positive `max_epochs`. Batch size caps one microbatch. Accumulation combines microbatches. |
| Draw timesteps | The `moss` distribution uses truncation and uniform mixing. `uniform` and `logit_normal` are also available. Training `time_shift` is independent of `sample.shift`. |
| Choose loss | For linear interpolation of clean latent and noise, the target velocity is noise minus clean latent. Use MSE, MAE or Huber. `x0` weights by σ² and `eps` by (1−σ)². Default `none` leaves it unchanged. |
| Update | Base and SFT use Muon for both LoRA and LoKr unless overridden. See [optimizer choices](Advanced.en.md#optimizers-and-learning-rates). |
| Schedule | Use a constant rate or a decay curve. Positive `warmup_steps` and `warmup_ratio` are mutually exclusive. `min_lr_ratio` sets the floor. Zero `max_grad_norm` disables clipping while finite checks remain. |
| Smooth | `ema_window` defaults to 0. A positive fraction enables a moving average. Choose the storage device, sampling preference and optional EMA export separately. |
| Save | `save_every` and `save_every_epochs` control adapter files. Matching checkpoint intervals have separate controls and default to inheritance. |

### MOSS Base epoch example

Since 0.4.16 an unspecified MOSS optimizer defaults to Muon for new runs. Specify `optimizer = "adamw"` to reproduce a previous AdamW run. A full resume inherits an omitted optimizer from the checkpoint and rejects an incompatible override.

The standard MOSS Base template sets a 1024 limit, all joint projections in layers 10–41, LoRA rank 32 and alpha 128. Check local model, data, output and CUDA BF16 and INT8 support. For existing TOML, merge this training section and remove any explicit `max_steps`.

```toml
[training]
optimizer = "muon"
learning_rate = 0.00005
schedule = "constant"
warmup_ratio = 0.05
max_epochs = 50
batch_size = 1
gradient_accumulation_steps = 1
ema_window = 0.1
ema_device = "device"
save_every = 0
save_every_epochs = 4
seed = 0
```

A positive ratio rounds down from total updates with a minimum of one. At 76 updates per epoch over 50 epochs this means 190 warmup steps. Check the planned count after changing the batch or dataset. A zero or absent ratio leaves the fixed-step option available.

## Memory and speed

1. For a 16 GB device start with batch 1, BF16, gradient checkpointing, `auto_offload = true` and `vae_tiling = true`. Try accumulation for a larger effective batch. Stages can run in separate processes. Look at the largest peak rather than adding them.
2. VAE stages move the required encoder or decoder onto the device. Sample sets can reuse the decoder. Tiling changes the cache key and can change latents slightly. Auto sample decode can fall back to CPU.
3. Text uses CPU embeddings. `text_reserve_gib` leaves space for activations and streamed layers. Increasing the reserve can keep more layers on CPU. Supported W4A8 codebooks can expand in chunks.
4. `offload_blocks` sets a manual count of frozen blocks. Automatic offload can add more based on free space, weights and `train_reserve_gib`. Check `training.offloaded`. Activation offload needs recomputation, additional RAM and transfers.
5. `base_storage` defaults to `native`. Use `int8` or `fp8` to quantize floating DiT projections on load. Original files and prequantized formats remain intact. Under deterministic or BF16 acceleration, required projections can expand again during backward. Storage compression can change numerics. It does not guarantee faster math.

### VRAM budget and Low VRAM mode

Select the model and purpose first, then the 24, 16, 8 or 4 GB preset or a custom allowance in [Acceleration](Node-Reference.en.md#acceleration). Smaller presets can move EMA to CPU. Check effective settings in preflight. A preset is a planning choice. `runtime.vram_budget_gib = 0` follows free VRAM. A positive value guides placement without a hard guarantee.

For severe memory pressure use `low_vram = true` in `[runtime]` with CUDA and checkpointing. It overrides normal placement, disables extra cache and prefetch, pages frozen blocks on demand and stages gradients and optimizer state in system RAM. Every group uses the same global clipping factor. Encoding can tile the VAE and stream text layers. SVD runs on CPU. Auto sample decode uses CPU.

To move only image encoding to CPU, use `vae_encode_cpu = true`. This uses FP32 and leaves other devices unchanged. Changing tiling or device can change numerical results. Keep the original mode for full resume. See [limited VRAM](Node-Reference.en.md#start-with-limited-vram).

### Compute modes

New Acceleration nodes use Smart auto. Preflight considers device, model, budget and relevant local benchmarks. Old native configurations with an omitted compute mode retain deterministic behavior.

Example for a native INT8 base

```toml
[training]
precision = "bf16"

[runtime]
device = "cuda"
compute_mode = "fast_int8"
kernel_mode = "auto"
base_storage = "native"
auto_offload = true
```

| Mode | Requirements and behavior |
| --- | --- |
| `deterministic` | Native default. CPU or CUDA baseline. |
| `fast_bf16` | CUDA BF16. Tries efficient attention and supported fusion. |
| `fast_int8` | CUDA BF16 and all relevant frozen projections stored in INT8. Can quantize forward input and backward gradients. |

Keep `native` for a compatible native INT8 file. Set storage to `int8` for floating-point shards. Acceleration can change gradient order even with fixed seeds. Inference sampling uses its own path. Match both mode and kernel strategy on resume.

#### Read kernel and timing logs

Set `runtime.kernel_profile = true` to collect stage timing. Short jobs may finish before warmup completes. Inspect `kernel_plan` candidates first, then `kernel_dispatch.operators` for actual calls, optimized uses and fallbacks. Recomputed forwards count again. A candidate count cannot prove that a kernel ran.

Distinguish dynamic INT8 from ConvRot. Plain INT8 needs no rotation. The presence of rotated projections alone does not establish fused execution. Read forward encodings, inverse rotations and the selected implementation. Gate and LoRA backward counts can overlap other operations.

### Streaming frozen weights

In **Acceleration**, choose accelerated CUDA training, automatic gradient checkpointing and automatic offload. Set Blocks to offload to 0, enable adaptive VRAM, leave weight prefetch on Auto and disable activation offload and ultra-low VRAM mode. Balanced mode may stream all frozen projections when enough RAM is available. Speed first minimizes transfers for the same activation plan. A manual block count remains a lower bound. To fix placement, turn off automatic offload and specify the count.

Preflight shows the size of the source weights in RAM and the GPU prefetch buffers separately. At startup the worker checks available memory, the actual text lengths and kernel support. If RAM is short, the worker can switch to two staging buffers or load weights on demand. Turning off automatic checkpointing, weight prefetch or activation caching disables the new trial.

Check **Weight scheduling** in the training log and the final `kernel_dispatch.operators.weight_prefetch` report. The worker measures the time the GPU waits for transfers. At most one alternative is tested on normal updates, without repeating examples. On an RTX 5080, a short run streamed all 42 MOSS blocks at 1.292 images/s, compared with 1.295 for 30 streamed blocks. Peak allocated VRAM was 1.26 GiB lower with all 42 streamed. These measurements cover one workload. They do not establish a general speedup or equivalent trained weights.

### Multiple images and adaptive activation caching

The planner considers actual buckets and token lengths. With `runtime.adaptive_cache` the engine checks larger upcoming microbatches, releases optional caches under pressure and requires several successful checks before restoring them. A reduced setting often retains attention and roughly half the gates or whole blocks. Experimental paths can reserve some Q/K/V/O results when the budget fits.

Add these keys to the existing runtime section. Setting a policy alone does not activate scheduling.

```toml
adaptive_cache = true
adaptive_cache_policy = "balanced"
```

| Policy | Throughput required to keep a reduced cache | Where applied |
| --- | --- | --- |
| `balanced` | At least 98% of initial throughput, including exactly 2% slower | Plans supporting multi-image batches |
| `speed` | At least 3% faster | Multi-image plans. When starting without recomputation automatically, skip the proactive comparison and restore checkpoints only under pressure. |
| `memory` | At least 90% of initial throughput | Can include single-image plans and shorter runs |

When a reduction is meaningful and memory and remaining steps allow, the worker compares once. It skips eight initial updates and two after a switch and collects 16 updates per setting. Matching uses comparable batch composition and image area groups with median per-image times and common image-count weights. At least eight matched pairs are required. The unrounded throughput ratio selects the result. Too few matches leave no measured preference.

Pressure protection can interrupt comparison, shrink caches further or move frozen projections. It does not force a restoration when memory is tight. Inspect `activation_policy` and the run summary.

### Offload and gradient checkpointing

Gradient checkpointing saves activation memory by rerunning part of the forward pass during backward. This is independent of full resumable checkpoints on disk.

Set `runtime.auto_checkpoint = true` while keeping `training.gradient_checkpointing = true` to let the planner decide. An explicit manual off conflicts with automatic checkpoint selection. If both fields are absent, the native engine retains its original enabled behavior. To adapt during accelerated CUDA training, enable adaptive cache and keep activation offload and Low VRAM mode off.

| Combination | Behavior |
| --- | --- |
| Automatic, balanced or speed | Deduct resident weights, reserves, prefetch and safety space. Start without recomputation if all needed activations fit. Otherwise use selective recomputation. Under pressure adaptive scheduling can restore some or all checkpoints. |
| Automatic, memory | Retain checkpointing and limit whole-block caching. |
| Manual on | Keep checkpoint rules. Available caches can reduce the actual recomputation. |
| Manual off | Remain off. Activation offload, Low VRAM mode and positive manual FFN chunks require recomputation. |
| Automatic offload off | Use the manual frozen block count in normal mode. |
| Automatic offload on | Treat the manual count as a lower bound and account for the largest microbatch, reserve and prefetch. |
| Activation offload or Low VRAM mode | Keep the input offload path and skip dynamic activation caching. |

Planning includes the first block needing gradients through the final block, including frozen blocks between them. Shared modulation can extend the range to block 0. Placement and prefetch take priority over optional caches. For attention-only caching, a reduction can halve the retained layers, rounded down. A predicted shortfall can move several independent frozen INT8 or FP8 projections. Live pressure alone moves one at a time. Three comfortable checks allow gradual restoration. OOM remains possible.

Read `estimates.schedule` in preflight. `checkpoint_reason` gives the basis, `checkpoint_eager` signals the no-recomputation plan and `eager_planned_bytes` includes optional activations and prefetch. Without reliable device data the final choice can wait for startup. Check `memory_plan.schedule`, `memory_plan.selected_offload_blocks` and later `residency` events. `checkpoint_blocks` counts covered blocks. `checkpoint_attention_blocks` counts those allowed to retain attention outputs.

## Fusion policy

Choose in Compute & precision or Acceleration. Older jobs omitting `runtime.kernel_mode` use automatic selection.

| Policy | Use |
| --- | --- |
| `auto` | Try compatible verified fusion such as Q/K normalization and rotary encoding, vector decoding and adapter projections. |
| `legacy` | Keep the original accelerated paths for a controlled comparison. |
| `experimental` | Try additional paths such as 256-channel butterfly ConvRot and compatible input or cache fusions. Compare throughput, memory and samples on a short run first. |

LoRA up fusion supports compatible wide projections at ranks 16, 32 and 64. Local numerical checks can fall back for one shape while other shapes remain eligible. With accelerated INT8, checkpointing and sufficient space, training both FFN projections on a contiguous suffix can reuse gate results. Check actual `moss_ffn.cached_gates`. The initial memory plan and the loaded-model estimate describe the same memory pool.

Multi-image attention uses masks for different text lengths. Eligible implementations can skip padded positions while retaining real captions. The exact path depends on the installed backend, hardware and tensor layout. For memory and measured throughput use the timing and run files below.

### Control individual kernels

Keep ordinary workflows compact. Use detailed settings or split a group when sharing it or testing one change. Here is a LoRA example. Merge only applicable keys into an existing configuration.

```toml
[training]
optimizer = "muon"
muon_batch = true
muon_update = "auto"
muon_momentum_precision = "fp32"
muon_orthogonalization_precision = "bf16"

[runtime]
kernel_mode = "auto"
kernel_profile = false
lora_forward = "auto"
lora_backward = "auto"
# The next two keys apply to LoRA only.
lora_down = "legacy"
lora_int8_projections = []
moss_input_fusion = false
# Only for MOSS-Image Base LoRA. Omit for SFT or LoKr.
# moss_int8_split = true
int8_gemm = "auto"
int8_decode = "auto"
convrot = "auto"
fp8_decode = "auto"
norm_rope = "auto"
nvfp4_backward = false
ffn_chunk_rows = -1
ffn_gate_cache = true
attention_backend = "auto"
weight_prefetch = "auto"
```

- [Optimizer kernels](Node-Reference.en.md#optimizer-kernels) control standard CUDA AdamW fusion, Muon grouping, updates and precision. For a per-matrix baseline, disable Muon grouping as well as selecting the original update. INT8 momentum and BF16 orthogonalization are independent.
- [LoRA and LoKr kernels](Node-Reference.en.md#lora-and-lokr-kernels) separate forward, backward and down projection choices. Disabling forward fusion also disables its dependent backward path. LoKr has separate `lokr_mix` and `lokr_projection` switches. See [LoKr](LoKr.en.md).
- [Low precision](Node-Reference.en.md#low-precision) separates matrix multiplication, decoding, rotation and input fusion. Ordinary INT8 and native ConvRot differ. Supported backward paths can transpose while reading weights. Some can combine the adapter input gradient before writing the result.
- `moss_int8_split` protects two high-value channels in layers 35–39 of unrotated MOSS Base LoRA. Leave it off for DoRA and rotated weights. `moss_input_fusion` can combine RMSNorm, modulation, optional rotation and quantization under experimental fusion. It is incompatible with trained shared modulation.
- `nvfp4_backward` is opt-in for supported Blackwell devices and compatible MOSS INT8 configurations. It changes the frozen input-gradient path only. Keep it stable across resume.
- `fp8_decode` applies to supported FP8 weights under BF16 acceleration. Experimental `fp8_gemm` defaults to `off`. With SM 8.9 or later and compatible projections, `forward` quantizes input rows to E4M3 and `full` also quantizes upstream gradients for the input derivative.
- [FFN chunks and cache](Node-Reference.en.md#ffn-chunks-and-cache) can reduce the largest intermediate tensors. Zero disables chunking. Positive rows apply to eligible LoRA only. Smaller chunks add calls. Gate retention trades optional memory for speed.
- [Attention backend](Node-Reference.en.md#attention-backend), [normalization and rotary encoding](Node-Reference.en.md#norm-and-position) and [weight and activation transfer](Node-Reference.en.md#weight-and-activation-transfer) have their own controls. Weight prefetch uses host memory independently of data prefetch.

### Read resource estimates and timings

Preflight `estimates` includes trainable counts, weights, state, data and proposed placement. `train_reserve_gib` is a lower bound for automatic offload. The actual estimate considers microbatches, checkpointing, activation offload, optimizer and EMA. With automatic offload disabled, inspect the manual choices.

- `peak_allocated_mib` covers live tensor allocations. `peak_reserved_mib` also includes memory managed by the allocator. Do not add them. Process RAM and whole-device use are separate readings.
- `progress.it_per_sec` measures optimizer updates. `images_per_sec` counts processed samples. Recent rates use up to 20 updates. `eta_seconds` excludes saving and preview time.
- `result.json` records actual updates, samples and stage times. Compare `events.jsonl` with the final report. In a source checkout use `python -B tools/measure_speed.py RUN_DIRECTORY` for update, steady and training-stage throughput.

## Weights, full checkpoints and samples

This example exports LoRA or LoKr every 100 updates, saves full state every 500 and enables two sample resolutions. The configuration also requests a final checkpoint and final samples.

```toml
[training]
save_every = 100
save_every_epochs = 0
checkpoint_every = 500
checkpoint_every_epochs = 0
checkpoint_at_end = true

[output]
export_ema = false

[sample]
enabled = true
negative_prompt = "blurry, low quality, text, watermark"
prompts = [
    { prompt = "foggy pine forest", width = 768, height = 1024 },
    { prompt = "sunset over a lake", width = 1024, height = 768 },
]
every_steps = 100
at_end = true
```

`output.export_ema = false` exports only regular weights. Enable both a positive EMA window and its export switch for additional files. EMA sampling has its own control. The full checkpoint retains enabled EMA state either way.

To retain only model exports on a normal run, set both checkpoint intervals and the timer to zero and disable `checkpoint_at_end`. A graceful stop can still request protective state. With an inherited interval of −1, each checkpoint schedule follows the corresponding weight interval. Read [checkpoint safeguards](Node-Reference.en.md#resume-checkpoints) for timing, retention and free space.

## Sample during training

Entries run in order with individually aligned dimensions. Older plain strings inherit `sample.width` and `sample.height`. Negative prompt and sampling settings are shared.

`sample.enabled = false` preserves prompts, sizes and timing. Preflight plans zero automatic images. Training skips sample prompt encoding and automatic outputs. One-off requests encode on demand. The initial canvas and regular starter workflows explicitly disable automatic sampling.

When enabled, or omitted by an older configuration, a nonempty prompt list normally generates at completion. `at_start`, `every_steps` and `every_epochs` add triggers. Coincident triggers generate one set. Seeds begin with `seed` and increment in list order. Each interval reuses this sequence.

MOSS uses FP32 initial noise, a discrete time grid, Euler steps and FP32 CFG composition. The defaults are guidance 3 and shift 5. Guidance 1 disables the negative branch. The default negative skipped layer is index 22. Set `skip_layer = -1` to disable that skip. `use_ema` temporarily switches adapter weights and restores them after generation or error.

The sampler can reuse prompt projections and positions during denoising and releases them before decoding. `sample` events include relative paths. Recoverable decoding or writing failures emit `sample_error` and training continues. The result includes `sample_errors`. On stop, only completed images remain.

## Resume boundaries

An active run uses the configuration and components bound during preparation. Never swap the base model or algorithm during full resume. Resume into a new directory after permitted changes to sampling, saving, cache or model paths. Model content digests must still match.

The engine checks execution conventions, component revisions, libraries, hardware, optimizer, data cursor and random state. To change data, LR, layer scope or the training plan, start a new run using `resume.weights` when compatible. For extra steps after a completed target, use the separate extension action where supported.

## Isolate model, data and cache problems

- `dataset --config run.toml` checks image pairing, captions, buckets and batch planning. Use it to narrow input errors.
- `plan` lists sources. `verify` reads local model contents offline. `check` also validates the training configuration and data.
- `runtime.ram_cache_mib` defaults to 256. Zero disables the training worker's recent CPU tensor cache. It excludes batches, models and OS file cache. Check `cache_reads`, `ram_cache_hits` and `ram_cache_peak_bytes`. Capacity can change across resume.
- Image and text encodings have separate cache identities. Replacing the VAE alone should not invalidate text. For text length errors check the template, tokenizer and full prompt including special tokens.
- When converting tags into a layout, verify actor positions and literal text before continuing. Direct layout files need a `summary` object. See [Captions](Node-Reference.en.md#captions).

### If a cache refresh is interrupted

Before training begins, `--refresh` on the caching command rescans data for the same configuration. After an interruption the engine refuses to mix manifests. Keep `.inputs.before-refresh.json`, verify the dataset and repeat `--refresh` for the same run. The engine acquires its lock and verifies the previous digest before rescanning.

Refresh is unavailable after training has begun, on full resume or while the directory is in use. Changes to resolution, base model or training targets need a new run.
