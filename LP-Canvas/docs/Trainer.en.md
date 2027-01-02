# LP-LatentPilot · LP-Trainer and the command line

[简体中文](../../LP-Trainer/README.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

LP-Trainer 0.6.63 supports single-device LoRA, DoRA, LoKr, LoHa and BOFT on MOSS-Image Base and SFT, Anima Base and Krea 2 RAW. Use the canvas for interactive training or run native TOML directly. Examples below use PowerShell from `LP-Trainer`. Replace sample paths with your own.

MOSS defaults to Muon, Anima and Krea 2 to AdamW. For other choices and 8-bit state, see [Optimizer & LR](Node-Reference.en.md#optimizer-and-lr). Muon normally keeps FP32 momentum and uses BF16 orthogonalization.

Select `components.adapter = "loha"` with `[loha]` or `"boft"` with `[boft]`. Use [Adapter](Node-Reference.en.md#adapter) for settings. All adapters support `runtime.base_storage` values `native`, `fp16`, `bf16`, `int8`, `fp8` and `nvfp4`. This selects how eligible floating-point projections are stored in memory. Existing encoded projections keep their encoding. See [Training precision](Node-Reference.en.md#training-precision).

`runtime.compute_mode` defaults to `deterministic`. CUDA BF16 can also use `fast_bf16` or experimental `fast_int8`. Accelerated computation changes floating-point order. INT8 can quantize inputs and gradients of frozen projections. `runtime.kernel_mode` defaults to automatic selection. Use `legacy` to compare original paths or `experimental` to try additional fusions. Read the [MOSS guide](MOSS.en.md) for constraints.

## Optional Flash Varlen support

For accelerated MOSS training with CUDA BF16, Flash Varlen can skip padding in uneven multi-image batches. The worker checks the forward pass and gradients before using an available PyTorch or flash-attn backend. Ordinary attention remains available for single-image or equal-length batches and for unsupported devices.

On Windows with SM120, an optional extension supports BF16 and a head size of 128. Use an x64 Visual Studio developer prompt with `cl.exe`, `CUDA_PATH` and a CUDA Toolkit matching your PyTorch build. The following example uses the [official PyPI source archive](https://pypi.org/project/flash-attn/2.8.3/#files) already on disk.

```bat
.venv\Scripts\python.exe -B tools\build_flash_varlen.py D:\packages\flash_attn-2.8.3.tar.gz
```

The script verifies the archive digest, compiles offline and installs into the current virtual environment. Existing files are preserved. To build elsewhere, pass `--output`. Recheck compatibility after changing Python or PyTorch. See [third-party notices](../../LP-Trainer/THIRD_PARTY.md) and [the optional MOSS settings](Node-Reference.en.md#optional-moss-acceleration-and-diagnostics).

## Low VRAM mode

In `[runtime]`, `auto_offload = true` and `vram_budget_gib = 6.0` plan around a 6 GiB target. Zero follows available memory. This guides planning without enforcing a hard cap. CPU and Low VRAM mode ignore it.

`low_vram = true` reduces peak VRAM with CUDA and gradient checkpointing at the cost of RAM, transfers and throughput. For image preparation alone, `runtime.vae_encode_cpu = true` switches VAE encoding to CPU FP32. The devices for training, text and sampling remain separate.

Automatic placement for accelerated NVIDIA training uses `auto_offload = true`, `offload_blocks = 0`, `auto_checkpoint = true`, `adaptive_cache = true`, `activation_offload = false` and `weight_prefetch = "auto"` in `[runtime]`, with `gradient_checkpointing = true` in `[training]`. A manual block count remains a lower bound. The engine can measure GPU wait time and adjust prefetching between updates. See [Weight and activation transfer](Node-Reference.en.md#weight-and-activation-transfer).

## Edit resources with an agent

Use `lp-trainer agent` or [the JSON and MCP interface](Agent.en.md) for validated reads, previews and revision-checked saves. Editing, preflight and submission are distinct actions.

## Connect the canvas

A submitted canvas job retains its workflow and parameters. After preparation the output includes `workflow.lpflow.json`, `config.toml` and `resolved.json`. Direct CLI training has no canvas graph. Default named workflows live in `workflows` at the project root. With a standalone or custom service home use `<home>/workflows`. Files use `.lpflow.json`. SQLite stores the search index, revisions and access information. Use the storage settings to migrate.

After setting up the engine and building LP-Canvas, open the desktop launcher or start a separate local service. The command here uses its own home.

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-service-win-cu130.txt
uv pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\lp-trainer.exe serve --canvas "..\LP-Canvas\dist" --home ".\local\canvas" --open
```

Only `127.0.0.1:7357` is used by default. Click the connection status to register local folders. Saving and checking paths do not download weights. In `[data]`, choose one of `resolution = 1024`, `megapixels = 1.0` or `resolutions = [512, 768, 1024]`. Each training image contributes once at every distinct output size. Use `buckets = true` and `bucket_step = 64` for a 64 px grid. The default step of `0` follows the model. Set `buckets = false` for square crops.

## Choose a base model and adapter

After `schema_version = 1` and before `[model]` choose a compatible pair.

```toml
[components]
base_model = "moss_image_base"
adapter = "lora"
```

Run `lp-trainer components` to list registered models, adapters and compatible combinations. Read the [MOSS](MOSS.en.md), [Anima](Anima.en.md), [Krea 2](Krea2.en.md), [LoKr](LoKr.en.md) and [Slider LoRA](Slider-LoRA.en.md) guides for their file and training requirements.

### Advanced training and comparisons

Use [layer groups, validation and gradient monitoring](Advanced.en.md) to vary rank or LR by projection. Hold data and seed constant when comparing runs. Inspect actual configuration snapshots and generated samples alongside the objective.

### Standalone sampling

Use [Sampling](Node-Reference.en.md#sampling) with an authorized local model and optional local adapter weights. History can supply a shortcut. Sampling and comparisons need an idle device and explicit confirmation.

## Schedule datasets by update step

Replace the data section in a training configuration with this example. Remove `training.max_epochs` and either omit `training.max_steps` or set it to 2000. To keep the images and change only the resolution, remove the second subset and use `sources = [1]` for both stages.

```toml
[[data.subsets]]
directory = "images"
caption_format = "auto"

[[data.subsets]]
directory = "details"
caption_format = "auto"

[[data.stages]]
end_step = 1000
sources = [1]
resolution = 768

[[data.stages]]
end_step = 2000
sources = [2]
resolution = 1024
```

Source indices start at one. Omitting `sources` uses every subset. Use up to 32 strictly increasing end steps. Update 1,000 uses the first stage. Update 1,001 starts the second. Accumulation stays within a stage and the optimizer and learning-rate schedule continue. A partial epoch at a boundary counts for epoch events. Resuming uses the completed step count and extra steps extend the last stage. Token limits, caption dropout and validation splits are shared. Slider LoRA cannot use dataset schedules.

With `auto`, each image uses the first available match in the order `.txt`, `.json`, `.caption`. A single dataset can mix prose, tag lists, MOSS layouts and JSON captions of multiple lengths. Existing configurations without a format keep `text`. See [Dataset](Node-Reference.en.md#dataset).

## Start a run

For a new environment follow [Install and check](#install-and-check). In the source tree, copy a suitable example such as `examples/config.native.toml` to `run.local.toml`. Replace all example paths and choose a new output location.

```powershell
$trainer = ".\.venv\Scripts\lp-trainer.exe"
& $trainer --version
& $trainer doctor
& $trainer dataset --config .\run.local.toml
& $trainer plan --config .\run.local.toml
& $trainer verify --config .\run.local.toml
& $trainer check --config .\run.local.toml
```

`dataset` checks pairs, buckets and batches. `plan` reads local files and explains model choices in `origins`. `download_bytes` gives missing bytes, and `remaining_bytes` accounts for resumable parts. `verify` checks the local model without needing data. `check` checks a training configuration. When everything is local the resolver skips remote requests.

`run`, `prepare` and `fetch` can fill missing components by default. An empty official MOSS pipeline may need about 25.35 GiB. To force offline operation, set `model.offline = true`. Prefer `model.root` or `model.search_dirs` for automatic lookup. A missing explicit custom component needs correction. For a small transfer limit use `model.max_download_gib = 0.1`.

If needed use `& $trainer fetch --config .\run.local.toml` to prepare missing files. Then repeat the checks. The following command **starts training**.

```powershell
& $trainer run --config .\run.local.toml
```

A missing or zero `data.max_tokens` keeps captions and prompts at full length. A positive limit includes model template tokens. Excess length raises an error.

## Read the outputs

The `prepared` event identifies the exclusive run directory. `output.parent` allocates `name-YYYYMMDD-sequence`. Alternatively specify only `output.directory` pointing to a directory that does not yet exist. New, resumed and initialized runs have separate directories.

| File or folder | Contents |
| --- | --- |
| `resolved.json`, `inputs.json` | Effective settings and input identities |
| `events.jsonl`, `result.json` | Stage events, progress and final results |
| `samples/*.png` | Generated images with sampling metadata |
| `exports/*.safetensors` | Adapter weights for inference |
| `checkpoints/step_XXXXXXXX/` | Training state, optimizer and progress for resume |

`step` counts optimizer updates. `it_per_sec` excludes encoding, saving and previews. Tail batches and final partial accumulations use actual sample counts. `sample_progress` counts generation alone.

`training.save_every` and `training.save_every_epochs` control exports. `training.checkpoint_every` and `training.checkpoint_every_epochs` control full state. Each defaults to −1 to follow its export interval. Zero disables that trigger. Completion exports final weights. `training.checkpoint_at_end` decides whether to keep final state.

Optional `training.checkpoint_minutes`, `training.checkpoint_keep` and `training.checkpoint_reserve_gib` are off by default. Timer events save only state. Retention applies to automatic checkpoints of this run after a new one verifies. Leave room for one more. A low-space stop pauses the service queue and attempts a save.

## Stop and resume

Use `Ctrl + C` in the running terminal or send a graceful request. The trainer saves at an update boundary. Sampling can respond during denoising. Stopping before the first update produces no new state. `stop_requested` acknowledges delivery. Check for `stopped` and a corresponding `saved` event before relying on a checkpoint.

```powershell
& $trainer stop --run-dir "D:/LP-Demo/runs/demo-20261221-001"
& $trainer report --run-dir "D:/LP-Demo/runs/demo-20261221-001"
& $trainer inspect --state "D:/LP-Demo/runs/demo-20261221-001/checkpoints/step_00000010"
```

- For full resume add `[resume]` with `state = "…/checkpoints/step_00000010"` and run again with the compatible original target and settings. Save timing, sampling and cache location can change. The model and data are checked by content.
- For a fresh schedule use `weights = "…/exports/demo.safetensors"` instead. Match rank, scale and target projections. This restarts optimizer, progress and random stream.
- The two modes are exclusive. Current state format is `state_version = 2`. Older version 1 checkpoints can be inspected and require the originating engine for their old trajectory. MOSS `deterministic-v2` requires compatible components, settings, inputs and environment. Earlier `deterministic-v1` experiments remain inspection-only even where their file format is version 2.

## Run individual stages

Normally use `run`. For separate stages choose an exclusive `output.directory` and use the same configuration and run identity.

```powershell
foreach ($stage in @("prepare", "cache-latents", "cache-text", "train")) {
    & $trainer $stage --config .\run.local.toml --run-id demo-001
    if ($LASTEXITCODE -ne 0) { break }
}
```

With automatic naming, pass `--run-dir` to the three later stages. If pairs change before training, use `--refresh` on the first caching command and repeat both encoding stages. Once training starts, do not reuse the run directory for another launch.

## Export again

With the original `resolved.json`, `inputs.json` and complete checkpoint, rebuild lost exports into a new directory. This uses the original regular and EMA choices without loading the base model or training.

```powershell
& $trainer export --state "D:/LP-Demo/runs/demo-20261221-001/checkpoints/step_00000010" --output "D:/LP-Demo/recovered-10"
```

## Install and check

These commands create a Windows CUDA 13.0 source environment under `LP-Trainer`. They require access to the pinned dependencies. Use uv offline mode when all packages are cached.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 --no-deps -r requirements-torch-cu130.txt
uv pip install --python .venv/Scripts/python.exe -r requirements-win-cu130.txt
uv pip install --python .venv/Scripts/python.exe --no-build-isolation --no-deps -e .
uv pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\lp-trainer.exe doctor
```

For the service also install `requirements-service-win-cu130.txt` in the same environment. You can check the engine with `.\.venv\Scripts\lp-trainer.exe --version`. Source tools under `tools/` cover speed, comparisons, validation and export checks. They are optional for training.
