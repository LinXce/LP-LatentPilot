# LP-LatentPilot · Train on Krea 2

[简体中文](../../LP-Trainer/docs/18-Krea2.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

Choose Krea 2 in LP-Canvas or copy `LP-Trainer/examples/config.krea2.toml`. The model ID is `krea2`. LoRA and LoKr support single-GPU image training, sampling, export and resume.

**Train on RAW first.** The project follows the [RAW model card](https://huggingface.co/krea/Krea-2-Raw) for fine-tuning and treats Turbo as an inference option. Their shapes agree, but sampling and intended use differ. Select the actual variant explicitly.

## Locate the local model

Change model, dataset, cache and output paths in the example. For ComfyUI use its `models` directory as `model.root`. You may also specify components directly.

| Field | Required component | Local example |
| --- | --- | --- |
| `model.transformer` | 28-block Krea 2 DiT including text fusion | `diffusion_models/krea2_raw.safetensors` or `raw.safetensors` |
| `model.text_encoder` | Qwen3-VL-4B-Instruct language model | `text_encoders/qwen3vl_4b_bf16.safetensors` |
| `model.tokenizer` | Matching Qwen tokenizer | Language directory containing `tokenizer.json`, or `comfy/text_encoders/qwen25_tokenizer` |
| `model.vae` | 16-channel Qwen-Image VAE | `vae/qwen_image_vae.safetensors` |

The tokenizer may also use `vocab.json`, `merges.txt` and `tokenizer_config.json` together. Special tokens and vocabulary are checked. Grant the local service access to any tokenizer directory outside the original roots.

From LP-Trainer, point the recipe at your copy. Review `plan`, verify model files with `verify`, then run `check` on the complete training setup. **The last line starts training.**

```powershell
$trainer = '.\.venv\Scripts\lp-trainer.exe'
$recipe = '.\examples\config.krea2.toml'
& $trainer plan --config $recipe
& $trainer verify --config $recipe
& $trainer check --config $recipe
& $trainer run --config $recipe
```

The example starts offline. To fill public files, set `model.offline = false` where permitted and use `fetch`, `prepare` or `run`. Existing local files take precedence. Correct missing explicit paths before proceeding. See `components/krea2/assets.py` in the engine for pinned sources.

For [Krea 2 RAW](https://huggingface.co/krea/Krea-2-Raw) obtain access under the model's terms and set `model.transformer` to the authorized file. No access token is required in a local workflow. Keep weights and private credentials out of shared workflows.

## Choose layers and projections

Blocks are numbered 0–27. `blocks = []` selects all 28, for 224 candidate projections. Text fusion, image input, time modulation, normalization and final output remain frozen.

| Target | Projection aliases |
| --- | --- |
| `qv` | `q`, `v` |
| `attention` | `q`, `k`, `v`, `o`, `attn_gate` |
| `ffn` | `ffn_gate`, `ffn_up`, `ffn_down` |
| `all` | All eight |
| `custom` | List a subset of the aliases in `projections`. |

For example, replace the LoRA table to train Q, V and the FFN down projection in the last two blocks.

```toml
[lora]
rank = 8
alpha = 8
targets = "custom"
projections = ["q", "v", "ffn_down"]
blocks = [26, 27]
```

With `lora.groups`, assign each projection to just one group. Groups can override rank, alpha and LR. LoKr uses its own `[lokr]` section for block and projection selection.

## Text, images and timesteps

The text encoder extracts 12 hidden states from 2 through 35 in steps of three. There are 34 prefix tokens for encoding that are removed before DiT, and five suffix tokens that remain. `data.max_tokens` counts the suffix. Zero means no extra cap. A positive limit must be at least 5. Overlong input is reported without truncation.

Frozen text fusion runs during caching, producing `[tokens, 6144]` rather than twelve separate 2560-wide states. This saves 80% of their feature storage. The cache depends on model, language model and tokenizer. The single-frame VAE packs normalized 2 × 2 latent patches into `[64, height / 16, width / 16]`.

Training defaults to `logit_normal`, `training.time_shift = 2.5` and MSE velocity prediction. At noise level σ, input is `(1 − σ) × latent + σ × noise` and the target is `noise − latent`.

## Starting on 16 GB

Begin with 512 resolution, microbatch 1, gradient checkpointing, INT8 storage and four test updates. Review `memory_plan`, `acceleration` and actual peak memory before increasing resolution. A historical RTX 5080 test at 1024 with batch 1, rank 16 attention, INT8 storage and 6 GiB training reserve offloaded 11 blocks and peaked at 11.29 GiB allocated over 20 updates. Start with storage and offload choices.

| Option | Use |
| --- | --- |
| `runtime.base_storage` | Native by default. Load floating-point block projections as `int8` or `fp8` without changing source files. Quantized projections retain their format. |
| `runtime.compute_mode` | Use `deterministic` for a baseline or `fast_bf16` for CUDA BF16 on floating, supported INT8, FP8 and NVFP4 weights. Experimental `fast_int8` requires all 224 main projections in INT8. |
| `runtime.kernel_mode` | Auto can fuse compatible dequantization and LoRA up projections. Rotation needs matching metadata. |
| `runtime.auto_offload` | Enabled for Krea 2 by default with `train_reserve_gib` of 5.5. You can choose a manual block count. |
| `runtime.activation_cache_mib` | −1 plans automatically, 0 disables extra retention and a positive value budgets MiB. |
| `runtime.activation_offload` | With checkpointing, use RAM for inputs needed by recomputation at the cost of transfers. |
| `runtime.vae_tiling` | Tile image encoding and decoding. Auto sample decode can fall back to CPU. |

Compatible accelerated paths try fused RMSNorm and time modulation, Q/K rotary encoding, attention gating and SwiGLU. Flash or cuDNN can handle 48 query and 12 key/value heads directly when supported. Other backends can use the fallback implementation.

Specify `model.transformer` for existing quantized files. Supported metadata includes INT8 ConvRot, scaled FP8 and Comfy NVFP4 in groups of 16. NVFP4 retains packed weights and scales and expands only the current projection. It can run on BF16 hardware without a native FP4 matmul. It cannot use `fast_int8`. Fully four-bit backbones can prefetch data and scales when memory allows. Mixed formats and Low VRAM mode transfer on demand. Fetching missing components never substitutes an arbitrary quantized file.

## Sampling and export

The [upstream Euler sampler](https://github.com/krea-ai/krea-2/blob/main/sampling.py) uses the conditional branch as its reference. LP’s CFG value is one higher than the equivalent upstream setting. Guidance 1 skips the negative branch.

| Selected base | Steps | LP guidance | Shift |
| --- | --- | --- | --- |
| RAW, recommended for training | 28 | 5.5, equivalent to 4.5 upstream | 0 for image-token-based shift |
| Turbo, experimental preview | 8 | 1, equivalent to 0 upstream | About 3.1582 fixed |

RAW auto shift maps image token counts from 256–6400 linearly to 0.5–1.15, then exponentiates. A positive shift directly sets a multiplier. Samples use the selected model without loading Turbo or a distillation LoRA. Structural compatibility alone does not establish quality.

See `samples/` for images and `exports/` for weights. Keys use `transformer_blocks.<layer>.<projection>`. For example `transformer_blocks.0.attn.to_k` maps to `diffusion_model.blocks.0.attn.wk.weight` on a compatible ComfyUI version. Recheck variant, steps and CFG when switching bases for inference.

## Implementation and verification

See the [Krea 2 implementation](https://github.com/krea-ai/krea-2) and the separate [weight terms](https://huggingface.co/krea/Krea-2-Raw). LP uses Diffusers components. In an engine development environment, `python -B -m unittest discover -s tests -p "test_krea2*.py" -v` checks component and cache behavior without full weights. Real-device results still depend on the exact files and hardware.
