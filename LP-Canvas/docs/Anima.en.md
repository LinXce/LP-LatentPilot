# LP-LatentPilot · Train on Anima Base

[简体中文](../../LP-Trainer/docs/17-Anima.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

Start with the Anima template or `LP-Trainer/examples/config.anima.toml`. Choose `anima` with `lora` or `lokr`. The trainer supports native Anima Base v1.0 split weights, single-frame images and one GPU. It handles training, sampling and export locally without a running ComfyUI instance.

## Check local files

Replace `model.root`, `data.directory`, `runtime.cache_dir` and `output.parent` in a copy of the example. For ComfyUI point the root at `models`. For renamed files or complete shard directories specify `model.transformer`, `model.text_encoder` and `model.vae` explicitly.

| Component | Expected files | Example local location |
| --- | --- | --- |
| DiT and frozen text adapter | `anima-base-v1.0.safetensors` | `models/diffusion_models/anima_baseV10.safetensors` |
| Qwen3-0.6B Base | `qwen_3_06b_base.safetensors` | `models/clip/anima_baseV10_txt.safetensors` |
| 16-channel Qwen-Image VAE | `qwen_image_vae.safetensors` | `models/vae/qwen_image_vae.safetensors` |
| Qwen3 tokenizer | `vocab.json`, `merges.txt` and `tokenizer_config.json` | `comfy/text_encoders/qwen25_tokenizer/` |
| T5 tokenizer | `tokenizer.json` with vocabulary and rules | `comfy/text_encoders/t5_tokenizer/` |

Another layout puts the two tokenizers under `qwen3/` and `t5/` inside one `model.tokenizer` directory. The local service reads only authorized folders. If only `models` is authorized, register the tokenizer folder as well.

Run from LP-Trainer, changing the recipe path to your copy. The example sets `model.offline = true` and reports missing pieces. The first two commands after setting the path are read-only. **The final command starts training.**

```powershell
$recipe = '.\examples\config.anima.toml'
.\.venv\Scripts\python.exe -B -m lp_trainer plan --config $recipe
.\.venv\Scripts\python.exe -B -m lp_trainer check --config $recipe
.\.venv\Scripts\python.exe -B -m lp_trainer run --config $recipe
```

If missing public files should be fetched, review `plan` and its byte counts first. Disable offline mode only when permitted by your environment. `fetch` fills missing components without training. Explicit missing paths must be corrected.

## Training scope and starting point

Use Base weights. Qwen3, the VAE and six-layer language adapter stay frozen. Defaults are LoRA rank 32, alpha 32, LR `2e-5` and AdamW. Flow matching predicts velocity and supports `logit_normal` and `uniform` timesteps.

The DiT has 28 blocks numbered 0–27. An empty `blocks = []` selects all.

| Target | Projections | Per layer |
| --- | --- | --- |
| `self_attention` | `q`, `k`, `v`, `o` | 4 |
| `cross_attention` | `cross_q`, `cross_k`, `cross_v`, `cross_o` | 4 |
| `attention` | Both attention groups | 8 |
| `ffn` | `ffn_up`, `ffn_down` | 2 |
| `all` | All of the above | 10 |
| `custom` | List the required names in `projections` | Selected count |

Across all projections the default full-scope LoRA has 45,875,200 trainable parameters. For LoKr change `components.adapter` to `"lokr"` and replace the entire LoRA table. Rank 16, factor 0 and alpha 0 select automatic factors and unit scale for 2,885,120 parameters.

To use different ranks, replace the original LoRA table with groups. Each projection may belong to only one group. Different projections of the same layer may use separate groups.

```toml
[[lora.groups]]
blocks = [0, 14, 27]
targets = "cross_attention"
rank = 16
alpha = 16

[[lora.groups]]
blocks = [14, 27]
targets = "ffn"
rank = 8
alpha = 8
learning_rate = 0.00001
```

LoRA also supports `down_init = "weight_svd_nodc"` and `svd_drop_loud`. Calibration uses Anima’s normalized images and dual tokenizer conditioning. The encoder remains frozen. See [Advanced training](Advanced.en.md).

## Two tokenizers and the memory budget

Qwen3 provides semantic features. T5 token positions determine the text adapter output rows. No T5 encoder weights are required.

- `data.max_tokens` checks both sequences including the T5 end token. Zero removes the extra limit. Exceeding a positive limit fails preflight without truncation. Sample prompts and the empty prompt for dropout are checked too.
- `source_tokens` records Qwen3 length and `text_tokens` T5 length. Encoding batches need matches for both. Empty prompt lengths are 0 and 1. `token_stats.source_maximum` reports the training Qwen3 maximum. Other length statistics use T5 and exclude sample prompts.
- Cached conditioning is BF16 with shape `[text_tokens, 1024]`. The key includes both tokenizers, encoder and the model containing the adapter. Cross-attention projects actual rows before padding.
- Budget per image is `(width / 16) × (height / 16) + max(512, text_tokens)` using the actual bucket size and longest caption in the microbatch.

## VRAM, speed and sampling

Use `deterministic` for a baseline. For acceleration the example uses `fast_bf16` and automatic offload. BF16, FP16 and FP32 floating-point sources support load-time compression of frozen projections with `runtime.base_storage` set to `int8` or `fp8`. Experimental `fast_int8` requires INT8 storage. Cross-attention K/V on short text retains BF16. Resume with the original compute and kernel modes.

In Auto, compatible self-attention can fuse Q/K normalization and rotary encoding after a local check. INT8 may accelerate vector decoding and compatible LoRA up projections. Spare memory can retain attention outputs, blocks and modulation. Set `runtime.activation_cache_mib = 0` to disable additional caching.

The single-frame Qwen-Image VAE loads the required encoder or decoder for the active stage. Each 2 × 2 latent patch packs into 64 channels. Cache shape is `[64, height / 16, width / 16]`.

Training samples use Euler with defaults of 35 steps, CFG 4 and shift 3. Guidance 1 skips the negative pass. When space allows, sampling reuses prompt K/V during denoising and decoder weights across images. Auto decoding can fall back to CPU. Images go to `samples/` and adapters to `exports/`.

### Verify acceleration

Training and sampling make separate plans. Read `events.jsonl`.

| Field | Interpretation |
| --- | --- |
| `memory_plan.modulation_bytes` | A nonzero value precomputes frozen time-dependent modulation. It uses 36 KiB per layer per image and can avoid recomputation. |
| `sample_memory.kv_bytes_per_condition` | K/V allowance for each prompt direction after reserving the denoising workspace and adapter. |

With BF16, all 28 layers at 512 rows need about 112 MiB of K/V, and 1024 rows about 224 MiB. Depending on space the sampler can cache padded rows, only actual rows or recompute.

## Verification coverage

The quick trial targets self- and cross-attention. A recorded 20-update BF16 run at 1024 square and microbatch 1 measured 1.40 it/s and 7.95 GiB peak allocated. Treat this as one configuration.

Earlier offline checks resolved three weight groups and two tokenizers. CPU reference tests covered image layout, time, rotary position, mixed prompt lengths and VAE behavior. A real 512-resolution rank-4 run trained every projection of blocks 0, 14 and 27 with validation and exports. ComfyUI 0.45.0 checks covered regular and EMA weights and 30 targets. Those tests establish compatibility for the recorded cases. Judge the desired style with your own dataset.

## Sources and licensing

Pinned files and digests live in `LP-Trainer/src/lp_trainer/components/anima/assets.py`. The resolver uses specified files from [Anima](https://huggingface.co/circlestone-labs/Anima), [Qwen3-0.6B Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [T5 Small](https://huggingface.co/google-t5/t5-small). The implementation uses PyTorch, Diffusers and Transformers. Consult each source for the applicable terms. The project does not include model weights.
