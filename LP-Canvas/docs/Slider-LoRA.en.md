# LP-LatentPilot · Train and use Slider LoRA

[简体中文](../../LP-Trainer/docs/20-Slider-LoRA.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

A Slider LoRA learns a direction in a single adapter. For example, assign cool colors to the negative end and warm colors to the positive end. Load the same weights at −1, 0 and +1 with an identical prompt to compare.

## Choose a source

| Source | Use it when | One sample |
| --- | --- | --- |
| Paired images | You have aligned examples that differ mainly in the desired attribute. | One positive and negative image pair |
| Text direction | The base model already understands both ends of the concept. | One noise draw shared between directions |

Start with one attribute such as color, brightness or distance. When several attributes change together, the adapter can learn them together.

## Start on the canvas

1. Open New workflow, select the base model and choose Slider LoRA.
2. Bind the matching local base model. In a custom graph connect a single Slider LoRA source to Dataset processing, then to Training task. Select LoRA. Leave ordinary datasets and LoKr off this branch.
3. Select paired images or text direction, describe the shared subject and set both endpoints. Swap to reverse them. Start at strength 1.
4. Check rank, layers, training length and export location. For a trial, keep automatic sampling off.
5. Run Preflight. Check the endpoints, actual sizes, step count and output name before queuing. Regular weights, EMA and full checkpoints have separate controls.

### Paired images

```text
cool/scene/001.png     warm/scene/001.jpg
cool/scene/002.png     warm/scene/002.png
cool/scene/002.txt
```

Match the relative subfolder and filename stem. Extensions may differ. Each pair must have matching dimensions. Keep the subject and framing as consistent as possible.

A common neutral prompt takes precedence. Otherwise a matching UTF-8 `.txt` on one side suffices. If both exist, they must agree. Without either, the tokenizer must accept an empty prompt. Supply one if needed.

One batch unit represents a pair. Buckets, membership in training or validation, noise, timesteps and caption dropout decisions are shared within the pair. Both sides are validated together. Ordinary dataset repeats, flips, alpha masks and caption types do not stack onto slider data.

### Text direction

| Role | Example |
| --- | --- |
| Neutral | a solid color circle on a plain white background |
| Negative endpoint | a solid blue circle on a plain white background |
| Positive endpoint | a solid orange circle on a plain white background |

The negative endpoint describes what negative adapter strength should produce. The negative sampling prompt is a separate control. Keep the subject and scene alike. Identical endpoints, including distinct strings that encode identically, are rejected.

There is no image dataset or VAE image cache for text mode, but all required base components are checked. The chosen size limits and alignment define the square noise shapes. Dynamic budgeting uses the longest condition. Each batch unit uses fresh noise. An epoch has one update per distinct noise size. Use steps, no validation split and zero caption dropout. Image-based calibration requires precomputed statistics.

## Native TOML

Example for MOSS-Image Base. Paths resolve relative to the TOML file. Point `model` and `runs` at your own locations. Save as `slider.toml` with **one** data table.

```toml
schema_version = 1

[components]
base_model = "moss_image_base"
adapter = "lora"

[model]
root = "model"
offline = true

[data]
slider_mode = "text"
slider_target = "a solid color circle on a plain white background"
slider_negative = "a solid blue circle on a plain white background"
slider_positive = "a solid orange circle on a plain white background"
slider_strength = 1.0
slider_guidance = 1.0
slider_steps = 2
resolution = 1024

[lora]
rank = 8
alpha = 8

[training]
precision = "bf16"
optimizer = "muon"
batch_size = 1
gradient_checkpointing = true
max_steps = 100
save_every = 50

[runtime]
device = "cuda"
auto_offload = true

[output]
parent = "runs"
name = "circle-slider"
```

For paired images replace the entire data table. Remove text-specific endpoints, direction guidance and denoising steps.

```toml
[data]
slider_mode = "paired"
slider_negative_dir = "cool"
slider_positive_dir = "warm"
slider_target = "a solid color circle on a plain white background"
slider_strength = 1.0
resolution = 1024
```

From LP-Trainer, the first command checks inputs. **The second starts training.**

```powershell
.\.venv\Scripts\python.exe -m lp_trainer check --config .\slider.toml
.\.venv\Scripts\python.exe -m lp_trainer run --config .\slider.toml
```

## Use exported weights

In Sampling open the weight comparison, select a local base and exported `.safetensors` or enter from a completed task. Keep the neutral prompt, seed and dimensions fixed. Start with the negative endpoint, the base and the positive endpoint. A training strength of 0.7 suggests trying −0.7 and +0.7.

Load it as a standard LoRA with a compatible inference tool. Change strength without rewriting or copying the weights. Check support for negative weights, names and quantized bases in the target tool. Full resume keeps the original direction. Changing images, descriptions or strength calls for a new run. You may initialize it with compatible weights.

## Objective and trade-offs

The approach draws on [Concept Sliders](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05660.pdf), the [authors’ implementation](https://github.com/rohitgandikota/sliders) and [AI Toolkit examples](https://github.com/ostris/ai-toolkit/blob/main/config/examples/train_slider.example.yml). LP applies a shared bidirectional objective in flow-matching velocity space. Each slider covers one direction with optional preservation. Joint multi-direction training and automatic disentanglement are outside this implementation.

For `s = slider_strength` the two branches apply +s and −s to the same low-rank update on top of the usual alpha-to-rank scaling. Each has its own forward and backward pass and half the loss. Scaling persists through recomputation. Clipping, optimizer, schedule and EMA advance once per ordinary update.

- Images share noise, timestep and neutral caption. Each side predicts its own flow velocity.
- For text, temporarily disable adapter contributions. Denoise under the neutral condition to the sampled timestep. Compute frozen predictions `v0`, `v+` and `v−` on the same state. Define `d = slider_guidance × (v+ − v−)`. The adapter sees the neutral description and learns `v0 + d` and `v0 − d`. No second model copy or teacher gradients are needed.
- Text adds `slider_steps + 3` frozen passes per microbatch, five by default. This is independent of update count, sample denoising steps and CFG. Direction guidance scales the target difference. Training strength scales the adapter branch.

## Optional preservation prompt

Set `slider_protect = "a green tree"` and, for example, `slider_protect_weight = 0.25` under `[data]`. Both sources support it. The multiplier defaults to 1. A blank prompt skips the extra work. Changing either setting needs a fresh run.

For a pair, use the midpoint of the two noisy latents. Text uses its shared latent. Under the preservation prompt the frozen model predicts one target and both signed adapters fit it. Add the weighted mean preservation loss to the original mean directional loss. Graphs are freed separately. The update and sample count stay the same. Validation still measures the image direction.

Preservation is part of cache, token checks, batching and benchmarking. It adds one frozen prediction and two forward/backward passes per microbatch. Excess weight may weaken the effect. It does not guarantee independent semantic control.

## Recorded results and limits

These are historical checks on an RTX 5080 16 GB, not performance estimates for a new device. The MOSS Base example used local shards, accelerated INT8, BF16, layers 10–41, rank and alpha 8, Muon, batch 1, checkpointing, seed 42, LR 0.0003, two warmup steps and 32 updates. The inputs used a synthetic 256-square cool/warm circle. The neutral sampling prompt, seed 48163, Euler eight steps and CFG 2 stayed fixed.

| Source | Update time | −1 | −0.5 | 0 | +0.5 | +1 |
| --- | --- | --- | --- | --- | --- | --- |
| Images | 12.62 s | −146.3 | −79.4 | 99.5 | 112.2 | 118.3 |
| Text | 27.13 s | −113.0 | −63.8 | 99.5 | 147.6 | 181.6 |

Numbers are mean red minus blue across the entire image, from −255 to 255. Loading, encoding, export and sampling are excluded from update times. Returning to zero matched the original base pixels. The circle’s position and size also changed. One synthetic example cannot establish linearity, style fidelity or disentanglement.

Separate CPU loader checks matched 192 MOSS projections for both exports and compared selected Q/K/V updates at −1, 0 and +1. The five generated strengths used LP-Trainer’s sampler. The loader check did not perform a full quantized ComfyUI render.

### Full Anima Base and Krea 2 RAW

Both used complete local models, matching tokenizers and encoders, Qwen-Image VAE, rank and alpha 8, all projections, AdamW, batch 1, two warmup steps and 32 updates. Anima used BF16, Krea 2 compressed RAW to INT8 storage with BF16 math. Exported FP16 adapters were reloaded for generation.

| Source and training size | Pure noise | Updates | Allocated peak | Red minus blue at −1, 0, +1 |
| --- | --- | --- | --- | --- |
| Anima pair, 256 | 0 | 8.37 s | 4812 MiB | −0.1, −0.1, 6.3 |
| Anima pair, 512 | 0 | 10.26 s | 6779 MiB | 8.1, −13.2, −24.8 |
| Anima pair, 512 | 25% | 10.41 s | 6779 MiB | −65.4, −13.2, 60.1 |
| Krea 2 pair, 256 | 0 | 21.03 s | 9213 MiB | −11.3, −3.1, 4.3 |
| Anima text, 256 | 0 | 12.50 s | 4812 MiB | −0.1, −0.1, 125.9 |
| Krea 2 text, 256 | 0 | 52.38 s | 9211 MiB | −11.1, −3.1, 77.2 |

Anima at 256 produced an almost blank base. Raising only sampling resolution did not reliably fix direction. At 512 with 0.25 pure-noise probability the ends improved while half strength could overshoot. Krea 2’s pair effect was weak but monotonic. All tested adapters returned to matching base pixels at zero.

### Library and benchmarks

Register a pair in Datasets. A shared caption fills only an empty neutral prompt. Inspect duplicate or unmatched stems and zoom both images together. The gallery checks names. Preflight checks actual files. Older services need `slider_pairs` for library support.

Benchmarking retains both conditions but skips preview-only prompts. Each update still trains both directions. A 256-pixel check used two warmups and five timed updates per option. Units are pairs/s for images and noise draws/s for text.

| Case | Current | Cache off | Transfer change | Attention change | Allocated / reserved MiB |
| --- | --- | --- | --- | --- | --- |
| Anima pair | 4.15 | 2.23 | 4.19 | 4.38 | 4812 / 4832 |
| Anima text | 2.81 | 1.80 | 2.68 | 2.86 | 4812 / 4832 |
| Krea 2 pair | 1.60 | 1.57 | 0.58 | 1.59 | 9189 / 9264 |
| Krea 2 text | 0.63 | 0.63 | 0.29 | 0.63 | 8796 / 8912 |

All four recommendations retained the current option. Automatic residency choices make these whole-configuration measurements. Benchmarking does not write adapter exports or raise the selected budget.

### MOSS-Image SFT INT8 ConvRot

The SFT check used a local INT8 ConvRot file, local text and VAE and the same MOSS training settings. Each 32-step FP16 export returned to identical base pixels at zero. Both reported 252 eligible projections and 10,752 MMA calls without fallback. CPU loading matched 192 projections. The paired updates took 12.69 s with 2757 MiB allocated peak and text took 28.52 s with 2754 MiB. Full BF16 SFT was outside this check.

### Paired resume comparison

The test resumed step 2 to step 4 and compared against uninterrupted runs. For accelerated Anima, the maximum weight difference was 0.000454 on resume and 0.001656 between fresh runs. Krea 2 values were 0.000561 and 0.001779. In deterministic mode all 560 Anima weight tensors and 1680 optimizer tensors matched byte for byte. Krea 2 matched all 448 weight and 1344 optimizer tensors. State and progress checks agreed. For strict comparisons use identical hardware, inputs and deterministic mode from the first step.

### Matched-size test in 0.5.0

Source, actual training bucket and sample size were all 512 × 512. Raising a limit alone cannot enlarge a smaller original. The run used all projections, rank and alpha 8, AdamW, BF16, one pair per batch and pure noise probability 0.25.

| Base and storage | 32 updates | Pairs/s | Peak reserved | Offloaded blocks |
| --- | --- | --- | --- | --- |
| Anima Base native BF16 | 10.54 s | 3.035 | 6.64 GiB | 0 |
| Krea 2 RAW native BF16 | 189.48 s | 0.169 | 12.36 GiB | 15 |
| Krea 2 RAW dynamic INT8 | 37.98 s | 0.843 | 12.47 GiB | 2 |

Times include the first update. Dynamic INT8 on the same RAW source reduced system memory and transfers but reserved slightly more VRAM. All three comparisons returned to the original pixels after resetting the adapter to zero. Strength response and composition varied.

### Compatibility

Ordinary workflows retain `slider_mode = "off"`. Older services without `slider_lora` do not offer this training template. The workflow and local API formats remain v1.
