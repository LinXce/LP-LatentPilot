# Adapters and base storage

[简体中文](../../LP-Trainer/docs/21-微调算法与底模精度.md) · [Node reference](Node-Reference.en.md#adapter) · [Engine and CLI](Trainer.en.md)

For LP-Canvas 0.4.58 and LP-Trainer 0.6.52. These settings apply to linear DiT projections on MOSS-Image Base, MOSS-Image SFT, Anima Base and Krea 2 RAW.

## Start in the canvas

1. Select LoRA, DoRA, LoKr, LoHa or BOFT in **Adapter**. If your workflow uses **New LoRA**, copy it, replace that node with Adapter in the copy and reconnect the model and training task.
2. Open **Acceleration → Base weight storage**. If you split out Training precision, edit it there. Try Fast BF16 first for FP8 or NVFP4. Preflight shows the source and loaded formats.
3. Inspect the layer map for projection names, parameter counts and factor or rotation details. Native TOML shows the actual settings. Start a new run after changing methods. A complete resume requires compatible settings and shapes.

## Support matrix

Each entry means a trainable branch can use frozen projections in the specified storage format for forward, backward and updates. The default `runtime.base_storage = "native"` stores floating projections in the model compute dtype.

| Adapter | FP16 | BF16 | INT8 | FP8 | NVFP4 | NF4 | Main settings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | Yes | Yes | Yes | Yes | Yes | Yes | Rank, alpha, optional LoRA+ |
| DoRA | Yes | Yes | Yes | Yes | Yes | Yes | Rank, alpha, magnitude multiplier, optional LoRA+ |
| LoKr | Yes | Yes | Yes | Yes | Yes | Yes | Factor and rank of second matrix |
| LoHa | Yes | Yes | Yes | Yes | Yes | Yes | Rank per pair and alpha |
| BOFT | Yes | Yes | Yes | Yes | Yes | Yes | Block size, stages and constraint |

- **Storage.** The loader preserves encoded projections and converts eligible floating projections in memory. A mixed file can still use several formats. FP16 and BF16 both use two bytes per value. FP16 has a narrower range. INT8 and FP8 E4M3 use row scales. NVFP4 shares a scale per 16 values. Output and input dimensions must be multiples of 128 and 64 respectively, including each slice of fused QKV. Experimental NF4 packs eligible floating-point rows in groups of 64 with one FP32 scale per group. The final group is padded as needed. This setting leaves source files, the text encoder and VAE unchanged.
- **Compute.** `training.precision` supports BF16 and, in deterministic mode, FP32. `training.adapter_precision` can follow the input or use BF16 or FP32. Master weights remain FP32. The runtime can decode FP8, NVFP4 and NF4 per projection. Native kernels depend on hardware, shape and compute mode. Fast INT8 requires compatible INT8 projections. LoHa and BOFT use their own adapter operations.
- **Export.** `output.precision` chooses BF16, FP16 or FP32 for adapter copies. Alpha stays FP32. Both new methods support EMA, sampling during training, local sampling, initialization, full resume and recovery from checkpoints.
- **Limits.** Source tensor names, layout, scales and configuration must match the model loader. A filename alone cannot establish compatibility. Slider LoRA, rank budgets and specialized SVD initialization retain their original method restrictions.

## LoHa

The [example TOML](../../LP-Trainer/examples/config.loha.toml) uses `components.adapter = "loha"`. Rank and alpha both default to 8 for a scale of 1. LoHa multiplies two low-rank updates elementwise before scaling. See the [LyCORIS study](https://arxiv.org/abs/2309.14859).

For the same target and rank, LoHa trains twice as many parameters as plain LoRA. LoRA rank 16 and LoHa rank 8 have the same parameter count. Compare scaling and learning rate separately. Small ranks use pairs of rank channels. Larger ranks process row stripes and rebuild them during backward.

Each export contains `hada_w1_a`, `hada_w1_b`, `hada_w2_a`, `hada_w2_b` and `alpha`. This implementation supports equal-rank matrix pairs on linear projections. The inspector flags convolutional, Tucker or mixed files with unsupported tensors.

## BOFT

The [example TOML](../../LP-Trainer/examples/config.boft.toml) uses `components.adapter = "boft"`. The method rotates output channels through a sequence of orthogonal blocks. See the [butterfly factorization paper](https://arxiv.org/abs/2311.06243).

| Field | Default | Usage |
| --- | --- | --- |
| `boft.block_size` | 0 | Try 8, 4 and 2 per projection or select an even size from 2 to 64 |
| `boft.stages` | 0 | Select up to three stages automatically, or enter 1–16. Every output width must be divisible by block size × 2^(stages−1) |
| `boft.constraint` | 0 | Zero disables the limit. A positive value caps the norm of the skew matrices across all stages of each projection. The file stores this value in Alpha |

For 3072 output channels and block size 8, each stage contains 384 groups. Three stages produce `oft_blocks` with shape `[3, 384, 8, 8]`. Training starts with the identity transform and solves in FP32. The optimizer sees a matrix and exports restore the four-dimensional layout. The base model supplies the input dimension. More stages require more intermediate activations, which preflight accounts for.

## Verification scope

[Precision tests](../../LP-Trainer/tests/test_adapter_precisions.py) checked the standard target shapes of all four models and ran 128 × 128 projections under their actual module paths. Five methods plus LoRA+ and DoRA with LoRA+, across seven storage options including Native, yielded 196 combinations on each device. CPU used FP32 compute and RTX 5080 used BF16. Tests checked storage dtype, initial equivalence, gradients, an update and unchanged base bytes.

[Backbone tests](../../LP-Trainer/tests/test_adapter_backbones.py) loaded synthetic, two-block model files with the MOSS, Anima and Krea 2 loaders. All 140 CPU combinations (four base selections, five algorithms and seven storage options) exercised the denoiser, gradient checkpointing and a parameter update.

[Algorithm tests](../../LP-Trainer/tests/test_structured.py) compared outputs and gradients with dense references. A miniature MOSS pipeline exercised Muon, EMA, resume, initialization, recovery and sampling. Small Anima and Krea 2 networks exercised recomputation.

The [CPU loader check](../../LP-Trainer/tools/verify_adapter_comfy.py) used synthetic exports and standard shapes with ComfyUI 0.45.0. Each new method matched 252 Base, 252 SFT, 280 Anima and 224 Krea 2 projections. One projection per combination received a numerical check. Additional FP32 checks compared strengths −0.5, 0, 0.5 and 1. See [ComfyUI LoHa](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/weight_adapter/loha.py) and [ComfyUI BOFT](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/weight_adapter/boft.py).

These checks do not establish image quality, full-model throughput or peak VRAM on other hardware.
