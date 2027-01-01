# LP-LatentPilot · Train LoKr on MOSS

[简体中文](../../LP-Trainer/docs/08-LoKr训练.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

MOSS Base and SFT share the LoKr implementation. Configurations without an explicit algorithm keep LoRA. To switch, use `[lokr]`, remove `[lora]` and choose LoKr in `[components]`. The source tree includes `examples/config.lokr.toml`.

```toml
[components]
base_model = "moss_image_sft"
adapter = "lokr"

[lokr]
factor = 8
rank = 16
alpha = 0
dropout = 0.0
targets = "all"
blocks = []
```

`targets` and `blocks` select layers as for LoRA. `dropout`, `rank_dropout` and `module_dropout` apply to the adapter during training only. Rank 0 requires rank dropout 0. Adapter math inherits incoming precision unless `training.adapter_precision` sets BF16 or FP32. Fusion needs BF16 and zero dropout. Choose BF16, FP16 or FP32 with `output.precision`. Checkpoint master weights and alpha stay FP32.

| Option | Meaning |
| --- | --- |
| `factor` | Side length of the first square matrix. It must divide both input and output widths. Zero tries factors from 8 down to 2 for each projection, choosing the largest compatible with shape and rank. |
| Positive `rank` | Factorize the second matrix into two parts. Rank cannot exceed the smaller dimension after factoring. Export keys include `lokr_w1`, `lokr_w2_a`, `lokr_w2_b` and `alpha`. |
| `rank = 0` | Train the full second matrix. Set alpha to 0. Export keys include `lokr_w1`, `lokr_w2` and `alpha`. |
| `alpha` | Zero gives unit scaling. For positive rank and alpha the multiplier is alpha divided by rank. Exports record the effective alpha. |

For input width `n`, output width `m` and factor `f` the components are `f × f` and `(m/f) × (n/f)`. The trainable count per projection is `f² + rank × (m+n)/f` in low-rank mode or `f² + mn/f²` for a full second matrix. A small factor in full mode can cost substantial VRAM and disk space.

The runtime multiplies smaller factors without materializing a full delta at every forward pass. The initial delta is zero. The adapter supports optimizers, EMA, offload, recomputation and training samples. Reference tests compare outputs, input gradients and trainable gradients to an explicit Kronecker product.

## MOSS LoKr acceleration

Switch Adapter to LoKr. Select BF16 or INT8 acceleration and automatic fusion. The native modes are `fast_bf16` and `fast_int8` with `runtime.kernel_mode = "auto"`.

Split [LoRA / LoKr kernels](Node-Reference.en.md#lora-and-lokr-kernels) to control `runtime.lokr_mix` and `runtime.lokr_projection` independently. Both default to `auto`. Set either to `legacy` for a controlled comparison.

- **Factor mixing.** A factor of 8 or 16, zero dropout and BF16 can accelerate the first factor forward and input gradient on compatible CUDA devices. For positive rank use multiples of 16. Rank 0 uses the factored input width. The mixing width must be a multiple of 16 between 16 and 2048. Layout checks run first. Factor 16 needs an explicit selection.
- **Residual fusion.** With INT8 matrix fusion, the second projection writes to the final BF16 buffer and dequantization applies the scaled residual. Disabling matrix fusion also disables the dependent gate cache.
- **FFN gates.** Train a contiguous suffix of all or FFN projections. Factor 8 accepts ranks 16, 32 or 64. Factor 16 accepts 0 or multiples of 16 through 192. Full rank retains larger inputs. Low VRAM mode, activation offload or insufficient space can force regular recomputation. Disable `runtime.ffn_gate_cache` to reduce memory without disabling factor mixing. Manual FFN chunks are for LoRA.
- **Measure.** In one rank-32 MOSS Base Muon run with factor 16 on an RTX 5080, the warm rate went from 1.154 to 1.346 images/s with gate caching. Peak allocated memory went from 3.72 to 10.17 GiB. This excludes idle allocator blocks and driver memory.

Inspect `kernel_dispatch.operators` for `lokr_mix` and `lokr_projection`, their `used` and `calls` values and `factor16_used`. Older results recorded `lokr_mix.fused_projections`. Recomputation adds calls. Residual and INT8 counts overlap. Sampling and validation use the original paths.

### Twelve-update example

This historical test used an RTX 5080 16 GB, MOSS-Image Base INT8 ConvRot, 76 synthetic grid images in 1024 buckets, batch and accumulation 1, all 192 projections in layers 10–41, factor 8, rank 32, alpha 128, Muon at 2e−4, seed 0, 5% warmup, 0.1 EMA, auto offload and a 13 GiB planning budget. No validation or samples ran.

| Build | All updates | After first | Allocated | Reserved | Process RAM |
| --- | --- | --- | --- | --- | --- |
| dev28 | 0.873 it/s | 0.936 it/s | 7.53 GiB | 7.97 GiB | 5.81 GiB |
| dev29 | 1.007 it/s | 1.097 it/s | 9.38 GiB | 9.96 GiB | 8.56 GiB |

The warm update rate improved by about 17.2% while using more memory. The later build cached gates in 32 layers and prefetched 22 offloaded blocks. This comparison combines the effects of kernels and caching. It measures neither quality nor performance on other hardware. Local checks agreed on 160 fused projections. End-to-end accelerated training still produced numerical differences.

## Resume and export

Full resume needs matching algorithm, scope and hyperparameters. `resume.weights` requires compatible keys, shapes, algorithm and scaling. LoRA and LoKr files are distinct. External convolutional or two-sided decompositions, other names or missing alpha values may be unsupported.
