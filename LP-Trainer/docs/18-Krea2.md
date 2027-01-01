# Krea 2 训练指南

[English](../../LP-Canvas/docs/Krea2.en.md)

在 LP-Canvas 选择 **Krea 2**，或从 [离线配置示例](../examples/config.krea2.toml) 开始。底模 ID 为 `krea2`，单卡图像训练可选 LoRA、LoKr。文本编码、图像编码、训练、采样、保存和恢复都由 LP-Trainer 执行。

**优先在 RAW 上训练。** [官方模型卡](https://huggingface.co/krea/Krea-2-Raw)建议用 RAW 微调，再在 Turbo 上推理。RAW 和 Turbo 的网络形状相同，采样方案和用途有区别。程序不会按文件名自动切换底模。使用其他变体前，请先确认文件来源、适用模型和参数。

## 先在本地找到模型

将示例里的权重、数据集、缓存和输出路径改为本机路径。使用 ComfyUI 时，`model.root` 指向其 `models` 目录。下表的组件都可以单独指定。权重支持单文件、完整分片目录和分片索引，按文件头检查通道、层数和量化元数据。

| 字段 | 所需内容 | 本地示例 |
| --- | --- | --- |
| `model.transformer` | 28 个主块、含文本融合层的 Krea 2 DiT | `diffusion_models/krea2_raw.safetensors` 或官方 `raw.safetensors` |
| `model.text_encoder` | Qwen3-VL-4B-Instruct 语言模型 | `text_encoders/qwen3vl_4b_bf16.safetensors` 或完整的 `Qwen3-VL-4B-Instruct` 目录 |
| `model.tokenizer` | 与上述语言模型匹配的 Qwen 分词器 | 语言模型目录内的 `tokenizer.json`，或 ComfyUI 的 `comfy/text_encoders/qwen25_tokenizer` |
| `model.vae` | 16 通道 Qwen-Image VAE | `vae/qwen_image_vae.safetensors` |

分词器也支持同一目录中的 `vocab.json`、`merges.txt`、`tokenizer_config.json` 三件套。组件会检查聊天模板所用的特殊 Token 与词表。LP-Canvas 连接本地服务时，服务只能访问已授权的目录。如果分词器在授权目录外，请指定授权范围内的副本，或调整服务的读取授权范围。

在 LP-Trainer 根目录执行。先阅读 `plan` 的本地命中、缺件和下载量，`verify` 只检查模型，`check` 同时检查训练配置与数据。最后一条开始训练，会创建任务目录。

```powershell
$trainer = '.\.venv\Scripts\lp-trainer.exe'
$recipe = '.\examples\config.krea2.toml'
& $trainer plan --config $recipe
& $trainer verify --config $recipe
& $trainer check --config $recipe
& $trainer run --config $recipe
```

示例开启 `model.offline = true`。缺件时会报告具体组件。要自动补齐公开文件，可将这个选项改成 `false`，清除环境中的离线限制，再运行 `fetch`、`prepare` 或 `run`。已找到的文件会优先使用，显式指定的文件若不存在，请先修正路径。远端仓库、固定修订和校验值见 [assets.py](../src/lp_trainer/components/krea2/assets.py)。

[官方 RAW 下载页](https://huggingface.co/krea/Krea-2-Raw)要求申请访问并接受 Krea 2 Community License。若下载提示访问受限，请通过授权账号取得权重，填入 `model.transformer` 后再检查。本地训练不要求在配置中填写访问令牌。不要把模型或私有凭据放进工作流分享包。

## 选层和训练目标

主块从 0 到 27。空的 `blocks = []` 表示全部 28 层。所有层合计 224 个候选投影，冻结的文字融合、图像输入、时间调制、归一化和末端输出不在适配器目标内。

| 目标 | 投影别名 | 每层权重路径 |
| --- | --- | --- |
| `qv` | `q`、`v` | `attn.to_q`、`attn.to_v` |
| `attention` | `q`、`k`、`v`、`o`、`attn_gate` | `attn.to_q`、`attn.to_k`、`attn.to_v`、`attn.to_out.0`、`attn.to_gate` |
| `ffn` | `ffn_gate`、`ffn_up`、`ffn_down` | `ff.gate`、`ff.up`、`ff.down` |
| `all` | 以上 8 项 | 注意力和前馈投影 |
| `custom` | 在 `projections` 指定子集 | 只能使用上表的别名 |

例如，只微调最后两层的 Q、V 与前馈下投影，可用下列配置替换示例的 `[lora]` 段。

```toml
[lora]
rank = 8
alpha = 8
targets = "custom"
projections = ["q", "v", "ffn_down"]
blocks = [26, 27]
```

LoRA 也支持按组分配秩、缩放和学习率。使用 `lora.groups` 时仅在组内指定范围，每个投影只归属一个组。LoKr 在 `[lokr]` 下同样可设置层和投影，需将 `components.adapter` 改为 `"lokr"`。具体规则见 [LoKr 说明](08-LoKr训练.md) 与 [精细化训练](15-精细化训练与验证.md)。

## 文本、图像和时间步

- 文本编码器只计算需要的语言层，提取第 2、5、8 到第 35 个隐藏状态，共 12 个。34 个前缀 Token 参与语言编码，进入 DiT 前裁去。5 个后缀 Token 保留。分组编码按实际长度执行，混合长度训练时只屏蔽补齐部分。
- `data.max_tokens` 包含上述 5 个后缀 Token。默认 `0` 表示不另设上限，设置正数时至少为 5，超出预算会报告文件并停止，保留原文。批次 Token 预算按分桶图像宽高分别除以 16 后相乘，再加本批最长文本长度。1024×1024 图像加 173 个文字 Token 共 4269 个。
- 冻结的文字融合只在建立缓存时执行。缓存形状为 `[Token 数, 6144]`，相比保存 12 份 2560 维状态，特征占用减少 80%。缓存标识包含主模型、语言模型和分词器摘要，切换底模会重新核对文字缓存。
- Qwen-Image VAE 使用单帧路径。归一化后每 2×2 个潜空间位置打包为 64 通道，缓存形状为 `[64, 高 / 16, 宽 / 16]`。采样解码按相反顺序处理。
- 训练默认使用对数正态采样 `logit_normal`，`training.time_shift = 2.5`，MSE 预测速度。插值为 `(1 - σ) × 图像潜变量 + σ × 噪声`，目标为 `噪声 - 图像潜变量`。这里的训练分布是 LP 预设，可自行调整。

## 16 GB 显存的起点

先用示例的 512 分辨率、微批 1、梯度重算、INT8 存储和四步短训验证文件。再根据 `memory_plan`、`acceleration` 和任务结果中的峰值显存提高分辨率、层数或批次。模型、桶尺寸、文本标签长度、显卡和系统内存都会影响结果。

画布「Krea 2 RAW · 16 GB」模板使用 1024 分辨率、微批 1、注意力 Rank 16、INT8 存储和 6 GiB 训练预留。在 RTX 5080 上的 20 步短测自动卸载 11 块，训练张量峰值 11.29 GiB。此配置对额外激活缓存的依赖较小。优先核对权重存储和自动卸载，具体见[实机复查](../experiments/0.4.0-dev8多底模与显存验证.md)。

| 设置 | 行为和取舍 |
| --- | --- |
| `runtime.base_storage` | 默认 `native`。浮点主块可选 `int8` 或 `fp8`，加载时压缩冻结投影，保留原文件。已量化投影沿用文件格式。 |
| `runtime.compute_mode = "deterministic"` | 默认计算模式，适合作为复现实验的基线。 |
| `runtime.compute_mode = "fast_bf16"` | 需要 CUDA 和 BF16 训练。支持浮点、带缩放的 INT8、FP8 及下述 NVFP4 文件。 |
| `runtime.compute_mode = "fast_int8"` | 实验性 CUDA BF16 训练。要求 224 个主块投影都为 INT8。浮点 RAW 可配合 `base_storage = "int8"`。冻结投影额外量化输入和反向梯度，可能改变训练轨迹。 |
| `runtime.kernel_mode` | 默认 `auto`。INT8 加速下可合并向量反量化和适配的 LoRA 上投影。带 256 通道 ConvRot 的文件可用通过本机核对的 Tensor Core 融合，`experimental` 改用蝶形变换。RAW 载入时直接压缩没有旋转。`legacy` 可用于对照。三种策略都保留 Krea 2 专用注意力实现。完整续训需保留原策略。 |
| `runtime.auto_offload` | Krea 2 默认开启，`train_reserve_gib` 默认为 5.5。可指定 `offload_blocks` 在 0 到 28 之间。预留足够时使用双缓冲预取，主存紧张时减少锁页占用。 |
| `runtime.activation_cache_mib` | 加速训练可在预留外保留部分注意力结果以减少重算，`-1` 自动，`0` 关闭，正数按 MiB 限制计划用量。需要启用梯度重算并关闭激活卸载。 |
| `runtime.activation_offload` | 开启梯度重算后可用，把主块重算所需的输入移至 CPU。减轻显存压力，增加主存和总线负担。 |
| `runtime.vae_tiling` | 分块处理图像编码和解码，适合大图。采样时 `sample.decode_device = "auto"` 可在显存不足时退回 CPU。 |

兼容的加速模式下，训练主块会尝试将 RMSNorm 与时间调制、Q/K 旋转位置编码分别融合，并融合注意力门控和 SwiGLU。归一化的累加、缩放与位置系数仍采用 FP32。算子编译不可用时沿用普通 PyTorch 计算。诊断时可在启动训练进程前设置 `LP_KREA2_FUSED=0`，仅关闭 Krea 2 的上述主块融合。核对 `acceleration.krea2_fused_blocks`，并保持同一底模、数据、种子、分辨率与适配器比较。完整续训请保留原计算模式和环境。

兼容的 Flash 或 cuDNN 内核可直接处理 48 个查询头和 12 个键值头，避免将 K/V 展开至 48 头。自定义注意力后端和不支持原生分组查询的环境仍走 Diffusers 分发。INT8 在同一层内复用 Q、K、V、门控投影的输入量化，FFN 上升和门控分支也能复用。带比例的 FP8 在加速模式下可直接转为 BF16，不满足条件时按行分块。`fp8_decode` 事件记录启用的投影数量。

**已有量化文件**需要明确指定 `model.transformer`。可读取带元数据的 INT8 ConvRot、FP8 scaled 以及 16 值一组的 Comfy NVFP4。NVFP4 保留四位权重、分组和全局比例，计算时仅展开当前投影。该路径可运行在具备 BF16 的设备上，无需原生 FP4 矩阵乘法。NVFP4 不能配合 `fast_int8`。从 0.6.20 起，全四位主干可在预算允许时同时预取权重和分组比例，混合精度、极低显存模式使用按需搬运。程序不会在下载缺件时换成相近的量化文件。

## 采样和导出

[官方 Euler 采样器](https://github.com/krea-ai/krea-2/blob/main/sampling.py)以条件分支为基准。LP 采用常规 CFG，等效系数比官方参数大 1。使用 `sample.guidance = 1` 时跳过负向分支。

| 当前选用的底模 | `sample.steps` | `sample.guidance` | `sample.shift` |
| --- | --- | --- | --- |
| RAW，推荐训练 | 28 | 5.5，对应官方 4.5 | 0，按图像 Token 数计算 |
| Turbo，蒸馏模型的实验性预览 | 8 | 1，对应官方 0 | 约 3.1582，固定倍率 |

RAW 的自动偏移先将图像 Token 数从 256 到 6400 线性映射到 0.5 至 1.15，再取指数。正的 `sample.shift` 直接指定倍率。采样始终使用任务已选的模型，训练期间不会另载 Turbo 或附加蒸馏 LoRA。能读入 Turbo 权重只表示结构兼容，微调质量需单独验证。

预览图保存在 `samples/`，LoRA 和 LoKr 权重保存在 `exports/`。导出的路径采用 `transformer_blocks.<层号>.<投影>`。例如 `transformer_blocks.0.attn.to_k` 在支持 Krea 2 的 ComfyUI 上映射到 `diffusion_model.blocks.0.attn.wk.weight`。替换底模验证推理效果时，还需核对变体、采样步数和 CFG。

## 实现来源和验证边界

- [Krea 2 官方实现](https://github.com/krea-ai/krea-2)的代码许可为 Apache-2.0，权重另受 [Krea 2 Community License](https://huggingface.co/krea/Krea-2-Raw) 约束。网络结构与训练思路可参阅 [技术报告](https://www.krea.ai/blog/krea-2-technical-report)。
- LP 调用 [Diffusers 的 Krea 2 模块](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_krea2.py) 与 Transformers 的语言模型。分词器与语言模型来源为 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 及 [Comfy-Org/Qwen3-VL](https://huggingface.co/Comfy-Org/Qwen3-VL)，图像编解码器取自 [Comfy-Org/Qwen-Image](https://huggingface.co/Comfy-Org/Qwen-Image/blob/1f12b17be14c89b026c51a91d67c32f84bb047bc/split_files/vae/qwen_image_vae.safetensors)。上述库和 Qwen 模型卡均标为 Apache-2.0。
- 低显存取舍参考 [Musubi Tuner 的 Krea 2 说明](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/krea2.md)。四位布局依据 [NVIDIA NVFP4](https://developer.nvidia.com/nvfp4)，用 [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) 的 Apache-2.0 实现核对数值。导出兼容性用 [ComfyUI 加载器](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/lora.py) 验证。LP 运行时无需这几个项目。
- 运行 `python -B -m unittest discover -s tests -p "test_krea2*.py" -v` 可在没有真实权重时核对分件、缓存、时间步、梯度、量化和配置。额外设置 `LP_TEST_CUDA=1` 可在支持 BF16 的独占测试卡上检查 CUDA 解码和训练算子。短程训练、兼容性测试和速度数据无法代替长期收敛与生成质量评测。
