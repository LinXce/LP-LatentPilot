# Anima Base 训练指南

[English](../../LP-Canvas/docs/Anima.en.md)

从 [Anima 示例](../examples/config.anima.toml) 开始。底模 ID 为 `anima`，适配器可选 `lora` 和 `lokr`。当前支持 Anima Base v1.0 的原生拆分权重、单帧图像和单卡训练。训练、采样和导出都在 LP-Trainer 内运行，无需启动 ComfyUI 或其他训练器。

## 先检查本机文件

将示例中的 `model.root`、`data.directory`、`runtime.cache_dir`、`output.parent` 改为本机路径。使用 ComfyUI 目录时，`model.root` 指向其 `models` 目录。可以用 `model.transformer`、`model.text_encoder` 和 `model.vae` 直接指定改名后的文件，也可以指定完整的分片目录。

| 用途 | 官方文件或所需内容 | 可复用的本地路径示例 |
| --- | --- | --- |
| DiT 和冻结的文本适配器 | `anima-base-v1.0.safetensors` | `models/diffusion_models/anima_baseV10.safetensors` |
| 文本编码器 | `qwen_3_06b_base.safetensors`，Qwen3-0.6B Base | `models/clip/anima_baseV10_txt.safetensors` |
| 图像编码与解码 | `qwen_image_vae.safetensors`，16 通道 | `models/vae/qwen_image_vae.safetensors` |
| Qwen3 分词器 | `vocab.json`、`merges.txt`、`tokenizer_config.json` | `comfy/text_encoders/qwen25_tokenizer/` |
| T5 分词器 | `tokenizer.json`，仅词表和规则 | `comfy/text_encoders/t5_tokenizer/` |

两套分词器也可以放在同一个目录的 `qwen3/` 和 `t5/` 子目录下，把父目录填入 `model.tokenizer`。LP-Canvas 通过本地服务运行时，服务只能读取已授权的路径。如果授权范围只包含 `models`，还需让服务能读取 `comfy/text_encoders` 或使用已授权位置的分词器。系统不会自动扩大授权范围。

在 LP-Trainer 根目录执行以下命令。示例开启 `model.offline = true`，缺件会列出缺失项并停止。前两条命令只读，最后一条会创建任务并开始训练。

```powershell
$recipe = '.\examples\config.anima.toml'
.\.venv\Scripts\python.exe -B -m lp_trainer plan --config $recipe
.\.venv\Scripts\python.exe -B -m lp_trainer check --config $recipe
.\.venv\Scripts\python.exe -B -m lp_trainer run --config $recipe
```

希望自动补齐时，先检查 `plan` 的文件列表和下载量，把 `model.offline` 改为 `false` 并确保环境没有强制离线。`fetch` 只补缺件，`run` 也会在准备阶段补齐。本地文件优先，显式路径失效、未授权、权重形状错误时会报错。下载缓存由 `model.cache_dir` 管理，图像和文本训练缓存由 `runtime.cache_dir` 管理。两者用途不同。

## 训练范围和推荐起点

选择 Base 权重，冻结 Qwen3、VAE 与底模内置的六层 LLM adapter。根据 [Anima 官方微调建议](https://huggingface.co/circlestone-labs/Anima#finetuning-tips)，LoRA 默认秩为 32，初始学习率为 `2e-5`。LP 的默认 `alpha = 32`，默认优化器 AdamW。训练目标是流匹配速度预测，支持 `logit_normal` 和 `uniform` 时间采样。

DiT 共 28 层，`blocks = []` 选择全部，指定层号时从 0 到 27。每层有 10 个可训练投影。

| `targets` | 投影名 | 每层数量 |
| --- | --- | --- |
| `self_attention` | `q`、`k`、`v`、`o` | 4 |
| `cross_attention` | `cross_q`、`cross_k`、`cross_v`、`cross_o` | 4 |
| `attention` | 自注意力和交叉注意力的全部投影 | 8 |
| `ffn` | `ffn_up`、`ffn_down` | 2 |
| `all` | 上述全部 | 10 |
| `custom` | 在 `projections` 中列出需要的投影名 | 按选择 |

全层全投影的默认 LoRA 有 45,875,200 个可训练参数。切换到 LoKr 时，把 `components.adapter` 改为 `"lokr"`，将示例中的整个 `[lora]` 表替换为 `[lokr]`。默认 `rank = 16`、`factor = 0`、`alpha = 0` 会自动选因子并使用单位缩放，共 2,885,120 个可训练参数。详见 [LoKr 指南](08-LoKr训练.md)。

如果希望给不同层使用不同的秩，下面的配置可以直接替换示例中的整个 `[lora]` 表。两个分组可以选择同一层的不同投影，重复选择同一投影会在预检时报错。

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

LoRA 也支持 `down_init = "weight_svd_nodc"` 和 `svd_drop_loud` 等初始化设置。校准会使用 Anima 自身的归一化图像和双分词条件，不训练文本编码器。初始化与恢复规则见[精细化训练指南](15-精细化训练与验证.md)。

## 读懂双分词与显存预算

同一条文本标签要经过 Qwen3 和 T5 两套分词器。Qwen3 提供语义特征，T5 的词元序列决定文本适配器输出的行数。无需另装 T5 编码器权重。

- `data.max_tokens` 分别检查两条序列，包含 T5 结束符。设为 0 时不设人工上限，正值超限会在预检报错，不截断。正向、负向预览提示和文本标签丢弃使用的空提示也按此规则检查。
- `source_tokens` 记录 Qwen3 长度，`text_tokens` 记录 T5 长度。两者都相同的文本标签才能在同一文本编码批次中处理。空提示的长度分别为 0 和 1。`token_stats.source_maximum` 是 Qwen3 的训练数据峰值，其余长度统计按 T5 计算，预览提示不参与这些统计。
- 缓存保存 `[text_tokens, 1024]` 的 BF16 条件，键包含两套分词器、文本编码器和包含文本适配器的底模摘要。交叉注意力只投影实际文本行，再补齐到至少 512 行。这样短文本标签保留 Anima 需要的注意力归一化，同时减少缓存和投影开销。**512 是计算预算的下限，长文本标签可以超过 512。**
- 每张图的训练预算为 `(宽 / 16) × (高 / 16) + max(512, text_tokens)`，按实际分桶尺寸计算。同一批使用最长的文本长度。短文本标签在 512×512 时每张占 1,536 个 Token，1024×1024 时占 4,608 个。两张 1024×1024 的短文本标签图同批至少需要 9,216 个。可用 `training.max_batch_tokens` 配合 `dynamic_batch_size` 控制批量。预算不能直接换算为显存保证。

## 显存、速度与采样

- 首次验证可以用 `runtime.compute_mode = "deterministic"`。示例选择 `fast_bf16` 和 `auto_offload = true`，适用于 CUDA 与 BF16。显存充足时会减少部分重算，显存不足时可卸载冻结投影。手动 `offload_blocks` 支持 0 至 28。
- 预检接受 BF16、FP16 和 FP32 的浮点源权重。可在加载时用 `runtime.base_storage = "int8"` 或 `"fp8"` 压缩冻结投影。实验性 `compute_mode = "fast_int8"` 必须搭配 INT8 存储。短文本的交叉注意力 K/V 保持 BF16 计算。压缩与加速可能引入数值差异，完整续训需维持原计算模式和算子策略。
- `runtime.kernel_mode = "auto"` 时，自注意力可启用通过本机核对的 Q/K 归一化与旋转融合。INT8 加速下另可用向量反量化、符合尺寸的 LoRA 上投影融合。Anima 当前的浮点底模在载入时直接压缩，没有 ConvRot，`experimental` 不会增加旋转。可用 `legacy` 对照原有算子。
- 显存富余时，加速模式会优先保留注意力输出，随后视余额保留整层和调制结果。使用 `runtime.activation_cache_mib = 0` 可关闭这些额外缓存，`-1` 自动选择，正值限制额外预算。未启用梯度重算或已启用激活卸载时不会保留。自注意力 Q、K、V 在 INT8 模式下可以共用一次输入量化。
- 图像缓存使用 Qwen-Image VAE 单帧路径，只加载当前阶段所需的编码或解码模块到计算设备。潜空间每 2×2 像素打包为 64 通道，缓存形状为 `[64, 高 / 16, 宽 / 16]`。大图可启用 `runtime.vae_tiling`。若训练阶段仍超显存，可先降低微批大小，保持梯度重算，必要时启用 `runtime.activation_offload`。
- 训练中采样使用 Euler，默认 35 步、CFG 4、偏移 3。`sample.guidance = 1` 时跳过负向分支。相同提示的多次去噪在预算允许时复用文本 K/V，采样结束即释放。同轮多张样图可在显存允许时复用解码器。`sample.decode_device = "auto"` 在 GPU 解码显存不足时可回退 CPU。采样图保存在任务的 `samples/`，适配器保存在 `exports/`。

### 如何判断加速是否生效

`fast_bf16` 与 `fast_int8` 会在训练和采样阶段分别估算余量。下列字段来自任务的 `events.jsonl`。

| 事件字段 | 解释 |
| --- | --- |
| `memory_plan.modulation_bytes` | 非零表示把重算层中仅依赖时间步的三组冻结调制提前计算，每层每张图增加 36 KiB，省去反向时重复执行的六个线性投影。关闭梯度重算、开启激活卸载或余量不足时为 0 |
| `sample_memory.kv_bytes_per_condition` | 表示正向或负向提示各自可使用的 K/V 上限。先预留去噪工作空间和适配器，再取剩余量的一半，合计上限 1 GiB。启用 CFG 时两路均分。只采样一步时无需复用，预算为 0 |

BF16 下 28 层完整保留 512 行 K/V 约需 112 MiB，1,024 行约需 224 MiB。短提示有余量时可以直接复用已补齐的结果，空间不足时只保存真实行。长提示超过预算时只缓存放得下的层。缓存仅服务当前提示的去噪过程，不跨训练更新或 EMA 权重切换复用。确定性模式沿用每路最多 64 MiB 的紧凑缓存。

## 已核验范围

在 LP-Canvas 的「Anima Base · 快速试训」（原「Anima Base · 分层 LoRA」）模板上，默认只训练自注意力和交叉注意力。1024 方图、微批 1 的 20 步加速 BF16 短测为 1.40 it/s，训练张量峰值 7.95 GiB。全投影 INT8 对照以及更省显存的设置见[实机复查](../experiments/0.4.0-dev8多底模与显存验证.md)。

| 检查 | 结果 |
| --- | --- |
| 离线预检 | 从已有 ComfyUI 文件发现三组权重与两套分词器。核对 DiT 和文本适配器合计 685 个张量、Qwen3 共 310 个、VAE 共 194 个。预检无需加载 PyTorch |
| CPU 小模型 | 对照 Diffusers 参考实现检查图像排列、时间步、位置编码、短长混合提示和单帧 VAE。LoRA、LoKr 均执行反向、优化器更新、导出和回读 |
| 真实权重训练 | 512 分辨率、LoRA 秩 4、层 0 / 14 / 27、每层全部投影、BF16 加速、批量上限 2、梯度累积 2，完成 4 次更新、验证、普通与 EMA 导出、PNG 采样 |
| ComfyUI 0.45.0 CPU | 使用真实 Base 模型加载第 2 步和最终的普通及 EMA 共 4 份 LoRA。每份 30 个目标全部命中，逐投影增量与 `up @ down × alpha / rank` 一致。实际应用 LoRA 后前向输出发生变化，卸载后恢复原输出 |

另用 ComfyUI 0.45.0 对两次独立实机训练的 4 份 LoKr 和 4 份 LoRA 导出复核。按真实底模的权重头建立映射后，8 份文件均匹配 30 个目标，逐层计算结果与对应的 Kronecker 积或低秩矩阵乘积一致。LoKr 校验覆盖文件识别和权重增量，整模前向、卸载还原检查覆盖 LoRA。上述短程测试用于核验执行和互操作性，不能判断收敛质量。

## 版本来源与许可

权重和分词器的固定版本、远端相对路径及完整性校验值见 [assets.py](../src/lp_trainer/components/anima/assets.py)。缺件补全使用 [CircleStone Anima](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files)、[Qwen3-0.6B Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) 和 [T5 Small](https://huggingface.co/google-t5/t5-small/tree/df1b051c49625cf57a3d0d8d3863ed4d13564fe4) 的指定文件。实现使用 PyTorch、[Diffusers](https://github.com/huggingface/diffusers) 和 [Transformers](https://github.com/huggingface/transformers)，参照 [anima_lora](https://github.com/sorryhyun/anima_lora) 的训练约定和 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 的加载行为做兼容验证。仓库不附带模型权重或其他引擎源码。

[CircleStone Labs 模型许可](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md) 将基于 Anima 的 LoRA 列为衍生物。使用、参赛展示或分发权重前，请核对非商业使用条款、适用例外、分发要求，以及[模型卡](https://huggingface.co/circlestone-labs/Anima#license)列出的 NVIDIA Open Model License 适用条款。训练器代码的许可不能替代模型许可。
