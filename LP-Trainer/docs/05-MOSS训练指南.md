# MOSS-Image 训练指南

[English](../../LP-Canvas/docs/MOSS.en.md)

[项目首页](../README.md) · [分组、初始化、批次与验证](15-精细化训练与验证.md) · [完整参数描述](../schema.json) · [底模组件](06-底模组件.md) · [微调算法](07-微调算法与保存点.md) · [MOSS 实测](../experiments/MOSS训练与采样验证.md)

## 先确定会用哪些文件

`lp-trainer plan --config run.local.toml` 可以只用模型配置。查看 `files` 的实际路径和 `missing`，确认变体、底模与文本编码器。`plan` 只盘点文件，`check` 会再校验张量头、数据集和训练计划。`fetch` 仅安装并校验模型，`run` 自动完成剩余步骤。

| 情况 | 行为 |
| --- | --- |
| 已有完整的 `MOSS-Image-Base` 或 `MOSS-Image-SFT` | 选择 `components.base_model`，微调算法 `components.adapter` 默认使用 `lora`，填写 `model.root`。没有指定组件或变体时根据 DiT 文件名和管线目录推断，无法识别时使用 `moss_image_base` |
| 有多个副本 | 使用 `model.transformer`、`model.text_encoder`、`model.vae`、`model.tokenizer` 固定组件。显式文件路径失效会报错，避免误用其他权重 |
| 只有 ComfyUI 分件 | `root` 可以指向 `ComfyUI/models`。识别 `diffusion_models`、`unet`、`text_encoders`、`clip`、`vae` 及其下一层子目录中的常用文件名。若在子目录发现多个匹配项，请指定具体文件。已验证的分件结构可用内置的官方小配置 |
| 官方 DiT 或 Qwen 只剩权重分片 | 同一组件目录内的完整原名分片可按锁定清单识别。在 `fetch` 或训练准备时逐片校验 SHA-256。无需为丢失的分片索引或结构配置联网 |
| 组件分散在不同盘 | 使用 `model.search_dirs = ["D:/models", "E:/ComfyUI/models"]` 或 `LP_TRAINER_MODELS`。环境变量在 Windows 以分号分隔，路径应为绝对路径 |
| 只有缓存 | 检查本机的官方 Hugging Face 快照、ModelScope 标准目录和引擎的内容寻址缓存。完整本地命中不发送远程请求 |
| 要切换 Base 和 SFT | 两个固定版本共用文本编码器、VAE、分词器和结构配置。DiT 的三个权重分片独立选取，禁止将明确命名的相反变体作为指定文件 |
| 所有权重均缺失 | `offline = false` 时只补齐官方目录中用于训练的权重、索引、JSON 和模板。`model.max_download_gib` 可限制缺件总大小，默认 0 表示无限制 |

会先检查本地管线，也会查相邻的 `MOSS-Image-Base` 和 `MOSS-Image-SFT` 目录。完整管线优先使用同一目录内的 VAE。如果官方分词器文件不齐，且没有显式指定分词器，引擎会尝试匹配 ComfyUI 的 `comfy/text_encoders/qwen35_tokenizer`。只有经验证的词表、合并表和模板配置摘要全部相符时才自动选用。

需要用量化文件时，直接指定那一份文件最明确。自定义命名的权重建议显式填写。程序不会扫描整台电脑。显式提供的本地权重可以是兼容的自定义模型，名称与形状校验无法证明其训练来源。启动前应核对 `plan`。

下载清单来自 [Base 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3) 和 [SFT 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9)。完整清单见 [catalog.json](../src/lp_trainer/models/catalog.json)。默认下载缓存为 `HF_HOME/lp-trainer`，未指定 `HF_HOME` 时按 Hugging Face 本地缓存惯例解析。可以把 `model.cache_dir` 放到空间充足的盘。

- `model.offline = true`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 任一生效都会禁用远端补件。编码、训练和采样子进程始终离线。
- 下载前检查缺件总量和可用空间。`.part` 保存未完成的下载。重试时请求 Range，若服务端忽略 Range 则从头写入。发布到缓存前校验长度以及 SHA-256 或 Git blob 摘要。已有的错误文件会指出具体路径，用户原始文件不被覆盖。
- 在命令行下载期间按 Ctrl+C 可保留断点。重新执行同一命令即可重试。训练目录在准备阶段完成模型和输入校验后分配，独立 `stop` 请求适用于已启动的缓存或训练阶段。
- 下载器只请求固定的公开资源。运行时不执行模型仓库的 Python 文件。下载缓存、编码缓存、训练数据和输出建议使用不同目录。

## 数据与缓存

`data.directory` 选择单目录。多个目录使用 `[[data.subsets]]`，与单目录互斥。每个「数据集」节点可以分别设置 `directory`、`caption_format`、`caption_extension`、`fixed_caption`、`prefix`、`suffix`、`recursive`、`repeats`、`weight`、`alpha_mask`、`flip` 和 `validation_only`，其余使用 `[data]` 的公共参数。

| 文本标签格式 | 文件与处理 |
| --- | --- |
| `text` | 同名 UTF-8 文本标签文件，默认扩展名 `.txt`，也可设为 `.caption` 或 `.json`。保留原文及句式 |
| `tags` | 按逗号或换行整理重复标签。提供 `tag_csv` 时优先放置质量、分数、元数据、年份、角色、作品与作者，保留引号内文字和位置描述 |
| `layout_json` | 已含 `summary` 的布局对象可直接使用。从标签生成布局时需要带 `name,category` 列的本地 `tag_csv`。布局模式禁用前后缀和左右翻转 |
| `fixed` | 每张图使用同一条非空 `fixed_caption`，无需同名文本标签文件 |

<a id="size-mode"></a>

在「数据集处理」或拆出的「分辨率与分桶」上切换尺寸单位。原生 TOML 在 `[data]` 下选择一项，三项都省略时沿用 `resolution = 1024`。

- `resolution = 1024` 使用参考边长的平方作为上限。MOSS 支持 64 到 2048，取 16 的倍数。1024 对应 1.048576 MP。
- `megapixels = 1.0` 直接使用 1,000,000 像素。允许 0.004096 到 4.194304，最多六位小数。修改现有配置时请移除 `resolution` 行。设置多种尺寸模式会在预检时报错。
- `resolutions = [512, 768, 1024]` 让每张训练图按三档分别处理，取值限制同单档。参考边长自动排序去重。单张图片若在不同档位得到相同输出宽高，只计一份。按图片内容划分验证集，验证图只取最大可用档。多档按实际裁切和宽高分别缓存图像，文本编码可共用。

默认 `buckets = true` 和 `bucket_step = 0`，按比例分桶并对齐到 16 的倍数，不放大小图。手动步长须为 16 的倍数，不超过最小档边长和原图短边。例如步长 64 时，2000 × 1000 的图片在上述三档分别得到 704 × 320、1024 × 512、1408 × 704。关闭 `buckets` 时每档按模型步长裁成正方形，忽略分桶步长。方向采用 EXIF 校正结果。开启 `alpha_mask` 时使用透明度图计算损失，透明区域用中性底色合成，缺失或全透明的蒙版会报错。`flip` 为每张图额外生成水平翻转训练项，注意图中可能有方向性文字。

- `repeats` 改变每轮训练次数。`weight` 只改变该数据集的损失倍率。组批在相同潜空间形状内进行，短批保留。每轮更新数等于各桶微批数之和除以梯度累积数再向上取整。
- 提示词使用 Qwen3.5 聊天模板。`[data]` 下的 `max_tokens` 可省略，默认值 `0` 表示不限制长度。填写任意正整数可自行设限，包含聊天模板在内的长度等于上限时仍可使用。训练文本标签、采样正负提示和缓存读取共用此规则。超限时会报告来源和实际长度，保留原文，不截断。`caption_dropout` 开启时预缓存空提示。
- 旧配置中显式填写的 `max_tokens = 4096` 仍然生效。要取消上限，可以删除该行或改成 `max_tokens = 0`。引擎不强制设置上限，实际能处理的长度仍受模型上下文和可用内存、显存影响。
- 图像特征和文本特征独立复用。配置 `runtime.cache_dir` 后，可从跨任务缓存复用相同内容。每次使用都会验证键、文件摘要、张量类型和维度，再复制到独占运行目录。原任务的缓存文件保持独立。
- 改学习率、LoRA 或 LoKr 的秩通常可复用两类编码。改一张图会重算它的图像特征。改一条文本标签会重算变化后的文本条件。切换 VAE、分词器、编码器及相关组件版本时，受影响的特征会生成新缓存键。

## 训练选择

| 目的 | 参数 |
| --- | --- |
| 指定训练范围 | `lora.targets` 可选 `all`、`attention`、`ffn`、`qv`。`lora.blocks = [0, 1, 10]` 指定从 0 开始的层号。空列表覆盖全部联合块 |
| 控制适配器 | `rank`、`alpha` 默认均为 16，系数为 `alpha / rank`。`lora.dropout` 仅在训练时作用于低秩分支。初始增量为零，适配器使用 FP32 主参数 |
| 计划训练量 | 默认 `max_steps = 100`。按轮次时省略显式 `max_steps`，改设正数 `max_epochs`。`batch_size` 和 `gradient_accumulation_steps` 分别控制实际微批大小和累积次数 |
| 时间步 | 默认 `moss` 为带均匀混合的截断离散分布。也支持 `uniform` 和 `logit_normal`。`time_shift` 控制训练时间偏移，与采样的 `sample.shift` 独立 |
| 流匹配 | 浮点潜变量与噪声线性插值，速度目标为噪声减干净样本。`loss` 支持 `mse`、`mae`、`huber`。`weighting` 默认 `none`，`x0` 乘 σ²，`eps` 乘 (1−σ)² |
| 优化器 | Base 和 SFT 的 LoRA、LoKr 默认用 `muon`，可批量更新同形矩阵。`adamw` 保留两组矩估计。`lion` 使用一组动量和符号更新。另支持 `adamw8bit`、`lion8bit`、`adafactor` 和 `prodigy`。切换时核对[学习率或倍率](15-精细化训练与验证.md#optimizer-options) |
| 学习率 | `schedule` 可选 `constant`、`linear`、`cosine`，`warmup_steps` 按更新次数预热，`warmup_ratio` 按总更新次数的比例线性预热，两项不能同时为正。`min_lr_ratio` 控制衰减下限。`max_grad_norm = 0` 关闭裁剪，仍检查非有限梯度 |
| 平滑权重 | `ema_window` 默认 0。大于 0 时用首次更新初始化，后续每次按 `1 / max(1, ema_window × 总步数)` 向新值移动。`ema_device` 默认 `cpu`，也可用 `device` |
| 权重输出 | `save_every` 按更新次数，`save_every_epochs` 按完整轮次。0 关闭该间隔。正常完成时始终导出最终权重 |
| 续训检查点 | `checkpoint_every` 和 `checkpoint_every_epochs` 控制完整状态。`-1` 跟随对应导出间隔，`0` 关闭该间隔。`checkpoint_at_end` 控制正常完成时的最后一步 |

### MOSS Base 按轮训练示例

从 0.4.16 起，Base 和 SFT 在未指定 `training.optimizer` 时默认使用 Muon。复现早期默认使用 AdamW 的训练时，在 `[training]` 里写明 `optimizer = "adamw"`。完整续训会在省略优化器时沿用原检查点的设置，手动指定不匹配的优化器会在校验时被拦截。

画布「MOSS-Image Base · 常规训练」按 1024 分辨率上限分桶，选择第 10–41 层的全部联合块投影，LoRA Rank 32、Alpha 128。运行前检查 CUDA、BF16 和 INT8 加速支持，绑定本地模型、数据与输出目录。模板使用本引擎的精度、卸载和检查点实现。以下是可用于已有 TOML 的训练段示例，替换时请保留适用于本机的其他设置并移除显式 `max_steps`。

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

比例为正时，按总更新次数乘以比例并向下取整，至少预热一次。每轮 76 次更新、50 轮时预热 190 次。改变批量或数据后应核对预检给出的实际次数。比例为 0 或省略时沿用旧的固定步数逻辑。

## 显存和速度

1. 在 16 GB 单卡先从 `batch_size = 1`、BF16 计算、梯度重算、`auto_offload = true`、`vae_tiling = true` 开始。需要更大有效批量时可先增加梯度累积。各阶段在独立进程中运行，峰值取最大值。
2. **图像编码或解码**按阶段将所需的那部分 VAE 载入设备。同一轮多张样图可复用解码器。大图可启用 VAE 分块。分块可能引入小的数值差异，所以图像缓存按分块开关区分。`sample.decode_device = "auto"` 在显存紧张时改用 CPU 解码，`cpu` 可强制在 CPU 解码。
3. **文本编码**使用 CPU 词嵌入，按 `text_reserve_gib` 为激活和流式传入的层留空间。增大预留量可让更多层留在 CPU。已验证的 W4A8 码本格式可以按块展开，减少常驻显存。
4. **训练**的 `offload_blocks` 是手工指定的冻结块卸载数量。启用 `auto_offload` 时，按加载时可用显存、模型尺寸和 `train_reserve_gib` 估算额外卸载量，结果写入 `training.offloaded`。`activation_offload` 需要梯度重算，会增加主存和主机传输开销。估算无法保证随后的其他进程不会占用显存。
5. **存储精度**默认 `base_storage = "native"`。`int8` 或 `fp8` 在加载时逐行量化浮点 DiT 联合块投影。磁盘权重不变，现成量化层保留原格式。在确定性或 BF16 加速模式下，只展开当次投影，反向传播重新展开。量化会改变数值，单独切换存储精度不能保证加速。训练精度由 `training.precision` 单独控制。

<a id="low-vram"></a>

### 显存预算与极低显存模式

在画布中先选 Base 或 SFT 的「常规训练」，再到「训练加速」按显卡标称容量选择 24、16、8、4 GB。四档都按 50 轮训练第 10–41 层，默认使用 Muon、1024、Rank 32 和 Alpha 128，8 GB 和 4 GB 档把 EMA 移到 CPU。「MOSS · 512 试训」使用 512、Rank 16、Alpha 64 和 CPU 图像编码。详见[档位与恢复方式](../../LP-Canvas/docs/用户节点手册.md#显存不够时怎么开始)。

`runtime.vram_budget_gib` 默认 0，继续跟随可用量。四档依次设为 21、13、6、2.75 GiB。正值用于规划文本编码层、训练层和可选缓存。开启自动卸载后，预检按预算估算需要卸载的层数，运行时再按当前可用量调整。训练预留计入预算，人工指定的最低卸载层数始终保留。CPU 和极低显存模式忽略此值。VAE、临时分配、驱动及其他程序都可能改变峰值。请用小批量试跑，确认可用后再扩展。

沿用自己的训练参数时，在已有的 `[runtime]` 段里加入 `low_vram = true`。先确认设备是 CUDA，并保留 `training.gradient_checkpointing = true`。无需修改计算精度、训练层、批量或优化器。EMA 默认保留当前放置方式，启用 EMA 时可单独选择 `training.ema_device = "cpu"`。

- **编码阶段**　文本编码器逐层换入，图像 VAE 分块。编码批量仍由 `vae_batch_size` 和 `text_encoder_batch_size` 控制。资源紧张请从 1 开始。
- **图像编码放到 CPU**　在已有的 `[runtime]` 段里加 `vae_encode_cpu = true`，仅训练和验证图片的编码改用 CPU 和 FP32。可独立于极低显存模式启用，比如在保留 1024 和原有秩的情况下减少图像准备阶段的显存。首次准备较慢。两种编码设备使用各自的图像缓存，文本缓存不受此选项影响。完整续训请保留原编码设备。
- **初始化阶段**　启用 SVD 时，在 CPU 上用所选求解器分解权重，再传回低秩基。完整分解会消耗较多内存，CPU 和 CUDA 求解器的结果可能有微小差异。
- **训练阶段**　全部冻结块按需换入，关闭权重预取与额外激活缓存。重算输入和反向已完成的梯度暂存到系统内存，各微批仍按样本数加权。先按原始参数顺序计算一次全局梯度范数，确认有限后，按组换入梯度和优化器状态。所有组使用同一个裁剪系数。单组参数通常不超过 8 MiB，若单个矩阵更大，按整个矩阵计算。此预算不包含优化器状态和计算工作区。
- **采样阶段**　`sample.decode_device = "auto"` 直接在 CPU 解码。指定 CUDA 时仍用显卡。提高采样分辨率会增加去噪时的显存需求。
- **完整续训**　保持显存策略和计算模式不变。低显存开关默认关闭，旧配置不需要补字段。若想中途换策略，可用 `resume.weights` 建新任务，此时优化器与步数重新开始。

开启后手动卸载层数、训练预留量和文本预留量不参与放置或续训设置比对。若原任务关闭 VAE 分块，启用后会使用对应分块方式的缓存，图像潜变量可能有数值差异。预检会按真正的放置方式估算。系统内存需容纳冻结权重、激活、梯度、优化器与缓存，传输成本会降低速度。不会自动缩小分辨率、批量或文本长度。

### 训练计算模式

新建「训练加速」节点默认选「智能自动」。预检根据本机显卡、底模和预算决定可用的加速路径，校验模型与数据后再参考本机测速。「显存优先」保留预算，单独的「极低显存模式」会接管卸载。LoRA、INT8、前馈、注意力和权重搬运可以直连训练加速。详见[接线与参数优先级](../../LP-Canvas/docs/用户节点手册.md#训练加速)。

仅对新任务选择计算模式。旧配置和工作流缺少 `runtime.compute_mode` 时使用 `deterministic`，无需重写。画布入口在「训练加速」的「训练计算模式」。若模板中没有该节点，请添加它并连到「训练任务」的「训练加速」输入。命令行用户可合并以下字段到已有 TOML 的对应分组。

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

| 取值 | 使用条件 | 训练时的变化 |
| --- | --- | --- |
| `deterministic` | 默认，可用 CPU 或 CUDA | 保留原确定性计算顺序、设置摘要和旧保存点兼容性 |
| `fast_bf16` | CUDA、BF16 | 优先使用高效注意力、融合归一化和门控。AdamW 启用融合更新。支持当前引擎能读的浮点及量化底模 |
| `fast_int8` | CUDA、BF16、联合块的冻结投影全部是 INT8 | 额外逐行量化投影输入和反向梯度，做整数矩阵乘法。适配器仍保留 FP32 可训练参数。实验性，需评估样图和收敛情况 |

- 原生 INT8 底模保留 `base_storage = "native"`。浮点底模用 `base_storage = "int8"` 在载入时转换，磁盘文件不变。联合块已有 FP8 或 W4 投影时改用 `fast_bf16`。文本编码器的量化格式不决定 DiT 的计算模式。
- 加速模式只在训练更新期间放宽确定性限制。采样使用原推理路径。设备或 PyTorch 不支持可选 NVRTC 算子时发出警告并使用 PyTorch 等价实现。INT8 矩阵乘法不可用时会明确报错。训练过程不会为这些算子联网安装依赖。
- 保留 `gradient_checkpointing = true` 时，加速模式会根据可用显存、预留量和微批的最大序列长度决定能保留多少注意力结果和块激活。`activation_offload = true` 会关闭这部分额外保留。`runtime.activation_cache_mib` 默认为 `-1`，会用预留之外的剩余空间。`0` 关闭额外保留，正数设置 MiB 预算。预算只约束可选缓存，显存仍紧张时可增加 `train_reserve_gib` 或启用激活卸载。
- 手工卸载的冻结块仍保留在 CPU。BF16 与 INT8 加速在满足内存条件时用两块显存缓冲预取相邻层，减少等待传输的时间。完整锁定 36 个标准 INT8 块约需 3.8 GiB 主存。主存较紧时只锁定两块作为暂存，再不足时继续按需换入。不同 CPU、PCIe 和显卡之间的收益可能不同。
- 同一随机种子下，加速模式也可能产生不同的梯度和权重。完整续训必须沿用原计算模式和算子策略。切换模式请用 `resume.weights` 初始化新任务，重新开始优化器、步数和学习率计划。

#### 查看算子与训练耗时

在「融合算子」打开「训练阶段计时」、在 `[runtime]` 设置 `kernel_profile = true` 或在启动训练进程前设置环境变量 `LP_KERNEL_PROFILE=1`，完成后用 `python tools/measure_speed.py <任务目录>` 查看 `kernels.kernel_profile`。默认关闭。使用同一条计算流上的 CUDA 事件或 CPU 单调时钟统计，通常跳过首步后最多记录 32 次更新。前向包含取批次与损失，反向包含激活重算，极低显存模式将分组裁剪、更新和状态搬运合并记为 `paged_update`。分段计时包含相应等待，其他流的拷贝时间可能与计算重叠。超长累积遇到事件上限会标出 `truncated` 并省略均值。正式吞吐对照时关闭计时，使用 `update_it_s` 和 `steady_it_s`。

`kernel_plan` 的 `candidate` 表示模式、模型和微调算法允许尝试。实际使用情况以加载后的实现、按形状的自检与执行统计为准。

**如何核对 MOSS 加速**　`kernel_dispatch.operators` 中的 `weight_prefetch.primed` 记录提前为后续微批搬运的层数。开启计时后，可从 `copy_ms` 和 `wait_ms` 分别查看复制与计算流等待。它们有重叠。使用动态激活缓存时，`moss_cache.expected_replays` 统计预算内微批需要重算的投影。超出尺寸和显存压力下停用的批次单列。

`moss_gate` 统计门控融合，包含重算时的再次编码。`lora_backward.nvfp4_inverse` 只统计 NVFP4 反向同时合并逆旋转和 LoRA 梯度写回的调用。没有启用 NVFP4、没有旋转，或未启用 LoRA 输入梯度融合时均可缺少该项。

### 冻结权重的流水换入

在「训练加速」选择 CUDA 加速，开启自动卸载，卸载块数设为 0，开启自适应显存调度。梯度重算和权重预取保持自动，关闭激活卸载和极低显存模式。默认均衡，在主存充足时可把冻结投影全部放在 CPU，通过显存窗口提前传入。速度优先倾向于在相同激活收益下少搬权重。手动卸载块数始终是下限。需要固定放置时关闭自动卸载并直接填写块数。

「预检 → 显存调度」分别显示主存中等待搬运的数据和显存预取窗口。可用显存、系统内存、算子和实际文本长度会在启动时复核。主存不足时可退回普通双缓冲暂存或按需换入。已手动关闭预取、自动重算或激活缓存时，不试用新的流水组合。

运行时看日志「权重调度」和 `kernel_dispatch.operators.weight_prefetch`。初期只在普通训练微批上采集复制和等待时间。若等待明显，最多试一次更深的预取或者让部分块留在显存。不会重跑训练样本。在日志中核对等待占比、试用前后吞吐与最终槽数。

### 多图微批与动态激活缓存

从 0.4.17 起，MOSS 的 INT8 训练按实际分桶和 Token 限制估算同时驻留的图像数量。遇到多图微批时，会先为额外的中间结果和不同尺寸的工作区留出空间。正数 `runtime.activation_cache_mib` 仍表示上限。增加梯度累积不会成倍增加这个预算。查看 `memory_plan` 中的 `microbatch_token_rows`、`activation_headroom_bytes` 和 `retention_bytes` 可核对峰值行数、预留空间与可选缓存计划。

开启 `runtime.adaptive_cache` 后，首次出现更大的微批会提前检查显存。低余量优先释放缓存，连续三次检查通过才恢复。常规缩减档保留注意力和约一半的门控或完整块，释放投影缓存。实验融合下，连续训练末段全部投影时，改用本批行数、查询对齐和门控容量计算缓存组合。缩减后允许保留部分 Q/K/V/O 以减少重算。恢复按两档之间的新增字节数加安全余量判断。

在已有的 `[runtime]` 段设置调度开关和偏好。只设置偏好不会强制开启调度。旧配置省略偏好时采用均衡模式，开关仍按原配置处理。

```toml
adaptive_cache = true
adaptive_cache_policy = "balanced"
```

| 取值 | 比较缩减档与初始档的图片吞吐 | 微批 |
| --- | --- | --- |
| `balanced`（默认） | 缩减后至少保留 98%，正好慢 2% 也保持缩减档 | 支持多图的计划 |
| `speed` | 缩减后至少提高 3%。自动免重算启动时跳过主动对照，仅在显存压力下恢复检查点 | 支持多图的计划 |
| `memory` | 缩减后至少保留 90%，可接受最多 10% 的损失 | 也尝试单图，剩余步数较少时仍可试验 |

有明确的缩减档估算、显存和剩余步数充足时，按每次训练进程做一次对照。跳过开头 8 步和切档后的 2 步，每档取 16 步。微批组成和图片面积分组相同才配对，使用分组内单图耗时中位数及两边相同的图片数权重。至少匹配 8 对。选择依据是未取整的吞吐比，样本不足时不保留测速偏好。通过门槛后即使显存充足也保持缩减档。压力保护优先，可中断对照、进一步减小缓存或搬移冻结投影。显存不足时不会为追求速度强行恢复。

日志的 `activation_policy` 和任务结果中的 `adaptive_matched_pairs`、`adaptive_initial_images_per_sec`、`adaptive_reduced_images_per_sec`、`adaptive_min_throughput_pct`、`adaptive_prefer_reduced` 记录有效对照。最后的实际档位见 `activation_final_level`（0 关闭、1 缩减、2 初始）。判断收益请使用真实图片数与更新总用时，并区分调档后的占用和全程峰值。该偏好不参与续训签名，不会重跑样本或增加存档。

### 卸载块数与梯度检查点

梯度检查点（界面中的「梯度重算」）通过在反向传播时重新计算部分中间结果减少显存占用。它和保存到磁盘的续训检查点相互独立。0.6.1 起，画布的「训练加速」节点可以选「自动 / 开启 / 关闭」。旧工作流里明确指定的开关、共享输入和原生配置保持原意。

原生 TOML 在已有的 `[runtime]` 段设置 `auto_checkpoint = true` 即可允许自动判断。`training.gradient_checkpointing` 保持默认的 `true`。自动模式与手动关闭互斥。两个字段都省略时，直接调用引擎仍使用原先的开启模式。要在 CUDA 加速模式下继续根据余量调整，可同时打开 `runtime.adaptive_cache`，并关闭激活卸载和极低显存模式。

自动模式按第一个需要梯度的块到末层估算，包含中途冻结的块。共享调制从第 0 层计。按最大微批的图像和文本行数计算，不乘梯度累积次数。满足条件的 LoRA（有效 Rank 至多 64、无 DoRA、无 Dropout、适配器未强制 FP32）在预算足够时可以免重算。其他组合沿用兼容的重算方案。MOSS 的标准融合 INT8 形状使用实测校准，启动未命中对应算子时回到检查点路径。

| 组合 | 预检与执行 |
| --- | --- |
| 自动重算，均衡或速度优先 | 先扣除驻留权重、训练预留、预取和安全余量，再检查额外激活缓存上限。能容纳完整激活时以免重算启动，否则使用选择性重算。自适应调度生效时，空间紧张可恢复部分或全部检查点。 |
| 自动重算，显存优先 | 保留检查点。使用自适应缓存时限制整块缓存，优先减少额外驻留。 |
| 手动开启梯度重算 | 沿用原检查点和缓存规则。可选缓存覆盖全部活动层时，实际重算块数仍可为 0。需要固定重算时将 `runtime.activation_cache_mib` 设为 0。 |
| 关闭梯度重算 | 保留关闭状态。无法启用要求重算的激活卸载、极低显存模式或显式 FFN 分块。 |
| 关闭自动卸载 | 普通模式按手动块数放置，运行中不增加冻结投影卸载。仍可独立调整可选激活缓存。 |
| 开启自动卸载 | 手动值是下限。按最大微批和预留量选择起始块数。显存或预取条件变化时，启动方案可能多卸载几块。 |
| 开启激活卸载或极低显存模式 | 保留重算输入的卸载路径，不启用动态激活缓存。极低显存模式固定全部块按需换入。 |
| 加速模式、开启重算和自适应调度 | 在缓存上限内保留能放下的注意力结果。MOSS 与 Anima 支持部分层，Krea 2 沿用分层注意力缓存。触发 FFN 分块时保留分块重算。 |

自适应调度和自动卸载同时生效时，规划器将最大微批的训练状态、激活和工作区与 `train_reserve_gib` 比较。预留已足够时不再增加，反之补足至工作集以上 384 MiB。多图微批另计激活估算的八分之一，最多 256 MiB。以上是规划余量，实际峰值受驱动、模型和其他程序影响。

启动时先确定卸载块数和预取空间，剩余空间才用于可选缓存。每次完整更新之间预测下一批。若只有注意力缓存，缩减档保留原层数的一半，奇数向下取整。一层也放不下时完全重算。整块缓存或融合门控已启用时，按各自的缩减规则处理。预测缺口明确时，可以一次移出多块独立的 INT8 或 FP8 冻结投影。单纯的实时压力每次只移出一块。连续三次有充裕空间时逐块恢复。显存不足时仍可能 OOM。

预检查看 `estimates.schedule`。自动判断的依据见 `checkpoint_reason`，预计免重算时 `checkpoint_eager` 为真，`eager_planned_bytes` 包括可选激活和预计预取空间。没有可靠设备信息和显存预算时，自动卸载块数和重算决策留到启动时计算。日志 `memory_plan.schedule` 记录复核结果，`memory_plan.selected_offload_blocks` 是启动放置，`residency` 记录额外的冻结投影搬移。调度结束报告中的 `checkpoint_blocks` 是检查点覆盖的块数，`checkpoint_attention_blocks` 表示其中允许保留注意力结果的块数。实际算子命中取决于具体后端和张量形状。

## 融合算子策略

在「计算与精度」或「训练加速」里选择。旧任务缺少 `runtime.kernel_mode` 时按 `auto` 读取。确定性模式不启用新算子，保持默认即可。

| 策略 | 适合的用法 | 路径 |
| --- | --- | --- |
| `auto` 自动 | 日常加速 | Q/K 的 RMSNorm 与旋转位置编码合并。INT8 加速还会尝试向量反量化、Tensor Core ConvRot 和 LoRA 上投影融合。Q/K 和 ConvRot 启动时先对照本机既有计算，未通过就保留原路径。 |
| `legacy` 原有算子 | 回测同一配置 | 保留旧版加速，包括高效注意力、已有门控、量化以及预取，关闭这一版增加的融合。 |
| `experimental` 实验融合 | 核对特定硬件和配置下的速度 | 旋转底模可使用 256 通道 ConvRot 蝶形变换。分片和旋转底模均可尝试动态分配缓存和输入融合。浮点运算顺序可能改变，先用短任务核对吞吐、显存和样图。 |

LoRA 上投影融合适用于 Rank 16、32、64，输出宽度至少 2048 且可被 16 整除，输入必须符合 CUDA BF16 布局要求。首次遇到对应形状时会用局部样本与本机 addmm 核对，结果在同一任务的各层间共享。单行输入、核对不一致的形状和其他秩沿用 addmm。LoKr 可以使用冻结投影和注意力优化。看日志中的 `norm_rope`、`lora_up`、`int8_kernels` 核对可用路径。`lora_up_summary` 汇总本次训练中候选投影的融合与回退次数，包含梯度重算，不包含训练前的自检、采样和常规投影。详情见[融合算子实测](../experiments/0.4.0-dev9融合算子实测.md)。

<a id="moss-ffn"></a>

**MOSS LoRA 的前馈层重算**　使用 `fast_int8`、`auto`、梯度重算、冻结调制和无 LoRA Dropout 的配置时，优先让引擎按可用显存决定缓存。整段参与训练的前馈层都要有合适的 LoRA 上下投影，两段可分别使用 Rank 16、32 或 64。连续从第 10 层训练到 41 层的 Muon 模板符合这一条件。

- `memory_plan` 给出装载前的显存上界估计。接入 LoRA 后，若原预算只能保留部分完整层，引擎可以改为保留门控张量和小型低秩结果，避免反向重复计算冻结的 INT8 矩阵乘法。只有收益合适且没有超出缓存预算时才选择此路径。
- 日志 `moss_ffn.cached_gates` 表示保留门控结果的层数，`split_down` 表示跳过前馈下投影重算的层数。关闭额外激活缓存、启用激活卸载、投影不连续或算子不可用时保持原有重算策略。切换到原有算子不会重现某个特定历史版本的全部实现。
- `int8_kernels.vector_gradient` 标识具备并行梯度量化能力。通道数、输入布局和权重缩放满足条件时，按四个相邻通道读取。前馈层的宽投影按行分块，LoRA 上投影对照失败时仍使用原始完整形状的 addmm。
- 较宽的 LoRA 上投影和输入梯度先验证每组 16 个值的归约顺序，必要时再验证每组 8 个值的实现。校验仍要求抽样值逐元素相等。两者都不通过时，LoRA 保留原生计算，已验证的底模 INT8 融合仍可独立使用。算子日志的 `k8_calls` 为第二种实现的实际调用数，`separate_addmm` 为单独执行原生 LoRA 叠加的次数。
- 支持查询对齐的 MOSS 自动注意力可处理多图微批和逐图文本补齐掩码。仅补齐查询并裁回原长，保留各图有效键值。指定其他注意力后端、使用逐查询掩码或确定性模式时，沿用原计算。
- 在本机验证的 SM 12.0、cuDNN 可用且 PyTorch 未编入 Flash 注意力的环境，`fast_int8` 加 `kernel_mode = "experimental"` 和自动注意力可对 BF16、24 头、每头宽 128、单图长度 2048～65535 的联合序列做进一步优化。单图优先由归一化与旋转算子直接写入补齐后的 Q。2～8 张图且文本长度不同时，使用丢弃文本后的真实长度，按图分别计算 K/V 有效前缀。后者在极低显存模式、激活卸载或无可信长度时保留原路径。无需改动图片分桶、文本上限和训练批量。
- 同一设备的实验性 INT8 融合在部分长矩阵上按 SM 数、共享内存和 L2 容量选择遍历顺序，优先级仍服从 INT8 形状策略与 NVFP4 反向。查看 `kernel_dispatch.operators.int8_gemm.grouped` 的命中与回退，`attention.fused_queries`、`variable_calls` 和 `removed_keys` 记录单图合并补齐、变长多图调用及累计跳过的填充键数。计数包含重算，不等于图片数。
- 用 `tools/measure_speed.py` 对照 `peak_allocated_mib` 与 `peak_reserved_mib`。前者是活跃张量的峰值，后者包括 PyTorch 为重用保留的内存。两项均不涵盖其他进程与 CUDA 驱动的显存。

<a id="operator-options"></a>

### 按算子单独控制

在紧凑工作流中可以直接搜索参数名。只有需要在分支间共享设置或做单项对照时才需要拆出独立组件。以 MOSS LoRA、CUDA、BF16 与 `fast_int8` 为例，以下是默认选择。手动修改已有 TOML 时，把字段放入现有分节，每个字段只填一次。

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
# 以下两个字段仅用于 LoRA
lora_down = "legacy"
lora_int8_projections = []
moss_input_fusion = false
# 仅 MOSS-Image Base LoRA 可设置。SFT 和 LoKr 请省略此行。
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

- 普通 AdamW 在 CUDA 加速下默认使用 PyTorch 融合更新。切换优化器后，可设置 `training.adamw_update = "legacy"` 逐张量更新。此开关不控制 AdamW8bit 或 Muon。
- `muon_update` 可改为 `legacy`，保持同形矩阵分组并使用原有更新。自动模式在 FP32 动量下对行数大于列数的矩阵尝试融合，使用 INT8 动量或选择 `fused` 时也尝试其他形状。关闭分组后逐矩阵计算，两项精度仍然有效。
- `muon_momentum_precision` 选 `int8` 时，动量按每 32 个元素共享一个 FP32 缩放值压缩。需要提高正交化计算精度时，可单独设置 `muon_orthogonalization_precision = "fp32"`。详见[精度与续训](15-精细化训练与验证.md#optimizer-options)。
- `lora_forward` 和 `lora_backward` 都可设为 `legacy` 做对照。上投影融合停用时，依赖它的输入梯度和门控复用一起停用。参数梯度仍由原生计算。LoKr 使用独立微调路径。
- 使用 MOSS LoKr 时可分别设 `runtime.lokr_mix` 和 `runtime.lokr_projection`。前者控制因子混合，后者控制 INT8 投影输出的残差融合。两项默认 `auto`，可按需改为 `legacy`。详见 [LoKr 加速](08-LoKr训练.md)。
- `lora_down` 默认为 `legacy`。在 MOSS 的 INT8 加速下，LoRA 可先试 `packed_qkv`，合并同秩 Q、K、V 的 BF16 下投影。选 `shared_int8` 时，`lora_int8_projections` 指定哪些投影复用底模输入，如 `["q", "v"]`，空列表代表全部符合条件的投影。前向量化，反向近似求导，适配器仍按原格式导出。
- `moss_int8_split` 默认为 `false`。未旋转的 MOSS-Image Base 标准结构训练 LoRA 时可选，要求关闭 DoRA，使用 CUDA、BF16、`fast_int8` 和自动或实验融合。只对第 35～39 层 `ffn_up_gate` 的输入列 42 与 1356 单独保留 BF16 值，其余列按行量化。冻结权重仍为 INT8，LoRA 的矩阵、学习率与导出格式不变。完整续训保持开关一致。
- `moss_input_fusion` 将 RMSNorm、调制、可选 ConvRot 与量化合并，并对支持的 SiTU 前馈层合并门控和逐行编码。仅在 `fast_int8` 和 `experimental` 下启用，不支持同时训练共享调制层。完整续训保留上述设置。普通动态 INT8 无需旋转，看到 `convrot_projections = 0` 属正常情况。原生 ConvRot 实际执行情况查看 `kernel_dispatch`。
- `int8_gemm` 可选 `auto`、`legacy`、`fused`。自动按设备和形状选择，优先融合仍要通过布局和本机数值检查。单次校验只覆盖特定输入和实现，无法保证整轮训练逐位一致。
- 从 0.6.15 起，受支持的反向投影优先在读取时分块转置，保留 BF16 舍入点。自动只在 SM 120 的适用尺寸上尝试。其他 SM 80 及以上设备可选 `fused` 尝试。未命中时沿用原矩阵乘法。
- `nvfp4_backward` 默认为 `false`。使用 MOSS Base 或 SFT、CUDA、BF16、`fast_int8` 与非 `legacy` 的融合算子策略时，可以设为 `true` 测速。需要原生 NVFP4 的 NVIDIA Blackwell 显卡和支持分块缩放矩阵乘法的 PyTorch、CUDA。无需转换模型文件。冻结层前向仍走 INT8，反向计算输入梯度时才临时将梯度与权重打包为四位。LoRA、LoKr 的参数和导出精度保持原设置，训练轨迹会改变。完整恢复时保持原开关。硬件或数值探测不通过时，关闭该项后重试。训练结束看 `kernel_dispatch` 的 `nvfp4_backward.used` 和 `fallbacks`，仅启动时列出的可用投影数无法说明实际加速次数。
- `ffn_chunk_rows` 设为 0 关闭。正数指定整个微批每段的目标行数，每张图至少保留一行。自动模式只对极低显存模式的大输入尝试分块。手动分块需要 MOSS LoRA 加速、梯度重算且 dropout 和 mod_rank 均为 0。使用分块会放弃相应的门控缓存，通常建议先从自动开始。
- `norm_rope` 控制 Q/K 的归一化和旋转位置编码融合，适用于 MOSS 和 Anima 的 128 维注意力头。选 `legacy` 时分步计算。
- `int8_decode` 控制 INT8 向量反量化。矩阵融合已完成反量化时，可能没有单独的调用。`convrot` 控制带旋转权重的专用路径。改为 `legacy` 仍会执行模型要求的旋转。普通 INT8 无需旋转。
- `fp8_decode` 用于 BF16 加速下的 FP8 E4M3 和 E5M2 投影。设为 `legacy` 时改用分块转换。该设置不改底模存储格式。FP8 解码和普通 AdamW 融合更新沿用各自的加速开关，不受融合总策略 `legacy` 控制。
- `fp8_gemm` 默认 `off`。CUDA SM 8.9 以上（含 8.9）在 `fast_bf16` 下开启融合算子时可试用。已有 FP8 投影或设置 `base_storage = "fp8"` 的浮点分片适用。选 `forward` 将冻结投影输入逐行转为 E4M3，选 `full` 还会将输入梯度计算中的上游梯度量化。两者都改变训练数值，完整续训沿用原选择。
- `attention_backend` 可优先尝试 `flash`、`cudnn`、`efficient` 或 `math`，仍保留兼容实现。长输入使用数学实现可能显著增加峰值。查看实际抽样后端再判断。在实测支持的 MOSS INT8 环境下，自动模式会为无掩码的短文本选择高效实现，并按需补齐长输入的查询行。文本和图像的有效长度保持不变。手动指定优先级会停用这两项自动选择。
- `weight_prefetch` 可选 `auto`、`off`、`overlap`。合适时可多卸载部分层，利用异步搬运留出显存复用门控，系统内存可能增加。手动激活预算和卸载下限继续生效。这里的预取独立于数据批次预读。

选择 8 GB、16 GB 等档位只影响规划。检查峰值时同时留意其他程序、驱动和系统内存。加速模式会按可用资源减少重算，CPU EMA 可与下一次前向重叠。

详见[训练加速实测和复测步骤](../experiments/0.3.1-dev1训练加速验证.md)。

### 读取资源和耗时

`check` 返回的 `estimates` 含训练参数个数、权重、优化器、EMA、底模存储和预留字节数。此时还没有编码文本标签，`max_text_tokens` 为空。训练阶段的 `memory_plan` 按实际缓存中最长的训练文本标签重新计算，单独的预览提示不计入训练长度。`estimated_device_bytes` 是只按手动卸载计算的估计，`estimated_after_offload_bytes` 计入实际选定的卸载块、预取缓冲和额外保留的激活。`acceleration` 事件给出融合算子、实际预取块数和保留块数。空闲量不足时会给出提示。显存估计没有包含其他应用和驱动的后续内存变化。

`train_reserve_gib` 为自动卸载预留量的下限，估算同时考虑实际微批、梯度重算、激活卸载、优化器和 EMA。`runtime.auto_offload = false` 时保留手动设置。显存和进程内存的实测值以各阶段结束事件为准。

- `peak_allocated_mib` 和 `peak_reserved_mib` 表示 PyTorch 分配峰值和保留峰值，`peak_process_mib` 表示当前进程的峰值工作集。各阶段独立启动，不能直接把多个峰值相加。
- `progress.it_per_sec` 是每秒优化器更新数，`images_per_sec` 是每秒实际处理样本数，使用最近最多 20 次更新。`eta_seconds` 不计保存和预览开销。
- `result.json` 记录本次更新数、实际样本数、准备、更新、保存、采样及训练进程内的总耗时。缓存阶段另有 `seconds`。恢复任务的 `step` 计入已完成的步数，`updated` 只计本次执行的更新。

源码环境可用 `python tools/measure_speed.py "运行目录"` 读取已结束任务的结果和事件。`update_it_s` 包含第一步，`steady_it_s` 默认跳过首步，`train_stage_it_s` 额外计入装载、保存和预览，三者都不含单独的编码缓存阶段。可提供多个目录逐项对照。`kernel_mode` 标明所选策略，`kernels` 列出当次注册的算子，包含 `mma`（Tensor Core）或 `butterfly`（蝶形）等信息。旧日志中没有记录时保持为空。

<a id="sampling-outputs"></a>

## 权重、续训检查点和采样

下面的例子每 100 次更新导出 LoRA 或 LoKr 权重，每 500 次更新保存一次完整状态。把这些字段合并到原配置对应的段，保留其他训练参数。第 500 步两者都有，同类产物只写一份。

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

`output.export_ema = false` 只导出普通权重。需要对比时，设置 `training.ema_window` 为正数并将 `output.export_ema` 设为 `true`。周期导出、最终导出、正常停止和从检查点重新导出都遵守这个选择。省略该项的原生配置保持旧行为，启用平滑后同时导出 `-ema` 文件。关闭额外导出不会关闭平滑运算，也不影响 `sample.use_ema` 或完整检查点里的 EMA 状态。

若只想导出模型，将两个检查点间隔设为 0，设 `checkpoint_at_end = false`。即使最后一步恰好命中检查点间隔，正常完成也只导出权重。主动正常停止时，有新更新仍会尝试保存可续训状态。没有指定检查点参数的旧配置继续按权重导出时机保存。

## 训练中采样

提示词按列表顺序出图。带尺寸的每项各自指定宽高，按所选底模的尺寸倍数校验。旧的纯文本项共用 `sample.width` 和 `sample.height`。负向提示词和采样参数由同一组图片共用。

`sample.enabled = false` 会保留提示词、尺寸和触发时机。预检按 0 张自动样图计算，训练跳过采样文本预编码和所有自动出图。手动临时采样按需编码。LP-Canvas 的初始工作流与三种常用训练模板显式写入关闭。

设为 `true` 或沿用旧配置省略该字段时，`sample.prompts` 非空会默认在正常结束时出图。`at_start`、`every_steps` 和 `every_epochs` 可增加触发点。多个条件同时命中只生成一组。第一个提示词使用 `seed`，后续依次加一。每次预览重复使用同一组种子，便于纵向比较。

采样采用 FP32 初始噪声、离散时间网格、Euler 更新和 FP32 CFG 合成。默认 `guidance = 3.0`、`shift = 5.0`。`guidance = 1` 跳过负向分支，`skip_layer = -1` 关闭负向跳层。默认负向跳过索引 22。开启 `use_ema` 后，采样临时切换适配器，结束或出错都会还原。

每张预览在去噪期间复用正负提示的文本投影和位置编码，解码前释放。文件名包含更新步、提示词序号和种子。PNG 内嵌底模与算法 ID、架构、正负提示、变体、分辨率、引导参数、EMA 使用情况、解码设备和引擎版本。`steps` 为请求步数，`iterations` 为时间网格去重后的实际步数。分享前请检查图片中的元数据。

正常输出发出 `sample` 事件，包含相对路径。采样遇到可恢复的解码或写入错误时发出 `sample_error` 并继续训练，最终报告保留 `sample_errors` 计数。停止时只保留完整写出的图片。

## 续训边界

同一运行中使用准备时绑定的配置和底模组件。完整恢复不能更换底模或微调算法。修改预览设置、保存间隔、缓存或模型来源后，需要从完整保存点在**新目录**恢复。即使换了路径，四个模型组件的内容摘要仍须一致。更换训练集、学习率、目标层或训练总量时，请用 `resume.weights` 新开任务。恢复完整状态时还会核对执行约定、组件修订号、库版本、硬件、优化器参数、数据游标和随机数流。

## 分开排查模型、数据和缓存

- `dataset --config run.toml` 完成实际配对、解码、布局校验和分桶，输出文件数、重复内容数、翻转数、不同提示词数、各数据集样本数与训练计划。最长文本以字符计。不会加载模型、输出完整文本标签或发起下载。
- `plan` 查看实际文件和来源。`verify` 离线完整读取模型，适合更换模型文件后确认各分件的完整性。显式路径错误、空目录和 tokenizer 词表不匹配须先修正。`check` 结合模型、数据与训练设置检查目标和预算。以上命令都不分配输出目录。
- `runtime.ram_cache_mib` 默认 256，设为 0 可关闭训练进程内的 CPU 缓存。该额度只计算保留的张量，不含批次、模型和文件系统缓存。`cache_reads`、`ram_cache_hits` 和 `ram_cache_peak_bytes` 分别记录磁盘读取、内存命中和缓存张量峰值。切换容量不影响续训身份。
- 更换图片或裁切会重算潜变量。更换 VAE 不会重算文本。更换文本标签、编码器、分词器或 token 限制影响文本缓存。修改标签表后需要重新准备，转换后提示词相同的条目仍可复用。
- 对长提示词，CUDA 上满足因果注意力条件的 Qwen 编码会按 KV 头分组计算，每组都能看到完整上下文。此优化仅作用于文本编码。训练阶段仍需为实际文本长度、图像分辨率和批次保留显存。显存不足时可主动限制 `data.max_tokens`。
- 标签转布局可识别人物位置及 `Japanese text reads as` 和 `Japanese SFX reads as`。逗号分隔不同文字，双引号内的逗号会保留，`\n` 表示换行。日文直角引号保留为正文。转换主要依据本地分类表，不推断文字框坐标。如有精确布局，直接使用带 `summary` 对象和可选 `items` 对象数组的 JSON。

### 刷新被中断怎么办

在开始训练前，向缓存命令传 `--refresh` 可重新读取同一配置对应的数据。若上次刷新中断，普通启动拒绝混用两份清单。保留 `.inputs.before-refresh.json`，在确认数据正确后向同一任务再次执行 `--refresh`，引擎会在持锁后验证上次提交的摘要，再重扫。任务已经开始训练、按完整保存点恢复或仍有进程在用时，不能刷新。更改分辨率、底模、目标层等配置需另建目录。
