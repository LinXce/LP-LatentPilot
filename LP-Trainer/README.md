# LP-Trainer

[English](../LP-Canvas/docs/Trainer.en.md)

使用画布训练请看[功能与使用指南](../LP-Canvas/docs/功能与使用指南.md)。使用独立引擎请看[安装与检查](#安装与检查)、[命令行训练](#开始一次训练)和[停止与恢复](#停止和恢复)。

项目原创代码和文档采用 [MIT 许可](licenses/LP-LatentPilot-MIT.txt)。第三方组件和模型见[来源说明](THIRD_PARTY.md)。新版支持在预检核对[卸载块数与梯度检查点](docs/05-MOSS训练指南.md#卸载块数与梯度检查点)，训练时按实际设备余量调整。

**LP-Trainer 0.6.63** 支持单卡上的 MOSS-Image Base、SFT、Anima Base 和 Krea 2。四种底模均可训练 LoRA、DoRA、LoKr、[LoHa 与 BOFT](docs/21-微调算法与底模精度.md)。要用正负权重调节同一属性，参见 [Slider LoRA 训练和使用](docs/20-Slider-LoRA.md)，可选配对图片或纯文本方向。保留独立 CLI 和原生 TOML，按需安装本地服务后可与独立的 LP-Canvas 画布配合。支持本地管线、ComfyUI 分件、预处理预览、分阶段缓存、训练中采样、完整续训和权重导出。

MOSS-Image Base 和 SFT 默认使用 Muon，Anima Base 和 Krea 2 默认使用 AdamW。所有微调算法采用同一规则。手动指定的 `training.optimizer` 优先。旧版 MOSS 配置未写优化器时，新训练采用 Muon。若要沿用旧设置，请指定 `optimizer = "adamw"`。完整续训从检查点读取原优化器，仍需通过一致性校验。

Muon 默认保持 FP32 动量与 BF16 正交化。可以只将动量存储改为 INT8（每 32 个元素一组），也可单独将正交化改为 FP32。参见[配置与续训](docs/15-精细化训练与验证.md#optimizer-options)。

MOSS 的 INT8 加速现在分别记录普通 INT8、ConvRot 和实际旋转次数。LoRA 可试用 BF16 合并 QKV 或按投影共享 INT8 激活。输入融合需单独启用。

四种底模和两种微调算法均支持 `adamw`、`adamw8bit`、`lion`、`lion8bit`、`muon`、`adafactor`、`prodigy`。用法见[优化器与学习率](docs/15-精细化训练与验证.md#optimizer-options)。升级旧的 Windows 环境时，先关闭空闲服务，在 LP-Trainer 目录执行 `uv pip install --python .venv/Scripts/python.exe --no-deps bitsandbytes==0.51.0`，再执行 `uv pip check --python .venv/Scripts/python.exe`。完整新装已包含此依赖。现有优化器无需加载 8 位后端。

本机服务支持[隔离测速](docs/12-本地服务与任务协议.md#local-tuning)、[数据集质量检查](docs/12-本地服务与任务协议.md#dataset-quality)和[存储统计与共享编码清理](docs/12-本地服务与任务协议.md#storage)。

[版本说明](CHANGELOG.md) · [MOSS](docs/05-MOSS训练指南.md) · [Anima](docs/17-Anima.md) · [Krea 2](docs/18-Krea2.md) · [选择底模](docs/06-底模组件.md) · [微调算法与保存点](docs/07-微调算法与保存点.md) · [LoKr 训练](docs/08-LoKr训练.md) · [诊断与故障恢复](docs/09-诊断与故障恢复.md) · [算子设置与显存指标](docs/05-MOSS训练指南.md#moss-ffn) · [配置字段](schema.json)

在 CUDA 上使用 BF16 训练时，可通过 `runtime.compute_mode` 选择 `fast_bf16` 或实验性 `fast_int8`。默认 `deterministic` 保留旧配置的计算方式。加速会改变浮点计算顺序，INT8 还会量化冻结投影的输入与反向梯度。融合算子默认按本机能力自动选择，用 `runtime.kernel_mode = "legacy"` 保留上一版路径，`"experimental"` 可额外试用 ConvRot 蝶形变换。请按[训练计算模式](docs/05-MOSS训练指南.md#训练计算模式)设置底模和显存选项。

可以[按算子单独控制](docs/05-MOSS训练指南.md#operator-options) LoRA / LoKr、低精度计算、前馈分块与缓存、注意力、归一化与位置编码、权重预取，以及 Muon 和 AdamW 更新。MOSS 的 INT8 加速还可手动开启 `runtime.nvfp4_backward`，用支持 NVFP4 的 Blackwell 显卡加速冻结投影的输入梯度。默认关闭，完整续训须保持原开关。需要诊断时在 `[runtime]` 设置 `kernel_profile = true`，训练结束后从日志或 `tools/measure_speed.py` 查看阶段均值。

在 LP-Canvas 的「训练加速」选择策略和显存预算，可将六类算子并排接入。优化器算子跟随「优化器与学习率」。正式预检才会参考通过校验的本机测速，命令行继续使用原生 TOML。参见[MOSS 算子设置](docs/05-MOSS训练指南.md#operator-options)。

## 极低显存模式

需要降低显存峰值时，在已有 TOML 的 `[runtime]` 下加入 `low_vram = true`。适用于 CUDA、开启梯度重算的训练。使用更多系统内存和传输，训练速度会下降。默认关闭。参见[设置与取舍](docs/05-MOSS训练指南.md#low-vram)。

在 `[runtime]` 中设置 `auto_offload = true` 和 `vram_budget_gib = 6.0`，可按 6 GiB 预算规划卸载。预算默认 0，跟随可用量。正值只影响显存规划，不能保证实际峰值。CPU 和极低显存模式模式忽略预算。显存紧张时，在画布的「训练加速」里选择合适的显存档位。

若在图像准备阶段显存不足，可单独设置 `runtime.vae_encode_cpu = true`。图片改用 CPU 和 FP32 编码，训练、文本编码和采样解码设备各自保持原设置。「MOSS · 512 试训」默认启用 CPU 图像编码，使用 512 分辨率、Rank 16 和 Alpha 64。详见[节点手册](../LP-Canvas/docs/用户节点手册.md#显存不够时怎么开始)。

## 用 Agent 修改工作流与资源

`lp-trainer agent` 提供本地 JSON 接口，可读取节点参数目录，预览并保存工作流、模型或数据集，检查本机模型，恢复修改前的条目。命令行复用本地服务环境。MCP 可选，单独安装在轻量环境中。见 [Agent 接入指南](docs/19-Agent接入.md)。

## 使用独立画布

通过画布提交的每个任务都保留工作流和参数快照。引擎准备完毕后，会把可重新导入的 `workflow.lpflow.json` 和 `config.toml` 写入本次输出目录，完整参数见 `resolved.json`。训练完成后在 `exports/` 获取微调权重。独立 CLI 不生成画布工作流。详见[任务文件](docs/12-本地服务与任务协议.md#run-documents)。

命名工作流默认保存在套件根目录的 `workflows` 下，可在「设置 → 存储空间」迁移。独立引擎或自定义服务数据目录默认使用 `<home>/workflows`，每个文件的后缀为 `.lpflow.json`。升级时自动备份并迁移旧库，SQLite 保留搜索索引、修订号和访问记录。可直接在工作流目录中调整分组，详见[工作流文件和恢复](docs/12-本地服务与任务协议.md#workflow-files)。

配套 LP-Canvas 0.4.70 支持独立[融合算子节点](docs/11-训练画布与节点.md)和[本机资源库](docs/12-本地服务与任务协议.md#library)。同一底模的多套路径、按顺序组合的图文数据集和工作流索引保存在服务的 `--home` 下。支持按访问时间和拼音首字母排序，资源筛选在分页前完成。[数据集图库](docs/12-本地服务与任务协议.md#dataset-gallery)可按需读取本机图片和文本标签。保存和检查路径不会触发权重下载。直接使用 CLI 时仍按原生 TOML 读取。

Windows 总项目安装环境、构建画布后可双击 `LP-LatentPilot.exe`，在独立窗口打开桌面画布。套件在项目根目录使用 `user/` 存放服务配置和任务库，`output/` 存放默认输出，`cache/` 存放共享缓存。旧版用户可先[复制原工作区](docs/14-安装与迁移.md#portable-home)。`--monitor` 直接打开原生轻量监视，`--no-open` 仅启动服务。`--gpu-ui` 允许编辑器使用硬件加速，与引擎训练设备和显存策略无关。下面的独立 CLI 示例通过 `--open` 明确要求打开浏览器，且指定了不同的服务目录。如需用 EXE 连接该实例，请传入同一目录的绝对路径和相同端口。

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-service-win-cu130.txt
uv pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\lp-trainer.exe serve --canvas "..\LP-Canvas\dist" --home ".\local\canvas" --open
```

「数据集处理」支持单档、MP 和多分辨率。原生 TOML 在 `[data]` 中只填 `resolution = 1024`、`megapixels = 1.0` 或 `resolutions = [512, 768, 1024]` 之一。`buckets = true` 时可指定 `bucket_step = 64`，默认 `0` 跟随底模。见[尺寸与分桶](docs/05-MOSS训练指南.md#size-mode)。

只监听本机 `127.0.0.1:7357`。点击「引擎已连接」登记本机目录，再在「底模组件」「数据集」和「权重输出」节点选择相应资源。模板和配置文件不会自行授予目录访问权限。检查不会下载文件，缺件时仅在确认计划后补齐。桌面版最小化到任务栏后可继续训练。关闭桌面窗口会请求退出本机服务，有任务时先确认，详见[桌面退出说明](../LP-Canvas/docs/用户节点手册.md#最小化和关闭桌面窗口)。只停止一项可用队列的「正常停止」。浏览器版关闭标签页会保留服务，可在连接设置中选择「退出服务」。

[独立安装、目录和升级](docs/14-安装与迁移.md) · [架构](docs/10-双项目架构.md) · [画布节点](docs/11-训练画布与节点.md) · [服务协议](docs/12-本地服务与任务协议.md)

## 选择底模和微调算法

在 `schema_version = 1` 下方、`[model]` 前面选择底模。Base 使用 `moss_image_base`，SFT 使用 `moss_image_sft`。Anima 选择 `anima`，Krea 2 选择 `krea2`。两个示例 [config.anima.toml](examples/config.anima.toml) 与 [config.krea2.toml](examples/config.krea2.toml) 默认只读本机模型。联网补件需显式关闭离线设置并具备上游要求的访问权限。

```toml
[components]
base_model = "moss_image_base"
adapter = "lora"
```

`lp-trainer components` 列出已注册底模、微调算法和兼容矩阵。`lp-trainer schema --base-model moss_image_sft --adapter lora` 查看所选组合的参数表。未指定算法时默认使用 LoRA。旧配置的 `[lora]`、`architecture`、`variant` 及本地路径推断继续可用。命令行选择与配置中的显式选择须一致。详见[微调算法与保存点](docs/07-微调算法与保存点.md)。

### 精细化训练与对比

[原生配置和验证方法](docs/15-精细化训练与验证.md) · [六步联调示例](examples/config.precision.toml)

保留现有基础配置即可沿用原行为。需要按投影控制训练时，可指定 `lora.groups`、`lora.down_init` 和 `training.optimizer`。批次按 `training.batch_size`、梯度累积及可选的图文预算编排。设置 `data.validation_split` 或为单独的数据集指定 `validation_only = true` 后，会把验证图片排除在训练与通道校准之外。设置 `training.gradient_every` 可按步记录分层信息。

### 独立生图采样

本地服务提供[独立采样接口](docs/12-本地服务与任务协议.md#local-sampling)。从模型库选择一组本地路径，可只用底模，也可加载兼容的微调权重文件。无须训练记录或数据集。使用 CPU 或 CUDA，确认生成后才启动独立进程，结束即释放设备。对比时复用底模和提示词编码，按顺序切换权重，每次只加载一份。训练记录入口仍会核对任务身份与权重，找不到原输出时可以查看先前独立保存的结果。

## 按步数或轮次切换数据集或分辨率

在训练配置中用下面的内容替换 `[data]` 部分。已有 `[training]` 请移除 `max_epochs`，将 `max_steps` 留空不写或设为 2000。第一段使用 `images`，第二段切到 `details`。如果只换分辨率，删去第二个 `[[data.subsets]]` 并把第二段也设为 `sources = [1]`。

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

要按轮次切换，将上面两行 `end_step` 分别改为 `end_epoch = 2` 和 `end_epoch = 4`，删除 `training.max_steps`。可以省略 `training.max_epochs` 或填 4。各段起点为上一段终点加 1，首段从 1 开始。预检按每段实际批次和梯度累积换算更新次数。整条排布与训练阶段须统一单位、总量一致。

`sources` 从 1 开始，省略时使用全部数据集。最多 32 段，结束位置必须严格递增。第 1000 次更新仍用第一段，第 1001 次更新才切换。梯度累积不跨段，优化器和学习率进度继续。按轮保存时，不足一轮的段尾也算一轮。续训按已完成的步数定位，追加步数沿用最后一段。每段可设尺寸、分桶和步长，Token 上限、文本丢弃和验证划分共用。暂不支持 Slider LoRA。

`auto` 对每张图片依次寻找同名 `.txt`、`.json`、`.caption`。支持自然语言、标签、MOSS 布局和多长度 JSON，例如 `{"caption":{"long":"白猫坐在窗边","short":"白猫"}}`。未指定格式的旧配置仍按 `text` 处理。详见[用户节点手册](../LP-Canvas/docs/用户节点手册.md#数据集)。

## 开始一次训练

新环境先按[安装与检查](#安装与检查)准备依赖。解压本地交付包后可在 `verification.json` 查看验收结果，在 `SHA256SUMS.txt` 核对包内文件摘要。包内未附带 Python、PyTorch、模型或训练数据。

选择示例并另存为 `run.local.toml`。请把里面的示例路径改成本机路径。相对路径均从配置文件所在目录解析，Windows TOML 路径可以使用正斜杠。

| 当前条件 | 使用示例 |
| --- | --- |
| 完整管线，或希望本地优先并自动补齐 | [Base 单数据集](examples/config.native.toml) |
| 16 GB 单卡、Base INT8 与 Qwen W4A8 | [1024 档离线示例](examples/config.16gb.toml) |
| 已有独立的 DiT、Qwen3.5、Flux2 VAE | [SFT 分件与严格离线](examples/config.comfy.toml) |
| 分组 LoRA、去均值 SVD、Muon、验证集与梯度监控 | [六步示例](examples/config.precision.toml) |
| Kronecker 分解微调 | [LoKr 配置](examples/config.lokr.toml) |
| 两组低秩增量逐元素相乘 | [LoHa 配置](examples/config.loha.toml) |
| 蝶形正交变换 | [BOFT 配置](examples/config.boft.toml) |
| 多目录、重复次数、固定提示词、EMA | [混合数据集](examples/config.subsets.toml) |
| 暂时没有数据集，先检查或安装模型 | [独立模型配置](examples/model.sft.toml) |

```powershell
$trainer = ".\.venv\Scripts\lp-trainer.exe"
& $trainer --version
& $trainer doctor
& $trainer dataset --config .\run.local.toml
& $trainer plan --config .\run.local.toml
& $trainer verify --config .\run.local.toml
& $trainer check --config .\run.local.toml
& $trainer run --config .\run.local.toml
```

`dataset` 独立检查图文配对、分桶及批次。`verify` 只读核验本地模型和分件，不需要数据集。缺件时可先用 `fetch` 补齐。`plan` 只读取本地文件，`origins` 按文件顺序说明选择依据。`download_bytes` 是缺件总大小，`remaining_bytes` 扣除了可续传的部分。已找到全部组件时不会请求远端。默认允许 `run`、`prepare` 和 `fetch` 补齐缺件，下载前会报告来源、固定版本、文件和字节数。第一次从空目录补齐一整套官方模型约需 25.35 GiB。设置 `model.offline = true` 可完全禁止联网，旧配置里的离线设置继续有效。

若要自动补齐，优先填写 `model.root` 或 `model.search_dirs`。显式指定的自定义分件路径失效时会提示修正，避免静默换成不同精度或变体的权重。仅想允许小文件下载时，可设置 `model.max_download_gib = 0.1`。

希望先把模型准备好，可以单独运行以下两条命令。只有 `check` 需要训练数据。`check` 遇到缺件会列出缺项并返回非零退出码。

```powershell
& $trainer fetch --config .\run.local.toml
& $trainer check --config .\run.local.toml
```

文本标签和采样提示词默认保留完整长度。省略 `[data]` 中的 `max_tokens` 或设为 `0` 都不限制 token 数。需要主动限制显存开销时可填正整数，长度统计包含聊天模板，超出时会提示并停止。详见[训练指南](docs/05-MOSS训练指南.md)。

## 在哪里看结果

`prepared` 事件给出独占目录。使用 `output.parent` 时自动分配 `名称-YYYYMMDD-序号`。使用 `output.directory` 时省略 `output.parent`，指定的目录须尚未创建。改名、续训和权重初始化都会创建新目录。

| 路径 | 用途 |
| --- | --- |
| `resolved.json`、`inputs.json` | 实际配置、模型路径与摘要、图文配对、分桶、训练及采样条件 |
| `events.jsonl`、`result.json` | 阶段、更新进度、保存、完成或停止状态及采样错误计数 |
| `samples/*.png` | 固定种子的预览，内嵌 `lp_trainer` 元数据 |
| `exports/*.safetensors` | 可用于 ComfyUI 的微调权重。启用 EMA 平滑时可[按需导出 `-ema` 文件](docs/05-MOSS训练指南.md#sampling-outputs) |
| `checkpoints/step_XXXXXXXX/` | 训练状态、优化器、随机数流、游标、可选 EMA 和完整性清单 |

训练的 `step` 只在优化器更新后增加一次。`it_per_sec` 以更新次数计，扣除编码、保存和预览耗时。一个分桶的尾批会保留。一个轮次结束时，剩余微批按实际样本量完成一次更新。`sample_progress` 只报告出图进度。

`training.save_every` 和 `training.save_every_epochs` 控制模型导出。`training.checkpoint_every` 和 `training.checkpoint_every_epochs` 单独控制完整状态，默认 `-1` 跟随对应的导出间隔，`0` 关闭该周期。正常完成会导出最终权重，`training.checkpoint_at_end` 控制是否同时保留最终状态。见[保存与逐图采样示例](docs/05-MOSS训练指南.md#sampling-outputs)。

可按需设置 `training.checkpoint_minutes`、`training.checkpoint_keep` 和 `training.checkpoint_reserve_gib`。三项默认关闭。定时保存只写状态。保留数只限制本次训练的自动检查点，新状态核验成功后才清理。请为新状态留出额外空间。接近输出盘预留空间时，服务先暂停后续任务出队，当前任务尝试保存后停止。见[续训检查点](../LP-Canvas/docs/用户节点手册.md#续训检查点)。

## 停止和恢复

在运行终端按 Ctrl+C，或向该运行目录发送正常停止请求。训练会在更新边界保存，采样能在去噪过程中响应停止。首次更新前或缓存阶段停止时没有新训练状态。等待 `stopped` 和 `saved`，再检查对应目录。`stop_requested` 仅表示已投递。停止请求绑定运行编号、进程和本次阶段的唯一标记。`run` 在两个阶段之间也可接收停止。

```powershell
& $trainer stop --run-dir "D:/LP-Demo/runs/demo-20261221-001"
& $trainer report --run-dir "D:/LP-Demo/runs/demo-20261221-001"
& $trainer inspect --state "D:/LP-Demo/runs/demo-20261221-001/checkpoints/step_00000010"
```

- **完整恢复**时在原配置增加 `[resume]` 和 `state = "…/checkpoints/step_00000010"`。保持训练目标与参数一致，重新运行 `run`。允许调整保存频率、采样设置和缓存位置，模型与训练数据按内容核验。
- **从权重新训练**时使用 `weights = "…/exports/demo.safetensors"`。秩、缩放与目标投影应匹配。步数、优化器和随机数流重新初始化。
- 两种恢复方式互斥。旧开发版 `state_version = 1` 保存点可用 `inspect` 检查，保持其原训练轨迹需用原版本。新版完整保存点为 `state_version = 2`。当前版本可完整恢复 dev1 起的 MOSS `deterministic-v2` 保存点，仍需通过组件、设置、输入和环境校验。少量 dev1 试验保存点虽然使用第二代文件格式，但计算顺序为 `deterministic-v1`，仅支持只读检查。

## 分阶段运行

日常使用 `run` 即可。分阶段运行时将配置改成独占的 `output.directory`，各阶段使用同一配置和运行编号。

```powershell
foreach ($stage in @("prepare", "cache-latents", "cache-text", "train")) {
    & $trainer $stage --config .\run.local.toml --run-id demo-001
    if ($LASTEXITCODE -ne 0) { break }
}
```

使用自动目录名时，在 `prepare` 后给其余三个阶段传入 `--run-dir`。开始训练前修改了图文对，可以给第一个缓存命令加 `--refresh`，再依次执行两次编码。首次训练启动后，原运行目录禁止复用。

## 重新导出

如果保存点已经提交，但权重意外丢失，可在新目录重新导出。需要有原任务的 `resolved.json`、`inputs.json` 和完整保存点。该命令不加载底模、不开启训练，普通与 EMA 权重按原设置生成。详见[诊断与故障恢复](docs/09-诊断与故障恢复.md)。

```powershell
& $trainer export --state "D:/LP-Demo/runs/demo-20261221-001/checkpoints/step_00000010" --output "D:/LP-Demo/recovered-10"
```

## 训练选项

MOSS 的按噪声区间统计损失、Clean-end、残差诊断、FP32 残差和在线残差旋转默认关闭。训练数据可用同名 JSON 保存长、中、短三种文本。底模加载时可选 `runtime.base_storage = "nf4"`，保留已有量化权重，按 64 元素分块压缩浮点投影。使用方法见[可选加速与诊断](../LP-Canvas/docs/用户节点手册.md#moss-的可选加速与诊断)及[底模精度矩阵](docs/21-微调算法与底模精度.md)。

## 可选的 Flash 变长注意力

MOSS 的多图微批在有效序列长度不同时可以尝试 Flash 变长注意力。优先使用可用的 PyTorch 或 flash-attn 接口。缺少内核或首次前向、梯度校验未通过时，训练沿用普通注意力。无需为单图训练安装扩展。

Windows 的 SM120 显卡还可以离线构建 BF16、头维度 128 的专用扩展。准备与 CUDA PyTorch 匹配的 CUDA Toolkit（已验证 CUDA 13.0）和来自 PyPI 的 [flash-attn 2.8.3 源码包](https://pypi.org/project/flash-attn/2.8.3/#files)。在 x64 VS 开发者命令提示符中确认 `cl.exe` 和 `CUDA_PATH` 可用，在引擎目录执行下列命令，将路径换成本地压缩包。

```bat
.venv\Scripts\python.exe -B tools\build_flash_varlen.py D:\packages\flash_attn-2.8.3.tar.gz
```

脚本核对源码包摘要后，在临时目录编译并写入当前虚拟环境。已有同名文件时停止。可用 `--output` 指定独立目录。更换 Python 或 PyTorch 后需重新核对兼容性。许可和来源见[第三方说明](THIRD_PARTY.md)。

## 安装与检查

已有环境直接运行 `.\.venv\Scripts\lp-trainer.exe --version`。以下命令用于新建 Windows CUDA 13.0 环境。依赖安装需要对应包源，本地软件包齐全时 uv 支持 `--offline`。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 --no-deps -r requirements-torch-cu130.txt
uv pip install --python .venv/Scripts/python.exe -r requirements-win-cu130.txt
# 源码开发使用此命令。使用本地交付包时，可改用下方的 wheel 安装方式。
uv pip install --python .venv/Scripts/python.exe --no-build-isolation --no-deps -e .
uv pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\python.exe -m unittest discover -v
```

使用 0.3.0 本地交付包时，先安装上面的两组依赖，再选择 wheel 安装命令。以下路径从交付包解压后的目录起算。仅运行训练不需要源码验证工具。

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps .\wheels\lp_trainer-0.3.0-py3-none-any.whl
uv pip check --python .venv/Scripts/python.exe
.\.venv\Scripts\lp-trainer.exe doctor
```

[依赖版本](requirements-win-cu130.txt) · [第三方来源](THIRD_PARTY.md) · [架构](docs/02-技术架构.md) · [管理器接入](docs/03-管理器接入.md)

源码仓库提供以下可选验证工具，训练本身不依赖它们。

- [生成管理器使用的源码目录和参数描述](tools/manager_package.py)
- [对照管理器导出配置和引擎解析结果](tools/manager_roundtrip.py)
- [统计训练速度、逐轮吞吐和保存开销](tools/measure_speed.py)
- [比较保存点和出图像素](tools/compare_runs.py)
- [固定噪声评估拟合程度](tools/evaluate_fit.py)
- [对照 Anima 与 Kohaku 的数值行为](tools/verify_reference.py)
- [用真实 ComfyUI 节点加载 MOSS 微调权重](tools/verify_comfy.py)
- [生成独立验收用图文](tools/make_validation_set.py)
- [记录实际取样与优化器对照摘要](tools/trace_updates.py)
- [对照连续与中断恢复的更新记录](tools/compare_traces.py)
