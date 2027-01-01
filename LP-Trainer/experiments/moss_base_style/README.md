# MOSS-Image Base 画风 LoRA 独立实验

这个目录是可选实验。正式训练器、服务、工作流和画布均不导入此处的模块。脚本使用相邻的 LP-Trainer 源码和 Python 环境。要求已准备本地完整 MOSS-Image Base、单个图文目录及一个 LP 原生 TOML。不要把个人路径、权重或实验目录提交到源码仓库。

## 用法

在 LP-Trainer 目录打开 PowerShell。把下方的配置路径指向要对照的原生 TOML。每次执行都在指定父目录内创建新的子目录。

```powershell
$runner = ".\experiments\moss_base_style\experiment.py"
$source = ".\local\moss-base.toml"
$out = ".\local\style-trials"

# 只读取本地文件、核对图文和生成排程
.\.venv\Scripts\python.exe -B -X utf8 $runner plan --config $source --parent $out --epochs 50 --arms A B

# 真实训练。此处每组仅 2 轮
.\.venv\Scripts\python.exe -B -X utf8 $runner run --config $source --parent $out --epochs 2 --arms A B
```

- 默认图像留出比例为 8/52，按内容哈希和种子 179 划分。可用 `--holdout`、`--split-seed`、`--plan-seed` 及 `--seed` 分别调整验证比例、划分种子、时间步重排种子和训练种子。留出比例为 0 时只能考察训练集拟合。先核对分组，避免相近构图在训练集和验证集之间重复。
- 每组使用相同的图序和初始化。每次更新固定一张图，不使用梯度累积、图片重复、多分辨率、翻转、蒙版、文本丢弃、Slider、DoRA、分阶段目标或续训。训练目标限原生 MOSS 未加权速度 MSE。运行前拒绝不匹配的配置。
- A 使用原始流程。B 仅在每轮内重新分配时间步。C 和 D 分别在 B 上独立改变文本或损失。C0、D0 在 A 上改变相同因素。用 `--arms B C` 或 `--arms B D` 做单因素比较。C 和 C0 还需 `--short 文件路径`，内容为以图片 SHA-256 为键、短句为值的 UTF-8 JSON 对象。只处理训练样本，所有组评估时均用相同的原文。
- 从原配置沿用优化器、训练层、精度和按轮保存普通权重的间隔。以命令行指定的轮数计算预热和总步数，训练结束时额外保存最终权重。关闭自动生图、EMA 文件导出和定时检查点。仅从原编码缓存读取通过校验的副本，写入本实验目录。默认离线。CUDA 运行前检查设备负载和 LP 的独占锁，`--min-free-mib` 可以额外设定启动所需的空闲显存。
- Ctrl+C 请求正常停止并中止后续组。中断时沿用 LP 的安全保存，实验不提供断点继续入口。请保留完整目录，勿将实验检查点直接交给正式流程。再次运行会创建新任务。
- 首次训练完成后打开 `report.html`。逐步记录在各组的 `observed.csv`，普通权重在各组的 `exports`。原生训练事件和最后的固定条件评估采用不同的抽样方式，不能混为同一曲线。固定评估用最后导出的权重，不用历史最小 loss 自动选模型。

## 实验约束

分配时将原生图序和时间步按轮记录，给 7 个时间段分别建立按图片数分块的访问序列。用二分图匹配把每轮和每块中的各次访问分给不同图片。每轮每个时间步的出现次数保持一致，每轮结束时同段内各图累计次数相差至多一次。训练真实消耗的 CPU 随机状态逐步对照，防止时间步抽样影响扩散噪声。此约束不承诺不同 GPU 上的浮点运算逐位一致。

长短句按图及时间段分别平衡，偶数轮下每图一半用原文，一半用短句。局部损失只在 600 < t ≤ 875 启用。设残差为 e，P 为逐通道的 4×4 空间分块平均，含非整块边界。目标为 `(mean(e²) + 0.1 × mean((e−Pe)²)) / 1.089`。0.89 为探索数据中块内误差的参照占比，只用于粗略控制尺度。其他时间步、固定评估均使用原始 MSE。空间变化误差不能直接评价风格保真度。

固定测量对留出图和至多 4 张训练图使用相同原文、同一初始噪声及 600、875、990 三个时间步。未留出时测量全部训练图。报告中的正增益表示对照误差减实验误差大于零。比较时以图片为单位，不把同一图的多个时间步当成独立样本。

## 离线复核

以下两项均为独立的可选步骤。将 `$run` 设为某一次已经完成的实验子目录。不会再次启动训练。

```powershell
$run = ".\local\style-trials\run-A-B-50e-你的目录"
.\.venv\Scripts\python.exe -B -X utf8 .\experiments\moss_base_style\diagnostics.py $run
.\.venv\Scripts\python.exe -B -X utf8 .\experiments\moss_base_style\milestones.py $run
.\.venv\Scripts\python.exe -B -X utf8 .\experiments\moss_base_style\report.py $run --review
```

- `diagnostics.py` 只用 CPU 和已生成的结果。在 `diagnostics/` 输出逐图差值、按图重采样的范围和单步 loss 波动分析。图像编号代表该图、原文、分桶等稳定因素。按连续轮次分成 5 份，轮流用四份预测另一份。单因素和组合的 R² 分别拟合，不相加。样本不足 100 步或不足 10 轮时不计算 R²。重采样按整张图抽取 10,000 次，固定种子 1201，不将同一图的 3 个时间步算成 3 个独立样本。结果只描述这批图片的波动。
- `milestones.py` 仅用于有留出图的 A/B，要求保留阶段权重、模型和缓存。使用原计算设备，在第 4、12、24、36、48、50 轮及最后一轮中取已达到的节点。复测主条件，再以另外两套噪声复测裸底模和最后一轮。首个种子沿用主评估，另两套起始种子为 1960320 和 2960323。每张图的种子是起始值加上 997 乘以从 0 起算的图号。结果在 `milestones/`，主评估不变。实测不解码图像，不更新模型。可以使用 `--min-free-mib` 设定启动条件。
- 两项复核都要求新目录。手动用 `--out` 指向其他目录后可复测。最后一条报告命令从默认目录合并复核数据，另存为 `review.html`，保留原来的 `report.html`。设备检查沿用 LP 的独占锁，显卡正忙时保留既有实验结果。

专项测试命令为 `.\.venv\Scripts\python.exe -B -X utf8 .\experiments\moss_base_style\test_style.py`。
