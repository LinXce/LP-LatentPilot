# ![LP-LatentPilot · 本地扩散模型微调工作台](docs/assets/readme-header.svg)

<div align="center">

**简体中文**　·　[English](README.en.md)

**[下载安装包 · GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases)**　·　**[从源码安装与更新](#从源码启动)**

在本机训练 **LoRA、DoRA、LoKr、LoHa 和 BOFT**，支持 **MOSS-Image、Anima 和 Krea 2**。  
简洁配置、训练面板和节点画布共用一份工作流。先填常用参数，再按需细调训练层、显存和输出。

[Windows 安装](docs/Windows安装.md)　·　[Linux 安装](docs/Linux安装.md)　·　[第一次训练](#第一次训练)　·　[使用指南](LP-Canvas/docs/功能与使用指南.md)　·　[节点手册](LP-Canvas/docs/用户节点手册.md#节点索引)　·　[源码启动](#从源码启动)

</div>

[![MOSS-Image Base 的 LoRA 训练画布。左侧的底模、数据、优化器与训练加速接入训练任务，右侧分别连接权重输出、续训检查点与采样出图。](docs/assets/readme/canvas-zh.png)](docs/assets/readme/canvas-zh.png)

*画布示例展示一份 50 轮训练计划。每 4 轮导出权重，每 5 轮保存续训检查点，采样节点已连接但未启用。点击图片可放大。*

## 第一次训练

已有 ComfyUI 模型时，直接登记本机路径即可。扫描不会复制权重，训练时也无需启动 ComfyUI。安装包面向单张 **NVIDIA CUDA 显卡**，请自行准备底模和图片。

**v0.6.63** 提供 Windows 和 Linux 安装器，也可以[直接下载本版源码 ZIP](https://github.com/LinXce/LP-LatentPilot/archive/refs/tags/v0.6.63.zip) 或[用 Git 安装](#从源码启动)。两个安装器都会在首次安装时联网获取训练依赖，安装盘建议预留 12 GiB，模型与输出另计。

- **[Windows x64 · 下载 EXE](https://github.com/LinXce/LP-LatentPilot/releases/download/v0.6.63/LP-LatentPilot-Install.exe)**　双击 `LP-LatentPilot-Install.exe`，按[安装向导](docs/Windows安装.md)操作。以后打开安装目录中的 `LP-LatentPilot.exe`。
- **[Linux x86_64 · 下载 RUN](https://github.com/LinXce/LP-LatentPilot/releases/download/v0.6.63/LP-LatentPilot-0.6.63-linux-x86_64.run)**　按[安装说明](docs/Linux安装.md)以普通用户运行 `sh ./LP-LatentPilot-0.6.63-linux-x86_64.run`。安装后默认运行 `~/LP-LatentPilot/LP-LatentPilot`。

新版安装器可选简体中文或 English，首次打开画布时沿用安装语言。按 `Ctrl + ,` 打开 **设置 → 外观 → 界面语言**，可随时切换。离线手册的语言按钮在顶栏，阅读偏好单独保存。

1. **接入底模。** 在「模型管理」导入 ComfyUI 模型、扫描本地目录或手动添加。先核对底模版本和组件，缺件时可选择[下载或修复路径](LP-Canvas/docs/功能与使用指南.md#选对底模和组件)。
2. **添加数据。** 在「数据集管理」选择图片目录。例如将 `001.png` 和 `001.txt` 放在同一目录，用「检查图片与文本标签」确认配对。整组图片共用一句描述时可选「固定提示词」。
3. **新建工作流。** 选对应底模的「快速试训」，点「创建并配置」。在「训练准备」选择模型、数据集和独立的输出目录。[完整示例](LP-Canvas/docs/功能与使用指南.md#从图片到第一份权重)使用输出名 `sketch-test`。
4. **核对再运行。** 点蓝色 **预检**，检查数据量、20 个更新步、显存方案与保存位置。确认后点「排队运行」。完成后从「训练队列 → 产物 → 打开目录」找到 `exports/sketch-test.safetensors`。

> **只想检查配置时，点「预检」。** 它不会下载模型或启动训练。绿色「预检并运行」通过后会自动入队。快速试训会实际更新权重，默认不生成样图。

## 界面预览

| [简洁配置](LP-Canvas/docs/用户节点手册.md#简洁配置) | [分层 Rank 预算](LP-Canvas/docs/用户节点手册.md#按参数预算分配-rank) |
| --- | --- |
| [![简洁配置中的本地底模、图片目录、文本标签和分辨率设置](docs/assets/readme/setup-zh.png)](docs/assets/readme/setup-zh.png) | [![按原参数量的 75% 预览分配，锁定第 10、11 层的 Rank，其余层优先分配给后层](docs/assets/readme/rank-zh.png)](docs/assets/readme/rank-zh.png) |
| 先填底模和数据集，选单档、MP 或多分辨率，按需调分桶步长。需要更多选项时打开训练面板。 | 指定总参数预算，预览每层的 Rank。可以锁定个别层，再把剩余预算分给其他层。 |
| **[训练计划](LP-Canvas/docs/用户节点手册.md#查看训练时间轴)** | **[曲线与事件](LP-Canvas/docs/用户节点手册.md#训练事件与曲线联动)** |
| [![训练时间轴显示学习率预热、13 次权重导出和 10 次续训检查点保存](docs/assets/readme/plan-zh.png)](docs/assets/readme/plan-zh.png) | [![损失曲线定位到第 480 步，同时查看权重导出与保存检查点事件](docs/assets/readme/curve-zh.png)](docs/assets/readme/curve-zh.png) |
| 在时间轴上核对学习率预热和保存频率。例中第 40 轮同时触发两种保存。 | 缩放步数轴，点击第 480 步的标记，分别跳到权重和检查点的日志。 |

截图使用示例路径和配置。时间轴与曲线用模拟记录演示操作，不能据此判断训练效果或速度。

## 选择训练方式

| 底模 | 常规 LoRA 模板 | 默认优化器 |
| --- | --- | --- |
| [MOSS-Image Base / SFT](LP-Trainer/docs/05-MOSS训练指南.md) | 训练第 10–41 层，Rank 32，Alpha 128 | Muon |
| [Anima Base](LP-Trainer/docs/17-Anima.md) | 注意力投影，Rank 32，Alpha 32 | AdamW |
| [Krea 2 RAW](LP-Trainer/docs/18-Krea2.md) | 注意力投影，Rank 16，Alpha 16 | AdamW |

四种底模都能训练 LoRA、[LoKr](LP-Trainer/docs/08-LoKr训练.md)、[LoHa 和 BOFT](LP-Trainer/docs/21-微调算法与底模精度.md)。LoRA 还支持 [DoRA](LP-Canvas/docs/用户节点手册.md#dora-的训练和导出)、LoRA+ 和 [Slider LoRA](LP-Trainer/docs/20-Slider-LoRA.md)。想让一份权重沿正负方向调节某种属性，可以给 Slider 准备正负配对图片，或用文字描述两个方向。

- **控制训练范围。** 在[分层训练](LP-Trainer/docs/15-精细化训练与验证.md)里选择层、注意力和 FFN 投影，按组设定 Rank 和学习率。常用组合可以[保存为预设或子工作流](LP-Canvas/docs/用户节点手册.md#保存参数预设和子工作流)。
- **平衡显存与速度。** 在[训练加速](LP-Canvas/docs/用户节点手册.md#训练加速)选择显存档位和策略。预检会说明卸载块数和梯度重算方案。预算用于规划，实际峰值随模型和批次变化。
- **复用训练配置。** 从历史任务中[选取部分参数](LP-Canvas/docs/用户节点手册.md#复用部分训练参数)，或让[本地 Agent](LP-Trainer/docs/19-Agent接入.md)预览并保存工作流、模型和数据集的改动。已提交任务保留提交时的快照。

<details>
<summary>显存有限时怎样选择加速方案</summary>

1. 在「训练加速」中选择「智能自动」。[显存档位](LP-Canvas/docs/用户节点手册.md#显存不够时怎么开始)按 24、16、8、4 GB 或可用显存规划。例如 16 GB 档按 13 GiB 规划，给系统和其他程序留出余量。
2. 在「预检」检查卸载块数、梯度重算和候选算子。**梯度检查点**靠反向传播时重算来减少显存占用，可能降低速度。**续训检查点**把状态写到磁盘，供日后恢复。
3. [本机测速](LP-Canvas/docs/用户节点手册.md#用本机测速选择运行设置)会执行真实更新，不导出权重。比较时保持模型、数据和有效批量一致，关注每秒处理的样本数和峰值显存。正式训练后查看日志里的「算子实测」，确认哪些算子实际生效。

如果瓶颈在加载阶段，可以为主干或文本编码器创建[量化副本](LP-Canvas/docs/用户节点手册.md#量化副本)。底模的存储精度、训练计算精度与导出精度[分别设置](LP-Canvas/docs/功能与使用指南.md#分清精度设置)。

</details>

## 取出权重与继续训练

每个画布任务有独立的输出目录，同名任务也会分开保存。**用于出图的权重和用于续训的检查点可以分别设置保存间隔。**

- **出图**　从 `exports/` 选择需要的 `.safetensors`，复制到 ComfyUI 的 `models/loras/`。保留原件供历史记录核对。可以额外导出 EMA 权重。
- **[续训](LP-Canvas/docs/功能与使用指南.md#继续训练还是重新开始)**　保留 `checkpoints/` 下的完整状态，恢复优化器和训练进度。仅加载导出权重会开始新任务。
- **复用配置**　用 `workflow.lpflow.json` 重新打开提交时的画布，用 `config.toml` 复用原生配置，在 `resolved.json` 核对实际生效参数。
- **查看样图**　启用采样后在 `samples/` 查看。也可在[生图采样](LP-Canvas/docs/用户节点手册.md#权重对比)中选择本地底模和权重，对比不同强度，无需关联任务。

**在 Windows 桌面端，想让训练在后台继续就点最小化。** 关闭窗口会请求退出服务，有任务时会先提示。浏览器端关闭标签页后服务继续运行。[队列控制与轻量监视](LP-Canvas/docs/功能与使用指南.md#监视和控制训练)

<details>
<summary>工作流保存、工作区迁移与 Windows 启动选项</summary>

用 `Ctrl + S` 保存本地工作流，`Ctrl + O` 重新打开，`Ctrl + Shift + S` 另存副本。右键页签可重命名、管理版本或定位文件。要交换文件，选「工作流 → 导出工作流」。

默认工作区在项目目录。`workflows/` 保存命名工作流，`output/` 保存各次训练结果，`user/` 保存资源、草稿和历史，`cache/` 保存模型补件与编码缓存。下载的模型通常在 `models/`。工作流目录可在「设置 → 存储空间」调整。

[移动工作区](LP-Canvas/docs/功能与使用指南.md#存储与迁移)前先退出服务。Windows 安装版连同 `local/` 和自定义工作区一起保留，换盘后检查外部模型和数据路径。旧版 `.lp-trainer` 用户先看[迁移说明](LP-Trainer/docs/14-安装与迁移.md#portable-home)。

| Windows 启动方式 | 用途 |
| --- | --- |
| `.\LP-LatentPilot.exe --monitor` | 直接进入原生轻量监视 |
| `.\LP-LatentPilot.exe --no-open` | 只启动或检查本机服务 |
| `.\LP-LatentPilot.exe --home "D:\LP-Data" --port 7360` | 指定服务目录和端口。不同端口的桌面草稿单独保存。 |
| `.\LP-LatentPilot.exe --gpu-ui` | 允许 WebView2 硬件加速。默认优先把显存留给训练。 |

默认服务地址为 `127.0.0.1:7357`。再次打开启动器会复用匹配的服务。启动失败时查看服务目录中的 `startup-*.log`，按住 Shift 双击启动器可进入检查与修复。

</details>

## 从源码启动

Windows x64 和 Linux x86_64 共用一套命令。准备 64 位 Python 3.12、uv、Node.js 22.18+ 和 npm，训练需兼容 CUDA 13.0 的 NVIDIA 驱动。Linux 可将下文的 `python` 换成 `python3.12`。

**Git 安装**支持后续快进更新。若使用[本版源码 ZIP](https://github.com/LinXce/LP-LatentPilot/archive/refs/tags/v0.6.63.zip)，请完整解压，进入含 `tools/source.py` 的目录，只执行下面最后两行。两种方式都可以直接启动浏览器版，无需先安装 EXE 或 RUN。

```sh
git clone https://github.com/LinXce/LP-LatentPilot.git
cd LP-LatentPilot
python tools/source.py install
python tools/source.py start
```

安装命令核对平台依赖清单，优先使用镜像，校验下载后在项目内准备 Python 环境。画布在临时目录构建，保留开发用的 `node_modules`。第二次可复用匹配的环境与画布。启动后会打开浏览器，关闭标签页仍会保留服务。可用 `start --no-open` 仅启动服务。

### 更新与本地修改

| 你使用的版本 | 如何更新 |
| --- | --- |
| Git 克隆 | 在项目根目录运行 `python tools/source.py check`。检查只获取上游记录。确认后正常退出训练器与服务，运行 `python tools/source.py update`，再用 `start` 启动 |
| 源码 ZIP | 将新版解压到新目录，运行 `install`。保留原目录和工作区，确认数据迁移完毕再清理 |
| Windows 安装版 | 在「设置 → 软件更新」检查新版。在线更新需要 Release 附带 `…-Update.zip`。v0.6.63 只提供安装器和源码，旧安装版可用新 EXE 选择原安装目录升级 |
| Linux 安装版 | 下载新的 `.run`，选择独立新目录。保留旧安装和工作区 |

**有自定义改动时**，先查看 `git status`。更新工具只对跟踪 `origin/main` 的干净分支做快进。已暂存或未暂存的修改、分支分叉、隐藏的索引条目、上游新增路径与本机文件重名都会中止更新。工具不会自动 stash、重置分支或清理未跟踪文件。长期维护的改动建议保存在个人分支，合并上游后运行 `install` 重建。手动 `git pull` 会绕过这些检查，[Git 默认可能覆盖被忽略的同名文件](https://git-scm.com/docs/git-merge)。

工具不会清空 `user/`、`workflows/`、`output/`、`cache/` 或模型目录。手工改过的 `LP-Canvas/dist` 请先另存，长期改动放在源码中。依赖不匹配时用系统 Python 执行 `install --renew-env` 或 `update --renew-env`。被替换的环境和画布保存在 `local/source-backups/`。自编译的桌面启动器需单独重建。

只想获取安装器时，可在源码根目录运行 `python tools/source.py download`，或加 `--platform windows` / `--platform linux`。命令只下载并核对 GitHub 正式版附件，默认存入 `local/downloads/`，不会自动运行或覆盖不同内容的文件。

<details>
<summary>手动配置 Windows 开发环境与独立桌面启动器</summary>

手动开发流程使用 PowerShell 7。先在 `LP-Trainer` 按[安装与检查](LP-Trainer/README.md#安装与检查)安装 CUDA 13.0 依赖和可编辑引擎，再在**项目根目录**运行以下命令。手动构建会重建 `node_modules` 和 `dist`。

```powershell
uv pip install --python .\LP-Trainer\.venv\Scripts\python.exe -r .\LP-Trainer\requirements-service-win-cu130.txt
npm --prefix .\LP-Canvas ci
npm --prefix .\LP-Canvas run build
.\LP-Trainer\.venv\Scripts\python.exe -B tools\maintain.py check --live
.\LP-Canvas\Start-Canvas.ps1
```

只想离线编辑可在构建后打开 `LP-Canvas/dist/index.html`。访问本机文件、预检和训练需要引擎服务。要构建独立桌面启动器，安装 MSVC x64 C++20 工具和 Windows 11 SDK，在根目录运行 `python -B tools\launcher\build.py`。首次构建会获取 WebView2 SDK，详见[启动器开发说明](CONTRIBUTING.md#launcher)。

</details>

## 项目与文档

| 组件 | 版本 | 职责 |
| --- | --- | --- |
| [LP-Canvas](LP-Canvas/README.md) | 0.4.70 | 画布、简洁配置、训练面板与任务监视。[57 类节点，251 个可配置参数](LP-Canvas/docs/用户节点手册.md#节点索引)。 |
| [LP-Trainer](LP-Trainer/README.md) | 0.6.63 | 本机训练引擎、命令行和 API。支持原生 TOML 独立运行。 |

引擎 **v0.6.63** · 本地 API v1 · 工作流格式 1 · 配置格式 1。安装包版本可能与源码不同，以底栏连接信息为准。

- **使用与排错**　[常见问题](LP-Canvas/docs/功能与使用指南.md#常见问题) · [诊断与恢复](LP-Trainer/docs/09-诊断与故障恢复.md) · [训练性能分析](LP-Canvas/docs/用户节点手册.md#训练性能分析)
- **底模指南**　[MOSS](LP-Trainer/docs/05-MOSS训练指南.md) · [Anima](LP-Trainer/docs/17-Anima.md) · [Krea 2](LP-Trainer/docs/18-Krea2.md)
- **参与开发**　[贡献指南](CONTRIBUTING.md) · [架构](LP-Trainer/docs/10-双项目架构.md) · [本地服务协议](LP-Trainer/docs/12-本地服务与任务协议.md) · [画布变更](LP-Canvas/CHANGELOG.md) · [引擎变更](LP-Trainer/CHANGELOG.md)

原创代码和文档采用 [MIT 许可](LICENSE)。模型、数据和第三方素材按各自授权使用，参见[画布第三方说明](LP-Canvas/THIRD_PARTY.md)与[引擎和模型来源](LP-Trainer/THIRD_PARTY.md)。[界面插图](LP-Canvas/THIRD_PARTY.md#界面插图)的再分发许可仍待确认。
