# ![LP-LatentPilot · 本地扩散模型微调工作台](docs/assets/readme-header.svg)

**v0.5.0**　[Windows 安装](docs/Windows安装.md)　·　[Linux 安装](docs/Linux安装.md)　·　[快速试训](LP-Canvas/docs/用户节点手册.md#第一次训练)　·　[节点手册](LP-Canvas/docs/用户节点手册.md)　　 [源码启动](#从源码启动)　·　[联调记录](LP-Canvas/docs/联调与复查.md)

用 **LP-LatentPilot** 在本机训练 **LoRA 和 LoKr**。在节点画布上连接底模、数据集和训练任务，或切到[训练面板](LP-Canvas/docs/用户节点手册.md#在节点上编辑或展开训练面板)集中填写参数。训练完成后，工作流、参数和导出的权重保存在同一个任务目录。

> **第一次使用**　点「新建工作流」，按底模选择「快速试训」。在「训练准备」填好模型、数据集和输出位置，先[试跑几步](LP-Canvas/docs/用户节点手册.md#先试跑几步)，确认能完成参数更新。

## 功能一览

- **底模与算法**　MOSS-Image Base、MOSS-Image SFT、[Anima Base](LP-Trainer/docs/17-Anima.md) 和 [Krea 2](LP-Trainer/docs/18-Krea2.md) 均支持 LoRA 与 LoKr。LoRA 还可选 [DoRA](LP-Canvas/docs/用户节点手册.md#dora-的训练和导出)、LoRA+ 和 [Slider LoRA](LP-Trainer/docs/20-Slider-LoRA.md)。Slider 支持正负配对图片或文本方向。
- **工作流编排**　右键保存节点预设，或将多个节点封装成子工作流。需要分别控制注意力层和 FFN 时，可参考[分层训练示例](LP-Trainer/docs/15-精细化训练与验证.md)。
- **训练与监控**　预检时核对模型来源、生效参数、预计用时和磁盘占用。入队后可查看[训练进度、曲线和样图](LP-Canvas/docs/用户节点手册.md#从排队到拿到权重)，随时暂停、保存、临时采样或指定停止轮次。
- **采样与对比**　可直接[检查已有权重](LP-Canvas/docs/用户节点手册.md#检查-lora-与-lokr-权重)，或在[生图采样](LP-Canvas/docs/用户节点手册.md#生图采样)选择本地底模，用矩阵对比不同 LoRA、LoKr 和强度。无需训练记录，手动采样只在确认后使用空闲设备。

## 项目组成

| 子项目 | 版本 | 用途 |
| --- | --- | --- |
| [LP-Canvas](LP-Canvas/README.md) | 0.3.0 | 支持离线编辑的节点画布，提供 **55 类节点、207 个参数**。3 组底模均有快速试训、常规训练和 Slider LoRA 模板。连接引擎后可管理资源、预检、排队和查看设备状态。 |
| [LP-Trainer](LP-Trainer/README.md) | 0.5.0 | 可通过命令行和原生 TOML 独立训练，也可开启本地 API。按训练目标组装组件，检查模型与数据，按提示词设置采样尺寸，分别保存权重与续训状态，可选导出 EMA 权重。 |

## 训练工作流

### 模型与数据集

[模型、数据集和工作流管理](LP-Canvas/docs/用户节点手册.md#资源管理)都支持跨页搜索，可按更新时间、访问时间或首字母排序。一个模型可保存多套本地路径，每套可分别指定管线、权重、编码器、分词器和 VAE。支持逐项检查、整组接入和一次撤销。

在图库中[检查图片与文本标签](LP-Canvas/docs/用户节点手册.md#训练前检查图片和标签)，将配好的图文对作为「数据集」。把一个或多个数据集接入「数据集处理」，按[分辨率或 MP](LP-Canvas/docs/用户节点手册.md#按分辨率或-mp-设置尺寸)设置像素上限，再选择是否分桶并设置 Token 上限。需要腾出空间时，可在[设置 → 存储空间](LP-Canvas/docs/用户节点手册.md#查看占用与清理共享缓存)查看占用并清理共享编码缓存。

### 训练加速

在[训练加速](LP-Canvas/docs/用户节点手册.md#训练加速)中先选「智能自动」，用[本机测速](LP-Canvas/docs/用户节点手册.md#用本机测速选择运行设置)比较更新速度和显存开销。正式预检会核对硬件、模型、数据与本机测速结果。

要在多条分支共享加速策略，选「自定义」并点「[拆出融合算子](LP-Canvas/docs/用户节点手册.md#融合算子)」。LoRA / LoKr、低精度计算、FFN、注意力、归一化与位置编码、权重搬运这六类算子可并排连接「训练加速」。第七类[优化器算子](LP-Canvas/docs/用户节点手册.md#优化器算子)连接「优化器与学习率」。

预检时展开「候选算子」查看选择原因，训练结束后在日志中核对「算子实测」。参见 [LoKr 训练与加速](LP-Trainer/docs/08-LoKr训练.md)。

### 低显存训练

先按底模和训练用途选择模板，再在「训练加速 → 显存档位」选择 **24、16、8 或 4 GB**。四档的规划预算依次为 21、13、6、2.75 GiB。切档保留当前分辨率、秩、批量、优化器和输出名。预算可手动修改，实际峰值受显卡、权重和素材影响。原来的极限样例保留为「MOSS · 512 试训」。参见[节点手册](LP-Canvas/docs/用户节点手册.md#显存不够时怎么开始)和[MOSS 显存设置](LP-Trainer/docs/05-MOSS训练指南.md#low-vram)。

### 编辑和保存工作流

用顶部的「+」新建页签，按 Ctrl + O 打开本地工作流。双击页签可改名。Ctrl + S 首次确认名称，再次保存会更新原条目。Ctrl + Shift + S 另存副本。要交换文件，选「工作流 → 导出工作流」。

套件默认把工作流保存为项目根目录 `workflows/` 下的独立 `.lpflow.json` 文件。可在「设置 → 存储空间 → 工作流目录」更改位置，确认后自动迁移。右键点已保存的页签，选「打开本地文件夹」即可定位并选中文件。支持在目录内自建分组、移动和重命名。首次升级会备份旧数据库并迁移已保存工作流，详见[文件、草稿与恢复](LP-Canvas/docs/用户节点手册.md#工作流的存放位置)。

排队后可以继续修改画布。任务的「快照」保留提交时的工作流和训练参数。成功训练的独立目录中有 `workflow.lpflow.json`、`config.toml`、记录实际参数的 `resolved.json` 和 `exports/` 下的微调权重。详见[任务输出说明](LP-Canvas/docs/用户节点手册.md#从排队到拿到权重)。

右键已保存页签的「版本管理」可以保存带备注的草稿版本、检查差异、回退或新建分支。在「训练准备 → 批量训练」可以用同一套参数为不同图文数据集或正负配对组分别训练和导出。先逐项预检，再确认全部入队。

### 让自己的 Agent 编辑工作流

在模型、数据集或工作流管理里选中条目，点「复制给 Agent」，把引用和修改要求发给你使用的本地 Agent。它可以用根目录的 `lp-agent.cmd` 直接修改资源库，也可以用可选的 [MCP 工具](LP-Trainer/docs/19-Agent接入.md#mcp)。先预览，校验条目版本后再保存。旧版本可恢复，不会自动开始训练。详见[接入与操作示例](LP-Trainer/docs/19-Agent接入.md)。

两个子项目共用一个源码目录，各自构建、测试和编号。当前配套使用 API v1、工作流格式 1 和原生配置格式 1。引擎负责参数校验和任务执行，画布通过本地服务访问引擎。

## Windows 启动器

**整合包首次启动**　解压到新的可写目录，双击 `LP-LatentPilot.exe`。选择随包离线依赖和存储位置，可选扫描本地 ComfyUI 模型。已有安装可按住 Shift 双击打开检查与修复。详见 [Windows 安装说明](docs/Windows安装.md)。

**从旧版升级**　若以前使用用户目录下的 `.lp-trainer`，请在首次启动前关闭旧服务，按[迁移说明](LP-Trainer/docs/14-独立安装与验收.md#portable-home)复制数据。原目录保留，不会自动合并两个库。

已有引擎环境和画布构建时，双击总目录的 **LP-LatentPilot.exe** 打开独立桌面窗口。它连接 `127.0.0.1:7357`，不会打开系统浏览器或终端。再次双击会唤回同一服务的窗口。默认使用安装位置下的四个数据目录。首次启动若选择了项目外的专用空目录，服务数据写到所选目录，工作流、输出和缓存位于其中。

| 项目目录 | 内容 |
| --- | --- |
| `workflows/` | 按底模分类的命名工作流，可在设置中自选位置 |
| `output/` | 默认训练输出，每个任务独立保存权重、工作流和参数 |
| `cache/` | `models/` 存放补件，`encoding/` 复用图像和文本编码 |
| `user/` | 资源登记、任务库、草稿、备份、队列文件、日志和桌面配置 |

这些目录都排除在源码快照和 Git 之外。更换项目所在磁盘前先退出服务，连同四个目录一起复制。手动授权的模型、数据集和其他外部路径仍保持原位置。

| 使用场景 | 操作 |
| --- | --- |
| 编辑、预检、提交训练 | 双击 `LP-LatentPilot.exe`。默认请求软件渲染，优先把显存留给训练 |
| 只看训练进度 | 在「任务队列」里点「轻量监视」，或者运行 `.\LP-LatentPilot.exe --monitor`。只保留原生监视窗口 |
| 点标题栏 − | 收到 Windows 任务栏，点击任务栏按钮还原。训练中自动切换到原生轻量监视，安全保留画布和撤销记录 |
| 仅启动或检查服务 | 运行 `.\LP-LatentPilot.exe --no-open` |
| 大工作流平移时 CPU 压力较大 | 等训练结束，关闭窗口后运行 `.\LP-LatentPilot.exe --gpu-ui`，允许 WebView2 硬件加速。训练设备不变 |

**关闭桌面窗口会退出本机训练服务，最小化会保留服务。** 点 ×、按 Alt+F4 或从托盘退出，空闲时保存草稿并直接退出。有执行中或排队任务时会显示[关闭确认](LP-Canvas/docs/用户节点手册.md#最小化和关闭桌面窗口)。选择「最小化到托盘」可继续训练，选择「停止并退出」会请求正常停止、尽量保存检查点，待服务退出后再关窗。排队任务保留，下次启动后手动恢复。默认选中「取消」。

桌面退出会断开连接同一服务的其他窗口。只想停一项任务可在队列点「正常停止」。浏览器版关闭标签页仍保留后台服务，可在「设置 → 资源与服务」中选择「退出服务」。

桌面画布和浏览器各自保存工作流页签、主题和最近草稿。要带入以前的草稿，请在原浏览器导出文件，再用「导入工作流」载入。也可以用 Ctrl + S 保存，在连接同一服务的另一端按 Ctrl + O 打开。手动切换轻量监视会先检查草稿，并在需要时提示清空撤销记录。自动切换遇到保存冲突、未完成的对话框或过大的撤销历史时，会保留当前画布。详见[操作说明](LP-Canvas/docs/用户节点手册.md#训练时减少界面占用)和[界面占用实测](LP-Canvas/docs/联调与复查.md#library14)。

启动器会复用现有服务。若管理页显示「当前服务仅支持单组」，请在任务全部结束、其他窗口不再使用服务后，关闭桌面窗口，等服务退出后重新打开 EXE。旧版启动器可用「设置 → 资源与服务 → 退出服务」。原条目仍可直接读取。

如需自选目录和端口，可运行 `.\LP-LatentPilot.exe --home "D:\LP-Data" --port 7360`。再次打开时沿用原参数。桌面数据存于服务目录的 `desktop-webview`，不同端口的草稿分开存储。启动器只复用目录、端口、画布和 Python 环境都匹配的实例。旧版或其他程序占用时，先从原地址查看任务，等任务结束后再退出原服务。启动诊断保存在服务目录下的 `startup-*.log`。

完整画布使用 [Microsoft WebView2 Evergreen 运行时](https://developer.microsoft.com/microsoft-edge/webview2/)，任务管理器会看到 `msedgewebview2.exe`。缺失时可用原生监视，安装或修复运行时后点击「返回画布」。启动器使用 `LP-Canvas\dist` 和已安装的 `local\runtime`。源码开发时也可使用相邻的 `LP-Trainer\.venv`，运行时无需 Node.js。请保留总目录结构，可给 EXE 创建桌面快捷方式。源码快照不含本机编译的 EXE、虚拟环境和静态产物。

## Linux 安装和启动

使用 [Linux x86_64 安装包](docs/Linux安装.md)，面向 NVIDIA CUDA 13.0。安装器内含独立 Python 和编译好的画布，首次安装按固定清单下载训练依赖。

```sh
sh ./LP-LatentPilot-0.5.0-linux-x86_64.run
~/LP-LatentPilot/LP-LatentPilot
```

服务器可以加 `--no-open` 仅启动服务，通过 SSH 转发访问画布。关闭画布后训练可继续运行。使用 `--stop` 关闭空闲服务。

## 从源码启动

以下示例适用于 Windows x64、PowerShell 7、Python 3.12、uv、Node.js 22.18+ 和 CUDA 13.0 版 PyTorch。首次安装会访问依赖源。使用现有开发环境时可直接执行最后的检查和启动命令。

1. 在 `LP-Trainer` 目录按[安装与检查](LP-Trainer/README.md#安装与检查)安装核心依赖，选择可编辑安装。再按[本地服务说明](LP-Trainer/README.md)安装 `requirements-service-win-cu130.txt`。
2. 回到总目录，构建画布并核对前后端。

```powershell
npm --prefix .\LP-Canvas ci
npm --prefix .\LP-Canvas run build
.\LP-Trainer\.venv\Scripts\python.exe -B tools\maintain.py check --live
```

3. 如需生成上述启动器，安装 MSVC x64 的 C++20 生成工具和 Windows 11 SDK，在总目录运行 `python -B tools\launcher\build.py`。首次构建从 NuGet 获取并核对 WebView2 SDK，离线缓存和许可见[开发说明](CONTRIBUTING.md#launcher)。也可直接使用原有 PowerShell 脚本启动画布，脚本遇到已占用的端口会退出。

```powershell
.\LP-Canvas\Start-Canvas.ps1
```

在右上角「设置 → 资源与服务」登记本地模型、数据集和输出目录。选择模板，核对底模和训练目标后点「预检」。预检不会下载模型。仅需离线编辑时，构建后打开 `LP-Canvas/dist/index.html` 即可。只使用命令行的用户可跳过画布和服务安装。

只想核对素材时，选「数据处理与预览」，绑定数据目录后点「预览数据」。无需准备模型、输出目录或 GPU。设置分件、共享增强或对比训练策略时，参见[组件与数据预览](LP-Canvas/README.md#组件与数据预览)。

快速复测可从顶部「工作流模板 → 更多示例」选择「MOSS · INT8 测速」，使用独立配置实际训练 152 步。旧工作流和原生配置未指定计算模式时保持确定性。新建「训练加速」节点默认智能自动，预检会列出本机加速方案。CUDA 和 BF16 环境可选 BF16 加速或实验性 INT8 加速。启用条件和完整续训要求见[训练指南](LP-Trainer/docs/05-MOSS训练指南.md#训练计算模式)，负载与计时口径见[实测记录](LP-Trainer/experiments/0.3.1-dev1训练加速验证.md)。

## 进一步阅读

- [MOSS 算子设置与显存规划](LP-Trainer/docs/05-MOSS训练指南.md#operator-options)
- [训练融合算子与测速](LP-Trainer/experiments/0.4.0-dev9融合算子实测.md) · [新模板、显存和速度实测](LP-Trainer/experiments/0.4.0-dev8多底模与显存验证.md) · [画布联调与复查](LP-Canvas/docs/联调与复查.md)
- [画布操作与启动选项](LP-Canvas/README.md) · [MOSS 训练指南](LP-Trainer/docs/05-MOSS训练指南.md) · [诊断与恢复](LP-Trainer/docs/09-诊断与故障恢复.md)
- [前后端职责](LP-Trainer/docs/10-双项目架构.md) · [节点设计](LP-Trainer/docs/11-训练画布与节点.md) · [本地服务协议](LP-Trainer/docs/12-本地服务与任务协议.md)
- [开发、版本维护与回归检查](CONTRIBUTING.md) · [画布变更](LP-Canvas/CHANGELOG.md) · [引擎变更](LP-Trainer/CHANGELOG.md)
- [画布第三方说明](LP-Canvas/THIRD_PARTY.md) · [引擎和模型来源](LP-Trainer/THIRD_PARTY.md)
