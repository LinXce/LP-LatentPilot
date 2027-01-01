# LP-LatentPilot

**面向扩散模型的本地可视化微调工作台。** 通过 LP-Canvas 编排工作流，使用 LP-Trainer 执行训练和采样。

最近的架构复查、修复及验证边界见[联调与复查](LP-Canvas/docs/联调与复查.md)。

在本机用节点画布、[训练面板](LP-Canvas/docs/用户节点手册.md#training-panel)或命令行训练 LoRA 和 LoKr。可选 MOSS-Image Base、MOSS-Image SFT、[Anima Base](LP-Trainer/docs/17-Anima.md) 和 [Krea 2](LP-Trainer/docs/18-Krea2.md)，共八种组合。可以先核对模型来源和有效参数，排队后查看[训练进度、样图、权重和保存点](LP-Canvas/docs/用户节点手册.md#results)。

从[用户节点手册](LP-Canvas/docs/用户节点手册.md)查找节点接线、参数默认值和范围。第一次使用可在侧栏点「新建工作流」，按底模选择[快速试训](LP-Canvas/docs/用户节点手册.md#start)，在「训练准备」集中设置模型、数据、输出和常用参数。需要分别控制注意力层和 FFN 时，可试用「分组 LoRA · ATTN 与 FFN」模板，或查看[六步示例和验证方法](LP-Trainer/docs/15-精细化训练与验证.md)。

| 子项目 | 当前版本 | 可独立使用的功能 |
| --- | --- | --- |
| [LP-Canvas](LP-Canvas/README.md) | 0.2.28 | 53 类节点、3 组底模，每组可选快速试训或常规训练，支持离线编辑。接入引擎后可管理模型、数据集和工作流，浏览图片与文本标签，预检、排队、查看设备和完整曲线 |
| [LP-Trainer](LP-Trainer/README.md) | 0.4.30 | 原生 TOML、CLI、按目标组装组件、模型与数据检查、训练、按提示词设置采样尺寸、独立保存权重和续训状态，按需导出 EMA 权重。按需启用本地 API |

右键保存节点预设，或多选节点封装为子工作流。预检时可查看训练用时和存储预估。训练中可暂停、保存、临时采样或约定停止轮次。打开[生图采样](LP-Canvas/docs/用户节点手册.md#sampling)，直接从模型管理选底模，可选本地 LoRA 或 LoKr 试一张图，也可切到「权重对比」生成矩阵。无需训练记录，已有任务可用于复用参数和导出权重。也可以直接[检查已有的 LoRA 或 LoKr](LP-Canvas/docs/用户节点手册.md#inspect-weights)。手动采样只在确认后使用空闲设备。

导入素材后，在图库做[数据集质量检查](LP-Canvas/docs/用户节点手册.md#dataset-quality)。训练前可以在「训练加速」用[本机测速](LP-Canvas/docs/用户节点手册.md#local-tuning)比较当前设备上的更新速度和显存开销。需要腾出空间时，在[设置 → 存储空间](LP-Canvas/docs/用户节点手册.md#storage)查看占用并按需清理共享编码缓存。

从侧栏打开[模型和数据集管理](LP-Canvas/docs/用户节点手册.md#resources)。三个资源库都支持跨页搜索、按更新时间、访问时间或首字母排序。一个模型可保存多套本地路径，每套可分别指定管线、权重、编码器、分词器和 VAE。图片和文本标签配成图文对，组成「数据集」。把一个或多个数据集接入「数据集处理」，按[分辨率或 MP](LP-Canvas/docs/用户节点手册.md#size-mode)设置每张图的像素上限，再选择是否分桶并设置 Token 上限。支持逐项检查、整组接入和一次撤销。要在多条分支共享加速策略，在「训练加速」选「自定义」并点「拆出融合算子」，详见[融合算子节点](LP-Canvas/docs/用户节点手册.md#node-kernels)。

新建工作流时可在[训练加速](LP-Canvas/docs/用户节点手册.md#node-runtime)直接选择策略和预算。先用「智能自动」，需要单独调节时再拆出算子。正式预检会核对硬件、模型、数据与本机测速。

六类算子可以并排连接「训练加速」，包括 LoRA / LoKr、低精度计算、FFN、注意力、归一化与位置编码、权重搬运。第七类[优化器算子](LP-Canvas/docs/用户节点手册.md#node-muon_kernel)连接「优化器与学习率」。在预检中展开「候选算子」查看原因，结束后在日志中核对「算子实测」。参见 [LoKr 训练与加速](LP-Trainer/docs/08-LoKr训练.md)。

### 低显存训练

先按底模和训练用途选择模板，再在「训练加速 → 显存档位」选择 **24、16、8 或 4 GB**。四档的规划预算依次为 21、13、6、2.75 GiB。切档保留当前分辨率、秩、批量、优化器和输出名。预算可手动修改，实际峰值受显卡、权重和素材影响。原来的极限样例保留为「MOSS · 512 试训」。参见[节点手册](LP-Canvas/docs/用户节点手册.md#low-vram)和[MOSS 显存设置](LP-Trainer/docs/05-MOSS训练指南.md#low-vram)。

### 编辑和保存工作流

用顶部的「+」新建页签，按 Ctrl + O 打开本地工作流。双击页签可改名。Ctrl + S 首次确认名称，再次保存会更新原条目。Ctrl + Shift + S 另存副本。要交换文件，选「工作流 → 导出工作流」。

套件默认把工作流保存为项目根目录 `workflows/` 下的独立 `.lpflow.json` 文件。可在「设置 → 存储空间 → 工作流目录」更改位置，确认后自动迁移。右键点已保存的页签，选「打开本地文件夹」即可定位并选中文件。支持在目录内自建分组、移动和重命名。首次升级会备份旧数据库并迁移已保存工作流，详见[文件、草稿与恢复](LP-Canvas/docs/用户节点手册.md#workflow-files)。

排队后可以继续修改画布。任务的「快照」保留提交时的工作流和训练参数。成功训练的独立目录中有 `workflow.lpflow.json`、`config.toml`、记录实际参数的 `resolved.json` 和 `exports/` 下的微调权重。详见[任务输出说明](LP-Canvas/docs/用户节点手册.md#results)。

### 让自己的 Agent 编辑工作流

在模型、数据集或工作流管理里选中条目，点「复制给 Agent」，把引用和修改要求发给你使用的本地 Agent。它可以用根目录的 `lp-agent.cmd` 直接修改资源库，也可以用可选的 [MCP 工具](LP-Trainer/docs/19-Agent接入.md#mcp)。先预览，校验条目版本后再保存。旧版本可恢复，不会自动开始训练。详见[接入与操作示例](LP-Trainer/docs/19-Agent接入.md)。

两个子项目共用一个源码目录，各自构建、测试和编号。当前配套使用 API v1、工作流格式 1 和原生配置格式 1。引擎负责参数校验和任务执行，画布通过本地服务访问引擎。

## Windows 启动器

**从旧版升级**　若以前使用用户目录下的 `.lp-trainer`，请在首次启动前关闭旧服务，按[迁移说明](LP-Trainer/docs/14-独立安装与验收.md#portable-home)复制数据。原目录保留，不会自动合并两个库。

已有引擎环境和画布构建时，双击总目录的 **LP-LatentPilot.exe** 打开独立桌面窗口。它连接 `127.0.0.1:7357`，不会打开系统浏览器或终端。再次双击会唤回同一服务的窗口。套件根据安装位置使用同级的四个数据目录。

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

**关闭桌面窗口会退出本机训练服务，最小化会保留服务。** 点 ×、按 Alt+F4 或从托盘退出，空闲时保存草稿并直接退出。有执行中或排队任务时会显示[关闭确认](LP-Canvas/docs/用户节点手册.md#desktop-exit)。选择「最小化到托盘」可继续训练，选择「停止并退出」会请求正常停止、尽量保存检查点，待服务退出后再关窗。排队任务保留，下次启动后手动恢复。默认选中「取消」。

桌面退出会断开连接同一服务的其他窗口。只想停一项任务可在队列点「正常停止」。浏览器版关闭标签页仍保留后台服务，可在「设置 → 资源与服务」中选择「退出服务」。

桌面画布和浏览器各自保存工作流页签、主题和最近草稿。要带入以前的草稿，请在原浏览器导出文件，再用「导入工作流」载入。也可以用 Ctrl + S 保存，在连接同一服务的另一端按 Ctrl + O 打开。手动切换轻量监视会先检查草稿，并在需要时提示清空撤销记录。自动切换遇到保存冲突、未完成的对话框或过大的撤销历史时，会保留当前画布。详见[操作说明](LP-Canvas/docs/用户节点手册.md#monitor)和[界面占用实测](LP-Canvas/docs/联调与复查.md#library14)。

启动器会复用现有服务。若管理页显示「当前服务仅支持单组」，请在任务全部结束、其他窗口不再使用服务后，关闭桌面窗口，等服务退出后重新打开 EXE。旧版启动器可用「设置 → 资源与服务 → 退出服务」。原条目仍可直接读取。

如需自选目录和端口，可运行 `.\LP-LatentPilot.exe --home "D:\LP-Data" --port 7360`。再次打开时沿用原参数。桌面数据存于服务目录的 `desktop-webview`，不同端口的草稿分开存储。启动器只复用目录、端口、画布和 Python 环境都匹配的实例。旧版或其他程序占用时，先从原地址查看任务，等任务结束后再退出原服务。启动诊断保存在服务目录下的 `startup-*.log`。

完整画布使用 [Microsoft WebView2 Evergreen 运行时](https://developer.microsoft.com/microsoft-edge/webview2/)，任务管理器会看到 `msedgewebview2.exe`。缺失时可用原生监视，安装或修复运行时后点击「返回画布」。启动还需要相邻的 `LP-Trainer\.venv` 和 `LP-Canvas\dist`，运行时无需 Node.js。请保留总目录结构，可给 EXE 创建桌面快捷方式。源码快照不含本机编译的 EXE、虚拟环境和静态产物。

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

- [训练融合算子与测速](LP-Trainer/experiments/0.4.0-dev9融合算子实测.md) · [新模板、显存和速度实测](LP-Trainer/experiments/0.4.0-dev8多底模与显存验证.md) · [画布联调与复查](LP-Canvas/docs/联调与复查.md)
- [画布操作与启动选项](LP-Canvas/README.md) · [MOSS 训练指南](LP-Trainer/docs/05-MOSS训练指南.md) · [诊断与恢复](LP-Trainer/docs/09-诊断与故障恢复.md)
- [前后端职责](LP-Trainer/docs/10-双项目架构.md) · [节点设计](LP-Trainer/docs/11-训练画布与节点.md) · [本地服务协议](LP-Trainer/docs/12-本地服务与任务协议.md)
- [开发、版本维护与回归检查](CONTRIBUTING.md) · [画布变更](LP-Canvas/CHANGELOG.md) · [引擎变更](LP-Trainer/CHANGELOG.md)
- [画布第三方说明](LP-Canvas/THIRD_PARTY.md) · [引擎和模型来源](LP-Trainer/THIRD_PARTY.md)
