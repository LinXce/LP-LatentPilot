# LP-Training-Suite

在本机用节点画布或命令行训练 LoRA 和 LoKr。可选 MOSS-Image Base、MOSS-Image SFT、[Anima Base](LP-Trainer/docs/17-Anima.md) 和 [Krea 2](LP-Trainer/docs/18-Krea2.md)，共八种组合。可以先核对模型来源和有效参数，排队后查看训练进度、样图、权重和保存点。

从[用户节点手册](LP-Canvas/docs/用户节点手册.md)查找节点接线、参数默认值和范围。第一次使用可从[六节点训练工作流](LP-Canvas/docs/用户节点手册.md#start)开始。需要分别控制注意力层和 FFN 时，可试用「分组 LoRA · ATTN 与 FFN」模板，或查看[六步示例和验证方法](LP-Trainer/docs/15-精细化训练与验证.md)。

| 子项目 | 当前版本 | 可独立使用的功能 |
| --- | --- | --- |
| [LP-Canvas](LP-Canvas/README.md) | 0.2.0-dev.10 | 42 类节点、14 个模板、离线编辑。接入引擎后可管理模型、数据集和工作流，预览、预检、排队、对照和恢复 |
| [LP-Trainer](LP-Trainer/README.md) | 0.4.0.dev10 | 原生 TOML、CLI、按目标组装组件、模型与数据检查、训练、采样、保存和恢复。按需启用本地 API |

常用路径可以在[本机资源库](LP-Canvas/docs/用户节点手册.md#resources)保存，选中节点即可填入。要在多条分支共享加速策略，在「运行资源」点「拆出融合算子」，详见[融合算子节点](LP-Canvas/docs/用户节点手册.md#node-kernels)。

两个子项目共用一个源码目录，各自构建、测试和编号。当前配套使用 API v1、工作流格式 1 和原生配置格式 1。引擎负责参数校验和任务执行，画布通过本地服务访问引擎。

## 从源码启动

以下示例适用于 Windows x64、PowerShell 7、Python 3.12、uv、Node.js 22.18+ 和 CUDA 13.0 版 PyTorch。首次安装会访问依赖源。使用现有开发环境时可直接执行最后的检查和启动命令。

1. 在 `LP-Trainer` 目录按[安装与检查](LP-Trainer/README.md#安装与检查)安装核心依赖，选择可编辑安装。再按[本地服务说明](LP-Trainer/README.md)安装 `requirements-service-win-cu130.txt`。
2. 回到总目录，构建画布并核对前后端。

```powershell
npm --prefix .\LP-Canvas ci
npm --prefix .\LP-Canvas run build
.\LP-Trainer\.venv\Scripts\python.exe -B tools\maintain.py check --live
```

3. 检查通过后，在总目录启动画布。默认打开 `http://127.0.0.1:7357/`。服务数据默认保存在当前用户的 `.lp-trainer` 目录。

```powershell
.\LP-Canvas\Start-Canvas.ps1
```

在右上角「设置 → 资源与服务」登记本地模型、数据集和输出目录。选择模板，核对底模和训练目标后点「预检」。预检不会下载模型。仅需离线编辑时，构建后打开 `LP-Canvas/dist/index.html` 即可。只使用命令行的用户可跳过画布和服务安装。

关闭浏览器后服务仍可继续训练。结束任务请用「正常停止」，等保存完成后再退出服务。

只想核对素材时，选「数据处理与预览」，绑定数据目录后点「预览数据」。无需准备模型、输出目录或 GPU。设置分件、共享增强或对比训练策略时，参见[组件与数据预览](LP-Canvas/README.md#组件与数据预览)。

快速复测可从顶部工作流菜单选择「MOSS 16 GB · INT8 测速」，使用独立配置实际训练 152 步。旧模板和未指定「训练计算模式」的任务默认保持确定性。CUDA 和 BF16 环境可选 BF16 加速或实验性 INT8 加速。启用条件和完整续训要求见[训练指南](LP-Trainer/docs/05-MOSS训练指南.md#训练计算模式)，负载与计时口径见[实测记录](LP-Trainer/experiments/0.3.1-dev1训练加速验证.md)。

## 进一步阅读

- [训练融合算子与测速](LP-Trainer/experiments/0.4.0-dev9融合算子实测.md) · [新模板、显存和速度实测](LP-Trainer/experiments/0.4.0-dev8多底模与显存验证.md) · [画布联调与复查](LP-Canvas/docs/联调与复查.md)
- [画布操作与启动选项](LP-Canvas/README.md) · [MOSS 训练指南](LP-Trainer/docs/05-MOSS训练指南.md) · [诊断与恢复](LP-Trainer/docs/09-诊断与故障恢复.md)
- [前后端职责](LP-Trainer/docs/10-双项目架构.md) · [节点设计](LP-Trainer/docs/11-训练画布与节点.md) · [本地服务协议](LP-Trainer/docs/12-本地服务与任务协议.md)
- [开发、版本维护与回归检查](CONTRIBUTING.md) · [画布变更](LP-Canvas/CHANGELOG.md) · [引擎变更](LP-Trainer/CHANGELOG.md)
- [画布第三方说明](LP-Canvas/THIRD_PARTY.md) · [引擎和模型来源](LP-Trainer/THIRD_PARTY.md)
