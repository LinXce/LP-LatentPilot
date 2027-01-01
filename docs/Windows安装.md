# LP-LatentPilot 0.5.0 · Windows 本地整合包

整合包包含 LP-Trainer 0.5.0、LP-Canvas 0.3.0、桌面启动器和独立 Python。用于本机安装与验收。底模、数据集和训练记录都留在用户自己的磁盘上。插图授权及第三方依赖的再分发条件尚待核对，请勿对外发布本包。

## 从空目录启动

1. 使用 Windows x64，在本地可写磁盘上将 ZIP **完整解压到新目录**。不要直接在压缩包中启动，不要覆盖原来的项目。首次离线安装建议预留 10 GiB 以上，模型、训练缓存和输出还需另计。可用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 对照 ZIP 旁边的校验文件。
2. 双击解压后的 `LP-LatentPilot.exe`。向导显示显卡、总显存、内存、项目盘剩余空间和 WebView2 信息。桌面画布使用 Windows WebView2 Runtime。此包的 GPU 训练环境为 PyTorch 2.13.0+cu130，需要兼容的 NVIDIA 显卡和驱动。
3. 选择「使用随包离线依赖」，点击「安装并继续」。安装器在 `local` 下建立新环境，逐一校验文件，在独立进程中验证导入成功后才切换。无需配置系统 Python、Node.js 或浏览器。若使用精简安装器，需手动选择并确认联网，从 PyTorch 和 PyPI 安装固定版本的依赖。离线失败不会自动转为联网。
4. 存储位置留空则使用项目目录，`user` 保存服务配置、队列和资源索引，`workflows`、`output`、`cache` 分别存放工作流、输出和缓存。初次使用也可选择项目外的专用空目录。已有工作区会原样保留。
5. 底模可以跳过。选择 ComfyUI 根目录，可检查其中的模型和分词器。只选择 `models` 时不会访问同级的分词器目录。Krea 2 还可以另选 Qwen3-VL-4B-Instruct 目录。扫描不下载、不复制模型。**只勾选需要登记的底模**，模型目录授权以所选目录为单位。已有同配置条目直接复用，同名不同配置创建新条目。
6. 打开画布，新建对应底模的工作流，绑定本地模型和数据集，核对保存位置，点击「预检」。向导核对组件路径、配置和权重文件头，训练预检还会核对实际文件内容。若多个版本共用同一份主权重，请按本地模型的实际版本选择。操作细节见包内 `LP-Canvas/docs/用户节点手册.md`。

## 检查与修复

包内的 `LP-Canvas/docs/用户节点手册.md`、`LP-Trainer/docs` 和 `LP-Trainer/experiments` 提供操作指南和实测记录。指向开发工具、测试和画布源码的链接适用于完整源码目录。

- 在底栏点连接状态，选「环境检查」查看版本差异。常规检查不启动训练，实际检测 CUDA 和全部文件校验均需主动点击。
- 先正常退出训练器，按住 **Shift** 双击 EXE，或运行 `.\LP-LatentPilot.exe --setup`。若有其他服务或命令行训练在使用这套环境，请等它们结束再修复。重新安装会将上一个独立运行环境保留在 `local/runtime-backup-…`，不会修改开发环境 `LP-Trainer/.venv`。
- 「导出诊断」使用新的 JSON 文件名。报告只包含环境摘要，不包含模型路径、提示词、日志、用户目录和训练数据。
- 移动整个目录时应连同 `local` 和工作区一起复制。外部模型与数据集保留原路径，需要时在画布内重新绑定。自定义存储目录更换盘符后，按住 Shift 打开向导，选择含原 `.latentpilot-home.json` 的目录。请保留这份标识和项目里的 `local/workspace.json`。路径失效时不自动生成新的空工作区。
- 关闭安装器中断首次设置后，再次双击可接续。已经完成安装后，正常双击直接打开桌面端。

## 命令行

以下命令从解压后的项目根目录执行。检查时无需开启服务。首次安装之前，环境检查会提示未就绪。

```powershell
$bootstrap = '.\local\installer\python\python.exe'
& $bootstrap -I -B -X utf8 tools/setup.py --check
& $bootstrap -I -B -X utf8 tools/setup.py --install --source offline
& $bootstrap -I -B -X utf8 tools/setup.py --check --files --cuda
& .\local\runtime\python.exe -I -B -X utf8 -m lp_trainer doctor
```

使用 `--check --report` 时指定一个尚不存在的 JSON 绝对路径。显式联网安装使用 `--install --source online`。交互向导和命令行使用同一套安装逻辑。在新项目中，也可在服务第一次运行前用 `--storage` 选择空目录。指定 `--home` 启动服务时，该进程使用显式目录。

`suite.json` 记录整合包中应用与引导文件的 SHA-256。它和包外校验文件用于发现传输或保存错误，不能证明来源。只运行来自可信构建的完整文件。
