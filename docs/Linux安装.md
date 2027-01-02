# LP-LatentPilot · Linux 安装

[English](../LP-Canvas/docs/Linux.en.md)

请在 [GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases) 的 Assets 中选择 `LP-LatentPilot-…-linux-x86_64.run`。没有对应附件时可[从源码安装](https://github.com/LinXce/LP-LatentPilot#从源码启动)。更新时选新的空目录，保留原安装和工作区。源码版的 Git 更新命令不用于安装版。

适用于 **Linux x86_64 和 NVIDIA 显卡**。安装器内含 LP-Canvas、LP-Trainer 和独立的 Python 3.12。只提供 CUDA 13.0 环境，缺少显卡或驱动时会给出提示。底模、数据集、用户工作流均不随包分发。

## 准备

- 需要 glibc 2.28 或更高版本、libstdc++、常用 GNU 工具、tar、gzip 和系统 CA 证书。建议使用 Ubuntu 22.04 或 24.04 的常规桌面或服务器环境。暂不提供 ARM、Alpine 或 AMD ROCm 版。
- 运行 `nvidia-smi` 确认 GPU 可见，驱动为 R580 或更高版本。显卡还需受所配 PyTorch 构建支持。参阅 [NVIDIA CUDA 兼容范围](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) 和 [PyTorch 构建列表](https://pytorch.org/get-started/previous-versions/)。
- 首次安装会获取约 **2.65 GiB** 的固定依赖。安装盘建议留出 12 GiB 以上空间，另为模型、缓存和训练输出留足空间。临时目录需可执行并有约 400 MiB 可用空间。
- 无需 sudo、系统 Python、Node.js 或全局 pip。请使用日常训练的普通用户。安装过程不会替换 NVIDIA 驱动或系统 CUDA。

## 安装和启动

进入文件所在目录。以下用 0.6.63 的文件名举例，运行时按实际收到的文件名替换。若同时收到校验文件，先执行第一行。请从可信来源取得安装文件和校验值。

```sh
sha256sum -c LP-LatentPilot-0.6.63-linux-x86_64.run.sha256
sh ./LP-LatentPilot-0.6.63-linux-x86_64.run
~/LP-LatentPilot/LP-LatentPilot
```

新版安装器按系统语言使用简体中文或 English。加 `--lang zh-CN` 或 `--lang en` 可指定安装语言，首次打开画布沿用该选择。已在浏览器选择的语言优先。联网安装会根据缓存估算剩余下载量，安装前再次核对固定文件的 SHA-256。

默认安装到 `~/LP-LatentPilot`。需要放在其他磁盘时加 `--prefix "/mnt/ssd/LP-LatentPilot"`，请选择新目录或空目录。已存在的非空目录会保留。安装时会先检查驱动，再下载、校验、安装和检查运行环境。验证通过后才会将项目放入目标目录。

有桌面时会创建当前用户的应用菜单入口。优先用 Chromium 或 Chrome 的独立应用窗口，默认关闭该窗口的 GPU 加速。若不可用，尝试用系统默认浏览器打开本机画布。也可手动访问 `http://127.0.0.1:7357/`。模型和数据集的目录选择优先使用 Zenity，在 X11 或 XWayland 下也可以使用内置 Tk。文件定位需桌面提供 FileManager1 和 gdbus。

在「模型管理」中导入 ComfyUI 模型、扫描本地目录或手动添加底模。建立数据集后，选择底模对应的「快速试训」，先执行「预检」。更多操作见安装目录的 `LP-Canvas/docs/用户节点手册.md`。

### 常用安装选项

| 选项 | 用途 |
| --- | --- |
| `--help` | 查看安装选项 |
| `--lang en` 或 `--lang zh-CN` | 指定安装提示和画布首次启动的语言，可与 `--help` 或 `--verify` 一起使用 |
| `--verify` | 仅核对包内数据的 SHA-256，不安装或下载。整包完整性请用独立校验文件核对 |
| `--official` | 跳过镜像，直接用 PyTorch 和 PyPI 官方源。默认先用镜像，失败回退官方源 |
| `--wheel-dir /mnt/wheels` | 仅使用指定目录的固定依赖，缺失、大小或哈希不符即停止。目录不会被修改 |
| `--prepare` | 为尚未挂载 GPU 的机器预装同一套 CUDA 依赖，跳过显卡检查。挂载后必须用 `--diagnose` 核对显卡 |
| `--no-desktop` | 跳过应用菜单快捷方式 |
| `--start` | 安装成功后直接启动 |

下载中断后重跑相同命令即可续传。安装目录的同级隐藏目录 `.lp-latentpilot-cu130` 用于下载缓存和互斥锁，成功后清理已验证的下载文件。安装器仅接受内置清单指定的依赖和 SHA-256。若 `/tmp` 禁止执行程序，可先设置可执行的私有目录，例如 `mkdir -p "$HOME/.cache/lp-tmp"`，再用 `TMPDIR="$HOME/.cache/lp-tmp" sh ./LP-LatentPilot-0.6.63-linux-x86_64.run`。

若所在网络需要代理，请在运行安装器的终端配置 `https_proxy`，并将 `127.0.0.1,localhost` 加入 `no_proxy`。出现证书错误时先检查系统时间和 CA 证书。安装包不会关闭 HTTPS 验证。

## 运行与关闭

以下命令在安装目录执行。

| 命令 | 用途 |
| --- | --- |
| `./LP-LatentPilot` | 启动或连接本目录的服务，打开画布 |
| `./LP-LatentPilot --no-open` | 仅启动本机服务 |
| `./LP-LatentPilot --monitor` | 打开轻量监视页 |
| `./LP-LatentPilot --status` | 核对服务身份与状态 |
| `./LP-LatentPilot --diagnose` | 查看依赖版本、驱动可用性和显卡信息 |
| `./LP-LatentPilot --stop` | 只关闭当前项目的空闲服务。有训练、排队、量化、测速或生图采样时会拒绝关闭。需要中止时请在画布确认退出服务 |
| `./LP-LatentPilot --shortcut` | 移动目录后重建应用菜单入口 |

关闭画布不会终止服务或训练。自定义 `--port` 或 `--home` 时，查询与关闭也需使用相同参数。默认监听回环地址，工作流、配置、模型、缓存和输出均使用项目内目录或已经指定的本地路径。移动整个项目之前先停止服务，保留目录结构、文件权限与软链接。移动后复查资源库内的绝对路径。

### 无桌面服务器

在服务器上使用前台模式，授权已存在的目录。参数可以重复。请仅授权训练需要的目录。

```sh
~/LP-LatentPilot/LP-LatentPilot --serve --no-picker --models /mnt/models --data /mnt/datasets
```

在自己的电脑上另开终端，建立本地隧道。将 `user@server` 换成服务器的 SSH 账号和地址。

```sh
ssh -N -L 127.0.0.1:7357:127.0.0.1:7357 user@server
```

在本机浏览器打开 `http://127.0.0.1:7357/`，保持服务进程与隧道运行。若需要跨 SSH 会话保留前台进程，可在服务器的 tmux 会话中启动。请勿把本地训练接口直接暴露到公网。

## 运行时来源

内置 CPython 来自 [Python Build Standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215)。对应构建的运行时许可说明已收录在 `tools/linux/THIRD_PARTY.txt`。依赖的版本、来源和校验值见 `tools/linux/wheels.json`。第三方说明位于 `LP-Trainer/THIRD_PARTY.md`、`LP-Canvas/THIRD_PARTY.md` 与各依赖的许可证目录。Linux 安装器独立分发，不能应用 Windows 更新 ZIP。
