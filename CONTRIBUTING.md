# 开发与版本维护

在总目录统一跟踪源码，保留两边现有的构建命令和版本号。涉及 API、节点、字段、默认值或工作流的改动应同时包含两端实现、兼容性测试和迁移说明。

## 许可与贡献

LP-LatentPilot 的原创代码和文档采用 [MIT 许可](LICENSE)。提交前请确认有权贡献相应内容。引用或引入第三方材料时，记录来源、版本、用途和适用许可，保留原声明，分别更新 [LP-Canvas](LP-Canvas/THIRD_PARTY.md) 或 [LP-Trainer](LP-Trainer/THIRD_PARTY.md) 的清单。模型、数据、个人工作流、训练日志、访问令牌和未确认可公开的素材请留在本机。

根目录的 `LICENSE` 是项目许可原文。[引擎随附副本](LP-Trainer/licenses/LP-LatentPilot-MIT.txt) 用于 Python 发行物和桌面程序。维护检查负责核对两个文件、画布和引擎的许可声明。公开源码前另行检查插图、依赖和各平台运行时的来源及分发范围。

改动说明请列明用户能观察到的变化、复现条件、已验证范围和限制。修复问题尽量附上能复现原问题的最小用例。测试使用隔离目录，声明使用模拟设备还是实机，避免将用户数据和本机绝对路径带入示例。

## 哪些文档需要提交

用户指南、接口与架构说明、变更日志、第三方来源和可复现的测试代码随项目维护。个人计划、逐轮复查记录、机器测量数据和实验报告请放在项目的 `local/` 下。新增公开文档时，确认链接在全新检出后仍可打开。实验脚本及其用法可保留在 `LP-Trainer/experiments/` 的子目录中。

## 按改动范围选择检查

日常按影响范围选用下面的命令。文档与样式做局部核对，普通功能运行模块和关联测试，核心逻辑与架构变更做受影响流程的专项联调。同批交付的前端、后端和启动器计为一个版本。每四版轻量复查累计改动，修复后复测相关场景。只有用户明确要求时才做全量回归。

以下命令在总目录用 PowerShell 7 执行。维护工具只需要 Python 3.12 或 3.13 标准库。需要运行代码时先按[安装说明](README.md#从源码启动)准备对应环境。全量回归包括下列检查、[完整浏览器联调](#browser-checks)和 [Windows 启动器验收](#launcher)。

```powershell
python -B tools\maintain.py check
python -B -m unittest discover -s tests -v
python -B tools\maintain.py check --live
npm --prefix .\LP-Canvas test
npm --prefix .\LP-Canvas run format:check
npm --prefix .\LP-Canvas run build
Push-Location -LiteralPath .\LP-Trainer
try {
    .\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -v
} finally {
    Pop-Location
}
```

- `check` 核对 MIT 许可、画布包与锁文件、引擎版本、组件矩阵、默认组合字段及协议样例。`--live` 另用相邻的引擎环境生成全部组合目录，逐项与画布内置目录比较。检查不会启动服务、训练或下载模型。
- 改参数定义时，先在引擎侧维护原生配置和 `schema.json`，核对变更后重新导出画布目录。不要单独修改画布副本来消除报错。
- 改协议时，同步两端 `tests/contract-v*.json`。新增不兼容协议须规定旧工作流的读取和错误提示，并覆盖离线编辑与重新连接。
- 影响服务或界面时按[浏览器联调步骤](#browser-checks)建立独立 CPU 测试目录。日常选择受影响的场景，复查时覆盖队列、重启、同名任务、停止、采样与恢复等完整流程。实机验证另用空闲设备和单独的数据目录。
- 在空闲 CUDA 设备上复查算子时，可在独立的 PowerShell 会话里设置 `$env:LP_TEST_CUDA = '1'` 再执行引擎测试。与测速、队列、启动器和浏览器训练用例顺序运行。
- `check-storage` 只操作临时服务目录中的合成缓存。清理前会检查整机 CPU 和 CUDA 训练锁，即使另一个任务使用不同的测试目录，也会返回 409。遇到设备忙时，保留原任务，等两种设备都空闲后再单独复测。`check-tuning` 需要所选训练设备空闲，用独立微型管线确认测速不入队、应用后的配置正确且可撤销。

<a id="browser-checks"></a>

### 浏览器联调

准备好引擎服务依赖、画布构建结果和 Chrome 或 Edge。在 `LP-Canvas` 目录运行以下 PowerShell 命令，创建独立的小型 CPU 测试管线。按改动范围选择场景，示例只检查节点手册。

```powershell
$engine = (Resolve-Path '..\LP-Trainer').Path
$env:LP_PYTHON = Join-Path $engine '.venv\Scripts\python.exe'
$env:LP_FIXTURE = Join-Path $engine ('local\test-' + [guid]::NewGuid().ToString('N'))
Push-Location -LiteralPath $engine
try {
    & $env:LP_PYTHON -B -X utf8 -c "from tests.fixtures import tiny_pipeline; from pathlib import Path; import os; p=Path(os.environ['LP_FIXTURE']); tiny_pipeline(p); (p/'runs').mkdir(exist_ok=True)"
    if ($LASTEXITCODE) { throw '生成微型管线失败' }
} finally { Pop-Location }
npm run test:e2e -- check-manual
```

可用 `CHROME_PATH` 指定浏览器，用 `LP_CANVAS_DIST` 指定独立画布目录。需要完整浏览器联调时执行 `npm run test:e2e` 和 `npm run test:dev`。使用真实设备的测试另用授权的测试目录，避免连接用户正在使用的服务。

### 离线检查简洁配置与显存调度

在总目录运行。界面检查使用上面构建好的 `LP-Canvas/dist` 和独立浏览器上下文，不连接本机服务。显存与设备检查使用模拟数据，不载入训练权重。两项都不运行训练，结果也不能用来判断显存峰值、速度或真实硬件支持。

```powershell
Push-Location -LiteralPath .\LP-Canvas
try {
    node tools/check-simple-config.mjs
} finally {
    Pop-Location
}
Push-Location -LiteralPath .\LP-Trainer
try {
    .\.venv\Scripts\python.exe -B -m unittest tests.test_hardware_policy tests.test_memory_scheduling
} finally {
    Pop-Location
}
```

### Agent 编辑与 MCP

编辑器使用[本机 JSON 接口](LP-Trainer/docs/19-Agent接入.md)，更新时覆盖库版本冲突、原位修改和备份恢复。先在 LP-Trainer 目录执行以下测试。MCP 客户端需要已按接入指南安装独立环境。测试使用临时资源库。完整回归时同时运行这两组测试。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest -v tests.test_agent tests.test_library
.\.venv\Scripts\python.exe -B -X utf8 -m unittest -v tests.test_workflow_files tests.test_service_http
.\local\mcp-env\Scripts\python.exe -B -X utf8 -m unittest -v tests.test_agent_mcp
```

在画布目录按[联调说明](#browser-checks)生成微型管线后执行 `npm run test:e2e -- check-agent`。检查代理命令、剪贴板失败回退、返回窗口刷新、草稿隔离及实际预检参数。此场景也会随默认浏览器套件运行。

涉及工作流存储时，在画布目录运行 `npm run test:e2e -- check-workflow-files check-workflow-menu check-workflow-pages check-workflow-picker`。使用一次性服务目录验证文件名、移位、复制、备份、冲突和清空测试浏览器缓存后的恢复。测试不会在用户桌面打开资源管理器。升级演练先用 SQLite 备份接口取副本，核对迁移前后的图、条目编号、修订和访问时间，再从文件重建副本索引。参见[文件迁移约定](LP-Trainer/docs/12-本地服务与任务协议.md#workflow-files)。

### 交互性能诊断

在套件根目录执行。两项测量可以单独运行，跨版本对照时请在同一台空闲机器上串行运行。

```powershell
npm --prefix .\LP-Canvas run measure:gestures
Push-Location -LiteralPath .\LP-Trainer
try {
    .\.venv\Scripts\python.exe -B -X utf8 tools\benchmark_ui_reads.py
} finally {
    Pop-Location
}
```

第一条命令使用画布的生产构建和无头浏览器，以软件渲染方式检查拖动、平移、缩放和概览切换。无需启动引擎。默认使用经典浅色主题，预热后测 5 次取中位数。可设置环境变量 `LP_DESIGN` 为 `classic` 或 `minimal`，`LP_REPEAT` 为 1 至 20，`LP_CANVAS_DIST` 为待测构建的绝对目录。

第二项使用装有服务依赖的开发环境，在临时数据库中测队列、采样记录、图库翻页和提示词查询。只用合成数据。输出按行记录版本、首个读数、后续中位数和单独一次调用的 Python 分配峰值，不含 SQLite 内部分配、图片解码和网络。这些读数不能推算训练速度或桌面帧率。

<a id="launcher"></a>

## 验证 Windows 启动器

总目录的 `LP-LatentPilot.exe` 是 x64 本机构建产物，版本资源跟随 LP-Canvas。快照保留 `tools/launcher/` 下的 C 和 C++ 源码、图标生成器、许可证、构建及验证工具，以及 LP-Trainer 中的启动辅助模块。前端仍构建 `index.html` 和 `monitor.html`，后者供浏览器使用。

在 Windows 安装 MSVC x64 C++20 生成工具和 Windows 11 SDK（含 C++/WinRT）。构建脚本使用 [WebView2 SDK 1.0.4402.50](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.4402.50) 的 x64 静态加载器。首次构建会从 NuGet 下载指定包，先验证 SHA-256 再提取声明的文件。离线构建可预先放入 `local/sdk/microsoft.web.webview2.1.0.4402.50.nupkg`。升级 SDK 时核对 `tools/launcher/sdk.py`、[许可](tools/launcher/licenses/WebView2-LICENSE.txt)与[随附声明](tools/launcher/licenses/WebView2-NOTICE.txt)。完整画布另需本机 WebView2 Evergreen 运行时。见[微软分发说明](https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/distribution)。

完成环境安装和画布生产构建后，按验证范围选用下列命令。替换 EXE 前先确认它未被占用。正在训练时保留用户的窗口与服务，使用独立测试目录。

```powershell
python -B tools\launcher\build.py
python -B tools\launcher\check.py
python -B tools\launcher\check_desktop.py
python -B tools\launcher\check_language.py
python -B tools\launcher\check_close_idle.py
python -B tools\launcher\check_close_operation.py
python -B tools\launcher\check_close.py
python -B tools\launcher\check_exit_queue.py
python -B tools\launcher\check_tray.py --measure
python -B tools\launcher\measure.py
python -B tools\launcher\measure.py --gpu-ui
```

- `check.py` 使用 `--no-open --no-picker` 核对启动、复用、冲突、失效记录和脚本兼容性。`check_desktop.py` 在单独的 Windows 桌面上检查原生窗口、唤回、任务栏最小化、编辑器切换和关闭。两者使用临时端口和测试目录，退出请求只发往已确认归属的空闲测试服务。
- `check_language.py` 在独立 Windows 桌面核对画布、退出提醒、轻量监视和重启后的语言。只创建暂停排队的合成任务，验证取消与退出，不执行训练。
- `check_close_idle.py` 在独立 Windows 桌面验证标题栏 ×、Alt+F4、未保存输入、暂停队列和托盘。只创建暂停的排队任务，不执行训练。可用 `--cycles 6` 重复取消退出，用 `--minimized-seconds 60` 检查 WebView 挂起恢复。
- `check_close_operation.py` 在独立 Windows 桌面用合成小模型启动 CPU 量化。验证关闭时提示、取消后继续、确认后服务释放以及已完成的副本保留。它只写入测试目录，不执行训练。
- `check_close.py` 在独立 Windows 桌面通过 Windows PowerShell 与 UI Automation 操作生产窗口，覆盖画布、原生监视、托盘的关闭提醒和渲染异常回退。用隔离的 CPU 任务核对最小化后的进度、关闭前的任务清单、服务端口释放、保存点核验与重启后的队列状态，无需操作用户桌面或打开浏览器调试端口。构建还会用 Windows SDK 的 `mt.exe` 核对通用控件清单，校验通过才替换 EXE。
- `check_exit_queue.py` 在暂停出队的独立目录中提交 103 个小型 CPU 任务，核对跨页确认、退出期间替换服务、同实例复用和重开后的编号清单。该用例不启动训练。
- `check_tray.py` 使用训练器的测试环境构造小型 CPU 模型，在独立 Windows 桌面与临时服务目录验证暂停队列、自动轻量监视、恢复画布和 512 步完整产物。加 `--measure` 时采集与下列脚本相同的界面计数。常规启动不会执行测试。
- `measure.py` 另需 PowerShell 7 和可用的 Windows GPU 性能计数器。它按进程统计界面私有工作集及显存，排除服务、训练和其他应用。用于对照，不能把某台机器的读数设成所有设备的固定门槛。
- 浏览器验证见画布 `tools/check-monitor.mjs` 和 `tools/check-launcher.mjs`，前者另需小型 CPU 测试模型。

### 本机 Windows 整合包

轻量安装器和应用更新包共用发布文件白名单、依赖锁和修订号。先按上节构建画布和桌面启动器。日常用 `--check` 检查输入，不会生成安装包或更新包，也不会下载依赖。只检查程序更新时用 `--check --target update`，跳过安装器编译器和独立 Python 文件扫描。

```powershell
$python = '.\LP-Trainer\.venv\Scripts\python.exe'
& $python -I -B -X utf8 tools/build_light.py --check
& $python -I -B -X utf8 tools/build_light.py --check --target update
```

检查结果里的 `application_bytes` 是应用文件原始大小，`full_runtime_download_bytes` 是从零下载训练依赖的总量。更新时若依赖锁相同，复用已安装的训练环境。两项都不能当作安装 EXE 或更新 ZIP 的实测大小。

前端构建在 `LP-Canvas/dist/.lp-build.json` 记录构建输入和产物的 SHA-256。两个平台都会复核源码、画布、轻量监视和静态资源。清单只供构建机使用，遇到不一致请重新构建前端。Windows 另检查启动器版本和源文件修改时间。为兼容 r2 的更新文件范围，Windows 随包手册在 `LP-Trainer/docs/config.*.toml.md` 提供可复制的 LoHa、BOFT 示例。源码和 Linux 继续提供对应 TOML。

**仅在明确要求出包时**，按当次要求把 `--check` 换成以下一种目标。未指定目标时构建命令会停止。出包前核对并递增 `tools/provision/release.py` 的 `REVISION`，画布和引擎继续分别维护版本。单独检查不会预留修订号。仅在本机验证特殊修订版时使用 `--revision` 和 `--output`。

| 目标 | 产物和依赖 |
| --- | --- |
| `--target installer` | 首次安装用 `LP-LatentPilot-Install.exe`，需要 Windows x64 CPython 3.12 和 .NET Framework 4.x 编译器。日常入口仍为原生 Win32。 |
| `--target update` | 应用内使用 `updates/*-Update.zip`。需要已构建的 Windows 启动器，无需生成安装器。可传 `--notes` 和 `--notes-en`，每种说明最多 1,200 个字符。 |
| `--target both` | 同一份应用清单同时生成以上两种产物。 |

输出在 `local/packages/Windows-<引擎版本>-r<修订号>/`，单独生成时目录名增加 `-installer` 或 `-update`。程序更新不包含解释器、训练依赖、下载缓存或用户数据。构建不配置更新站点或后台检查。

三份固定依赖清单变化时，使用 Windows x64 Python 3.12 和 `packaging` 运行 `tools/lock_wheels.py`，复核 PyTorch 和 PyPI 提供的 wheel、大小与 SHA-256，同步 `tools/provision/windows-wheels.json`。普通构建只核对现有清单，不发起联网解析。镜像候选仅由 `tools/provision/downloads.py` 对固定的官方路径作前缀映射，新增镜像要核对分段响应、整包摘要、超时和切换来源时的续传。软件更新包只支持本地文件。首次安装、缓存复用、跨依赖版本升级要分别测试。

两平台先按锁定清单核对下载，再将本机 wheel URI 与对应 SHA-256 交给 pip，配合 `--no-index --no-deps --only-binary=:all: --require-hashes`。参考 [pip 官方校验说明](https://pip.pypa.io/en/stable/topics/secure-installs/)。16 MiB 以内的文件最多 3 个并发，更大的文件逐个处理，超过 128 MiB 且剩余超过 1 MiB 时尝试分段并发。安装器文案集中在 `tools/provision/english.py`。将路径、文件名和自定义值作为 `Text` 参数传入，切勿直接翻译用户数据。

在独立目录跑 `python -B -m unittest discover -s tests`。在 LP-Canvas 目录设置 `LP_PYTHON` 后，运行 `node tools/check.mjs check-updates check-menu check-close`。Windows 实机可用下面的命令传入轻量 EXE、与它匹配的旧离线整合包，以及依赖锁相同但修订号更大的程序更新 ZIP。该检查在专用桌面验证安装、选择 ZIP、延后、排队和运行保护、重启及历史记录保留。

```powershell
& $python -I -B -X utf8 tools/launcher/check_updates.py $installer $offlineZip $nextUpdateZip
```

#### 完整离线 ZIP

先完成画布构建和上方启动器验收。使用装有三份 Windows 固定依赖的 64 位 CPython 3.12。可先执行 `& $python -I -B -X utf8 tools/build_portable.py --check`，按 wheel 安装记录只读核对文件大小和摘要。已有安装组件时可传 `--kit 目录` 核对其运行时、依赖锁与压缩文件摘要。`--bootstrap-only --check` 只核对应用与引导解释器。以上检查都不写 ZIP。

仅在明确需要完整离线包时运行下方命令。在独立临时目录安装和验证，自带的测试不会使用日常服务目录。

```powershell
$python = '.\LP-Trainer\.venv\Scripts\python.exe'
& $python -I -B -X utf8 tools/build_portable.py
& $python -I -B -X utf8 tools/launcher/check_setup.py '.\local\packages\LP-LatentPilot-0.5.0-Windows-x64.zip'
```

已有文件不会覆盖。复测时用 `--output` 指定空闲文件名。检查 ZIP 与依赖摘要、首次启动、切换存储、移动目录、桌面打开和退出、服务使用中的修复保护及 Agent。用户操作见[安装说明](docs/Windows安装.md)。安装包放在本机 `local/packages/`，不进入源码快照。公开发行前核对插图与第三方依赖来源，保留随包许可声明。

## 生成和验证 Linux 安装器

可在 Windows 或 Linux 上维护，需要 Python 3.12 和已安装前端依赖的源码目录。日常执行 `python -I -B -X utf8 tools/build_linux.py --check`，只读检查应用、Python 清单与固定依赖。有本地 Python 归档时一并校验，未缓存时提示构建需要下载。仅在明确要求 Linux 安装包时执行下面的出包命令。

```sh
npm --prefix LP-Canvas run build
python -I -B -X utf8 tools/build_linux.py
```

输出到 `local/packages/Linux-<引擎版本>-x86_64/`，包含单个 `.run` 和整包 SHA-256。仅分发 CUDA 13.0 依赖清单。指定 `--python-archive` 可以复用独立 CPython 归档，也可以传入可信的旧版 `.run` 文件。构建工具只读取内嵌的 `python.tar.gz`，不执行旧脚本。只有大小和 SHA-256 都与当前锁定记录相同才会复用，失败时不会自动联网。可先用 `--check --python-archive 文件路径` 验证。指定 `--out` 可更换测试输出目录。构建时校验 Python 来源、摘要和依赖版本，遇到已有同名产物会停止。Linux 构建不会调用 Windows 打包工具或改变安装包修订号。

固定清单在 `tools/linux/wheels.json`。同步引擎依赖时，核对 Linux CPython 3.12、manylinux 2.28、x86_64 的完整传递依赖与官方 wheel 摘要。核对 CUDA PyTorch 和 Triton 版本。运行 `python -B -m unittest discover -s tests -p test_linux_installer.py`，再按 [Linux 安装指南](docs/Linux安装.md)用普通用户做安装、重开、路径迁移、目录授权及空闲退出检查。没有 GPU 的测试机只能验证 `--prepare` 预装和服务流程，驱动检查与训练需在 NVIDIA 机器另验。

## GitHub Releases 与在线更新

准备公开版本时，从将要发布的提交检出独立干净的目录。核对文档与插图的分发范围，避免把本地实验记录、安装缓存或工作区带入安装包。源码更新跟踪 `origin/main`，Windows 桌面更新读取 [LinXce/LP-LatentPilot 的最新正式版](https://github.com/LinXce/LP-LatentPilot/releases)。启动和打开设置都不自动查询网络。

| 文件 | 读取方式 |
| --- | --- |
| `LP-LatentPilot-Install.exe` | Windows 首次安装，可由源码工具的 `download` 命令获取 |
| `LP-LatentPilot-<引擎版本>-linux-x86_64.run` | Linux 安装到独立目录，源码工具支持 `download --platform linux` |
| `LP-LatentPilot-<引擎版本>-r<修订号>-Update.zip` | Windows 安装版在线更新，或手动选择可信的本地文件 |

同一正式版每种附件最多提供一份，保持构建工具生成的名称。要支持应用内在线更新，需在该正式版附上程序更新 ZIP，文件名、引擎版本、修订号及包内清单必须匹配。新版 Windows 安装器和对应更新包应使用同一份源码及修订号。检查 GitHub 附件状态、大小与 SHA-256。草稿、预发布和自动生成的源码压缩包都不作为在线更新来源。

发布前可用独立目录运行 `python -B -m unittest discover -s tests -p test_source_install.py`，再分别运行 `test_github_downloads.py` 和 `test_updates.py`。在画布目录执行 `node tools/check-updates.mjs` 验证入口、离线回退和重启保护。测试使用临时 Git 仓库、模拟下载响应和桌面消息，不会向 GitHub 发布文件。

## 维护项目首页

同步更新[中文首页](README.md)和[英文首页](README.en.md)的版本、安装步骤、模板默认值和手册链接。界面截图放在 `docs/assets/readme/`，按场景配对保存为 `*-zh.png` 和 `*-en.png`。在独立工作区使用示例路径和数据，避免截入个人目录、真实任务和未获授权的素材。图表使用模拟数据时在图旁说明。

新增截图时同步维护 `tools/suite_files.py` 的 `README_IMAGES`。运行 `python -B -m unittest discover -s tests -p test_handbook_links.py` 核对两种语言的图片、链接和安装目录中的文档入口。

## 持续维护用户节点手册

同步维护[中文节点手册](LP-Canvas/docs/用户节点手册.md)和[英文节点手册](LP-Canvas/docs/Node-Reference.en.md)。节点、端口、模板、参数、校验或操作方式变动时，同步检查手册。生成区内容来自画布内置的各组引擎目录和实际控件名称。底模或算法扩展时按照最新兼容矩阵核对。交互示例、模型文件要求、跨字段规则和排错建议由维护者复核。

- 改引擎字段时先按下方命令导出目录。只改画布时可直接运行 `npm --prefix .\LP-Canvas run docs:nodes`。生产构建也会先同步，内容相同则不写文件。
- 按节点库顺序添加三级标题和用途，标题中的斜线分隔符写成「与」。把手写说明放在标题下、节点编号行之前。新增节点时照已有章节写编号行和「返回节点索引」链接。同步程序更新两者之间的内容（含首尾）、节点索引和附录参数表。使用 Markdown 标题链接，正文不放生成标记、引用定义或 HTML。删除或改名时检查旧链接。新增模板也要补充模板速查表。
- 修改手册后运行 `npm --prefix .\LP-Canvas run docs:nodes`，同步维护 `LP-Canvas/tools/node-manual.sha256.txt`。该文件用于离线核对版本、目录、字段名和手册内容，不需要手动编辑。
- 用 `npm --prefix .\LP-Canvas run docs:nodes -- --check` 只读核对两份手册。总项目 `check` 另核对版本、目录、字段名和翻译来源，`check --live` 再与后端实时目录比对。历史版本随源码快照存档。

### 界面翻译和离线阅读

- 界面中文原文作为 `tx` 的键，英文按功能放在 [LP-Canvas/src/i18n/en](LP-Canvas/src/i18n/en) 的 JSON 中。保留所有 `{0}`、`{1}` 插值位置，可按语序重排。轻量监视独立加载 `monitor.json`，所需通用词也放在那里。一个键只定义一次。脚本模块中的固定文案用 `messageMap`、响应式计算或读取属性，避免启动时锁定语言。
- 语言只影响显示。状态、端口、参数名与枚举值用稳定标识符。用户名称、提示词、路径、原始日志和导出值保留原样。引擎错误在显示时匹配已知模板。新模板要测试中文文件名、占位符和未知错误透传。
- 在 `LP-Canvas` 目录运行 `node --import tsx --test tests/localization.test.ts tests/translationCoverage.test.ts tests/node-manual.test.ts`。页面改动构建后，按上文设置 `LP_PYTHON`，运行 `npm run test:e2e -- check-language`。该场景使用独立服务和浏览器配置，只模拟监视进度，不启动训练。
- [使用指南](LP-Canvas/docs/功能与使用指南.md)和[英文指南](LP-Canvas/docs/User-Guide.en.md)以及各专题按相同顺序和标题层级组织，Markdown 页首互链。生成离线手册时按标题匹配章节，按原生字段名匹配参数。用支持 `markdown-it-py` 和 `lxml` 的文档环境，在套件根目录执行 `python -B -X utf8 tools/handbook/render.py`，生成的单文件 HTML 位于 `local/`。这两个依赖仅用于制作手册，阅读时无需安装。生成后可在 `LP-Canvas` 目录运行 `node tools/check-handbook.mjs`，离线验证两种语言下的搜索结果和参数定位。

参数、组件或引擎版本变动后，先同步原生 `schema.json` 和画布内置目录。两份文件都包含引擎版本，单独升版也要同步。

```powershell
$schema = & .\LP-Trainer\.venv\Scripts\python.exe -I -B -X utf8 -m lp_trainer schema
if ($LASTEXITCODE -ne 0 -or -not $schema) { throw '引擎参数表生成失败' }
($schema -join "`n") + "`n" | Set-Content -LiteralPath .\LP-Trainer\schema.json -Encoding utf8NoBOM -NoNewline
.\LP-Trainer\.venv\Scripts\python.exe -I -B -X utf8 .\LP-Trainer\tools\export_catalog.py --output .\LP-Canvas\src\catalog.json
npm --prefix .\LP-Canvas run docs:nodes
python -B tools\maintain.py check --live
```

## 本地源码快照

命名工作流默认保存在套件根目录的 `workflows/`。根目录的运行数据目录及任意子目录中的 `*.lpflow.json` 都不进入公开源码快照。更改工作流目录后，可运行 `node tools/check.mjs check-workflow-location check-workflow-files` 验证迁移、恢复和文件同步。该命令在 LP-Canvas 目录运行，使用上文配置的隔离环境。

大改前、完成一个可验证的改动后、当天收工时按需保存。说明中写清改动和实际测试结果。前后端没有同时改完也能保存，此时静态配套检查失败会显示为「工作中」。快照校验只核对内容，功能测试要单独运行。

```powershell
python -B tools\maintain.py files
python -B tools\maintain.py diff
python -B tools\maintain.py save "描述本次改动、已测范围与待办"
python -B tools\maintain.py list
python -B tools\maintain.py verify
```

首次保存前可跳过 `diff`。省略编号时读取最近完成的快照。`diff` 逐文件标出新增 A、修改 M、删除 D。默认存放于总目录的同级路径 `_backups/LP-LatentPilot/versions/<编号>/`，内含源码 ZIP 和 `manifest.json`。清单保留本机时间、说明、静态检查结果、归档和各文件的 SHA-256。用 `--store` 指定其他盘时，把它放在子命令之前。

```powershell
$id = Read-Host '输入 list 中的快照编号'
python -B tools\maintain.py verify $id
python -B tools\maintain.py diff $id
python -B tools\maintain.py restore $id --to "..\LP-LatentPilot-review-$id"
```

恢复要求一个全新的目录，路径不能位于工作区或快照库内。先对照恢复的文件，确认后只取需要的改动。快照仅含源码、文档、测试、依赖清单和构建工具。依赖环境、模型权重、用户数据、队列数据库、训练记录与产物需另外备份。请定期把完整的快照目录复制到另一块物理盘，并从副本验证恢复。

`tools/suite_files.py` 定义了源码范围。每个项目的 `local/` 用来放本机路径、测试数据和临时输出。新的源码目录或文件类型未纳入时，先核对内容再调整范围和忽略规则。工具只检查部分常见密钥格式，公开前仍需人工检查示例、截图、第三方许可和日志。

## 在同一个 Git 仓库里维护

- 以 `main` 保留可验证版本，每项改动开一个短期分支，如 `codex/canvas-history`。按目的拆分提交，示例为 `fix(canvas) 保留重载前选中的任务`、`test(contract) 覆盖默认值往返`。跨两端的接口变更应能一起回退。
- 画布版本由 `package.json` 和 `package-lock.json` 记录，引擎版本由 `lp_trainer.__version__` 记录。各自更新 `CHANGELOG.md`，不要求版本号同步增长。实际发布时可使用 `canvas/vX.Y.Z` 和 `trainer/vX.Y.Z` 标签指向验证过的提交。
- 每四个版本的联合复查覆盖两端的接口、依赖、性能、错误恢复和历史数据兼容性。在本地保留测试环境、实际结果和未覆盖的条件。
- `check --staged` 用于全量核对。它要求整棵源码树与暂存区的文件清单一致、没有未暂存改动，并拒绝嵌套仓库、冲突和链接。日常分批提交时分别审阅暂存差异。
