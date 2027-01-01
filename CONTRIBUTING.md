# 开发与版本维护

在总目录统一跟踪源码，保留两边现有的构建命令和版本号。涉及 API、节点、字段、默认值或工作流的改动应同时包含两端实现、兼容性测试和迁移说明。

## 一次改动的检查顺序

以下命令在总目录用 PowerShell 7 执行。维护工具只需要 Python 3.12 或 3.13 标准库。先按[安装说明](README.md#从源码启动)准备开发环境，再做实时校验和两端测试。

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

- `check` 核对画布包与锁文件、引擎版本、组件矩阵、默认组合字段及协议样例。`--live` 另用相邻的引擎环境生成全部组合目录，逐项与画布内置目录比较。检查不会启动服务、训练或下载模型。
- 改参数定义时，先在引擎侧维护原生配置和 `schema.json`，核对变更后重新导出画布目录。不要单独修改画布副本来消除报错。
- 改协议时，同步两端 `tests/contract-v*.json`。新增不兼容协议须规定旧工作流的读取和错误提示，并覆盖离线编辑与重新连接。
- 影响服务或界面时按[浏览器联调步骤](LP-Canvas/docs/联调与复查.md)建立独立 CPU 测试目录。检查队列、重启、同名任务、停止、采样与恢复。实机验证另用空闲设备和单独的数据目录。

## 持续维护用户节点手册

统一维护 [LP-Canvas/docs/用户节点手册.md](LP-Canvas/docs/用户节点手册.md)，该文件随画布静态包和源码包分发。节点、端口、模板、参数、校验或操作方式变动时，同步检查手册。生成区内容来自画布内置的四组引擎目录和实际控件名称。底模或算法扩展时按照最新兼容矩阵核对。交互示例、模型文件要求、跨字段规则和排错建议由维护者复核。

- 改引擎字段时先按下方命令导出目录。只改画布时可直接运行 `npm --prefix .\LP-Canvas run docs:nodes`。生产构建也会先同步，内容相同则不写文件。
- 在生成标记外写使用说明。新增节点时按节点库顺序添加 `<a id="node-节点编号"></a>`、同名三级标题、用途、`<!-- lp:auto 节点编号 -->` 和 `<!-- lp:end -->`。同步程序只更新标记内的内容。删除或改名时检查旧链接。新增模板也要补充模板速查表。
- `npm --prefix .\LP-Canvas run docs:nodes -- --check` 和 `npm --prefix .\LP-Canvas test` 只核对手册。总项目 `check` 另核对版本、目录与字段名称来源，`check --live` 再与后端实时目录比对。保持一份手册，历史版本随源码快照存档。

以下命令仅在需要同步参数时运行，会更新画布内置目录。

```powershell
.\LP-Trainer\.venv\Scripts\python.exe -I -B -X utf8 .\LP-Trainer\tools\export_catalog.py --output .\LP-Canvas\src\catalog.json
npm --prefix .\LP-Canvas run docs:nodes
python -B tools\maintain.py check --live
```

## 本地源码快照

大改前、完成一个可验证的改动后、当天收工时按需保存。说明中写清改动和实际测试结果。前后端没有同时改完也能保存，此时静态配套检查失败会显示为「工作中」。快照校验只核对内容，功能测试要单独运行。

```powershell
python -B tools\maintain.py files
python -B tools\maintain.py diff
python -B tools\maintain.py save "描述本次改动、已测范围与待办"
python -B tools\maintain.py list
python -B tools\maintain.py verify
```

首次保存前可跳过 `diff`。省略编号时读取最近完成的快照。`diff` 逐文件标出新增 A、修改 M、删除 D。默认存放于总目录的同级路径 `_backups/LP-Training-Suite/versions/<编号>/`，内含源码 ZIP 和 `manifest.json`。清单保留本机时间、说明、静态检查结果、归档和各文件的 SHA-256。用 `--store` 指定其他盘时，把它放在子命令之前。

```powershell
$id = Read-Host '输入 list 中的快照编号'
python -B tools\maintain.py verify $id
python -B tools\maintain.py diff $id
python -B tools\maintain.py restore $id --to "..\LP-Training-Suite-review-$id"
```

恢复要求一个全新的目录，路径不能位于工作区或快照库内。先对照恢复的文件，确认后只取需要的改动。快照仅含源码、文档、测试、依赖清单和构建工具。依赖环境、模型权重、用户数据、队列数据库、训练记录与产物需另外备份。请定期把完整的快照目录复制到另一块物理盘，并从副本验证恢复。

`tools/suite_files.py` 定义了源码范围。每个项目的 `local/` 用来放本机路径、测试数据和临时输出。新的源码目录或文件类型未纳入时，先核对内容再调整范围和忽略规则。工具只检查部分常见密钥格式，公开前仍需人工检查示例、截图、第三方许可和日志。

## 在同一个 Git 仓库里维护

- 以 `main` 保留可验证版本，每项改动开一个短期分支，如 `codex/canvas-history`。按目的拆分提交，示例为 `fix(canvas) 保留重载前选中的任务`、`test(contract) 覆盖默认值往返`。跨两端的接口变更应能一起回退。
- 画布版本由 `package.json` 和 `package-lock.json` 记录，引擎版本由 `lp_trainer.__version__` 记录。各自更新 `CHANGELOG.md`，不要求版本号同步增长。实际发布时可使用 `canvas/vX.Y.Z` 和 `trainer/vX.Y.Z` 标签指向验证过的提交。
- 每两个配套里程碑复查一次两端的接口、依赖、性能、错误恢复和历史数据兼容性。保存测试环境、实际结果和没有覆盖的条件，参见[验收计划](LP-Trainer/docs/13-双项目开发与验收.md)。
- `check --staged` 用于全量核对。它要求整棵源码树与暂存区的文件清单一致、没有未暂存改动，并拒绝嵌套仓库、冲突和链接。日常分批提交时分别审阅暂存差异。
