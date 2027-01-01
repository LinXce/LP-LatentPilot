# 用自己的 Agent 编辑工作流和资源

[English](../../LP-Canvas/docs/Agent.en.md)

适用于 LP Agent 0.1.0、LP-Trainer 0.4.0.dev22、LP-Canvas 0.2.0-dev.28。桌面端、本地命令和 MCP 共用同一份资源库。用本机命令即可完成所有编辑，MCP 是可选入口。

编辑训练工作流前先查询服务的节点目录。支持 `output_sink` 的服务从训练任务右侧的 `output` 端口连到保存节点的 `output` 输入。旧服务沿用相反方向。每个训练任务需要一个保存节点。旧工作流在新服务中仍可编辑，见[保存连线与兼容性](11-训练画布与节点.md#save-policy)。

## 直接告诉 Agent 要改什么

1. 先用桌面端初始化本机服务。在「工作流管理」保存当前工作流，或从「模型管理」「数据集管理」选择条目。多组资源先选中要用的组。
2. 点「复制给 Agent」。把引用和修改要求一起粘贴到能访问本机套件目录的 Agent。剪贴板不可用时选中下方文本手动复制。
3. 切回该详情页时会检查版本。也可以用「刷新资源库」手动获取最新内容。确认后点「打开工作流」或将模型、数据集填入目标节点。

可以直接这样说。

> 把这个工作流另存为“对照实验”。使用模型库的 Anima Base，保持离线，分辨率改为 1.2 MP，Batch Size 改为 2。先展示差异，检查通过后保存，不启动训练。

> 把数据集第 2 组的重复次数改为 3，第一组和默认选择都保留。

> 检查我选的 Krea 2 模型还缺什么，列出需要重新指定的分件。只检查，先不要改动。

**范围**　引用只包含类型、编号、修订号、可选的组下标和操作提示。Agent 读取条目时可以看到保存的参数、文本标签设置和提示词等内容。请根据所用客户端的数据处理方式选择可分享的条目。复制不会自动联网或向外发送信息。

**保存边界**　浏览器或 WebView 中尚未保存的草稿、已打开的画布、历史任务和运行中任务的配置快照保持原样。资源是填入时复制的参数，修改资源库不会联动改写已有工作流。模型和数据集需要在桌面端预先授权目录。这里没有目录授权、删除库条目、直接编辑权重、下载、训练、停止或关闭服务的命令。

从引擎 `0.4.0.dev37` 起，套件默认将命名工作流保存在项目根目录的 `workflows`，可在「设置 → 存储空间」更改。条目摘要的 `info.file` 相对于当前工作流目录。Agent 读取工作区的目录设置，`--home` 仍指定服务数据目录。首次升级先启动一次新版套件完成[旧库迁移](12-本地服务与任务协议.md#workflow-files)。Agent 仍使用库条目的 `id` 和 `revision`。外部改动后先重新 `get`，核对内容并重新预览。直接编辑 JSON 时请保留工作流内部编号，先备份文件。直接编辑会跳过 Agent 的预览和历史备份。

<a id="cli"></a>

## 本地 JSON 命令

先按 [LP-Trainer 安装说明](../README.md) 准备含 service 依赖的环境。Windows 在套件根目录执行以下命令。其他平台可用引擎环境中的 `lp-trainer agent` 或 `python -m lp_trainer agent` 替换 `.\lp-agent.cmd`。桌面端可以关闭，无需常驻 HTTP 服务。

```powershell
.\lp-agent.cmd about
.\lp-agent.cmd roots
'{"kind":"workflow"}' | .\lp-agent.cmd list --input -
'{"base_model":"anima","adapter":"lora","node":"train"}' | .\lp-agent.cmd catalog --input -
.\lp-agent.cmd schema
```

输入为一个 UTF-8 JSON 对象。`--input -` 从标准输入读取，也可传 `--input 文件路径`。套件内默认连接项目的 `user/`，独立安装沿用用户目录的 `.lp-trainer`。首次升级先[复制旧服务目录](14-独立安装与验收.md#portable-home)，项目搬动后先打开一次桌面端核对工作流目录。启动桌面端时若指定了自定义 `--home`，每次调用时传相同的绝对目录。工具只连接已初始化的资源库，不会在错误路径创建空库。

修改训练总量时，用 `training.max_epochs` 指定轮次或用 `training.max_steps` 指定更新步数。只传一个正整数，另一单位的旧值会暂存在节点的 `inactive` 中。继续使用旧版输入时，0 轮表示回到步数模式。切换单位不会自动修改保存、采样或验证周期。

步数和轮次共用一个共享参数输入。接入后，预检只读取来源节点的值，断开后恢复训练任务本地的值。多个任务共用来源时，需明确编辑来源节点或先拆分连线。

### 完整示例

以下示例使用 PowerShell 7，选取名称匹配的工作流，另存一份并设置批量。把 `q` 改成要匹配的名称。多条匹配时先选择明确的 ID。已有名称冲突会拒绝保存。

```powershell
$matchesFound = '{"kind":"workflow","q":"Anima"}' | .\lp-agent.cmd list --input - | ConvertFrom-Json
if ($LASTEXITCODE -or $matchesFound.total -ne 1) { throw '请用具体名称缩小范围' }
$row = $matchesFound.items[0]
@{ id = $row.id } | ConvertTo-Json -Compress | .\lp-agent.cmd get --input -
if ($LASTEXITCODE) { throw '读取失败' }
$edit = @{
    kind = 'workflow'
    id = $row.id
    revision = $row.revision
    as_copy = $true
    name = '批量 2 对照'
    nodes = @{ train = @{ params = @{ 'training.batch_size' = 2 } } }
} | ConvertTo-Json -Depth 12 -Compress
$preview = $edit | .\lp-agent.cmd plan --input - | ConvertFrom-Json
if ($LASTEXITCODE) { throw $preview.error.message }
$preview.changes | Format-List
```

核对变更内容后，原样传入 `$edit` 和预览返回的摘要。

```powershell
$result = $edit | .\lp-agent.cmd apply --input - --digest $preview.digest | ConvertFrom-Json
if ($LASTEXITCODE) { throw $result.error.message }
@{ id = $result.saved.id; revision = $result.saved.revision } |
    ConvertTo-Json -Compress | .\lp-agent.cmd check --input -
```

工作流参数按**节点 ID** 修改。例子中的 `train` 是默认训练节点的 ID，实际 ID 从 `get` 的 `payload.nodes` 读取。省略 `as_copy` 表示原位修改。已有条目需要 `id` 与库条目的 `revision`，不要用 `payload.revision` 代替。新建时省略两者，指定 `kind` 和 `name`。新工作流从已连好的六个节点开始，默认开启离线模式。

## 命令与输入

| 命令 | 输入或作用 |
| --- | --- |
| `about`、`schema` | 可用底模、节点类型、编辑协议以及每个请求的 JSON Schema |
| `catalog` | `base_model`、`adapter` 和可选的节点类型 `node`。返回可接端口、参数归属、默认值、范围与选项 |
| `roots`、`browse` | 已授权根目录引用。用 `{"ref":"@models_…","q":"anima"}` 查找该层的目录及权重，数据集只列目录。支持 `offset` |
| `list` | `kind` 取 `workflow`、`model` 或 `dataset`。可加 `q`、`offset`、`sort`。每页最多 50 条 |
| `get` | `{"id":"条目编号"}`。读取参数、分组、路径问题、修订号与可恢复的 `backups`，不更新访问时间 |
| `plan` | 返回操作、差异、摘要和未绑定输入。最多列 64 处差异，过长值展示摘要。未写入资源库 |
| `apply` | 重新校验同一份请求及 `--digest`。更新前备份，通过版本检查后提交。发生冲突需重新读取并核对差异 |
| `check` | 输入 `id` 和 `revision`。默认检查工作流结构、模型分件清单或数据集图文对。模型或数据集可选 `group`，工作流可选 `target`。加 `"full":true` 对模型或训练分支做完整离线预检，可能读取数十 GB 权重 |

**Slider LoRA 配对图片**　保存 dataset 时使用 `collection.paired = true`，`primary = 0`，两条 entries 依次为负向和正向。可选的 `collection.caption` 为两端共用的中性描述，仅填充空提示词。每条为 name、params，参数只填 `data.directory` 与 `data.recursive = true`。用 `check` 核对文件名的配对、重名和缺配数。给 slider 节点指定 `use` 的 id 和 revision，不传 group，两个目录将同时填入。普通 subset 不能直接绑定整对。训练前还需在工作流中预检内容和尺寸。

**模型和数据集**　`params` 使用原生字段名，支持已授权绝对路径或 `roots` 返回的 `@` 引用。只提交改动的键，用 `null` 清除显式值。编辑分组资源时，`group` 从 0 开始，省略则更新主组。`collection` 代表整体替换，包含 `primary`、`entries` 和可选的 `note`，每个 entry 有 `name` 与 `params`。保留其他组时请优先用 `group` 和 `params`。切换模型类型时须同时传入新模型路径，未指定的旧分件不会沿用。下面是新建模型请求示例，需替换示意引用。

```json
{
  "kind": "model",
  "name": "本机 Anima",
  "params": {
    "components.base_model": "anima",
    "model.root": "@models_0000000000000000",
    "model.tokenizer": "@models_1111111111111111"
  }
}
```

**工作流**　`nodes` 是按节点 ID 索引的对象。用 `params` 改参数，`use` 将指定版本的模型或数据集填入 `model` 或 `subset` 节点。新增节点还要写 `kind`、`x`、`y`。`connect` 与 `disconnect` 是连线数组，若不写 `out`，默认与 `port` 同名。`remove_nodes` 移除指定节点及其连线。`target` 选择训练目标。下面把已有训练目标连接到新优化器节点。

```json
{
  "kind": "workflow",
  "name": "离线试验",
  "nodes": {
    "model": {"use": {"id": "11111111111111111111111111111111", "revision": 1}},
    "subset": {"use": {"id": "22222222222222222222222222222222", "revision": 1, "group": 0}},
    "dataset": {"params": {"data.megapixels": 1.2}},
    "optimizer": {"kind": "optimizer", "x": 0, "y": 500, "params": {"training.learning_rate": 0.00002}},
    "output": {"params": {"output.parent": "@output_3333333333333333"}}
  },
  "connect": [{"source": "optimizer", "target": "train", "port": "optimizer"}]
}
```

- 已拆分的字段沿连线写到实际来源。共用来源返回 `shared`，明确要改全部分支时可以直接修改来源节点。只改这一条分支时先拆开共用连线。
- `unbound` 列出还未选择的模型、数据或输出位置。保存草稿与完整预检是两个步骤。只有 `check` 完整检查返回 `ready` 才表示当前预检通过。GPU 显存、速度和实际训练结果还需实机训练验证。
- 原位更新前会在服务数据目录的 `agent-history/<id>/<revision>.json` 备份条目。用当前 `kind`、`id`、`revision` 和 `restore_revision` 指定备份版本，经过同样的 `plan` 和 `apply` 保存为新版本。备份里没有权重和数据文件。条目被删除后此接口不能恢复它。
- `digest` 用于核对内容一致性。权限由本机账户与客户端设置控制。应由用户决定 Agent 可以修改哪些内容。不要直接修改数据库或资源登记文件。

<a id="mcp"></a>

## 可选 MCP 接入

桥接器使用 [MCP 官方 Python SDK](https://github.com/modelcontextprotocol/python-sdk) 的 stdio 传输。客户端在本机启动子进程，无需新增 HTTP 端口。所有操作仍会调用对应项目的训练环境，避免不同环境的参数和预检结果不一致。

Windows 在套件根目录执行一次。桥接环境单独安装，不改动训练依赖。

```powershell
$root = (Resolve-Path .\LP-Trainer).Path
$python = Join-Path $root 'local\mcp-env\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    uv venv --no-project --python "$root\.venv\Scripts\python.exe" "$root\local\mcp-env"
}
uv pip install --python $python -r "$root\requirements-mcp.txt"
uv pip check --python $python
```

在支持 stdio 的客户端填写以下示例，把 `D:/LP-LatentPilot` 换成实际套件目录。默认提供八个只读工具。需要保存操作时，在 `args` 最后追加 `"--allow-write"`，才会提供第九个工具 `lp_apply`。自定义工作区可追加 `"--home"` 和数据目录的绝对路径。

```json
{
  "mcpServers": {
    "lp_training": {
      "command": "D:/LP-LatentPilot/LP-Trainer/local/mcp-env/Scripts/python.exe",
      "args": ["-I", "-B", "-X", "utf8", "D:/LP-LatentPilot/LP-Trainer/tools/serve_mcp.py"]
    }
  }
}
```

- 只读工具为 `lp_about`、`lp_catalog`、`lp_roots`、`lp_browse`、`lp_list`、`lp_get`、`lp_check`、`lp_plan`。查询类传 `query`，预览传 `change`，保存传 `change` 和 `digest`。`lp_about` 和 `lp_roots` 不需要参数。
- 对使用独立命令配置的客户端，启动文件填写上面的 `command`，各参数依次填写。命令会等待客户端握手，直接在终端启动后没有界面属于正常情况。只读模式只限制这一条 MCP 连接。
- macOS 或 Linux 在套件源码目录使用对应的 `.venv/bin/python` 与 `local/mcp-env/bin/python`。同一环境已安装服务依赖和 MCP SDK 时，也可以运行 `lp-trainer agent mcp`。
