# LP-LatentPilot · Use a local agent or MCP

[简体中文](../../LP-Trainer/docs/19-Agent接入.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

The desktop, local JSON command and optional MCP bridge share one resource library. Query the running engine's node catalog before editing. With `output_sink` support, each training target connects from its `output` port to the export node's `output` input. Older services use the opposite direction. Every training target needs an export connection.

## Ask your agent for a change

1. Initialize the workspace in the desktop. Save the workflow or select an entry in Models or Datasets. For grouped resources select the group first.
2. Choose Copy for agent. Paste the reference and request into an agent that can access this installation. If the clipboard is unavailable, copy the displayed text.
3. Return to the detail page to check for a changed revision, or refresh manually. Open the saved workflow or apply the model or dataset to the intended node after review.

> Save a copy named “Comparison”. Choose Anima Base from my library, keep local-only mode, set 1.2 MP and batch size 2. Preview the differences and check the copy. Do not start training.

> Check the selected Krea 2 model and list components I need to rebind. Leave the entry unchanged.

**What is shared.** A reference contains a kind, ID, revision, optional group index and guidance. Reading the entry can reveal settings, captions and prompts. Consider your client's data handling before sharing access. Copying alone sends nothing.

**Scope.** Unsaved drafts, open canvases, job history and active snapshots stay unchanged. A library resource supplies a copy when applied. Editing it does not rewrite earlier workflows. Authorize directories in the desktop first. The resource interface does not grant directories, delete entries, modify weights, download files, train, stop jobs or exit the service.

Named workflows normally live in `workflows` under the project. Settings → Storage can move them. `info.file` is relative to the active workflow directory. `--home` selects the service data folder. Open the desktop once after upgrading or moving it. Use the library ID and revision for edits. After external file changes, read and preview again. Direct JSON edits skip these previews and backups.

## Local JSON commands

Install [the engine and service dependencies](Trainer.en.md#install-and-check). Run the following from the Windows suite root. Other platforms can use `lp-trainer agent` or `python -m lp_trainer agent` in the engine environment. The desktop and HTTP server can be closed.

```powershell
.\lp-agent.cmd about
.\lp-agent.cmd roots
'{"kind":"workflow"}' | .\lp-agent.cmd list --input -
'{"base_model":"anima","adapter":"lora","node":"train"}' | .\lp-agent.cmd catalog --input -
.\lp-agent.cmd schema
```

Pass one UTF-8 JSON object on standard input with `--input -` or supply a file path. The suite defaults to `user/` and standalone installations to `.lp-trainer` in the user's home. For custom service data pass the same absolute `--home` every time. The tool connects to an initialized library and avoids creating an empty library at a wrong path.

Set either `training.max_epochs` or `training.max_steps` to a positive integer. The other value stays in `inactive`. Zero epochs in older input switches to steps. This leaves save, sample and validation intervals unchanged. For a shared duration edit the shared source intentionally or disconnect the target first.

### Worked example

Use PowerShell 7. Adjust the search term until exactly one workflow matches. Check its ID and actual training node ID before modifying this example. The copy needs a unique name.

```powershell
$matchesFound = '{"kind":"workflow","q":"Anima"}' | .\lp-agent.cmd list --input - | ConvertFrom-Json
if ($LASTEXITCODE -or $matchesFound.total -ne 1) { throw 'Narrow the query to one workflow' }
$row = $matchesFound.items[0]
@{ id = $row.id } | ConvertTo-Json -Compress | .\lp-agent.cmd get --input -
if ($LASTEXITCODE) { throw 'Read failed' }
$edit = @{
    kind = 'workflow'
    id = $row.id
    revision = $row.revision
    as_copy = $true
    name = 'Batch 2 comparison'
    nodes = @{ train = @{ params = @{ 'training.batch_size' = 2 } } }
} | ConvertTo-Json -Depth 12 -Compress
$preview = $edit | .\lp-agent.cmd plan --input - | ConvertFrom-Json
if ($LASTEXITCODE) { throw $preview.error.message }
$preview.changes | Format-List
```

After reviewing the changes, pass the identical request and the returned digest to save and check the copy.

```powershell
$result = $edit | .\lp-agent.cmd apply --input - --digest $preview.digest | ConvertFrom-Json
if ($LASTEXITCODE) { throw $result.error.message }
@{ id = $result.saved.id; revision = $result.saved.revision } |
    ConvertTo-Json -Compress | .\lp-agent.cmd check --input -
```

Use IDs from `payload.nodes`. Omitting `as_copy` updates the entry in place. Use the library entry's `revision`, which is different from `payload.revision`. For creation omit ID and revision and set kind and name. The service supplies a connected starter workflow.

## Commands and inputs

| Command | Purpose |
| --- | --- |
| `about` and `schema` | Supported models, node types, editing protocol and request schemas. |
| `catalog` | Send `base_model`, `adapter` and optionally `node` to get ports, field owners, defaults, ranges and choices. |
| `roots` and `browse` | List authorized roots. Search one level with `{"ref":"@models_…","q":"anima"}`. Datasets list folders only. Supports `offset`. |
| `list` | Use `kind` of `workflow`, `model` or `dataset`. Optional `q`, `offset` and `sort`. Up to 50 entries per page. |
| `get` | Send `{"id":"entry ID"}` for parameters, groups, path problems, revisions and backups. Leaves access time unchanged. |
| `plan` | Read up to 64 differences, digest and unbound inputs without saving. Long values are summarized. |
| `apply` | Recheck the unchanged request and `--digest`, back up the old entry and save with a revision check. Read and preview again after conflicts. |
| `check` | Send `id` and `revision` for workflow structure, model components or image pairs. Optional `group` for model or data, `target` for workflows. `"full":true` performs an offline check of a model or branch and may read tens of GiB. |

**Slider pairs.** Use `collection.paired = true`, `primary = 0` and two entries in negative then positive order. Include a name and params with `data.directory` and `data.recursive = true` for each. An optional `collection.caption` fills an empty neutral prompt. Check missing or duplicate matches. Bind the whole pair with `use` on the slider by ID and revision without a group. A regular subset cannot consume the whole pair. Run preflight for contents and sizes.

**Models and datasets.** Use native fields, authorized paths or `@` references. Submit only changed keys and use `null` to clear an override. `group` is zero-based and defaults to the primary group. `collection` replaces the entire set with `primary`, `entries` and an optional `note`. Use `group` and `params` to preserve other groups. When changing model family include its new paths. Replace the placeholder references below.

```json
{
  "kind": "model",
  "name": "Local Anima",
  "params": {
    "components.base_model": "anima",
    "model.root": "@models_0000000000000000",
    "model.tokenizer": "@models_1111111111111111"
  }
}
```

**Workflows.** Index `nodes` by ID. Use `params` for settings and `use` for a specific resource revision. New nodes require `kind`, `x` and `y`. In `connect` and `disconnect` the source `out` defaults to the same name as `port`. `remove_nodes` removes nodes and their links. `target` selects the training target.

```json
{
  "kind": "workflow",
  "name": "Offline trial",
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

Split inputs resolve to the actual source. A `shared` result needs a deliberate shared edit or separation first. `unbound` lists missing inputs. Only a full check returning `ready` confirms preflight. Hardware performance and quality require real runs.

An in-place change backs up the entry under `agent-history/<id>/<revision>.json`. Use the current kind, ID and revision with `restore_revision` and repeat plan and apply to restore as a new revision. Backups exclude data and weights and cannot restore a deleted entry. Digests check request consistency. The local account and client control access. Keep edits within the user's authorization.

## Optional MCP connection

The bridge uses the [official MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) over stdio. The client starts a local process without an additional HTTP port. Operations use the training environment of the corresponding project.

Run once from the Windows source root to create a separate bridge environment.

```powershell
$root = (Resolve-Path .\LP-Trainer).Path
$python = Join-Path $root 'local\mcp-env\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    uv venv --no-project --python "$root\.venv\Scripts\python.exe" "$root\local\mcp-env"
}
uv pip install --python $python -r "$root\requirements-mcp.txt"
uv pip check --python $python
```

Replace the sample project path in your client's configuration. The default exposes eight read-only tools. To allow saving, append `"--allow-write"` to `args` for `lp_apply`. For a custom workspace append `"--home"` and the absolute data directory.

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

The read-only tools are `lp_about`, `lp_catalog`, `lp_roots`, `lp_browse`, `lp_list`, `lp_get`, `lp_check` and `lp_plan`. Queries take `query`, previews take `change`, and saving takes `change` and `digest`. About and roots take no parameters.

For clients with separate fields enter the command and arguments individually. The process waits for a client handshake without showing a window. Read-only mode applies to that MCP connection alone. On Linux or macOS source setups use the matching `.venv/bin/python` and `local/mcp-env/bin/python`. Environments with both dependencies can run `lp-trainer agent mcp`.
