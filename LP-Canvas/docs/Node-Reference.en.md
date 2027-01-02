# LP-Canvas Node Reference

[简体中文](用户节点手册.md) · [User guide](User-Guide.en.md) · [Node index](#node-index)

**Change language**　Use the top bar in the offline handbook or the language link above in Markdown. In the trainer, press `Ctrl + ,`, open Appearance and select **English** or **简体中文** under **界面语言 / Language**. The canvas, form editors and compact monitor share the language selected during setup until you choose a different one in the app. Your saved desktop or browser preference takes priority. The names you enter, prompts, paths, native keys and submitted snapshots retain their original values. System dialogs, raw logs and unrecognized service messages can use the original language.

**Updates**　Open Settings → Updates. In a Git checkout, copy the check and update commands. Save your edits first. Use a separate folder for a new source ZIP or Linux installation. On Windows, the installed app can update online. Restart only after the queue is empty.

Search by label or by native key, such as `training.learning_rate`. The latter is identical in both editions.

| Task | Useful sections |
| --- | --- |
| Start a run | [First run](#first-run) · [Wiring](#wiring-examples) · [Templates](#choose-a-template) · [MOSS example](#train-moss-for-50-epochs) |
| Edit settings | [Quick setup](#quick-setup) · [Training panel](#edit-on-the-canvas-or-in-the-training-panel) · [Rank allocation](#allocate-rank-by-budget) · [Parameter tables](#read-the-parameter-tables) |
| Organize files | [Library](#resource-library) · [Image gallery](#dataset-gallery) · [Workflows](#workflow-files) · [Storage](#review-storage-and-clean-shared-caches) |
| Run training | [Trial copies](#run-a-short-trial) · [Preflight](#check-layer-and-dataset-usage) · [Queue](#queue-and-snapshots) · [Recovery](#recover-an-interrupted-run) |
| Use outputs | [Files](#run-outputs) · [Inspect weights](#inspect-adapter-weights) · [Sampling](#sampling) · [Compare weights](#compare-weights) |
| Tune performance | [Performance](#training-performance) · [Compact monitor](#reduce-interface-overhead) · [VRAM](#start-with-limited-vram) · [Benchmark](#benchmark-this-device) |
| Troubleshoot | [Preflight](#preflight-tips) · [Dependencies](#parameter-dependencies) · [Troubleshooting](#troubleshooting) |

## Node index

For **LP-Canvas 0.4.70** and **LP-Trainer 0.6.63**. Workflow format 1, local API v1.

**57 node types** in 9 groups. There are 3 model families with 3 starter workflows each and 15 additional examples. The 16 model and adapter combinations expose **251 configurable fields** plus 8 managed fields. The 31 components reuse 123 existing fields.

| Library group | Count | Connections and parameters |
| --- | --- | --- |
| Models & data | 8 | [Base model](#base-model) · [New LoRA](#new-lora) · [Adapter](#adapter) · [Dataset](#dataset) · [Slider LoRA](#slider-lora) · [Dataset processing](#dataset-processing) · [Dataset stage](#dataset-stage) · [Dataset schedule](#dataset-schedule) |
| Parameters & layers | 6 | [Layer selection](#layer-selection) · [Layer group](#layer-group) · [LoRA initialization](#lora-initialization) · [Channel calibration](#channel-calibration) · [Batch settings](#batch-settings) · [Parameter value](#parameter-value) |
| Training setup | 8 | [Training task](#training-task) · [Training stage](#training-stage) · [Optimizer & LR](#optimizer-and-lr) · [Acceleration](#acceleration) · [Weight export](#weight-export) · [Resume checkpoints](#resume-checkpoints) · [Image sampling](#image-sampling) · [Sample prompts](#sample-prompts) |
| Model components | 4 | [DiT loader](#dit-loader) · [Text encoder](#text-encoder) · [Tokenizer](#tokenizer) · [VAE codec](#vae-codec) |
| Data processing | 6 | [Captions](#captions) · [Augmentation](#augmentation) · [Size & buckets](#size-and-buckets) · [Validation set](#validation-set) · [Preview preprocessing](#preview-preprocessing) · [Dataset statistics](#dataset-statistics) |
| Training options | 10 | [Compute & precision](#compute-and-precision) · [Training precision](#training-precision) · [Encoding cache](#encoding-cache) · [LR schedule](#lr-schedule) · [LR warmup](#lr-warmup) · [Decay & clipping](#decay-and-clipping) · [Timestep sampling](#timestep-sampling) · [Loss function](#loss-function) · [EMA smoothing](#ema-smoothing) · [Gradient monitor](#gradient-monitor) |
| Training kernels | 8 | [LoRA / LoKr kernels](#lora-and-lokr-kernels) · [Low precision](#low-precision) · [FFN chunks & cache](#ffn-chunks-and-cache) · [Attention backend](#attention-backend) · [Norm & position](#norm-and-position) · [Weight and activation transfer](#weight-and-activation-transfer) · [Optimizer kernels](#optimizer-kernels) · [Fused kernels](#fused-kernels) |
| Resume | 2 | [Resume training](#resume-training) · [Load weights](#load-weights) |
| Results | 5 | [Training plan](#training-plan) · [Training curves](#training-curves) · [Compare runs](#compare-runs) · [Compare samples](#compare-samples) · [Checkpoints & weights](#checkpoints-and-weights) |

| Base model | Adapter | Editable fields | All engine fields |
| --- | --- | --- | --- |
| MOSS-Image Base | LoRA | 225 | 233 |
| MOSS-Image Base | LoKr | 210 | 217 |
| MOSS-Image Base | LoHa | 205 | 212 |
| MOSS-Image Base | BOFT | 204 | 211 |
| MOSS-Image SFT | LoRA | 224 | 232 |
| MOSS-Image SFT | LoKr | 210 | 217 |
| MOSS-Image SFT | LoHa | 205 | 212 |
| MOSS-Image SFT | BOFT | 204 | 211 |
| Anima Base | LoRA | 199 | 207 |
| Anima Base | LoKr | 188 | 195 |
| Anima Base | LoHa | 186 | 193 |
| Anima Base | BOFT | 185 | 192 |
| Krea 2 | LoRA | 199 | 207 |
| Krea 2 | LoKr | 188 | 195 |
| Krea 2 | LoHa | 186 | 193 |
| Krea 2 | BOFT | 185 | 192 |

Each field counts once across all combinations. Conditional settings are counted even when inactive. Each workflow can hold up to 1000 nodes and 4000 links.

## First run

1. Start LP-LatentPilot and verify the connection in the bottom bar. Register a compatible base model and a dataset with matching captions. A static canvas can edit drafts. Local file checks, training and resource registration require the service.
2. Open **New workflow**, choose a family and select **Quick trial**. Give the workflow a name. Choose **Create & configure** to open Setup. Select your model, dataset and output folder. A model in the library still needs to be selected in the workflow.
3. Pick a short output name. Avoid putting the output root inside the source images, model, cache or an earlier job. Choose the blue **Preflight** button. Check actual sources, planned updates, memory, free disk space and exports.
4. Choose **Queue run** when ready. Follow the selected job in **Training queue**. When complete, open **Outputs** and verify the exported weights. Press `Ctrl + S` to keep the workflow. See the [20-step walkthrough](User-Guide.en.md#from-images-to-your-first-weights).

### Wiring examples

| What flows through the graph | Connect |
| --- | --- |
| Trainable model | Base model → Adapter → Training task. Use New LoRA for grouped LoRA or DoRA training. |
| Images | Dataset → Dataset processing → Training task. Connect multiple Dataset nodes to combine sources. |
| Direction | Slider LoRA → Dataset processing → Training task, with a LoRA model. Use only one slider source. |
| Update settings | Optimizer & LR → Training task. LR schedule and LR warmup can feed the optimizer. |
| Device and kernels | Low precision or another kernel component → Acceleration → Training task |
| Inference weights | Training task → Save → Weight export. This connection is required. |
| Restart state | Training task → Checkpoint → Resume checkpoints for independent timing and retention |
| Sample images | Training task → Sample → Image sampling. Sample prompts supplies the prompt list and dimensions. |
| Data-only preview | Dataset → Dataset processing → Preview preprocessing. No model or GPU needed. |

A filled port has a connection. Drag from a compatible port to a blank area and choose **+** to create a connected node. Each training target resolves its own upstream settings and connected outputs. Select the intended target before running preflight.

### Preflight tips

**Preflight** checks the current branch and waits for confirmation. **Check & run** queues it automatically when checks pass. A model download requires separate confirmation. Cancel while checking to stop this request after the current read. Manage an already queued run separately in Training queue.

A moving bar means a scan is in progress. Once the total byte count is known, the fill shows verified bytes across shards. The last file name is just one of the parallel reads. Wait for the entire report before submitting.

An invalid edit leaves the previous valid value in the draft. Preflight brings the invalid input back into focus. Correct it or press `Esc` in that field to restore the value. Rerun preflight after changing model links, data, version or settings.

Click an issue in training preparation or follow the link in a preflight error or sidebar warning. The canvas temporarily opens the node that supplies the setting, including a separate operator or shared input. The card and sidebar scroll to the field and briefly highlight it. Your saved layout and training parameters stay unchanged.

## Canvas and workflows

### Favorite parameters

Click ☆ next to a parameter you change often. Open Favorites in Quick setup or in the parameter sidebar. A favorite points to a control in the current branch. Changing its value edits the same draft as the full control. A field can be unavailable when its algorithm or input is inactive.

### Quick setup

Open Quick setup in the sidebar to work through Model, Dataset, Adapter method, Training, VRAM & speed and Save. Choose existing resources or fill paths. A counter flags missing setup steps. Use Details to locate advanced settings or open the Training panel.

Use this view for common single-branch edits. Return to Canvas to switch or connect branches, share components or inspect the actual graph. Switching views never submits a job.

### Edit on the canvas or in the training panel

Press `Ctrl + F` in the parameter sidebar or training panel. Search for a label or a field name such as `training.batch_size`. In the search box, press `Enter` to jump to the first matching field or `Esc` to clear the search and return to your previous position. While composing text, Enter confirms the input method's suggestion.

The training panel lists every matching group in the directory and counts all matching fields. Large searches show up to 18 groups per page, normally within 128 fields. A node stays on one page. Click a directory entry to jump straight to its page. Clear the search to return to your original group and page.

When you zoom in, selected nodes and nodes near the center show details first. Pinch with two fingers to zoom and lift one finger to continue panning. The canvas respects the system setting for reduced motion.

Click a card title to select it. Edit numeric fields, choices and toggles directly on the card. Use **Expand details** for additional rows, the sliders button to see all parameters for one node, or the expand button in the Node parameters header to open the Training panel. In a narrow sidebar, look for **Parameters** and an expand icon or **Panel**. Fields can be grouped into optional components. Search `Ctrl + F` by visible name or key. Explicit template and import values also count as changes.

| Setting | Modes | Meaning |
| --- | --- | --- |
| Training length | Steps / Epochs | One target. Switching back recalls the previous input. |
| Image size | Side / MP / Multi | Use one pixel limit or train each image at several sizes. Only the selected mode is submitted. |
| LR warmup | Steps / Ratio | Set the active value to zero to disable warmup. |
| Dataset use | Training / Validation only | Controls whether a folder contributes updates. |
| Validation source | Ratio / Separate folder | A group change can be undone as one action. |
| Starting point | Full resume / Load weights | Choose a checkpoint folder or a model file. |
| Weight exports, resume checkpoints, samples | Steps / Epochs / Both | Each has its own schedule. Both fires on either condition and deduplicates coincident events. |

| Gesture | Result |
| --- | --- |
| Wheel, pinch or + / − | Zoom the canvas. Click the percentage for 100%, or press `F` to fit. The overview simplifies distant nodes. |
| Drag sidebar boundaries | Resize navigation, node library and inspector independently. Double-click to reset. |
| Drag the monitor’s top border | Change its height. Focus it for ↑ / ↓, Shift for finer changes, End for maximum height or Home to reset. |
| Drag a node’s bottom-right grip | Scale text, controls and ports together from 65–200%. Double-click to reset. |
| Drag its right edge | Adjust card width without changing the type size. |
| Drag its bottom center | Reveal rows or collapse them. Double-click to show all applicable rows and again to reset. |
| Alt-drag a node | Duplicate it. Escape before dropping cancels. |
| Shift-drag on blank canvas | Select several nodes. Use the context menu to group or reuse them. |
| Enter or focus out | Commit a single-line edit. Escape cancels uncommitted input. Arrow keys move among available choices. |
| Click blank canvas | Clear selection and show workflow hints and node count. |

### Workflows and settings

Launch the installed application using [Windows setup](Windows.en.md) or [Linux setup](Linux.en.md). The connection indicator opens Resources & service. Check the running engine and environment there. On Windows, open Updates → Check GitHub for updates → Download and prepare update. The app downloads and verifies the files. Review any environment change before downloading new dependencies. Choose Install & restart when the queue is empty. A trusted local update ZIP is optional.

Settings opens in the workspace. Appearance controls language, Classic or Minimal design, light or dark colors, system theme, font, grid and minimap. Drag inside the minimap to move a large workflow. The sidebar can collapse to icons. Hover for labels. Escape returns to the previous view.

| Shortcut | Action on the canvas |
| --- | --- |
| `Ctrl + ,` | Open settings |
| `Ctrl + O` | Open local workflows and recent drafts. Select Import workflow for an external file. |
| `Ctrl + S` / `Ctrl + Shift + S` | Save this tab / save a copy |
| `F2` / `Shift + F10` | Rename the selected tab / open its menu |
| `Space` / `F` | Add a node / fit the workflow |
| `Ctrl + Z` / `Ctrl + Y` | Undo / redo |
| `Ctrl + C` / `Ctrl + V` / `Ctrl + D` | Copy / paste / duplicate |
| `Ctrl + A` / `Delete` | Select all nodes / remove the selection when the canvas has focus |
| `Ctrl + G` / `Ctrl + Shift + G` | Group / ungroup |
| `Esc` | Cancel the current action or close the active menu |

Text inputs retain their normal editing shortcuts. In the node library use ↑ / ↓ and Enter to inspect, Tab to move to **+**, then Enter or Space to add. A dragged connection filters the list to compatible nodes. Enter and Escape stay with an active input method while composing text.

**Version notice.** A workflow can omit values that the connected engine fills from defaults. Click the bottom notice → Check defaults. Review **Engine defaults** in Effective parameters. Select **Update version** to change the draft marker, then save the tab. This leaves explicit values intact. A normal save alone keeps the original marker. A shared workflow marker covers all branches, while preflight checks the selected target. Copy a read-only snapshot before editing.

**Device readings.** Click the waveform in the bottom bar for individual NVIDIA GPUs, VRAM use, utilization, power, temperature and system memory. The compact summary uses the first readable GPU. Unavailable readings appear as dashes. The displayed usage also includes other processes.

### Presets and subworkflows

Right-click a node and save chosen settings as a preset. For a group, select its nodes, open the context menu and create a subworkflow. Name it, choose exposed settings and save it to reuse in other tabs. Presets carry settings and internal links. Local resource paths, hidden drafts, resume sources and training extensions stay with the original workflow. Reconnect outside ports and verify paths after insertion.

## From queue to exported weights

### Review the training timeline

Open the preflight overview and look at the training plan. Read exports, checkpoints, validation and sampling as separate event sequences. Inspect first and final events as well as periodic intervals. A scheduled event and a final event of the same kind at one step count once. Recheck the timeline after changing batches or duration.

### Reorder jobs and manage history

With focus in History or Favorites, press `Ctrl + F` to search, then `↓` to enter the results. Use `↑` and `↓` to move the focus and `Enter` to open a job. Browsing results leaves the queue order intact. Resource lists and the prompt library use the same keys. Collections with more than six model path groups or datasets show a filter above the list. With focus inside the group, press `Ctrl + F` to search by name or path. Moving with the arrow keys keeps the current selection until you press `Enter`.

Pause the queue before reorganizing later jobs if needed. The active run keeps going. In Queued, drag a waiting job or use Alt + ↑ / ↓. Resume the queue after checking the order. An estimated start depends on preceding jobs and known preparation or postprocessing times.

Search by name, model, ID or note. Star important runs and save notes with `Ctrl + Enter`. In History or Favorites, choose Select and then select all matching finished entries across pages. You can deselect individual entries. Review the count and any favorites before confirming. Changed selections must be checked again. Deletion permanently removes history, snapshots, logs, curves and notes. It keeps on-disk outputs, checkpoints, samples and saved workflow files.

### Reuse part of a configuration

Keep the destination workflow active. Choose a completed source under Training queue → History → Snapshot → Reuse settings. Review before and after values by group, including any new connections. For example, reuse the optimizer and warmup while keeping the current dataset, starting point and output. Apply to the draft. Undo the change together with `Ctrl + Z` and run preflight before submitting.

### Locate folders and files

Use Outputs → Open folder on the intended job. Show file selects an existing file where supported. Copy the original path if the drive is unavailable. The run ID and step help distinguish identical output names. Refresh after reconnecting a drive or restoring a folder.

### One-off samples and completion notices

Open Training controls and enter one temporary prompt for one image. The temporary text is encoded on the CPU and stays out of the workflow. Leaving it blank can run the configured list, so read the count before confirming. Configure completion notifications under Settings → Resources & service.

### Automatic settings

Select the model, data and target in Setup before opening **Auto settings**.

1. By model uses the current template and catalog. The regular MOSS LoRA reference uses layers 10–41, rank 32, alpha 128, Muon, LR 0.00005 and 5% warmup.
2. When compatible history for the same folder exists, select a prior run and inspect its values. Favorites are prioritized. The base variant, adapter and device type must match.
3. Compute and storage are reconsidered for this machine. Existing low-precision files retain their encodings. Mixed FP8, W4A8, W6A8 or NVFP4 backbones usually call for BF16 computation. Review any proposed INT8 changes.
4. Only suggestions that keep existing explicit choices are preselected. Batch and duration are opt-in. Review added nodes, then apply. Data, output and sampling settings are preserved. Undo is available.

Shared controls, full resumes and adapter shapes fixed by initial weights can prevent a change. Without a connection, only built-in references are available. Hardware and weight checks take precedence over a suggestion.

### Run a short trial

In Setup choose Trial run. Create a separate copy of the target branch with 1–4 updates per stage. For a typical single stage, the default is three steps at constant LR without warmup, with a final checkpoint and export. Review the `trial-` name and the output location. Submitting the copy performs actual training. A copy without the original resume source cannot exercise strict restoration.

### Train separate datasets with the same settings

Open Batch training in Setup. Choose 2–16 registered datasets, review their order and distinct output names, and run batch preflight. Resolve missing components with a single-job check first. Submit only after all pass. The jobs run independently in queue order. To combine images into one adapter, feed several datasets into a single processing node instead.

### Check layer and dataset usage

In preflight verify selected layer indices, projection types, parameter counts, train and validation images, exposures per folder and batches per epoch. Check which images were excluded or duplicated. A horizontal flip, repeats and a validation split can all change exposure counts. The displayed optimizer steps include accumulation and tail handling.

### Layer learning rates

Select trainable layers first. Assign positive learning rate ratios to disjoint inclusive layer intervals. Check for duplicate indices. To freeze a layer, remove it from the training scope. A zero learning rate multiplier is not a valid substitute. Per-layer rates and rank allocation control different parts of training.

### Train and export DoRA

Select **DoRA** in the **Adapter** menu to train a magnitude per output channel. The canvas, inspector, Quick setup and training panel share the same choice. DoRA skips the fused addition used for plain LoRA.

**LoRA+** is a separate switch for both LoRA and DoRA. Turning it on for the first time gives the up projection twice the learning rate of the down projection. Set the multiplier to 1 or turn the switch off for equal rates. Turning it back on restores the last multiplier. The DoRA magnitude multiplier is independent. LoKr, LoHa and BOFT hide both controls.

Existing workflows keep their values. `lora.dora = true` selects DoRA, and a `lora.up_lr_ratio` other than 1 enables LoRA+. Opening a workflow leaves its parameters unchanged.

Use the default ComfyUI-compatible export with loaders that normalize against the original base weight. Choose Standard DoRA for loaders that normalize after applying the update. The direction matrices are shared. The saved magnitude follows the selected convention. Keep the complete resume directory and parent files. Old checkpoints that trained DoRA on NVFP4 projections before the 0.6.42 correction can be incompatible with optimizer restoration.

### Time and disk estimates

Preflight deducts restored steps from remaining updates, counts coincident events once and includes each output’s final-save policy. EMA exports add storage only when enabled. Unknown preparation or sampling timings can make the total an underestimate. Review free space on the output and cache drives separately.

### Queue and snapshots

Each submission freezes its workflow, resolved settings and input references. Further draft edits leave the job unchanged. The service rechecks files before starting. After a lost response, locate the submitted ID before retrying with the same ID. Open Snapshot to examine the submitted graph read-only, export native settings or copy a new editable workflow.

### Control or extend a run

| Command | What happens |
| --- | --- |
| Pause training | Stops at a safe point and keeps the model in memory. Resume to continue. |
| Save now | Writes weights and a full checkpoint. Wait for the confirmed event. |
| Save & pause | Ends the run and holds the queue after saving. Frees training VRAM. |
| Stop early | Stops at the chosen epoch and retains the original LR plan. Can be canceled before the boundary. |
| Stop gracefully | Tries to save completed updates. Other jobs can start unless the queue is paused. |
| Extend training | From a verified endpoint checkpoint, add steps or epochs. The new target can raise LR and alter the EMA window. |

### Recover an interrupted run

Check the final log events, recovery suggestions and verified files. When a checkpoint is available, create a resume draft from the latest valid one. If newer files are incomplete, review how many updates an older checkpoint repeats. Keep the original target during partial resume. For a changed LR, optimizer or model setup, initialize from compatible exported weights with a fresh optimizer. Verify a new draft before queueing.

### Run outputs

Each job receives a separate folder under the output root. Keep the original folder for verification. The typical contents are listed in [Run files](User-Guide.en.md#use-and-compare-weights). In particular, `exports/` contains inference weights, `checkpoints/` contains restart state and `samples/` contains generated images when enabled. A snapshot holds configuration and cannot regenerate deleted weight files.

### Inspect adapter weights

The inspector recognizes LoRA, DoRA, LoKr, LoHa and BOFT exports. LoHa needs two complete pairs of matrices. Four-dimensional `oft_blocks` describe output channels only. The matching base supplies the input width. BOFT stores the rotation constraint in Alpha, with 0 meaning no limit.

Inspect a verified run export in Outputs or choose a local file in Models. Check target architecture, key layout, ranks, alpha, algorithm and shapes. A converted copy can change a compatible naming layout. Changing key names cannot adapt an incompatible architecture. Copy the verified file to your authorized ComfyUI LoRA directory and keep the original for history.

### Link events and curves

Select a metric. Scroll to zoom the step axis, drag or use Shift + scroll to pan, then double-click to show the full history. Filter events, jump to an event step and inspect its log entry. From the log, locate the corresponding point on the chart. Gaps mean a metric was not recorded. Validation and sampling can occur at sparse steps.

### Training performance

Compare mean update speed, samples per second, step median and P90. P90 is the time within which 90% of measured updates finished. Per-step history emphasizes recent updates and omits the first when several are available. For a breakdown, enable **Profile training stages** in Acceleration before running. Timing covers up to 32 steps after warmup. GPU stream waits and shared transfers can overlap. Use measured throughput to judge the overall effect.

Allocated VRAM measures live tensors. Reserved VRAM already includes the allocator’s live allocations. The sum would count them twice. Peak process RAM can include caches and resident file mappings. Compare device totals, per-stage readings and job peaks separately.

## Sampling

Sampling runs outside the training graph when the device and queue are idle. It can start from a registered base model without a training record. Generated files go to a separate folder.

### Generate one image

Choose a model and path group, then use the base alone or attach local adapter weights. Enter a positive prompt, image size, seed, number of denoising steps and guidance. For a negative prompt use guidance above 1. Review the expected count and confirm. Leaving the page lets generation continue. Stopping the service cancels it.

### Use a training record

Select a completed run as a shortcut to its local base and verified exported weights. A record may still exist after its output was removed. If a file is unavailable, restore it and refresh or select a local model and weights directly. Previous images can remain available even if a source moved.

### Compare weights

Select files or training steps, strengths and prompts. Each prompt keeps the same seed across its row and column comparisons. Include a base control if useful. For a slider, the three-way shortcut uses −1, base and +1. Check the image count before confirming. A comparison is limited to 64 images. Split larger comparisons.

Switch prompts to see the corresponding matrix. Compare strengths across columns and weights across rows. Enlarge a cell, star it or copy its settings. For eligible training weights, copy the original adapter to the chosen ComfyUI folder. Set the desired strength when loading the adapter.

## Reduce interface overhead

The Windows launcher opens a WebView2 canvas, normally on local port 7357. An existing matching instance can be restored on a second launch. Drag empty title-bar space to move the window. Double-click to maximize or restore. The default renderer requests software rendering. If you need hardware acceleration for a large graph, close after training and use `.\LP-LatentPilot.exe --gpu-ui`. This setting concerns the interface.

Use **Compact monitor** to see the current stage, queue, progress, speed, loss and ETA with less interface overhead. The Windows launcher also supports `.\LP-LatentPilot.exe --monitor`. A manual switch caches open drafts and clears per-tab undo and redo history after warning you. Save important edits first. Returning reloads the canvas.

The monitor prefers the running job, then the next waiting job, then a recent finished run. It is independent of the history selection. Updates normally arrive about every five seconds during activity and every fifteen seconds while idle. An interrupted connection marks displayed progress as stale.

### Minimize and close

- On Windows, drag empty space in the custom title bar to move the window. Double-click to maximize or restore it. Both the canvas and compact monitor show a thin, theme-matched border and a system shadow when restored. Drag an edge or corner to resize. Maximizing hides the border and shadow.
- On Windows, click the title bar × once, even with the navigation sidebar open in a narrow window. If a confirmation appears, choose an action there.
- Use the minimize button to keep the Windows application on the taskbar. During training the app can switch to compact monitoring when safe. An unsaved dialog or pending submission may keep the canvas active. Restore from the taskbar.
- The desktop × and Alt + F4 request shutdown. With active jobs, cancel to continue, minimize to the tray or confirm stopping. Double-click the tray icon to restore it. Saving is best effort at a safe boundary. There may be no checkpoint before the first update.
- Let pending saves finish. After restarting, check waiting jobs before resuming a paused queue. Benchmarking, quantization and separate image generation may also require confirmation.
- Closing a browser tab leaves its service running. On Linux use the launcher again to reconnect or use `~/LP-LatentPilot/LP-LatentPilot --stop` to stop an idle service.

## Resource library

Library entries reference files at their original locations. Keep the actual files and required folder permissions available. A new entry can have several path groups or dataset members.

### Let a local agent edit a resource

Use Copy for agent to provide the entry reference and give specific instructions. The local agent can read a revision and prepare a change. Review the diff before saving and reload the entry if another editor has changed it. Changes to files, preflight and actual submission are separate actions. See [Agent access](Agent.en.md).

### Search a large library

Use the search box and change the sort to recent access or name. Check the type and revision before applying an entry. New dataset entries are easy to find in recent results. Opening a resource to inspect it leaves the current training job alone.

#### Find paths and group members

Filter by a folder fragment, group label or member name. Expand a match and confirm the full path. A saved default group is a starting selection. Check the selected path group when several model variants share components.

### Models

| Location | Entry point | What to check |
| --- | --- | --- |
| ComfyUI tree | Import from ComfyUI | Select the distribution root or the ComfyUI folder so adjacent tokenizers and `extra_model_paths.yaml` can be discovered. Review external folder access. |
| Multiple disks | Scan folders | Ctrl-select sibling folders in the Windows chooser, add more locations on other drives or use authorized roots. |
| Renamed files or custom layout | Add manually | Select the model type and fill a pipeline root or individual component paths. Partial entries can be completed later. |

Review detected component paths and precision. Select complete models and add them to the library. A weight header can identify renamed files but cannot always distinguish Base from SFT. Verify the actual variant before adding it.

#### Download models and choose precision

Start with **Download model** or reuse the scan results through **Download missing files**. Choose an available file, reuse a local one or skip a component. Review source, size, disk space and destination. Automatic source selection checks supported official and mirror endpoints. A skipped component can leave an incomplete set. A complete, verified set can be registered automatically.

| Model | Backbone options | Text encoder options |
| --- | --- | --- |
| MOSS-Image Base / SFT | INT8 ConvRot by default, or BF16 shards | INT8 ConvRot by default, W4A8 GPTQ or BF16 shards |
| Anima | BF16, optionally quantize at load time | BF16 |
| Krea 2 RAW | Provide an authorized local backbone | Scaled FP8 or BF16 |

#### Quantized copies

Choose a saved base and path group. Select **Quantized copy** while the queue and device are idle. Preview the source, destination and components. Quantization uses local files and keeps the originals. A persistent copy takes additional disk space. Sampling a numerical error cannot predict image quality.

| Format | Practical effect |
| --- | --- |
| INT8 | A common first choice when reducing storage. Keep floating-point originals for comparison. |
| INT8 ConvRot | Rotate groups of 256 columns before compression. Incompatible with original-position outlier splitting. |
| FP8 E4M3 | Row-wise FP8. Check support in any external loader that expects a tensor-wide scale. |
| W6A8 ConvRot | Six-bit values with 256-column rotation and a scale per 16 columns. Use native storage and BF16 acceleration. |
| NVFP4 | Experimental smaller backbone format. Per-group scales and larger quantization error are possible. Use a compatible BF16 path. |

Create a copy from a supported FP16, BF16 or FP32 source. By default only the backbone and required configuration are written. Other components can keep their original paths. Compressing a text encoder separately offers INT8, INT8 ConvRot, FP8 E4M3 and W6A8 ConvRot, retaining the weights needed for text input.

#### Use existing models

All three model families accept compatible local backbone projections encoded as FP32, FP16, BF16, INT8, INT8 ConvRot, FP8 E4M3 / E5M2, NVFP4, W4A8 or W6A8. File names are hints. Inspect the header, matching architecture, projection shapes and scale tensors. Available download choices are a smaller set.

- **MOSS** supports separate and fused QKV. Outlier splitting is limited to the eligible unrotated INT8 Base LoRA path.
- **Anima** supports self-attention, cross-attention and FFN projections. Preserve floating-point weights for the frozen text adapter.
- **Krea 2** needs its exact backbone structure and projection layout. NVFP4 requires both grouped and global scales.
- **NVFP4** needs aligned projections without padding, 128-row and 64-column alignment, grouped scales every 16 columns and a global scale. MOSS fused QKV must align after splitting too. Native storage and BF16 acceleration can decode by projection. NVFP4 backward on MOSS INT8 is a separate experiment.
- **Temporary quantization** converts eligible floating-point projections in memory at load time. Existing encodings stay unchanged. Repeated loads repeat the work. Create a separate quantized copy for frequent reuse.
- **INT8 decoding** can retain BF16 activations. INT8 acceleration also changes activation computation. Confirm the selected path in preflight and actual kernel usage after loading.
- **Text encoders** have separate projection checks. The backbone storage option only applies to the backbone. Existing supported low-precision text encoders can decode independently. A full text cache hit may avoid encoding altogether.

#### Repair moved paths

Choose **Models → Repair paths** after moving a drive or folder. Select the affected entries, choose the new location, preview matching components and check shared groups and affected workflows. A matching name alone cannot establish compatibility. Recheck any remaining missing paths and refresh affected open drafts before training.

#### Configure and apply manually

Add a path group for a different local layout with the same base model type. Set a root folder or link components such as the backbone, text encoder, tokenizer and VAE separately. Check paths with **Check model only**, then use the group in the active workflow. Leave unrelated explicit paths blank. A stale explicit path can block an otherwise usable model.

### Datasets

Choose an image folder and matching caption format. New entries include subfolders by default. Set a file extension, prefix, suffix or shared fixed prompt where applicable. Keep training-specific settings in the workflow. For a slider pair, select two distinct folders containing matching subpaths, stems and image sizes.

#### Crops, exclusions and tag edits

In Datasets open a resource and use **Crops, exclusions & tags**. Preview the crop on the actual bucket, exclude unwanted images and apply tag operations to eligible formats. Check the changed caption. Saved adjustments leave original images and sidecar files intact. A rename can break a relative adjustment key.

#### Mix datasets by share

Use Repeats for per-image counts. To request a mixture, choose Share on every participating training dataset. For example, assign 60, 25 and 15 positive units to three folders. Keep independent validation folders outside the mixture. Check rounded counts and actual exposures in preflight. A folder with no usable training samples cannot participate.

#### Mask part of an image

Use an image alpha channel or a separate grayscale PNG folder. For `photos/winter/01.jpg` use `masks/winter/01.png` outside the image folder, with dimensions matching the oriented image. White has full weight. Black contributes nothing by default. Gray values interpolate. Inversion swaps black and white. Background weight 0.1 gives black pixels a relative weight of 10%. The mask follows the same crop, flip and bucket as the image.

#### Regularization datasets

Keep regularization off on the primary dataset. Add a second dataset and select **Class images** for ordinary denoising of general examples or **Preserve base model** to approach frozen-base predictions under the same noise, timestep and text. The latter requires an extra no-gradient forward when present in a batch. Set shares and loss multipliers separately. Regularization images stay out of automatic validation splits. Keep at least one ordinary training folder. Slider LoRA uses a separate source.

#### Bind resources

Select an authorized root or choose a local folder using the picker. Select the intended model group or dataset entry and apply to the target. Look for shared-branch warnings. Verify every active source in preflight. Choosing a different library entry or changing a linked folder after preflight requires a new check.

#### Dataset gallery

Focus a thumbnail and use the arrow keys to select an image. Left and right can cross pages. `Home` and `End` select the first and last items on this page. Use `Page Up` and `Page Down` to switch pages. Press `Enter` to open the large preview, then zoom with the wheel or a pinch and drag to pan. Press `Esc` to return focus to the current thumbnail, even after changing pages.

Hover over a linked dataset card to see a thumbnail when available. Open the gallery to inspect original images, paths and captions. Refresh after files move. The preprocessing preview shows crops, effective dimensions and processed captions. Sampling generates new images using the model and is a separate operation.

#### Check images and captions

Use **Check images and captions** to verify folder access, image counts and matched captions. Use UTF-8 sidecars with the same stem. Correct missing pairs, unreadable images and invalid masks before training. With a fixed prompt, enter the shared description instead of per-image captions.

### Review storage and clean shared caches

Open **Settings → Storage**. Review which locations consume space and preview eligible shared encodings. Check the selected categories before removing anything. A future run may need to encode again. Protect run folders, checkpoints and user data separately. Keep enough free space on the output drive for both the next export and a full checkpoint.

### Protect shared resources

Applying a group writes values into the nodes that actually supply them. Shared sources can affect several branches. Select the intended target, isolate it where needed and review the indicated number of affected jobs. Undo a single application with `Ctrl + Z`. Editing a library record does not silently replace values already submitted to training.

### Manage workflows

Choose **New workflow** for templates, **Open workflow** for local files or recent drafts, and **Import workflow** for an external file. Every tab retains its own viewport, selection and edit history. Edits and undo affect the active tab. A dot indicates unsaved edits.

Double-click a tab or press F2 to rename. Enter accepts and Escape cancels. Saving updates the file name while keeping the folder. Output naming stays independent. Right-click to save a copy, open the local folder or manage versions. Compare versions, restore to a draft and save explicitly. If another application changed a file, reopen it or save a separate copy.

#### Workflow files

Saved workflows use `.lpflow.json` files. An index supports search and history. The default location is `workflows/` in the workspace. Settings → Storage can change the folder using the system chooser. Old and new folders must be separate. Resolve conflicting names first. Keep a backup during migration. A portable workflow can include resource references. Rebind on the destination and check actual files before running.

## Choose a template

Choose the family first. MOSS-Image includes Base and SFT in one group. **Quick trial** is for a 20-step pipeline check. **Regular training** supplies a longer starting plan. **Slider LoRA** learns an attribute in two directions. The acceleration strategy is selected independently. Set a VRAM tier in Acceleration. Review the preview before creating a workflow.

| Template | Starting point |
| --- | --- |
| MOSS-Image Base · Quick trial | Test Fast INT8 for 20 steps with the regular settings of Muon, 1024 px, rank 32, alpha 128 and layers 10–41. |
| MOSS-Image Base · Regular training | Train on the full dataset for 50 epochs and save every 4 epochs. Muon · 1024 px · Rank 32 / Alpha 128 · Layers 10–41. CUDA + BF16 + INT8, 5% warmup then a steady 0.00005. |
| MOSS-Image Base · Slider LoRA | Select two image folders or enter three prompts in text mode. Muon, 100 steps, rank 8, alpha 8. Adjust direction with positive or negative weights on one LoRA. |
| MOSS-Image SFT · Quick trial | Test Fast INT8 for 20 steps with the regular settings of Muon, 1024 px, rank 32, alpha 128 and layers 10–41. |
| MOSS-Image SFT · Regular training | Train on the full dataset for 50 epochs and save every 4 epochs. Muon · 1024 px · Rank 32 / Alpha 128 · Layers 10–41. CUDA + BF16 + INT8, 5% warmup then a steady 0.00005. |
| MOSS-Image SFT · Slider LoRA | Select two image folders or enter three prompts in text mode. Muon, 100 steps, rank 8, alpha 8. Adjust direction with positive or negative weights on one LoRA. |
| Anima Base · Quick trial | Run 20 steps to check the model, dataset and weight export. Attention LoRA · AdamW · 1024 px · Rank 32 / Alpha 32. CUDA + BF16. Verify both tokenizers first. |
| Anima Base · Regular training | Train on the full dataset for 10 epochs and save every 2 epochs. Attention LoRA · AdamW · 1024 px · Rank 32 / Alpha 32. CUDA + BF16. Verify both tokenizers first. |
| Anima Base · Slider LoRA | Select two image folders or enter three prompts in text mode. AdamW, 100 steps, rank 8, alpha 8. Adjust direction with positive or negative weights on one LoRA. |
| Krea 2 RAW · Quick trial | Run 20 steps to check the model, dataset and weight export. Attention LoRA · AdamW · 1024 px · Rank 16 / Alpha 16. CUDA + BF16 + INT8. Use RAW or compatible INT8 weights. |
| Krea 2 RAW · Regular training | Train on the full dataset for 10 epochs and save every 2 epochs. Attention LoRA · AdamW · 1024 px · Rank 16 / Alpha 16. CUDA + BF16 + INT8. Use RAW or compatible INT8 weights. |
| Krea 2 RAW · Slider LoRA | Select two image folders or enter three prompts in text mode. AdamW, 100 steps, rank 8, alpha 8. Adjust direction with positive or negative weights on one LoRA. |
| MOSS single task | Start with eight connected nodes for your first MOSS LoRA run. Positive and negative prompts are included. Sampling is off by default. |
| MOSS · 512 px trial | Muon · 512 px · Rank 16 / Alpha 64 · CUDA + BF16 + INT8. Layers 10–41 for 50 epochs. CPU image encoding and layer streaming. The smaller size and rank may reduce detail. |
| MOSS · Sample during training | Muon · 1024 px, 20 steps. Sample every 10 steps and at the end. |
| MOSS components | Choose the DiT, text encoder, tokenizer and VAE separately when components are in different locations. |
| MOSS loss & timesteps | Set loss and timestep sampling separately to compare training configurations. |
| MOSS · INT8 benchmark | Muon · 1040 px, 152 steps. Compare INT8 speed and memory use on the same data. |
| Process & preview data | Preview crops, augmentation, buckets and captions without training. |
| Progressive resolution training | Select one dataset. Train at 768 for steps 1–1,000 and 1024 for steps 1,001–2,000. |
| Staged multi-dataset training | Select datasets A and B separately. Train on A for 1,000 steps, then B for 1,000. Both resolutions start at 1024 and can be changed independently. |
| Batch planning · Token budget | Plan batch sizes from resolution and token budget, then preview the training schedule. |
| Resume from checkpoint | Restore optimizer state and progress from a full checkpoint. For adapter files alone, use Load weights. |
| New LoRA · Layers | Choose rank, initialization and trainable layers to limit the scope of fine-tuning. |
| LoRA groups · ATTN & FFN | Set separate ranks and learning rates for attention and FFN. |
| LoRA vs. LoKr | Share one dataset between two branches. Submit LoRA and LoKr separately to compare them. |
| Compare ranks with validation | Compare two ranks with the same validation data and base model. |

### Train MOSS for 50 epochs

Choose MOSS-Image → Base → Regular training. Confirm a local Base pipeline, the caption files, 1024 resolution, aspect buckets and a 4096-token limit. Check rank 32, alpha 128, Kaiming initialization and layers 10–41 for Q, K, V, O and FFN projections. Start with one image per batch.

The template uses Muon with LR `0.00005`, linear 5% warmup followed by a constant rate, weight decay `0.01` and gradient clipping at 1. It targets 50 epochs and exports every four epochs. Check CUDA, BF16, the proposed storage and compute paths, offload floor, EMA window and final output separately. A matching old workflow may have different explicit settings. Confirm the current report.

## VRAM and training speed

### Start with limited VRAM

| GPU tier | Planning budget | Starting behavior |
| --- | --- | --- |
| 24 GB | 21 GiB | Keep more weights resident and use headroom to reduce recomputation |
| 16 GB | 13 GiB | Adjust residency and caches to available memory |
| 8 GB | 6 GiB | MOSS offloads at least 32 layers and uses CPU EMA. Spare memory can retain attention results. |
| 4 GB | 2.75 GiB | Offload frozen blocks and recomputation inputs. Disable extra activation caching. |

These are planning budgets. GPU architecture, drivers, free host RAM and other programs still matter. A budget of 0 follows available memory. A positive budget covers the training reserve, resident weights, prefetch and optional caches. A fixed tier updates related placement fields while preserving compute mode and the selected base storage. The 4 GB mode needs checkpointing for activation offloading.

Check the failing phase. Reduce encoding batch size for encoder peaks. During updates, try a smaller microbatch, more offload or recomputation. During sampling, lower the size or switch decoder placement. Review the total step count after changing batches.

### Benchmark this device

Use **Acceleration → Benchmark** on an idle device. Compare one change at a time with the same scope, input order, images, buckets and effective batch. The short run performs actual updates without producing a usable adapter. It excludes loading, setup, validation, sampling and exports. Use generated samples separately to judge quality.

#### Hold effective batch constant

An effective batch of 4 allows microbatch × accumulation combinations of `1 × 4`, `2 × 2` and `4 × 1`. The search accepts 2–64 and considers exact factors with up to eight accumulation steps. Token ceilings, tail handling or warmup can disqualify a candidate. Large enough buckets can be compared separately and weighted by exposures.

Compare samples per second, or pairs per second for paired slider training. Read peak reserved VRAM and the number of examples covered. Exclude failed, numerically rejected and over-budget candidates. Review projected epoch counts and steps before applying. Changing microbatch layout may change the training result even at the same nominal effective batch.

#### Kernels and memory

Smart auto considers hardware, model, available budget and matching local measurements. Manual component settings take priority. Benchmark history can match across restarts when device, software, sources, data, adapter and batch settings agree. A candidate in preflight can still fall back at runtime because of tensor shapes or numerical checks. Read **Kernel usage** for actual calls.

- **Gradient checkpointing** recomputes activations during backward. Automatic mode estimates whether the largest microbatch fits. Speed first can avoid recomputation with headroom. VRAM first, activation offload, ultra-low VRAM and manual FFN chunking can require checkpointing.
- **Dynamic activation caching** changes retained intermediates according to available headroom. Compare measured reduced and initial levels on similar batches. A policy may trade a small throughput change for lower VRAM.
- **Weight prefetch** can overlap host transfers and computation. Pinned or double-buffered staging uses RAM. Adjacent compatible jobs may reuse a frozen model copy in RAM while keeping adapter state and outputs separate.
- **Low precision** changes storage, computation or both. Check which path applies to the backbone, text encoder and adapter. For MOSS Base LoRA, original-position outlier splitting and rotated ConvRot weights are incompatible. Select a matching path, then rerun preflight.

### Allocate rank by budget

Choose LoRA or New LoRA and select the layers and projections. Open **Allocate rank by parameter budget**. This budget counts trainable parameters. Set GPU memory separately in Acceleration.

1. Start from a fraction of the current parameter count, such as 75%, or set an integer limit. Compare even parameter distribution, similar rank, existing proportions or a bias toward earlier or later layers.
2. Review each layer’s projections, old and proposed rank and parameter cost. Wider projections can receive a smaller rank for the same cost. Preflight checks the actual model.
3. Editing a row locks it. Unlock with the lock icon. Preview distributes the remainder across unlocked layers. Explicit group ranks, shared modulation and DoRA parameters contribute fixed costs. Integer ranks can leave an unused balance.
4. Apply the allocation to the workflow or close to discard the preview. Undo in one action. Resetting the layer table keeps explicit group ranks.

A group override takes precedence over the layer table, followed by global rank. Alpha and learning rate stay unchanged, so the scale `alpha / rank` can change. The table applies to LoRA, LoRA+, DoRA and Slider LoRA. LoKr uses its own factorization. Keep the original table on full resume. See [advanced training](Advanced.en.md).

## Optional MOSS acceleration and diagnostics

Start with the existing training settings. Check Effective parameters in Preflight. Keep data order, buckets, batch size and precision fixed when comparing runs.

**Choosing kernels**　Start with Auto in training acceleration. Run local auto-tuning when the GPU is idle. It compares eligible implementations and cache layouts using observed calls, throughput and peak memory. Explicit overrides and separate operator nodes take precedence.

| Node | When to try it | Trade-off |
| --- | --- | --- |
| FFN chunking and cache | Frozen FFN fusion on an INT8 prefix. Gate gradient encoding on trainable layers | Avoids the wide intermediate or reuses gradient codes. The latter needs temporary storage |
| FFN chunking and cache → Projection cache policy | Checkpointing and gate cache on, activation offload off, all projections in a contiguous trainable suffix | Original keeps the existing layout. Cost compares gates, QKV and O. Attention first prioritizes QKV. Keep weights resident favors fewer transfers within the budget |
| Normalization and position | Residual fusion with BF16 residuals and INT8 projections | Turn off FP32 residuals and online rotation |
| Low-precision compute | Shape-aware INT8 tiles vary traversal by token count, matrix dimensions and GPU cache | Preserves precision. Short inputs can keep the original order |
| LoRA / LoKr kernels | LoKr factor backward with factor mixing and factor 8 or 16 | A small FP32 reduction replaces full transposes. Accumulation order can change |
| Attention backend | Single-image attention backward for unmasked BF16 sequences of 128–8192 joint tokens, 24 heads of width 128 | Efficient forward with a tiled backward. Compare against Auto. Try variable-length attention for uneven batches |

Gate gradient encoding and projection caching apply to LoRA and LoKr. Switching to LoHa or BOFT preserves the previous draft. With uneven batches and the local SM120 variable-length kernel, auto-tuning can test both options together after separate hits on Flash Varlen and projection caching. It checks for real output reuse, memory fit and a measured benefit. First-use compilation can dominate very short runs.

MOSS projection counts separate forward calls, recomputation and backward calls. The log compares against the plan only for supported layouts. The JSON file beside an export reports layers with an all-zero factor under `verification.zero_factor_layers`.

**Optional training strategies**　Both start off and stay outside auto-tuning.

- In timestep sampling, choose the two-epoch Clean-end cycle. The target rises from the lower share to the upper share and back, initially 12%–38% with a floor at the native share. The phase follows absolute updates and survives resume.
- In the learning rate schedule, choose two-stage cosine restart. Updates split roughly 2 to 1. With a peak of 0.0002 over 1,800 updates, update 1,200 reaches 0.000016, update 1,201 restarts at 0.00009 and the final update reaches 0.000002. Warmup and hold belong to stage one. At least five updates are required.

- **Flash variable-length attention** (`runtime.moss_flash_varlen`) packs unequal image and text sequences in a multi-image microbatch. CUDA BF16 acceleration checks forward and backward results first. Single images, equal lengths or unavailable kernels use regular attention. Check the actual backend and hit count.
- **Asynchronous activation offload** (`runtime.async_activation_offload`) requires gradient checkpointing and activation offload. It uses pinned host memory and prefetches one layer during backward. Allow room for one extra buffer. Automatic tuning evaluates eligible candidates and requires a real kernel hit.
- **Loss by noise band** (`training.moss_loss_by_noise`) groups per-image errors and counts into four equally wide σ bands. The measurement follows mask normalization and precedes loss weighting. Hover over a point to see its sample count. Empty bands have no point for that update. Compare trends within a band.
- **Clean-end sampling** (`training.moss_clean_end`) starts off. Progress mode gradually increases the probability of σ ≤ 0.5. Adaptive mode also compares recent windows of loss by noise level. Use it with the native MOSS time distribution and ordinary training. A full checkpoint preserves the feedback state.
- **Residual diagnostics** (`training.moss_residual_interval`) inspect the image positions of the first microbatch at the first step, at each positive interval and at the last step. Check peak-to-RMS and the energy share of the top eight channels. Hover over a point to see the corresponding layer and dominant channel.
- **FP32 residuals** (`runtime.moss_fp32_residual`) increase storage and accumulation precision. **Online residual rotation** (`runtime.moss_residual_rotation`) uses a grouped Hadamard transform within joint blocks. Both start off, conflict with MOSS input fusion and keep the original export basis.

### Caption variants and NF4

With Auto-detect, put the JSON in `cat.txt` or `cat.json` next to `cat.png`. The explicit Multi-length JSON mode expects `cat.json`. Supply at least one of the following keys. Training samples distinct nonempty captions uniformly. Validation uses the first available caption in long, medium, short order. Encoding includes all alternatives and budgets for the longest one.

```json
{"long":"A white cat on a windowsill, its fur lit by the afternoon sun","medium":"A white cat sunbathing on a windowsill","short":"white cat"}
```

Choose **NF4** in base storage to pack floating-point projections with one FP32 scale per 64 values. Training decodes them on demand. This preserves source files, compute precision and export precision. Compare decoding speed as well as peak VRAM.

## Read the parameter tables

- **Default** comes from the engine catalog for each applicable model and adapter. Templates, paths, components and explicit edits may supply other values. Check Effective parameters for the current job. Blank means unspecified. Toggles correspond to `true` and `false`.
- **Range** includes both endpoints unless the description says otherwise. Read the purpose to interpret zero. Some settings only apply under a compatible model, algorithm, optimizer or mode. A red asterisk marks a required input in context.
- **Find a control** by name, its original key or a relevant node. Click **?** beside it for details. The library’s **+** adds a node. Clicking a name alone only opens help.
- **Follow ownership.** Component fields stay on the parent until a component takes over. Splitting inherits current values. Connecting an existing component uses its values. Disconnecting restores local drafts. Merging writes the current settings back. Tables list a field once, under its owning node.
- **Isolate edits** with Copy for this branch when multiple targets share a component. Read-only snapshots require a new editable copy.

## Models & data

### Base model

Choose a registered [model](#models), or select the base model version first and locate the files manually. Point to a pipeline directory, add search folders or specify components individually. Give the resolver at least one local folder or component to start from.

| Base model | Text and image components | Layers | Projections per layer |
| --- | --- | --- | --- |
| MOSS-Image Base / SFT | Qwen3.5 and Flux.2 VAE | 0–41 | Four attention and two feed-forward |
| Anima | Qwen3 0.6B, Qwen and T5 tokenizers, Qwen-Image VAE | 0–27 | Four self-attention, four cross-attention and two feed-forward |
| Krea 2 | Qwen3-VL 4B Instruct, matching tokenizer and Qwen-Image VAE | 0–27 | Q, K, V, output, attention gate and three feed-forward |

Switching versions retains the previous paths, timesteps and projection choices in a local draft. Reselect any incompatible layers or projections. Switch back to restore the draft, or use `Ctrl + Z` to undo. Make a branch copy to edit a node shared across model families.

For ComfyUI, select the `models` root and grant access to any external encoder or tokenizer folders separately. Anima and Krea 2 templates start offline. Krea 2 RAW requires the appropriate access. You can provide a complete local path.

Select local files only to stay offline. A model-only check lists resolved files and missing components without downloading. If you allow missing files to be fetched, review the proposed downloads before the run. They go to the model cache.

`model` · Fields · 10 · 4 available as components

- **Output · Model** → [Adapter](#adapter) · Model, [New LoRA](#new-lora) · Model, [Dataset statistics](#dataset-statistics) · Model

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| DiT | [DiT loader](#dit-loader) | DiT weights |
| Text encoder | [Text encoder](#text-encoder) | Text encoder |
| Tokenizer | [Tokenizer](#tokenizer) | Tokenizer |
| VAE | [VAE codec](#vae-codec) | VAE |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Base model version | `components.base_model` | `moss_image_base` | MOSS-Image Base `moss_image_base`, MOSS-Image SFT `moss_image_sft`, Anima Base `anima`, Krea 2 `krea2` | Base model component used for training. |
| Pipeline folder | `model.root` | Blank | Path | Local pipeline, ComfyUI model root or folder where missing components can be resolved. |
| Local models only | `model.offline` | Off | Toggle | Prevent automatic downloads of missing files. |
| Extra search folders | `model.search_dirs` | Empty list | List of folders | Additional local model folders, searched in order. |
| Download cache | `model.cache_dir` | Blank | Path | The engine caches downloads here and leaves the original model folder intact. |
| Download limit (GiB) | `model.max_download_gib` | `0` | Number, 0–1024 | Maximum combined size of missing files to download. Set to 0 for no limit. |

[Back to node index](#node-index)

### New LoRA

Connect [Base model](#base-model) here and send the trainable model to [Training task](#training-task). Choose LoRA or DoRA and optionally enable LoRA+. Set rank and alpha before selecting the training scope. Use one rank or [allocate rank by budget](#allocate-rank-by-budget). For LoKr, LoHa or BOFT, use [Adapter](#adapter) instead. Existing six-node workflows remain usable.

Choose either a scope or layer groups. Connecting a group keeps the original scope as a draft until you disconnect it. A LoRA+ multiplier of 2 gives each up matrix twice the learning rate of its down matrix.

A positive modulation rank adds MOSS's shared time modulation layers. With their alpha set to 0, the engine uses main alpha multiplied by the square root of modulation rank divided by main rank. These layers use the global learning rate and Kaiming initialization. Block SVD and channel calibration do not apply to them.

`new_lora` · Fields · 21–23 · 11 available as components

- **Required inputs**　Model ← [Base model](#base-model)
- **Optional inputs**　Group ← [Layer group](#layer-group) (multiple, in order), Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Trainable model** → [Training stage](#training-stage) · Trainable model, [Training task](#training-task) · Trainable model

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Initialize | [LoRA initialization](#lora-initialization) | Down projection init, SVD solver, SVD slice index, Interleaved slices |
| Calibrate | [Channel calibration](#channel-calibration) | High-activation channels to skip, Channel mean absolute values, Channel means, Calibration samples |
| Layers | [Layer selection](#layer-selection) | Block indices, Target layers, Custom projections |

See [LoRA adapter settings](#adapter) for rank, alpha, dropout, layer learning rates, LoRA+, DoRA and modulation.

[Back to node index](#node-index)

### Adapter

The menu lists **LoRA, DoRA, LoKr, LoHa and BOFT**. LoRA and [DoRA](#train-and-export-dora) share rank, alpha, training scope and the LoRA+ setting. Returning to LoRA stashes the DoRA magnitude multiplier. LoKr, LoHa and BOFT each keep a separate draft. Only the active settings are submitted.

- **Targets.** Train all, attention, feed-forward or only query and value (`qv`). Custom projections require at least one selection. An empty block list means all eligible blocks. Enter unique, in-range indices. See [Layer selection](#layer-selection) and [rank budgets](#allocate-rank-by-budget).
- **LoRA.** Rank must fit each target matrix. The scale is alpha divided by rank. Rank 16 and alpha 8 give 0.5.
- **LoKr.** A manual factor must divide both dimensions of every target and cannot be 1. Rank must fit the smaller factored dimension. For a positive rank, alpha 0 uses the rank and yields scale 1. Rank 0 uses a full second matrix and requires both alpha and rank dropout to be zero.
- **LoHa.** The adapter multiplies two low-rank updates elementwise and scales the result by alpha / rank. Rank and alpha both default to 8. For the same rank, LoHa trains twice as many parameters as plain LoRA. Input and module dropout are available.
- **BOFT.** Rotate output channels in blocks. Leave block size and stages at 0 for automatic selection per projection. Inspect actual widths, stages and group counts in the preflight layer map. The output width must be divisible by `block size × 2^(stages−1)`. Set the rotation constraint to 0 for no limit.
- **Layer selection.** Drag across layers for a LoHa or BOFT parameter estimate based on standard model sizes. Preflight uses the actual model layout. A learning-rate table that would exceed the depth of another base stays in the original base’s draft.
- **Training and export.** Both support layer and projection selection, block learning rates, training stages, EMA, resumable checkpoints and local sampling. See [LoHa TOML](../../LP-Trainer/examples/config.loha.toml) and [BOFT TOML](../../LP-Trainer/examples/config.boft.toml). Both can use low-precision base kernels. LoRA and LoKr fusion stays specific to those methods.
- **MOSS LoKr acceleration.** Select BF16 or INT8 acceleration with automatic fusion. A factor of 8 or 16, three zero dropout rates and BF16 adapter math allow the mixing kernel on compatible layouts including ranks 16, 32 and 64, and full rank 0. INT8 can also fuse the residual. Check actual calls after training. See [LoKr](LoKr.en.md).
- **Dropout.** Available controls depend on the method. BOFT has none. Input dropout masks individual values, rank dropout masks rank channels per sample, and module dropout skips the whole adapter residual for a layer. All apply only during training.

`adapter` · LoRA 22–24, LoKr 11, LoHa 9, BOFT 8 fields including adapter choice

- **Required inputs**　Model ← [Base model](#base-model)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Trainable model** → [Training stage](#training-stage) · Trainable model, [Training task](#training-task) · Trainable model

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Adapter | `components.adapter` | `lora` | LoRA (`lora`), DoRA, LoKr (`lokr`), LoHa (`loha`), BOFT (`boft`) | Adapter method used for training. DoRA uses `lora` with `lora.dora = true`. |

**LoRA settings**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Rank | `lora.rank` | MOSS-Image Base → `16`, MOSS-Image SFT → `16`, Anima Base → `32`, Krea 2 → `16` | Integer, 1–256 | **MOSS, Krea 2**　Low-rank dimension of each target projection.　·　**Anima Base**　Anima LoRA rank. Start with 32. |
| Alpha | `lora.alpha` | MOSS-Image Base → `16`, MOSS-Image SFT → `16`, Anima Base → `32`, Krea 2 → `16` | Number, 0.000001–4096 | LoRA scaling numerator. The effective scale is alpha / rank. |
| Layer rank budget | `lora.block_ranks` | Empty list | List | Ranks indexed by layer starting at 0. Set 1–256 to override. A value of 0 or an omitted entry uses global rank. Manual group ranks take precedence. Unselected layers stay frozen. |
| Layer LR multipliers | `lora.block_lr` | Empty list | List | Learning rate multipliers for inclusive, non-overlapping layer ranges. Unspecified layers use 1. Applies only to selected layers and multiplies group, stage and projection factors. |
| Enable DoRA | `lora.dora` | Off | On when DoRA is selected | DoRA learns magnitude per output channel and direction in the low-rank branch. It computes an extra direction norm and skips LoRA-only fused addition. |
| DoRA magnitude LR multiplier | `lora.dora_lr_ratio` | `1` | Number, 0.000001–1000 | Magnitude learning rate relative to the down projection. Applies only with DoRA. |
| LoRA+ up LR multiplier | `lora.up_lr_ratio` | `1` | Number, 0.000001–1000 | LoRA+ up-projection learning rate divided by the down-projection rate. Use 1 for equal rates. |
| Modulation rank | `lora.mod_rank` | `0` | Integer, 0–256 | Only for MOSS. LoRA rank for the shared time modulation layer. Use 0 to leave it frozen. |
| Modulation alpha | `lora.mod_alpha` | `0` | Number, 0–4096 | Only for MOSS. Modulation alpha. A value of 0 takes the main alpha and scales it by the square root of the rank ratio. |
| Input dropout | `lora.dropout` | `0` | Number, 0–0.95 | Randomly drop adapter input elements during training only. |
| Rank dropout | `lora.rank_dropout` | `0` | Number, 0–0.95 | Randomly mask rank channels per sample and compensate the remaining channels for dropout probability. LoKr requires a positive decomposition rank. |
| Module dropout | `lora.module_dropout` | `0` | Number, 0–0.95 | Probability of skipping a layer’s entire adapter residual, keeping the base output. Drawn independently on each forward pass. |

**LoKr settings**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Rank | `lokr.rank` | `16` | Integer, ≥ 0 | Decomposition rank of the second matrix. Use 0 for a full matrix, which may increase VRAM and file size. |
| Alpha | `lokr.alpha` | `0` | Number, 0 or 0.000001–4096 | Decomposed mode scales by alpha / rank. Use 0 for a scale of 1. Keep 0 in full mode. |
| Layer LR multipliers | `lokr.block_lr` | Empty list | List | Learning rate multipliers for inclusive, non-overlapping layer ranges. Unspecified layers use 1. Applies only to selected layers and multiplies group, stage and projection factors. |
| Factor | `lokr.factor` | `0` | Integer, 0 or ≥ 2 | Side length of the first square matrix. Must divide both input and output dimensions. Use 0 to choose the largest valid factor from 2 to 8. |
| Input dropout | `lokr.dropout` | `0` | Number, 0–0.95 | Randomly drop adapter input elements during training only. |
| Rank dropout | `lokr.rank_dropout` | `0` | Number, 0–0.95 | Randomly mask rank channels per sample and compensate the remaining channels for dropout probability. LoKr requires a positive decomposition rank. |
| Module dropout | `lokr.module_dropout` | `0` | Number, 0–0.95 | Probability of skipping a layer’s entire adapter residual, keeping the base output. Drawn independently on each forward pass. |
| Target layers | `lokr.targets` | `all` | **MOSS, Krea 2**　All projections `all`, `attention`, Feed-forward `ffn`, Q and V only `qv`, Custom projections `custom`　·　**Anima Base**　All projections `all`, `attention`, Self-attention `self_attention`, Cross-attention `cross_attention`, Feed-forward `ffn`, Custom projections `custom` | **MOSS**　Joint block projections to adapt.　·　**Anima Base, Krea 2**　Projection types to train. |
| Custom projections | `lokr.projections` | Empty list | Unique projection names | **MOSS**　Choose at least one of q, k, v, o, ffn_up_gate and ffn_down without duplicates.　·　**Anima Base**　Choose at least one of q, k, v, o, cross_q, cross_k, cross_v, cross_o, ffn_up and ffn_down without duplicates.　·　**Krea 2**　Choose at least one of q, k, v, o, attn_gate, ffn_gate, ffn_up and ffn_down without duplicates. |
| Block indices | `lokr.blocks` | Empty list | Unique layer indices for this model | **MOSS**　Zero-based joint block indices to adapt. An empty list includes all blocks.　·　**Anima Base, Krea 2**　Block indices from 0 to 27. An empty list selects all blocks. |

**LoHa settings**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Rank | `loha.rank` | `8` | Integer, 1–256 | Rank of each LoHa factor pair, capped by the smaller projection dimension. Increasing it costs more compute and VRAM. |
| Alpha | `loha.alpha` | `8` | Number, 0.000001–4096 | Scale the elementwise product of the two LoHa updates by Alpha / Rank. |
| Layer LR multipliers | `loha.block_lr` | Empty list | List | Learning rate multipliers for inclusive, non-overlapping layer ranges. Unspecified layers use 1. Applies only to selected layers and multiplies group, stage and projection factors. |
| Input dropout | `loha.dropout` | `0` | Number, 0–0.95 | Randomly drop adapter input elements during training only. |
| Module dropout | `loha.module_dropout` | `0` | Number, 0–0.95 | Probability of skipping a layer’s entire adapter residual, keeping the base output. Drawn independently on each forward pass. |
| Target layers | `loha.targets` | `all` | **MOSS, Krea 2**　All projections `all`, `attention`, Feed-forward `ffn`, Q and V only `qv`, Custom projections `custom`　·　**Anima Base**　All projections `all`, `attention`, Self-attention `self_attention`, Cross-attention `cross_attention`, Feed-forward `ffn`, Custom projections `custom` | **MOSS**　Joint block projections to adapt.　·　**Anima Base, Krea 2**　Projection types to train. |
| Custom projections | `loha.projections` | Empty list | Unique projection names | **MOSS**　Choose at least one of q, k, v, o, ffn_up_gate and ffn_down without duplicates.　·　**Anima Base**　Choose at least one of q, k, v, o, cross_q, cross_k, cross_v, cross_o, ffn_up and ffn_down without duplicates.　·　**Krea 2**　Choose at least one of q, k, v, o, attn_gate, ffn_gate, ffn_up and ffn_down without duplicates. |
| Block indices | `loha.blocks` | Empty list | Unique layer indices for this model | **MOSS**　Zero-based joint block indices to adapt. An empty list includes all blocks.　·　**Anima Base, Krea 2**　Block indices from 0 to 27. An empty list selects all blocks. |

**BOFT settings**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Layer LR multipliers | `boft.block_lr` | Empty list | List | Learning rate multipliers for inclusive, non-overlapping layer ranges. Unspecified layers use 1. Applies only to selected layers and multiplies group, stage and projection factors. |
| Block size | `boft.block_size` | `0` | Integer, 0 or an even value from 2 to 64 | Output channels per rotation block. Choose an even number from 2 to 64, or 0 to pick 8, 4 or 2 automatically for each projection. |
| Butterfly stages | `boft.stages` | `0` | Integer, 0–16 | Number of butterfly stages. The output width must be divisible by block size × 2^(stages−1). Set 0 to select up to 3 stages automatically. |
| Rotation constraint | `boft.constraint` | `0` | Number, 0 or 0.000001–4096 | Limit the norm of the skew-symmetric matrices across each projection. Use 0 for no limit. BOFT stores this constraint in Alpha. LoRA uses Alpha for scaling. |
| Target layers | `boft.targets` | `all` | **MOSS, Krea 2**　All projections `all`, `attention`, Feed-forward `ffn`, Q and V only `qv`, Custom projections `custom`　·　**Anima Base**　All projections `all`, `attention`, Self-attention `self_attention`, Cross-attention `cross_attention`, Feed-forward `ffn`, Custom projections `custom` | **MOSS**　Joint block projections to adapt.　·　**Anima Base, Krea 2**　Projection types to train. |
| Custom projections | `boft.projections` | Empty list | Unique projection names | **MOSS**　Choose at least one of q, k, v, o, ffn_up_gate and ffn_down without duplicates.　·　**Anima Base**　Choose at least one of q, k, v, o, cross_q, cross_k, cross_v, cross_o, ffn_up and ffn_down without duplicates.　·　**Krea 2**　Choose at least one of q, k, v, o, attn_gate, ffn_gate, ffn_up and ffn_down without duplicates. |
| Block indices | `boft.blocks` | Empty list | Unique layer indices for this model | **MOSS**　Zero-based joint block indices to adapt. An empty list includes all blocks.　·　**Anima Base, Krea 2**　Block indices from 0 to 27. An empty list selects all blocks. |

[Back to node index](#node-index)

### Dataset

Open **Data folder → Datasets** and search by name or folder. Select a group from a multi-folder entry. The node shows the library name and copies caption and reading settings while keeping existing training parameters. **Replace folder only** keeps the node's caption settings and clears image-specific adjustments. **Local folder** opens the folder picker. The folder name is used when there is no unique library match.

New nodes and library entries use **Auto-detect**. Existing settings stay intact. Older configurations without a format use the engine default `text`. For each image, the trainer checks for `.txt`, then `.json`, then `.caption` and reads the first match. You can mix these formats in one directory.

| Content | Interpretation |
| --- | --- |
| `a white cat, looking out of the window.` | A plain description, kept intact |
| `cat, blue_eyes, windowsill` | A short tag list. Ambiguous text stays intact. Choose Tags to force tag processing. |
| `{"caption":{"long":"a white cat on a windowsill","short":"white cat"},"watermark":[]}` | Read long, medium and short from the top level or under caption. Sample distinct nonempty versions uniformly during training. Validation uses the first available version. |
| MOSS layout with `summary` and optional `items` | Spatial information stays intact. Disable horizontal flips and caption prefixes or suffixes. |

Preflight identifies invalid or unsupported JSON by file. In Auto-detect mode, group tag edits apply only to recognized tag lists. Check each result in the gallery or review counts and examples in preflight.

Pair images and captions in one directory. Choose an existing [dataset](#datasets) to replace just the path or also use its reading and caption settings. A configured node retains training and validation options. Connect multiple folders to [Dataset processing](#dataset-processing) to give each its own captions, repeats and loss multiplier. Repeats change the number of samples per epoch. Loss scaling only changes their contribution.

The first folder selected for an empty node or during setup enables subfolders. Turning it off persists across folder changes. The engine default shown below applies when `data.recursive` is omitted. Imports keep their settings.

Use still PNG, JPEG, WebP or BMP files. By default `lake.png` pairs with a UTF-8 `lake.txt` beside it. Avoid duplicate image stems in one folder and overlapping roots.

Hover for about 0.35 seconds to see the first matching image, file name and original dimensions. Panning, zooming, dragging or leaving closes the preview. Empty or unreadable sources produce no thumbnail. The briefly cached thumbnail respects recursion. Use the header image icon to [browse the gallery](#dataset-gallery) and refresh changed files.

`subset` · Fields · 18 · 10 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Dataset** → [Dataset processing](#dataset-processing) · Dataset

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Captions | [Captions](#captions) | Caption format, Fixed prompt, Caption extension, Caption prefix, Caption suffix |
| Augment | [Augmentation](#augmentation) | Horizontal flip, Alpha mask, Mask folder, Invert mask, Background weight |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Data folder | `data.directory` | Blank | Path | Folder with images and matching UTF-8 captions. You can also specify subsets. |
| Repeats | `data.repeats` | `1` | Integer, 1–1000 | Number of times each sample appears per epoch. |
| Include subfolders | `data.recursive` | Off | Toggle | Scan subfolders recursively, skipping links and directory junctions. |
| Sampling share | `data.sampling_share` | `0` | Integer, 0–1000 | Set to 0 to use repeats. Positive shares such as 60, 25 and 15 allocate samples proportionally each epoch. Excludes validation sets. Leave repeats at the default when using shares. |
| Dataset edits | `data.edits` | Empty list | List | Store crop positions and exclusions by relative image path. Apply whole-tag additions, deletions and replacements in order to comma-separated tags. Source files stay intact. |
| Loss multiplier | `data.weight` | `1` | Number, 0.0001–100 | Scale the training loss for samples in this folder. |
| Regularization | `data.regularization` | `off` | `off`, Class images `class`, Preserve base model `preserve` | Class images use the usual denoising target. Preserve base model matches the frozen model’s prediction at the same noise and timestep, adding one forward pass to affected batches. Both modes exclude these images from validation splits and allow separate shares and loss weights. |
| Dataset role · Validation only | `data.validation_only` | Off | Toggle | Reserve this entire folder for validation. Exclude its images from training, flipping and calibration. |

[Back to node index](#node-index)

### Slider LoRA

Start a Slider LoRA workflow for the desired model. Connect this node alone to [Dataset processing](#dataset-processing), then to [Training task](#training-task). Choose LoRA on [Adapter](#adapter). A branch accepts one slider source with no ordinary datasets or LoKr.

- **Paired images.** Match `cool/scene/01.png` to `warm/scene/01.jpg` by relative folder and file stem. Keep dimensions identical and vary one attribute. A shared neutral description overrides matching `.txt` captions. Captions present on both sides must agree. Preflight checks pairs. Both sides share buckets and validation membership.
- **Text direction.** Use “a potted plant by a window” as neutral, then add “in cool light” and “in warm light” for the two ends. The negative endpoint describes a concept to learn, distinct from a sampling negative prompt. Use a base model that understands the distinction. Disable validation splits and caption dropout. One epoch gives one update per distinct noise size. Use steps to set a fixed update count.
- **Direction.** Swap the endpoints to reverse the effect. Start at multiplier 1. The engine backpropagates once per direction and combines the gradients. In Sampling, compare the exported LoRA at −1, base and +1 using the same seed and neutral prompt. Training does not generate this comparison automatically.
- **Optional preservation.** A separate concept such as “a green tree” adds a frozen prediction and two differentiable predictions per microbatch. Leaving it blank skips all three. Benchmark again if enabled. A high weight can weaken the intended effect.

Save paired folders in Datasets. Search for missing or duplicate matches and zoom both sides together. Applying the folders fills an empty neutral description and preserves existing prompts, settings and files. The gallery matches names. Preflight checks dimensions and captions.

The node starts with paired images. Ordinary configurations omit slider training. The two sources keep separate drafts. Disconnect text-only shared inputs before switching to images. Speed counts one pair or one noise sample as a unit. Text direction also runs the configured base denoising steps plus three extra forward passes without gradients per microbatch.

Check a base image first, particularly on Anima at 256 pixels. A 512-pixel cool/warm test improved direction with pure-noise probability 0.25, but the slider was nonlinear. Treat that value as a single observation. For strict [resume comparisons](Slider-LoRA.en.md), select deterministic mode before starting and keep the hardware and environment fixed.

`slider` · Fields · 11

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Slider data** → [Dataset processing](#dataset-processing) · Dataset

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Training source | `data.slider_mode` | `off` | `off`, Paired images `paired`, `text` | For paired images, match the two folders by relative file name. Text direction uses three prompts. |
| Negative images | `data.slider_negative_dir` | Blank | Path | Folder for the effect toward which negative slider weights should move. |
| Positive images | `data.slider_positive_dir` | Blank | Path | Folder for the effect toward which positive slider weights should move. |
| Neutral prompt | `data.slider_target` | Blank | Text | Neutral description shared by both endpoints. Paired images can use matching .txt files instead. Text direction requires this prompt. |
| Positive prompt | `data.slider_positive` | Blank | Text | Full prompt for the positive endpoint. Preserve the neutral subject and composition. |
| Negative prompt | `data.slider_negative` | Blank | Text | Full prompt for the opposite endpoint. This is independent of the negative sampling prompt. |
| Text guidance | `data.slider_guidance` | `1` | Number, ≥ 0.000001 | Scale the difference between text direction targets. Higher values push the endpoints farther apart. Independent of sampling CFG. |
| Base denoising steps | `data.slider_steps` | `2` | Integer, 1–64 | Euler steps the frozen base model takes from pure noise toward the current timestep before each text direction batch. More steps take longer. |
| Training strength | `data.slider_strength` | `1` | Number, ≥ 0.000001 | Apply positive and negative values of this multiplier to LoRA during training. Alpha and export format remain unchanged. |
| Protected prompts | `data.slider_protect` | Blank | Text | Optional description of an unrelated concept to preserve. Adds one base prediction and two signed training passes per batch. Leave blank to avoid that cost. |
| Protection loss weight | `data.slider_protect_weight` | `1` | Number, 0.000001–1000 | Protection loss relative to direction loss. Higher values favor the original base response and can weaken the slider. |

[Back to node index](#node-index)

### Dataset processing

Connect one or more [datasets](#dataset), or a single [Slider LoRA](#slider-lora). Adding a dataset from the library also creates the link. Reorder inputs using the node name or folder name and hover to see each path. Check the dataset alone, or send it to both preprocessing preview and training.

#### Size by resolution or MP

Choose **Side**, **MP** or **Multi** on the node, in its parameters or in setup. Enter one or more numbers and press `Enter` or click outside. Editing a shared [Size & buckets](#size-and-buckets) or [Parameter value](#parameter-value) also affects its other branches.

| Mode | Input | Pixel limit |
| --- | --- | --- |
| Resolution | Reference side, default `1024`. Use 64–2048 in multiples of 16 for current models. | Squared side. `1024` gives 1,048,576 pixels or exactly `1.048576` MP. |
| MP | For example `0.5`, `1` or `1.5`. Range 0.004096–4.194304, up to six decimal places. | `1 MP` caps the area at 1,000,000 pixels. Dimensions are aligned down after bucketing. |
| Multi | Starts at `512 768 1024`. Separate sides with spaces or commas, or click presets. The same range and stride apply to each side. | Apply each squared side as a separate pixel limit. Repeated sides and equal output shapes for the same image merge automatically. |

Switching from MP to resolution uses the square root aligned down to the model increment. For 1 MP this displays 992. Switch back without editing to recover 1 MP. Enter 768 first to get 0.589824 MP. Only the local draft keeps the inactive entry. Exports and runs contain the active choice.

Preflight shows the actual bucket, or the count and largest area for several buckets, excluding fully dropped tails. Text direction displays the noise dimensions. Training size is a ceiling. A 256 × 256 image pair remains at 256 even at a reference side of 512. Sample sizes are separate.

[Preview preprocessing](#preview-preprocessing) shows each size. With aspect buckets, a 2000 × 1000 image becomes 1408 × 704 at 1 MP or 1392 × 688 at resolution 992. Disabling buckets crops to a square. No mode upscales small images.

#### Multiple resolutions and bucket step

Choose **Multi** on Dataset processing or Size & buckets. Enter `512 768 1024`. Edit **Step** beside the bucket switch or use the presets in the panel. The default of `0` follows the model stride, currently 16 px. Choose a multiple of that stride no greater than the smallest reference side or the image’s shorter edge. A larger step usually means fewer buckets and may crop more. Turn buckets off for square crops. Turning them on restores your previous step.

| Training image | 512 | 768 | 1024 | Distinct samples |
| --- | --- | --- | --- | --- |
| 2000 × 1000, 64 px grid | 704 × 320 | 1024 × 512 | 1408 × 704 | 3 |
| Same image, square crops | 512 × 512 | 768 × 768 | 992 × 992 | 3 |
| 400 × 350, 64 px grid | 384 × 320 | 384 × 320 | 384 × 320 | 1 |

With the grid on, the two images above produce four samples. Two duplicate sizes merge before flips and repeats. Each pair of Slider images shares a size and crop. Validation uses the largest available size once. Distinct files with equal dimensions remain separate samples.

Check the sample count and per-bucket table in preflight. Each microbatch contains one shape. Dropping incomplete batches can skip small buckets entirely. Extra sizes usually mean more steps per epoch and more image cache space. A fixed update target stays the same and may stop before every size appears. For native TOML, set `resolutions = [512, 768, 1024]`, `buckets = true` and `bucket_step = 64`. Omit `resolution` and `megapixels`. Multiple sizes and a custom bucket step require LP-Trainer 0.6.53 or later.

Older workflows continue to use resolution. MP needs `data.megapixels` support, introduced in LP-Trainer 0.4.0.dev16. An older service can still edit and save drafts. Finish running jobs before restarting the service or switch back to resolution.

#### Token limits and captions

Token counts include model-specific templates and special tokens. A limit of 4097 is valid. Longer encoded captions raise an error without silent truncation. Zero disables this length check, though longer text can consume more VRAM. For tags or layout, supply a local CSV with `name` and `category` columns.

`dataset` · Fields · 12 · 9 available as components

- **Required inputs**　Dataset ← [Dataset](#dataset) or [Slider LoRA](#slider-lora) (multiple, in order)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Training data** → [Dataset stage](#dataset-stage) · Training data, [Training task](#training-task) · Training data, [Preview preprocessing](#preview-preprocessing) · Training data, [Dataset statistics](#dataset-statistics) · Training data

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Size | [Size & buckets](#size-and-buckets) | Resolution, Pixel limit (MP), Multiple resolutions, Aspect ratio buckets, Bucket step |
| Validation | [Validation set](#validation-set) | Validation split, Validation seed, Validate every (steps), Max validation images |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Token limit | `data.max_tokens` | `0` | Integer, ≥ 0 | **MOSS**　Token limit including the chat template. Set to 0 for no limit. A positive limit rejects overlong captions without truncating them.　·　**Anima Base**　Qwen3 and T5 each check the limit. T5 includes its end token. A value of 0 removes the limit. Overlong text raises an error. The 512-row batch budget minimum has no effect on this check.　·　**Krea 2**　Text tokens passed to Krea 2, including five suffix tokens. A value of 0 removes the limit. Overlong text is never truncated. |
| Tag categories | `data.tag_csv` | Blank | Path | Local CSV for sorting tags by category or converting tags to a layout. Optional for existing layout JSON. |
| Caption dropout | `data.caption_dropout` | `0` | Number, 0–1 | Probability of replacing a caption with an empty prompt during training. |

[Back to node index](#node-index)

### Dataset stage

Connect a Dataset processing node. Choose Steps or Epochs on the card or in the inspector and set an inclusive range. The first stage starts at 1. Editing the start of a later stage adjusts the previous end. If extending a stage leaves no room for a later one, the affected endpoints move forward to preserve at least one step or epoch per stage. This is a single undoable edit. The entire schedule uses one unit and remembers step and epoch values separately. Reuse a Dataset across stages or connect different folders. To mix several folders within a stage, connect them to one processor.

`data_stage` · Fields · 2

- **Required inputs**　Training data ← [Dataset processing](#dataset-processing)
- **Output · Dataset stage** → [Dataset schedule](#dataset-schedule) · Dataset stage

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| End step | `data.end_step` | `1000` | Integer, 1–100000000 | Last update in this stage, inclusive. Stages run in order of end step. The last stage sets the total updates. |
| End epoch | `data.end_epoch` | `1` | Integer, 1–1000000 | Last epoch in this stage, counted from the beginning of the run. Preflight uses each stage’s actual batches and gradient accumulation to calculate updates. |

[Back to node index](#node-index)

### Dataset schedule

Connect each Dataset stage to the schedule, then send its output to the training task. To convert an existing workflow, select the task, choose **Schedule resolutions or datasets by steps or epochs** in the inspector, set the first endpoint and the total duration, and generate the nodes. The original processor becomes the final stage. Append stages as needed. Disconnecting the schedule restores the original duration settings.

Several stages can share a Dataset node. To change the images in just one stage, click **Make independent** in the schedule before choosing another library entry. Editing a shared node affects every stage that uses it.

For a 2,000-step run, set the first stage to 768 with an end step of 1,000 and the second to 1024 ending at 2,000. Step zero is the initial state. Updates 1–1,000 use the first stage and 1,001–2,000 use the second. Buckets and source dimensions can change the actual size. All microbatches within one update use the same stage. Optimizer state and learning-rate progress carry over.

For epochs 1–2 on A and 3–4 on B, suppose A takes two updates per epoch and B takes three. Preflight shows steps 1–4 and 5–10. The calculation uses the actual samples, repeats, buckets, batches and gradient accumulation in each stage. Existing step schedules keep their original unit.

Use up to 32 distinct endpoints, executed in ascending order. Choose sizes, multi-resolution and buckets separately per stage. Match the token limit, tag table, caption dropout and validation settings across processors. With a holdout ratio, identical images share one assignment across all stages. Validation uses each held-out image once at its largest available training size. If you also use training stages, match their unit and total duration to the dataset schedule. Slider LoRA is unsupported.

`data_schedule` · No separate training settings

- **Required inputs**　Dataset stage ← [Dataset stage](#dataset-stage) (multiple, in order)
- **Output · Scheduled data** → [Training task](#training-task) · Training data, [Preview preprocessing](#preview-preprocessing) · Training data, [Dataset statistics](#dataset-statistics) · Training data

[Back to node index](#node-index)

## Parameters & layers

### Layer selection

Split this node from [New LoRA](#new-lora), or share it with several LoRAs. Click a layer to toggle it. Drag across layers to select or deselect in one undoable action. Shift-click extends from the last position. You can also enter `0-5,12,20-41`. Blank selects all. Duplicates are invalid.

MOSS attention includes Q, K, V and O. Its feed-forward block has fused up/gate and down projections. Choose custom projections to select individual ones. Anima separates self-attention from cross-attention. Krea 2 has an attention gate and separate feed-forward gate, up and down projections. Preflight checks the actual weights. Selecting fewer targets still runs the full base model forward pass.

Expand the whole-LoRA summary to see projections, trainable parameters and estimated device state across linked tasks. This includes shared modulation, FP32 weights, gradients, optimizer state and device EMA. Allow additional room for the base model, activations and temporary buffers.

`layers` · Fields · 3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Layers** → [New LoRA](#new-lora) · Layers, [Layer group](#layer-group) · Layers

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Block indices | `lora.blocks` | Empty list | Unique layer indices for this model | **MOSS**　Zero-based joint block indices to adapt. An empty list includes all blocks.　·　**Anima Base, Krea 2**　Block indices from 0 to 27. An empty list selects all blocks. |
| Target layers | `lora.targets` | `all` | **MOSS, Krea 2**　All projections `all`, `attention`, Feed-forward `ffn`, Q and V only `qv`, Custom projections `custom`　·　**Anima Base**　All projections `all`, `attention`, Self-attention `self_attention`, Cross-attention `cross_attention`, Feed-forward `ffn`, Custom projections `custom` | **MOSS**　Joint block projections to adapt.　·　**Anima Base, Krea 2**　Projection types to train. |
| Custom projections | `lora.projections` | Empty list | Unique projection names | **MOSS**　Choose at least one of q, k, v, o, ffn_up_gate and ffn_down without duplicates.　·　**Anima Base**　Choose at least one of q, k, v, o, cross_q, cross_k, cross_v, cross_o, ffn_up and ffn_down without duplicates.　·　**Krea 2**　Choose at least one of q, k, v, o, attn_gate, ffn_gate, ffn_up and ffn_down without duplicates. |

[Back to node index](#node-index)

### Layer group

To train FFN in layers 0 and 4 and attention in layers 1 and 7, create two groups. Enter `0,4` with FFN in the first and `1,7` with attention in the second. Connect both to Groups on the same [New LoRA](#new-lora). All remaining block projections stay frozen.

Each group can use a separate selector. Blank indices mean all layers. You may target different projections in the same layer. Overlapping assignments to the same projection are rejected with the group numbers, layer and projection.

For MOSS, try attention in layers 10–41 at rank 16, alpha 32 and LR 0.00003, and FFN in the same layers at 8, 16 and 0.00002. Layers 0–9 remain frozen. If rank is blank, the allocation takes precedence over the main rank. Blank alpha and LR inherit the main alpha and branch optimizer LR. Schedule ratios apply to all groups. TOML retains them in `[[lora.groups]]`.

`layer_group` · Fields · 6 · 0–3 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Group** → [New LoRA](#new-lora) · Group

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Layers | [Layer selection](#layer-selection) | Block indices, Target layers, Custom projections |

Choose the scope in [Layer selection](#layer-selection). This group can override [rank and alpha](#adapter) and [learning rate](#optimizer-and-lr). Leave blank to inherit them.

[Back to node index](#node-index)

### LoRA initialization

Kaiming is the initial choice. Weight SVD initializes the down matrix with the base weights’ right singular vectors and leaves the up matrix at zero. Centered SVD also removes the mean input direction. Auto uses full decomposition for a shorter side of at most 512 and approximate subspace iteration for larger matrices. Full decomposition can take more time and VRAM.

At slice 1, rank 4 and stride setting 0, directions 4–7 are used. With interleaving 2 they are 1, 3, 5 and 7. The entire selection must fit. Loading existing weights precludes SVD. A full resume restores the trained matrices.

Switching to Kaiming keeps SVD and calibration choices in the local draft only. Setting the exclusion count to zero similarly retains the absolute-mean path. Separate shared nodes keep their own settings. Check all branches that use them.

`lora_init` · Fields · 4 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Initialize** → [New LoRA](#new-lora) · Initialize

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Down projection init | `lora.down_init` | `kaiming` | `kaiming`, Weight SVD `weight_svd`, Centered SVD `weight_svd_nodc` | Initialize the down projection. Centered SVD removes the calibrated mean input direction. |
| SVD solver | `lora.svd_solver` | `auto` | `auto`, `exact`, `randomized` | Auto uses exact decomposition for small matrices and approximate subspace iteration for large ones. |
| SVD slice index | `lora.svd_slice` | `0` | Integer, ≥ 0 | Starting slice of singular vectors. A value of 0 selects the first slice. |
| Interleaved slices | `lora.svd_slice_count` | `0` | Integer, ≥ 0 | A value of 0 uses contiguous slices. A positive interleave stride must exceed the slice index. |

[Back to node index](#node-index)

### Channel calibration

Connect to New LoRA with weight or centered SVD. An exclusion count of 1 excludes the highest mean-absolute input channel for each projection at initialization only. Later updates can change that column. Centered SVD also requires signed means.

The engine normally derives reusable statistics from cached training samples. To supply your own, use local safetensors keyed by full projection name, such as `layers.0.proj.q`. Each value must be a floating-point vector of the input width. Means may have either sign. Absolute means must be nonnegative. Both must remain finite in FP32.

Run preflight again after replacing a file. Resume reuses the saved paths and initialized matrices without rereading calibration files. Keep the original directories authorized. Automatic statistics exclude validation images and are keyed by model, selected projections, samples, precision, device type and compute mode.

`calibration` · Fields · 4 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Calibrate** → [New LoRA](#new-lora) · Calibrate

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| High-activation channels to skip | `lora.svd_drop_loud` | `0` | Integer, ≥ 0 | Exclude this many input channels with the largest mean absolute activations per projection during initialization. Set to 0 to disable. |
| Channel mean absolute values | `lora.channel_stats` | Blank | Path | Optional safetensors file of mean absolute activations by projection. Leave blank to calibrate automatically. |
| Channel means | `lora.channel_mean` | Blank | Path | Optional safetensors file of mean inputs by projection. Leave blank to calibrate automatically. |
| Calibration samples | `lora.calibration_samples` | `8` | Integer, ≥ 1 | Maximum local image and caption pairs used for automatic calibration, selected with a fixed seed. |

[Back to node index](#node-index)

### Batch settings

Batch size caps each microbatch. Gradient accumulation sets how many microbatches contribute to one update. A size of 4 with accumulation 2 uses up to eight samples. A partial final accumulation still updates. The loss is weighted by actual sample count.

- Estimated input cost is `((width / 16) × (height / 16) + longest training text) × image count`. Anima counts at least 512 text tokens. Krea 2 includes its extra tokens. The estimate accounts for empty prompts used by caption dropout. The separate [caption limit](#token-limits-and-captions) and batch budget never truncate text.
- Dynamic batching needs a positive budget. Batches group compatible image buckets, per-image capacity and optionally 64-token text bands. The batch is capped by both budget and batch size. Preflight identifies single samples over budget. With dynamic batching off, an oversized fixed batch is an error.
- Tails are kept by default. Dropping them can remove an entire small bucket. Review the actual distribution, exclusions and updates in preflight. A plan with no samples cannot start. A token budget alone cannot guarantee a VRAM fit.

`batch` · Fields · 6 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Batch** → [Training task](#training-task) · Batch, [Dataset statistics](#dataset-statistics) · Batch

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Batch Size | `training.batch_size` | `1` | Integer, 1–64 | Maximum microbatch size per bucket. |
| Gradient accumulation | `training.gradient_accumulation_steps` | `1` | Integer, 1–65536 | Microbatches per update. The final update of an epoch may use fewer. |
| Batch token budget | `training.max_batch_tokens` | `0` | Integer, ≥ 0 | Image and text token budget per batch, including padding. Set to 0 to disable. Text stays intact. |
| Dynamic batching | `training.dynamic_batch_size` | Off | Toggle | Reduce microbatch size to meet the image and text token budget. Requires a positive budget. |
| Bucket by text length | `training.token_bucketing` | Off | Toggle | Within each resolution, group samples by text length in intervals of 64 tokens. |
| Drop last batch | `training.drop_last` | Off | Toggle | Drop incomplete batches from each bucket. A small bucket may be skipped for a whole epoch. |

[Back to node index](#node-index)

### Parameter value

Right-click a parameter heading or use its input icon. For example, choose epochs in one training task and expose its total duration. Drag the new value node’s output to the highlighted upper-left input of another training task. Clicking the two ports in sequence also works.

Unused shared ports stay hidden. Connected ports remain visible and share changes. Disconnect to restore local drafts. Connect split fields to their owner component. Paths and algorithm choices remain on their original nodes.

Duration, size and warmup each share a single connection across units. Switching units affects all consumers. Equal epochs can mean different step counts with different data or batch sizes. Weight, checkpoint and sample intervals can use steps and epochs together and share them separately.

`value` · No separate training settings

- **Parameter value** → Shared parameter input with the same field name

[Back to node index](#node-index)

## Training setup

### Training task

Connect the trainable model and data on the left. Optionally add an optimizer, acceleration and a starting point. On the right, **Save must connect to [Weight export](#weight-export)**. Attach optional [Resume checkpoints](#resume-checkpoints) and [Image sampling](#image-sampling). Metrics, samples and artifacts feed inspection nodes. Only the selected branch is checked and submitted.

Choose a positive step or epoch count. Canvas, inspector, training panel and setup share the same value. Each unit remembers its entry. The first switch to epochs starts at 1. Zero epochs in older files means steps.

- **Steps.** One optimizer update is one step. `training.max_steps` defaults to 100 with a maximum of 100 million. The target includes updates completed before resume.
- **Epochs.** One pass over the training set is one epoch. The configuration specifies `training.max_epochs` and omits `training.max_steps`. Preflight computes the updates from the data, batches and accumulation.

Only the selected unit is submitted. If an import specifies both positive epochs and explicit steps, select one before preflight. Saving and sampling have independent intervals.

For each bucket, divide samples by microbatch size and round up, or down when dropping tails. Sum the microbatches, divide by accumulation and round up. Ten samples in one bucket, batch 2 and accumulation 2 give five microbatches and three updates per epoch, or twelve updates in four epochs. For dynamic batches check the [training plan](#training-plan).

`train` · Fields · 21–29 · 18–26 available as components

- **Required inputs**　Trainable model ← [Adapter](#adapter) or [New LoRA](#new-lora) or [Training stage](#training-stage), Training data ← [Dataset processing](#dataset-processing) or [Dataset schedule](#dataset-schedule)
- **Optional inputs**　Optimizer ← [Optimizer & LR](#optimizer-and-lr), Acceleration ← [Acceleration](#acceleration), Start ← [Resume training](#resume-training) or [Load weights](#load-weights), Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Required output · Save** → [Weight export](#weight-export) · Training task
- **Output · Checkpoint** → [Resume checkpoints](#resume-checkpoints) · Training task
- **Output · Sample** → [Image sampling](#image-sampling) · Training task
- **Output · Metrics** → [Training curves](#training-curves) · Metrics, [Compare runs](#compare-runs) · Training task, [Training plan](#training-plan) · Training task
- **Output · Samples** → [Compare samples](#compare-samples) · Samples
- **Output · Outputs** → [Checkpoints & weights](#checkpoints-and-weights) · Outputs

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Batch | [Batch settings](#batch-settings) | Batch Size, Gradient accumulation, Batch token budget, Dynamic batching, Bucket by text length, Drop last batch |
| Timestep | [Timestep sampling](#timestep-sampling) | Timestep sampling, Sigma mean, Sigma std. dev., Sigma cutoff, Uniform mix, Pure noise probability, Training time shift, Clean-end sampling, Starting low-noise share, Maximum low-noise share, Feedback window (steps) |
| Loss | [Loss function](#loss-function) | Loss function, Loss weighting, Huber delta, Loss by noise level |
| EMA | [EMA smoothing](#ema-smoothing) | EMA window ratio, EMA device |
| Gradient monitor | [Gradient monitor](#gradient-monitor) | Log gradients every (steps), Top gradient channels, Residual check interval (steps) |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Training length · Total steps | `training.max_steps` | `100` | Integer, 1–100000000 | Target update count including steps already completed before resuming. |
| Training length · Total epochs | `training.max_epochs` | `0` | Integer, 0–1000000 | Train for whole epochs. Omit max_steps when this is positive. |
| Seed | `training.seed` | `42` | Integer, 0–4294967295 | Fix initialization, noise and sample order in each epoch. |

[Back to node index](#node-index)

### Training stage

Use the stage action on a training task or wire Adapter → Training stage → Training stage → Training task. The first stage inherits the original duration. Each added stage copies the previous duration. Their sum replaces the target until all stages are removed.

For example, train attention for 10 epochs at 0.0003, all projections for 30 at 0.0001, then selected layers for 10 at 0.00003. The adapter must cover all planned targets. Each stage can narrow that scope. Preflight rejects empty intersections.

Each stage takes steps or epochs using the current batch plan. Data order, base model, cache, learned weights and EMA carry over. Blank LR, warmup and schedule inherit the optimizer. Warmup 0 disables it for that stage. State resets by default. Inheritance retains only parameters active in both adjacent stages. The first stage initializes, and resume uses the checkpoint. Save, sampling and checkpoint intervals track global progress. Extension adds steps to the last stage. Benchmarks estimate the full adapter, so some stages can be cheaper.

`train_stage` · Fields · 10

- **Required inputs**　Trainable model ← [Adapter](#adapter) or [New LoRA](#new-lora) or [Training stage](#training-stage)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Stage model** → [Training stage](#training-stage) · Trainable model, [Training task](#training-task) · Trainable model

Chain up to 32 stages between Adapter and Training task. Each inherits the optimizer’s learning rate, schedule and warmup. A stage trains only weights that the adapter actually created.

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Optimizer state | `training.stage_optimizer` | `restart` | Reset `restart`, Inherit shared parameters `inherit` | Reset the optimizer at each stage or carry over state for shared parameters. The first stage starts fresh. A full resume restores checkpoint state. |

[Back to node index](#node-index)

### Optimizer and LR

Choose the update rule and base learning rate. Use [LR schedule](#lr-schedule) for warmup and decay. Set gradient clipping to 0 to disable it. With no connection, the engine uses the model and adapter defaults.

**Model defaults.** MOSS-Image Base and SFT use Muon. Anima and Krea 2 use AdamW. An unspecified optimizer follows model changes. Explicit presets, shared inputs and manual selections take precedence. Reset to follow the model again.

**Older configurations.** If a workflow or TOML omits the optimizer, a fresh job uses the current model default. For older MOSS AdamW runs, select AdamW or copy the original job. Full resume inherits an unspecified optimizer from the checkpoint and rejects incompatible overrides. Search for `training.optimizer` in effective parameters. The native configuration records the resolved choice.

**Muon.** It orthogonalizes updates to two-dimensional adapter matrices. Grouping equal shapes reduces calls and can cost VRAM. `match_rms_adamw` scales by the longer matrix side. `original` uses the original scaling. The displayed LR precedes scaling. For comparisons, keep data, layers and seed fixed and vary initialization and optimizer independently.

Search for `AdamW8bit`, `AdamW 8-bit` or `adaw8bit`. Select the optimizer first to see its detailed controls. For INT8 Muon momentum select Muon, then search for `Muon 8-bit` or `INT8`.

| Goal | Choice | Trade-off |
| --- | --- | --- |
| First training or reproduction | Model default or the recorded optimizer | Keep the original settings for full resume. |
| Reduce Muon state | INT8 momentum and BF16 orthogonalization | Each matrix uses separate 32-element blocks. Quantization adds error. See [Optimizer kernels](#optimizer-kernels). |
| Keep AdamW or Lion updates with smaller state | AdamW8bit or Lion8bit | Only tensors with at least 4096 elements are compressed. Small matrices, including many LoKr factors, stay FP32. |
| Reduce second-moment storage | Adafactor | Uses row and column statistics without first momentum. Update clipping is independent of global gradient clipping. |
| Estimate step size | Prodigy | Start with multiplier 1. The estimation coefficient defaults to 1. Bias correction and warmup protection start enabled. Saved starting weights and accumulators cost space. |

Switching ordinary optimizers retains the LR, batch and warmup. Prodigy keeps a separate multiplier. Switching from AdamW at `0.0001` to Prodigy, entering `0.7` and switching back restores `0.0001`. Check per-group and shared overrides. Explicit `training.learning_rate` in TOML wins. To change optimizers with existing weights, initialize a new run from those weights and preflight again.

Optimizer state precision is independent of INT8 base storage and adapter export precision. State estimates omit shared tables, step scalars and allocator overhead. Muon uses a built-in INT8 implementation. If `bitsandbytes` is missing for AdamW8bit or Lion8bit, check the [engine environment](Trainer.en.md).

For MOSS-Image Base with every projection in layers 10–41, rank 32 and alpha 128, the main optimizer state alone takes about 432 MiB for AdamW or 109.69 MiB for AdamW8bit. Keep room for the model, trainable weights, gradients, activations and scratch buffers.

`optimizer` · Fields · 28 · 15 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Optimizer** → [Training task](#training-task) · Optimizer

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Optimizer kernels | [Optimizer kernels](#optimizer-kernels) | Fused AdamW update, Group by shape, Muon update, Momentum precision, Orthogonalization precision |
| Schedule | [LR schedule](#lr-schedule) | LR curve, Warmup steps, Warmup ratio, Starting LR ratio, Min LR ratio, Peak hold steps, Cosine cycles, Polynomial power |
| Update limits | [Decay & clipping](#decay-and-clipping) | Weight decay, Gradient clipping |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Optimizer | `training.optimizer` | MOSS-Image Base → `muon`, MOSS-Image SFT → `muon`, Anima Base → `adamw`, Krea 2 → `adamw` | `adamw`, `adamw8bit`, `lion`, `lion8bit`, `muon`, `adafactor`, `prodigy` | AdamW keeps two moments and Lion keeps one. Their 8-bit variants compress tensors of at least 4,096 elements. Muon separates momentum storage from orthogonalization precision. Adafactor factors the second moment by row and column. Prodigy estimates step size and treats the learning rate as a multiplier. Start at 1. |
| Learning rate | `training.learning_rate` | MOSS-Image Base → `0.0001`, MOSS-Image SFT → `0.0001`, Anima Base → `0.00002`, Krea 2 → `0.0001` | Number, 1e-12–1 | **MOSS, Krea 2**　Learning rate per update. Prodigy treats it as a multiplier and defaults to 1 when omitted.　·　**Anima Base**　Anima learning rate per update. Prodigy uses a multiplier that defaults to 1 when omitted. |
| First moment β1 | `training.beta1` | `0.9` | Number, 0–0.99999999 | First moment coefficient for AdamW, Lion, their 8-bit variants and Prodigy. |
| Second moment β2 | `training.beta2` | `-1` | Number, -1–0.99999999 | Second moment coefficient. A value of -1 selects 0.99 for Lion variants and 0.999 for AdamW variants or Prodigy. |
| Epsilon ε | `training.eps` | `0` | Number, 0–1 | Numerical stability term. A value of 0 selects 1e-8 for AdamW variants and Prodigy, 1e-7 for Muon or 1e-30 for Adafactor. |
| Adafactor clip threshold | `training.adafactor_clip_threshold` | `1` | Number, 1e-8–1000000 | Clip the factored Adafactor update by RMS, independently of global gradient clipping. |
| Step estimate factor | `training.prodigy_d_coef` | `1` | Number, 1e-8–1000000 | Prodigy step size coefficient. Lower values slow the growth of the adaptive step size. |
| Bias correction | `training.prodigy_bias_correction` | On | Toggle | Correct the bias of Prodigy’s first and second moments during early updates. |
| Safeguard warmup | `training.prodigy_safeguard_warmup` | On | Toggle | Keep a low initial learning rate from inflating Prodigy’s step size estimate during warmup. |
| Muon momentum | `training.momentum` | `0.95` | Number, 0–0.99999999 | Muon momentum |
| Nesterov momentum | `training.nesterov` | On | Toggle | Use Nesterov momentum with Muon. |
| Orthogonalization steps | `training.ns_steps` | `5` | Integer, 1–99 | Number of Newton–Schulz iterations for Muon. |
| Update scaling | `training.adjust_lr_fn` | `match_rms_adamw` | Match AdamW `match_rms_adamw`, `original` | Scale Muon updates by matrix shape. |

[Back to node index](#node-index)

### Acceleration

Connect Acceleration to the training task. New nodes use Smart auto. Older workflows and native imports keep their settings as Custom. The training panel also has a strategy selector. Without this node the engine uses its defaults.

| Strategy | Behavior |
| --- | --- |
| Smart auto | Filter kernels by local CUDA device, base model, adapter and memory plan. Prefer applicable local measurements. |
| Speed first | Retain more activations when space allows and consider overlapping transfers for MOSS INT8. Check local history. |
| VRAM first | Reduce extra allocations, prefetch and gate caching as needed. Consider activation offload and MOSS LoRA FFN chunks. Preserve the VRAM budget. |
| Precision first | Prefer BF16. Switching may change INT8 acceleration on this node to BF16. Storage and adapter precision remain separate. |
| Compatibility first | Prefer original kernels when investigating fusion. Check explicit overrides and connections. |
| Custom | Use native settings and connected values as supplied. |

**View plan** reads the settings and device. Preflight also checks the model and dataset. The first three strategies consider historical measurements. Expand the strategy in preflight to see changes, evidence and pinned values. Neither viewing the plan nor running preflight starts a benchmark. Compare candidates with actual calls and fallbacks in the training log. Runtime shape, compilation and numerical checks can change the final path.

Ordinary dynamic INT8 shards need no rotation. Zero ConvRot calls are expected. Native rotated weights also require a compatible group and channel width. Recomputations count as calls. Kernel counts and training steps represent different things.

**Split only the controls you need.** Connect LoRA / LoKr, low precision, FFN, attention, normalization and position, and transfer directly in parallel. Precision and cache are two more components. Split optimizer kernels from [Optimizer & LR](#optimizer-and-lr). A dedicated node owns all settings of its group, including defaults. Disconnect to restore the parent draft. Only one link is allowed per group. Older Fused kernels → Compute & precision links remain valid. Activating a strategy lets it tune unspecified options without a dedicated owner.

When compute mode is unspecified, a recognized CUDA device with BF16 can use BF16 acceleration. Explicit deterministic mode stays pinned. Automatic tuning does not enable NVFP4, shared INT8 down projection or experimental fusion, or change the batch, resolution, rank or optimizer precision. Queued and output workflows record effective settings as Custom. The editable original retains the strategy. Full resume skips automatic changes. Use the saved job copy.

Use [local benchmarks](#benchmark-this-device) with identical data to compare performance. Review recommendations before applying. See [Storage](#review-storage-and-clean-shared-caches) for shared cache use.

**VRAM budget.** Pick a [preset or GiB value](#start-with-limited-vram) on the node, in the inspector or in the training panel. Edit or disconnect a shared source first. Copy the branch for independent model settings. Check microbatch size and resolution, then identify the stage using memory. Activation offload requires gradient checkpointing. Manual offload cannot exceed the layer count. Automatic offload can increase the count based on free VRAM and reserves at some speed cost.

**Low VRAM mode** supersedes the normal budget. It pages in the encoder, conditioning and frozen blocks on demand, splits large INT8 intermediates and stores checkpoint inputs and finished gradients in RAM. One gradient norm and clipping factor apply across all groups. VAE tiling starts automatically. Auto sample decode and SVD use the CPU. SVD and re-encoded latents can differ numerically. Cache keys distinguish tiling. Disabling this mode restores the previous budget, manual and automatic offload, activation, reserve and tiling choices. There is no hard VRAM ceiling.

**Activation cache.** With CUDA acceleration, recomputation on and activation offload off, `-1` uses available memory to avoid some recomputations. Set `0` to disable the extra cache or specify a positive MiB budget such as `1024`. This excludes required inputs, model, optimizer and sample decoding. Deterministic mode skips this cache.

In short synthetic runs on one 16 GB GPU, disabling this cache on Anima Base at resolution 1024, microbatch 1, rank 32, all projections and accelerated INT8 cut peak allocated memory from 7.70 to 3.63 GiB and reduced update speed from 1.76 to 1.54 it/s. At the same size and batch on Krea 2 RAW with rank 16 attention, it saved about 153 MiB. For Krea 2 also inspect storage precision, offload and reserve. Actual results depend on the dataset and settings.

Preflight estimates include manual offload before any automatic additions. The training reserve covers training state, activations and temporary workspaces. Actual counts are available after startup. In Metrics, allocated and reserved peaks overlap. Do not add them.

`runtime` · Fields · 43–58 · 29–44 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Acceleration** → [Training task](#training-task) · Acceleration

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Cache | [Encoding cache](#encoding-cache) | Encoding cache, RAM cache (MiB), Encode images on CPU, VAE batch size, Text batch size, Prefetch microbatches |
| Compute | [Compute & precision](#compute-and-precision) | Device, Compute mode, Kernel strategy, Profile training stages, Fused up projection, LoRA down projection, Shared INT8 projections, Fused input gradients, LoKr factor mixing, Fused LoKr residual, LoKr factor backward, INT8 matmul, Shape-aware INT8 tiles, INT8 vector dequantization, Fused ConvRot, FP8 weight decoding, FP8 matmul (experimental), Compensated NVFP4 forward (experimental), Grouped INT8 matmul (experimental), Outlier split (experimental), MOSS input fusion (experimental), NVFP4 backward (experimental), FFN chunk rows, Gate cache, Projection cache policy, Frozen FFN fusion, Gate gradient encoding, Attention priority, Flash Varlen attention, Single-image attention backward, Q/K norm & RoPE, Residual fusion, Online residual rotation (experimental), Model compute precision, Adapter precision, Base weight storage, FP32 residuals |
| Transfer | [Weight and activation transfer](#weight-and-activation-transfer) | Weight prefetch, Async activation offload |
| LoRA / LoKr | [LoRA / LoKr kernels](#lora-and-lokr-kernels) | Fused up projection, LoRA down projection, Shared INT8 projections, Fused input gradients, LoKr factor mixing, Fused LoKr residual, LoKr factor backward |
| Low precision | [Low precision](#low-precision) | INT8 matmul, Shape-aware INT8 tiles, INT8 vector dequantization, Fused ConvRot, FP8 weight decoding, FP8 matmul (experimental), Compensated NVFP4 forward (experimental), Grouped INT8 matmul (experimental), Outlier split (experimental), MOSS input fusion (experimental), NVFP4 backward (experimental) |
| FFN | [FFN chunks & cache](#ffn-chunks-and-cache) | FFN chunk rows, Gate cache, Projection cache policy, Frozen FFN fusion, Gate gradient encoding |
| Attention | [Attention backend](#attention-backend) | Attention priority, Flash Varlen attention, Single-image attention backward |
| Norm & RoPE | [Norm & position](#norm-and-position) | Q/K norm & RoPE, Residual fusion, Online residual rotation (experimental) |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Low VRAM mode | `runtime.low_vram` | Off | Toggle | On CUDA, stream frozen layers and text encoder weights, offload activations, tile the VAE and stage gradients and optimizer state in RAM. Disable extra activation caches and full-layer prefetch. SVD initialization and automatic decoding use CPU. Requires gradient checkpointing and adds RAM and transfer costs. Preserves resolution, batch size, layer selection and precision. |
| Auto offload | `runtime.auto_offload` | MOSS-Image Base → Off, MOSS-Image SFT → Off, Anima Base → Off, Krea 2 → On | Toggle | Respect the manual offload floor. With automatic gradient checkpointing, adaptive VRAM and weight prefetch, choose resident or streamed weights based on available VRAM and system RAM. Balanced mode can try streaming all blocks. Under pressure, some frozen quantized projections can move to RAM between updates. |
| Gradient checkpointing | `training.gradient_checkpointing` | On | Toggle | Gradient checkpointing recomputes activations during backpropagation to save VRAM and may slow training. Auto checks the largest microbatch and free VRAM. Off disables caches that need recomputation and conflicts with activation offload, low VRAM mode and FFN chunking. |
| Adaptive VRAM | `runtime.adaptive_cache` | Off | Toggle | In accelerated CUDA training, adapt recomputation to the next batch’s image and text lengths and available VRAM, keeping attention outputs when possible. Auto offload plans for the largest microbatch and can move individual frozen quantized projections. Requires Auto or On for gradient checkpointing with activation offload disabled. Restores one level after three checks with headroom. Preserves batch size and precision. Peak VRAM can still exceed capacity. |
| VRAM policy | `runtime.adaptive_cache_policy` | `balanced` | `balanced`, Speed first `speed`, VRAM first `memory` | Compare image throughput on similar microbatches when a smaller cache is available. Balanced tolerates a 2% slowdown. Speed first requires a 3% gain and skips testing smaller caches when Auto avoids recomputation. VRAM first allows a 10% slowdown and can test single-image batches. Insufficient samples defer decisions. Memory pressure takes priority. |
| Activation offload | `runtime.activation_offload` | Off | Toggle | Keep block inputs needed for gradient checkpointing on CPU. |
| Text reserve (GiB) | `runtime.text_reserve_gib` | `3` | Number, 1–128 | VRAM reserved for activations and incoming layers during text encoding. |
| Blocks to offload | `runtime.offload_blocks` | `0` | **MOSS**　Integer, 0–42　·　**Anima Base, Krea 2**　Integer, 0–28 | Number of frozen DiT blocks held in RAM and loaded on demand. With auto offload, this is a minimum. Set it to 0 to let the engine choose. |
| Activation cache budget (MiB) | `runtime.activation_cache_mib` | `-1` | Integer, ≥ -1 | Extra activation cache in MiB for accelerated training. Use -1 for Auto, 0 to disable or a positive planning limit. Requires Auto or On for gradient checkpointing and no activation offload. Excludes required block inputs, optimizer and workspaces. |
| Auto checkpointing | `runtime.auto_checkpoint` | Off | Toggle | Auto considers the largest microbatch, layer selection, budget and available VRAM to avoid recomputation in accelerated training. If the full batch does not fit, keep checkpoints and reuse some intermediate results. VRAM first, activation offload and FFN chunking keep recomputation. Shown as part of Gradient checkpointing. |
| Reuse model between runs | `runtime.reuse_base` | On | Toggle | Keep frozen weights in RAM for adjacent runs with matching models and precision to reduce loading and quantization. Each run initializes independently. Skip in low VRAM mode, on full resume or with insufficient RAM. |
| VRAM budget (GiB) | `runtime.vram_budget_gib` | `0` | Number, 0–128 | CUDA VRAM planning budget in GiB. A value of 0 uses available capacity. Positive values limit resident text layers, prefetch, optional caches and training layers with auto offload. Ignored on CPU and in low VRAM mode. This is an estimate, with no hard peak limit. |
| Training reserve (GiB) | `runtime.train_reserve_gib` | MOSS-Image Base → `4.5`, MOSS-Image SFT → `4.5`, Anima Base → `4.5`, Krea 2 → `5.5` | Number, 1–128 | VRAM reserved for activations, the optimizer and temporary weights with auto offload. |
| VAE tiling | `runtime.vae_tiling` | Off | Toggle | Tile large images for VAE encoding and decoding to reduce peak VRAM. |

[Back to node index](#node-index)

### Weight export

Drag Save on the training task into empty canvas space to create and connect this required node. Rewiring replaces the previous connection. Undo with `Ctrl + Z`. Multiple tasks may share it. Use distinct nodes for separate folder or interval choices. Older graphs convert the connection when opened, preserving the original files, branch relationships and history.

Choose a registered output root and a name up to 120 characters without a folder, extension, leading or trailing spaces, trailing period, path separators or reserved system names. Keep the output outside model, dataset and previous job folders.

The service allocates an exclusive directory like `lake-20261222-001`. Identically named runs get separate directories. An interval of zero disables that periodic trigger. Normal completion still exports final weights. To finish early, request a graceful stop and wait for verification.

**EMA export.** New workflows export regular adapter weights. Set a positive [EMA](#ema-smoothing) window and enable additional EMA export for a second file such as `lake-ema.safetensors` beside `lake.safetensors` in `exports/`. Check the export summary in preflight. EMA sampling is independent. [Checkpoints](#resume-checkpoints) retain EMA state when active. You may change export preference on resume. For compatibility, omitted `output.export_ema` in older files exports EMA when smoothing is active. Explicitly turn it off and save to export regular weights alone.

BF16, FP16 and FP32 export precision applies to intermediate, final and EMA weights. Alpha scalars stay FP32. The Artifacts connection only displays files.

With both 2 steps and 1 epoch selected and three updates per epoch, the first two epochs export at steps 2, 3, 4 and 6. Coincident events produce one export. Switching units retains inactive entries. On first use, a positive engine interval takes precedence over the fallback of ten steps or one epoch. Edit shared intervals at their source or disconnect them.

`output` · Fields · 7

- **Required inputs**　Training task ← [Training task](#training-task) (shareable across jobs)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Output name | `output.name` | LoRA → `lora`, LoKr → `lokr`, LoHa → `loha`, BOFT → `boft` | File name, 1–120 characters | Export file name without folder or extension. |
| Output folder | `output.parent` | Blank | Path | Root for automatically named output folders with date and sequence number. |
| Weight export interval · Save every (steps) | `training.save_every` | `10` | Integer, 0–100000000 | Export adapter weights every N updates. Set 0 to disable periodic exports by step. The final export still runs. |
| Export precision | `output.precision` | `bf16` | `bf16`, `fp16`, `fp32` | Precision for intermediate, final and EMA adapter exports. Alpha and master weights in resume checkpoints stay in FP32. |
| Also export EMA | `output.export_ema` | On | Toggle | Also export a separate -ema file when EMA is active. This does not change sampling or resume checkpoints. New nodes default to off. Older configurations without this switch follow the EMA setting. |
| Weight export interval · Save every (epochs) | `training.save_every_epochs` | `0` | Integer, 0–1000000 | Epochs between exports. Set the step interval to 0 for epoch-only exports. |
| DoRA export format | `output.dora_format` | `comfy` | Local ComfyUI `comfy`, Standard DoRA `standard` | Local ComfyUI converts magnitude using the original base channel norms. Standard DoRA normalizes the direction after adding the low-rank update. Both keep the original parameters for full resume. |

[Back to node index](#node-index)

### Resume checkpoints

Connect Checkpoint on Training task. Each full snapshot under `checkpoints/` includes trained weights, optimizer, random state, data cursor and active EMA. Use [Resume training](#resume-training) for a checkpoint short of its target.

New nodes save each epoch and at completion. Choose steps, epochs or both. Zero disables the corresponding trigger, while −1 inherits its weight interval. Without this node, checkpoints follow weight intervals and include the final checkpoint. To export every 100 steps and checkpoint every 500, use the steps option on both nodes.

Turning off the final checkpoint leaves only regular exports on the last normal step. With both intervals, timer and final save disabled, protective saves remain possible. After at least one new update a graceful stop still attempts to save state and weights.

**Optional safeguards** default to zero.

- **Timer.** With 15 minutes selected, the next completed update after the interval saves state, measured from training updates or the last full save. Overlapping triggers coalesce. A timer does not export extra weights or override the final-step switch. It does not write midway through a pause.
- **Automatic retention.** With 3 selected, the fourth automatic checkpoint must verify before the oldest automatic checkpoint in this run is removed. Keep room for the extra copy. Manual, stop, protective and final checkpoints, exports and other jobs are excluded. Unexpected files suspend cleanup.
- **Free space reserve.** With 5 GiB selected, the engine estimates remaining space roughly every 30 seconds and before scheduled saves. When space approaches the reserve plus save size it attempts to save at the next update boundary and stop. The queue pauses. Check Recovery tips, clear space or choose another output disk in a new draft, inspect pending jobs and resume the queue manually. Sudden power loss or rapid disk filling can still prevent saving.

Recovery tips verifies usable checkpoints again and skips damaged or missing ones, showing progress that needs repeating. A draft from history shows differences at preflight. Retention, intervals and reserve can change. Model, data and optimizer must remain compatible.

`checkpoint` · Fields · 6

- **Required inputs**　Training task ← [Training task](#training-task) (shareable across jobs)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Checkpoint interval · Checkpoint every (steps) | `training.checkpoint_every` | `-1` | Integer, -1–100000000 | Updates between full checkpoints. Use 0 to disable this interval or -1 to follow the weight export step interval. |
| Checkpoint interval · Checkpoint every (epochs) | `training.checkpoint_every_epochs` | `-1` | Integer, -1–1000000 | Epochs between full checkpoints. Use 0 to disable this interval or -1 to follow the weight export epoch interval. |
| Checkpoint at end | `training.checkpoint_at_end` | On | Toggle | Save a full checkpoint at the target. When off, only weights are exported at the final step. An explicit stop still saves resume state. |
| Save every (minutes) | `training.checkpoint_minutes` | `0` | Integer, ≥ 0 | After this many minutes since the last full save, checkpoint at the next update boundary without exporting additional weights. Set to 0 to disable. |
| Auto checkpoints to keep | `training.checkpoint_keep` | `0` | Integer, ≥ 0 | Keep the most recent N automatic checkpoints for this run. A value of 0 keeps them all. Manual, stop and final checkpoints and exported weights are never pruned by this setting. |
| Disk reserve (GiB) | `training.checkpoint_reserve_gib` | `0` | Number, ≥ 0 | Try to save and stop when free space on the output drive approaches this reserve in GiB. Set to 0 to disable. No other files are removed. |

[Back to node index](#node-index)

### Image sampling

Default workflows and starter templates include a disabled sampler with prompts. Enable sampling to generate one image at normal completion with the initial settings. Select a periodic step or epoch interval for progress images. Jump to the connected list to edit prompts.

Disabling automatic sampling keeps the prompts and timing and skips sample prompt encoding, initial, interval and final images. You can request a one-off sample while training. The engine default below applies to files omitting `sample.enabled`. Existing workflows and the dedicated MOSS sampling example retain their original schedule.

Connect Sample on Training task and the list from [Sample prompts](#sample-prompts). Adding this node from the library or training panel also sets up a prompt node. Automatic sampling needs a prompt and at least one trigger. Older graph links are converted on open. Embedded prompts still work and can be split into their own node.

Choose steps, epochs or both. Multiple triggers on the same step run once. Guidance 1 skips the negative branch, including its negative prompt and skipped layers. Sampling shift and steps affect image generation independently of training timesteps and update count.

`sample` · Fields · 15–16 · 3 from Sample prompts

- **Required inputs**　Training task ← [Training task](#training-task) (shareable across jobs), Prompts ← [Sample prompts](#sample-prompts)
- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)

**Sampling inputs**　New workflows connect these components automatically. Older workflows can keep embedded prompts.

| Input port | Component | Settings |
| --- | --- | --- |
| Prompts | [Sample prompts](#sample-prompts) | Positive prompt, Negative prompt, Seed |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Enable sampling | `sample.enabled` | On | Toggle | Enable automatic sampling during training. When off, prompts and timing are retained, with no prompt pre-encoding or automatic images. Manual sampling remains available. |
| Sampling steps | `sample.steps` | MOSS-Image Base → `50`, MOSS-Image SFT → `50`, Anima Base → `35`, Krea 2 → `28` | Integer, 1–200 | Euler denoising steps. |
| Sampling interval · Sample every (steps) | `sample.every_steps` | `0` | Integer, 0–100000000 | Optimizer updates between samples. Set to 0 to disable. |
| Sampling interval · Sample every (epochs) | `sample.every_epochs` | `0` | Integer, 0–1000000 | Full epochs between samples. Set to 0 to disable. |
| Width | `sample.width` | `1024` | Integer, 64–2048, multiple of 16 | Default sample width for plain text prompts. Must be divisible by 16. |
| Height | `sample.height` | `1024` | Integer, 64–2048, multiple of 16 | Default sample height for plain text prompts. Must be divisible by 16. |
| Use EMA weights | `sample.use_ema` | Off | Toggle | Sample with EMA weights. Before the first update, use the initial weights. |
| Sample at start | `sample.at_start` | Off | Toggle | Sample before training with initial or restored weights. |
| Sample at end | `sample.at_end` | On | Toggle | Sample on normal completion. A coincident interval produces only one set of images. |
| Guidance | `sample.guidance` | MOSS-Image Base → `3`, MOSS-Image SFT → `3`, Anima Base → `4`, Krea 2 → `5.5` | Number, 1–30 | **MOSS**　Classifier-free guidance scale. A value of 1 disables the negative branch.　·　**Anima Base**　CFG scale. A value of 1 disables the negative branch.　·　**Krea 2**　LP uses a CFG value one higher than native Krea. For example, 5.5 corresponds to RAW 4.5. A value of 1 disables the negative branch. |
| Sampling shift | `sample.shift` | MOSS-Image Base → `5`, MOSS-Image SFT → `5`, Anima Base → `3`, Krea 2 → `0` | **MOSS, Anima Base**　Number, 0.1–50　·　**Krea 2**　Number, 0–50 | **MOSS**　MOSS sampling time shift.　·　**Anima Base**　Anima sampling time shift.　·　**Krea 2**　Use 0 for automatic Krea 2 RAW sampling shift by image size. Positive values specify a shift multiplier. |
| Decode device | `sample.decode_device` | `auto` | `auto`, `cpu`, `cuda` | Auto decodes on CPU in low VRAM mode and falls back to CPU when VRAM runs short elsewhere. |
| Skip layer | `sample.skip_layer` | `22` | Integer, -1–41 | Only for MOSS. Layer skipped in the negative branch. Use -1 to disable. |

[Back to node index](#node-index)

### Sample prompts

1. Create a prompt template in the library, or save one from a node or Sampling. It stores prompt texts, individual dimensions and a shared negative prompt locally. A negative-only template is valid.
2. One prompt can span multiple lines. To make one entry per line use **Add by line**. Blank lines are skipped. New entries inherit the last dimensions.
3. Open the bookmark beside the positive prompts or the prompt library in the editor. Search names and positive or negative contents, combining words with spaces. Sort by recent use, save time or name.
4. Select entries. Replace applies the selected prompts and sizes. The negative is optional and can be replaced alone. Append leaves the negative untouched. Single image mode takes one entry. Undo the workflow edit with `Ctrl + Z`.

Applying a template copies it without enabling sampling, changing the seed or starting training. Later changes to the template leave previous copies intact. Single-node presets are also listed. Shared fields remain controlled by their source.

Reorder entries or swap dimensions. One image is generated per entry, with the seed increasing in list order. Check alignment for the selected model. Older string lists inherit sampler dimensions until edited.

Example list

`[{ "prompt": "blue lake", "width": 1024, "height": 768 }, { "prompt": "pine forest", "width": 768, "height": 1024 }]`

The negative prompt is used with guidance above 1. This seed controls images. The training seed controls training. For a fair branch comparison, share the list and match sample sizes, steps and timing.

`prompts` · Fields · 3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Prompts** → [Image sampling](#image-sampling) · Prompts

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Positive prompt | `sample.prompts` | Empty list | Ordered list of prompt, width and height. Legacy strings are supported. | Generate in order. Each entry has prompt, width and height. Legacy text entries use the default sampling size. |
| Negative prompt | `sample.negative_prompt` | Blank | Text | Negative prompt for classifier-free guidance. |
| Seed | `sample.seed` | `42` | Integer, 0–4294967295 | Reuse the same independent seeds at every sampling event. |

[Back to node index](#node-index)

## Model components

### DiT loader

Choose a DiT folder or `.safetensors` file matching the selected version. MOSS Base and SFT need their respective transformers. Leave it blank to use the base model’s search scope. Rebind moved files and check the resolved source on Base model.

`dit` · Fields · 1 · Shared with the parent node

- **Output · DiT** → [Base model](#base-model) · DiT

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| DiT weights | `model.transformer` | Blank | Path | **MOSS**　Preferred DiT folder or safetensors file.　·　**Anima Base**　Anima Base single file with its frozen LLM adapter.　·　**Krea 2**　Krea 2 model folder or safetensors file. RAW is recommended for training. |

[Back to node index](#node-index)

### Text encoder

Choose the matching local encoder folder or weights. MOSS uses Qwen3.5. The encoder turns processed captions and sample prompts into conditioning. It needs its matching tokenizer and chat template.

`text_encoder` · Fields · 1 · Shared with the parent node

- **Output · Text encoder** → [Base model](#base-model) · Text encoder

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Text encoder | `model.text_encoder` | Blank | Path | **MOSS**　Local Qwen3.5 folder or component weights.　·　**Anima Base**　Qwen3-0.6B Base text encoder weights.　·　**Krea 2**　Qwen3-VL-4B-Instruct folder or weight file. |

[Back to node index](#node-index)

### Tokenizer

Select the tokenizer directory. A standard folder contains `tokenizer.json` and `tokenizer_config.json`. The configuration or a separate `chat_template.jinja` can supply the chat template. Encoder weights alone do not include the tokenizer.

`tokenizer` · Fields · 1 · Shared with the parent node

- **Output · Tokenizer** → [Base model](#base-model) · Tokenizer

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Tokenizer | `model.tokenizer` | Blank | Path | **MOSS**　Local tokenizer and chat template folder.　·　**Anima Base**　Parent folder containing both Qwen3 and T5 tokenizers.　·　**Krea 2**　Qwen3-VL tokenizer folder or tokenizer.json file. |

[Back to node index](#node-index)

### VAE codec

Select the VAE folder or component matching your model, such as Flux.2 VAE for MOSS. It turns images into latents during preparation and decodes samples. Configure tiling in [Acceleration](#acceleration) and the sample decoding device in [Image sampling](#image-sampling).

`vae` · Fields · 1 · Shared with the parent node

- **Output · VAE** → [Base model](#base-model) · VAE

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| VAE | `model.vae` | Blank | Path | **MOSS**　Local Flux2 VAE folder or component weights.　·　**Anima Base**　16-channel Qwen-Image VAE. The 2.1 version is incompatible.　·　**Krea 2**　16-channel Qwen-Image VAE folder or file. |

[Back to node index](#node-index)

## Data processing

### Captions

Set rules on [Dataset](#dataset) or share this component between folders. Text, tags and fixed prompts can use a prefix and suffix together. For example, prefix `style, ` and suffix `, daylight` turn `sky, clouds` into `style, sky, clouds, daylight`. The library previews concatenation. Tag processing can also use a category CSV.

`data.caption_extension` selects the source file. For `lake.png` the extension `.txt` reads `lake.txt`. `data.suffix` appends text in memory. A suffix of `, sunset` turns `lake` into `lake, sunset`. Neither changes the file on disk.

| Format | Source | Notes |
| --- | --- | --- |
| Text `text` | A matching UTF-8 caption file per image | Include any needed separator in the prefix or suffix. |
| Tags `tags` | Comma-separated tags in the matching file | Optionally add a category CSV in Dataset processing. |
| Layout `layout_json` | JSON with a `summary` object or a conversion from tags and category CSV | Set the extension for `.json` files. Disable prefix, suffix and horizontal flip. |
| Fixed `fixed` | One nonempty prompt shared by the folder | No caption files required. Other modes omit the fixed prompt. |

Switching to layout disables incompatible values. Returning to the previous mode before saving restores draft entries. Disable flipping separately on a connected augmentation node.

`caption` · Fields · 5 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Captions** → [Dataset](#dataset) · Captions

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Caption format | `data.caption_format` | `text` | `auto`, `text`, `tags`, Multi-length JSON `variants`, Layout JSON `layout_json`, Fixed prompt `fixed` | Auto-detect checks .txt, .json, then .caption for each image. Mix plain text, tags, layout JSON and multiple lengths (including nested caption). Text, tags and fixed prompts accept both a prefix and a suffix. Multi-length JSON mode picks uniformly from long, medium and short in a matching .json. Validation uses the first valid text. Layouts contain positions and cannot use affixes or horizontal flips. |
| Caption prefix | `data.prefix` | Blank | Text | Text to prepend to each caption. Include any commas and spaces. You can also set a suffix. |
| Caption suffix | `data.suffix` | Blank | Text | Text to append to each caption. Include any commas and spaces. You can also set a prefix. |
| Fixed prompt | `data.fixed_caption` | Blank | Text | A shared, nonempty prompt for fixed mode. Matching caption files are optional. |
| Caption extension | `data.caption_extension` | `.txt` | `.txt`, `.caption`, `.json` | File extension for captions that share each image’s base name. |

[Back to node index](#node-index)

### Augmentation

Horizontal flip adds one mirrored sample per image and can change updates per epoch. Check images with text or directional meaning. Layout JSON disallows flips.

An alpha mask weights the loss by transparency. The image needs usable alpha data and at least some nontransparent content after cropping.

`augment` · Fields · 5 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Augment** → [Dataset](#dataset) · Augment

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Horizontal flip | `data.flip` | Off | Toggle | Also train on horizontally flipped images. Use care with text or directional details. |
| Alpha mask | `data.alpha_mask` | Off | Toggle | Use image opacity to weight the loss in each region. |
| Mask folder | `data.mask_directory` | Blank | Path | Folder of grayscale PNG masks. Match each image’s relative path, base name and dimensions after orientation correction. White counts fully, black is ignored and gray contributes proportionally. Choose either external masks or alpha masks. |
| Invert mask | `data.mask_invert` | Off | Toggle | Invert external masks. This changes loss weighting only. The encoder still receives the original image. |
| Background weight | `data.mask_floor` | `0` | Number, 0–1 | Relative loss outside the mask. For example, 0.1 keeps 10% of the background weight. Loss is normalized by effective area per image before applying the loss multiplier. |

[Back to node index](#node-index)

### Size and buckets

Connect to Size on [Dataset processing](#dataset-processing). Choose [Side or MP](#size-by-resolution-or-mp) or [multiple sizes and a bucket step](#multiple-resolutions-and-bucket-step). Share a component across branches for a common limit such as `0.75 MP`. Use [Preview preprocessing](#preview-preprocessing) to check source and bucket dimensions. Actual MP equals `bucket width × bucket height / 1,000,000`.

`buckets` · Fields · 5 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Size** → [Dataset processing](#dataset-processing) · Size

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Resolution | `data.resolution` | `1024` | Integer, 64–2048, multiple of 16 | Single reference side, divisible by 16. Its square sets the pixel limit. |
| Aspect ratio buckets | `data.buckets` | On | Toggle | Group images by aspect ratio. Turn off to crop each scale to a square aligned to the model stride. |
| Bucket step | `data.bucket_step` | `0` | Integer, 0–2048, multiple of 16 | Round width and height down to this grid. Use 0 for the model stride. A larger step usually reduces bucket count and may crop more. Use a multiple of 16 no greater than the smallest reference side or the shorter image edge. |
| Pixel limit (MP) | `data.megapixels` | `1.048576` | Number, 0.004096–4.194304 | Pixel limit, up to six decimal places. 1 MP equals one million pixels. Dimensions round down to fit the source and bucket grid. |
| Multiple resolutions | `data.resolutions` | `[512,768,1024]` | List, multiple of 16 | Enter reference sides from 64 to 2048, each divisible by 16. Each training image uses each distinct output size once without upscaling. Validation uses the largest available size only. |

[Back to node index](#node-index)

### Validation set

Connect to Validation on Dataset processing. A zero fraction with no validation directory leaves all images in training. Choose one approach.

- **Fraction.** At `0.2` the engine orders unique image content hashes using a fixed seed and rounds the count, leaving at least one distinct image on each side. Exact copies and flips stay together. This needs at least two distinct images.
- **Separate folders.** Connect two or more datasets and mark validation folders, leaving a training folder. This suspends the fraction. Switching back restores it. Check which folders will return to training. Byte-identical images across groups are rejected. Review near duplicates yourself.

Validation uses updated regular weights with fixed noise and timesteps, the current loss and masks. It takes the first original record of each distinct image without flips, repeats, folder weights or caption dropout. It does not update gradients, step counts or SVD statistics. Zero as an image limit evaluates everything. A positive limit selects a fixed subset. Validation still uses cache and forward time.

An interval of 0 evaluates only at normal completion. Positive intervals include the final step at most once. A stop does not add a final evaluation. Incomplete results stay off the curve. The minimum is local to the run and never triggers rollback or early stopping.

`validation` · Fields · 4 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Validation** → [Dataset processing](#dataset-processing) · Validation

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Validation source · Validation split | `data.validation_split` | `0` | Number, 0–1 | Fraction held out by image content for validation. Set to 0 to disable. Choose either a split or a separate validation folder. |
| Validate every (steps) | `data.validation_every` | `100` | Integer, 0–100000000 | Number of updates between validations. Set to 0 to validate only after the last update. |
| Max validation images | `data.validation_limit` | `0` | Integer, ≥ 0 | Maximum number of images in the fixed validation sample. Set to 0 for all distinct images. |
| Validation seed | `data.validation_seed` | `42` | Integer, 0–4294967295 | Fixed seed for the validation split and noise, independent of the training random sequence. |

[Back to node index](#node-index)

### Preview preprocessing

Connect Dataset processing and preview data before encoding, either on a separate graph or in a training workflow. Only the upstream dataset is checked. No base model, GPU, output directory or queue entry is needed.

The first six processed samples follow dataset order and include enabled flips. Thumbnails have a maximum long edge of 256 pixels. Captions show up to 512 characters before random training dropout. Reopen via the thumbnail. After changing inputs, preview again.

`preview` · No separate training settings

- **Required inputs**　Training data ← [Dataset processing](#dataset-processing) or [Dataset schedule](#dataset-schedule)

[Back to node index](#node-index)

### Dataset statistics

Connect Dataset processing to inspect source resolution, duplicate files and captions. Bucket counts include flips and repeats. Add Base model for local tokenizer statistics including minimum, mean, median, P95 and maximum. Share [Batch settings](#batch-settings) with training to check the actual batch distribution. Otherwise the engine estimates with default batching.

Read-only checks use local tokenizers. MOSS supports original pipelines, verified ComfyUI Qwen3.5 components and simple pass-through templates. It avoids downloads and unverified chat templates. Other templates may still work for ordinary fixed batches.

Anima checks Qwen3 and T5 separately. Its distribution uses T5 including the end token and lists the maximum Qwen3 length. Batch planning reserves at least 512 text rows per image. Krea 2 includes five template suffix tokens after removing the system prefix. Sample prompts have a separate preflight limit and stay out of the training distribution.

`statistics` · No separate training settings

- **Required inputs**　Training data ← [Dataset processing](#dataset-processing) or [Dataset schedule](#dataset-schedule)
- **Optional inputs**　Model ← [Base model](#base-model), Batch ← [Batch settings](#batch-settings)

[Back to node index](#node-index)

## Training options

### Compute and precision

Compute precision chooses BF16 or FP32. Base storage controls frozen projections. Compute mode enables acceleration. Set the fusion policy here or split out [Fused kernels](#fused-kernels).

- **Deterministic** is the native default. For a CPU check use `cpu` and `fp32` in this mode.
- **BF16 acceleration** needs CUDA and BF16. **INT8 acceleration** also needs compatible native INT8 projections or `int8` storage for a floating-point base. Prequantized FP8 or W4 projections cannot take this path directly.
- **Auto** tests forward and backward agreement before fusing Q/K normalization and rotary encoding for compatible MOSS and Anima self-attention heads of width 128. Krea 2 uses its own implementation. INT8 can use vector dequantization and fuse compatible LoRA up projections at rank 16, 32 or 64. Other ranks and LoKr remain usable. For 256-channel ConvRot, encoding, scaling and backward checks precede Tensor Core fusion.
- **MOSS FFN.** With INT8 acceleration, automatic fusion, gradient checkpointing, no activation offload and automatic activation budget, compatible consecutive LoRA blocks can cache gates when both FFN projections train at rank 16, 32 or 64. Low budget, dropout or attention-only training can prevent this path.
- **Original kernels** help compare the prior acceleration path. **Experimental fusion** can combine butterfly rotation and INT8 quantization on compatible rotated weights. Compare validation and samples under the same data, seed and step count before adopting it.

Inspect the log for skipped FFN recomputations, parallel gradient quantization, Tensor Core or butterfly rotation, LoRA up projection and Q/K fusion. The initial activation allowance and its recalculation after model loading describe the same pool. Do not add them.

A LoRA candidate count is preliminary. Each new shape gets a local numerical check. An `addmm` fallback for a specific rank and output width allows other shapes to use acceleration. Final counts include recomputations. Incompatible layouts, devices or compilers fall back. Deterministic mode skips these kernels and keeps the acceleration choices for later.

Acceleration can change numerical results. Preserve the compute mode and policy for full resume. Older configurations without a policy use automatic selection. See [Parameter dependencies](#parameter-dependencies) after changing devices or precision.

`precision` · Fields · 22–36 · 20–34 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Compute** → [Acceleration](#acceleration) · Compute

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Precision | [Training precision](#training-precision) | Model compute precision, Adapter precision, Base weight storage, FP32 residuals |
| Kernels | [Fused kernels](#fused-kernels) | Kernel strategy, Profile training stages, Fused up projection, LoRA down projection, Shared INT8 projections, Fused input gradients, LoKr factor mixing, Fused LoKr residual, LoKr factor backward, INT8 matmul, Shape-aware INT8 tiles, INT8 vector dequantization, Fused ConvRot, FP8 weight decoding, FP8 matmul (experimental), Compensated NVFP4 forward (experimental), Grouped INT8 matmul (experimental), Outlier split (experimental), MOSS input fusion (experimental), NVFP4 backward (experimental), FFN chunk rows, Gate cache, Projection cache policy, Frozen FFN fusion, Gate gradient encoding, Attention priority, Flash Varlen attention, Single-image attention backward, Q/K norm & RoPE, Residual fusion, Online residual rotation (experimental) |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Device | `runtime.device` | `cuda` | `cuda`, `cpu` | Run on a single device. |
| Compute mode | `runtime.compute_mode` | `deterministic` | `deterministic`, Fast BF16 `fast_bf16`, Fast INT8 (experimental) `fast_int8` | Deterministic by default. Fast BF16 prefers fused kernels and efficient attention. Experimental Fast INT8 also quantizes frozen projection inputs and backward gradients by row. It needs INT8 weights or storage. Accelerated modes require CUDA and BF16 and may produce numerical differences. Keep the original mode for full resume. |

[Back to node index](#node-index)

### Training precision

Connect to [Compute & precision](#compute-and-precision). Base compute controls model math. Adapter compute controls the adapter branch. Auto follows the incoming dtype. Base storage applies to floating-point projections. Quantized files keep their own format. Adapter master weights and full checkpoints retain FP32. Select export precision separately in [Weight export](#weight-export).

[All five algorithms](Adapters.en.md) support these base storage formats on MOSS-Image Base and SFT, Anima and Krea 2. Check the source and loaded formats in preflight.

| Base storage | What happens to floating backbone projections |
| --- | --- |
| Native | Follows model compute precision. Existing workflows keep their default |
| FP16 / BF16 | Stores the chosen 16-bit type and reads it in the input dtype. Out-of-range conversions fail before training |
| INT8 | One scale per row. Fast INT8 requires compatible INT8 projections |
| FP8 | E4M3 with row scales. Compatible existing E4M3 or E5M2 weights retain their original representation |
| NVFP4 | One scale per 16 values. Output and input dimensions must be multiples of 128 and 64 respectively. Decoding is available without native 4-bit kernels |

The source file and existing encoded projections stay intact. Accelerated compute uses BF16. Deterministic compute can also use FP32. For FP8 or NVFP4 storage, start with Fast BF16 and check kernel usage for hardware-specific acceleration.

`dtypes` · Fields · 3–4 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Precision** → [Compute & precision](#compute-and-precision) · Precision

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Model compute precision | `training.precision` | `bf16` | `bf16`, `fp32` | Accelerated modes use BF16 for base model computation. Deterministic mode also supports FP32. |
| Adapter precision | `training.adapter_precision` | `auto` | `auto`, `bf16`, `fp32` | Compute precision for the adapter branch. Auto follows the base input. Master weights stay in FP32. Configure optimizer state and orthogonalization separately. Forcing FP32 costs more and disables BF16-only adapter fusion. |
| Base weight storage | `runtime.base_storage` | `native` | `native`, `fp16`, `bf16`, `int8`, `fp8`, NVFP4 (experimental) `nvfp4`, NF4 (experimental) `nf4` | Convert only floating-point backbone projections in memory. Leave encoded weights and source files intact. Native follows compute precision. FP16 and BF16 affect storage only. INT8 and FP8 E4M3 scale by row, NVFP4 by 16 values, and NF4 by 64 with an FP32 scale. Quantization saves weight memory at the cost of loading time, decoding and possible error. BF16 acceleration works without native four-bit hardware. |
| FP32 residuals | `runtime.moss_fp32_residual` | Off | Toggle | Only for MOSS. Accumulate and store joint-block residuals in FP32. Matrix projections keep their training dtype. Requires additional memory and disables fusion paths that require BF16 residuals. |

[Back to node index](#node-index)

### Encoding cache

Cache image latents and encoded text. A blank path uses the canvas service’s cache. Across jobs only validated matching content and settings can be reused. Setting RAM to 0 MiB disables the recent tensor cache alone.

VAE batches group images of the same bucket dimensions. Text batches group captions with equal token lengths and require read-only tokenizer length support. Both default to 1 independently of training batch size. Increasing them raises peak encoding VRAM and changes the cache key. For batches above 1, the engine remembers actual width and position. It recomputes partial misses at the original shape and writes only missing entries. Zero prefetch reads sequentially. Prefetch depth can change on resume.

- Before training, the service checks hashes, types and shapes. With prefetch enabled and at least eight reusable entries, two background threads copy up to four files at a time. Copies are verified and independent across jobs. Damaged entries are recomputed.
- During training, one background reader at most prefetches future microbatches. The window shrinks to fit distinct files in the current and upcoming batches. The RAM cache needs no extra VRAM. In-flight reads can be shared without waiting for unrelated files.
- In Metrics, expand training phase timing for foreground hit ratio, disk reads including prefetch, evictions and recent tensor peaks. A prefetched tensor can still be loading or already evicted. A single epoch without repeated content can show few hits. The RAM limit excludes working copies, transient reads and models.

Configure model downloads on [Base model](#base-model). Keep the encoding cache separate from datasets and previous jobs.

`cache` · Fields · 6 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Cache** → [Acceleration](#acceleration) · Cache

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Encode images on CPU | `runtime.vae_encode_cpu` | Off | Toggle | Encode training and validation images in FP32 on CPU to lower the initial VRAM peak. Encoding takes longer and caches are separate per device. Text encoding, training and sample decoding keep their own device settings. |
| VAE batch size | `runtime.vae_batch_size` | `1` | Integer, 1–64 | Maximum same-size images to encode in one VAE batch. |
| Text batch size | `runtime.text_encoder_batch_size` | `1` | Integer, 1–64 | Maximum captions of equal token length to encode together. |
| Encoding cache | `runtime.cache_dir` | Blank | Path | Optional encoding cache shared between runs. Reuse requires matching content and successful verification. |
| RAM cache (MiB) | `runtime.ram_cache_mib` | `256` | Integer, ≥ 0 | RAM in MiB for recently read image and text tensors. Set to 0 to disable. |
| Prefetch microbatches | `runtime.prefetch_batches` | `0` | Integer, 0–32 | Microbatches to prefetch into RAM in training order, subject to cache capacity. Preparation can reuse encodings in parallel. A value of 0 disables prefetch. This reserves no GPU memory. |

[Back to node index](#node-index)

### LR schedule

Choose fixed warmup steps or a fraction of total optimizer updates. A fraction of `0.05` rounds down to 5%, with at least one step when active. At 76 updates per epoch for 50 epochs, 3800 updates give 190 warmup steps. Resume uses the original target. Zero disables warmup. Fixed steps cannot exceed the total.

Constant LR leaves the minimum ratio unused. Keep it at zero or reset it. With linear or cosine decay, base LR `0.0001` and minimum ratio `0.1` give `0.00001` as the minimum.

After warmup the LR can hold, then decay with a linear, cosine, cosine-restart or polynomial curve. Each restart cycle needs at least two decay steps. Polynomial power 1 is linear. Switching curves retains inactive inputs in the draft.

`schedule` · Fields · 8 · 3 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Schedule** → [Optimizer & LR](#optimizer-and-lr) · Schedule

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| Warmup | [LR warmup](#lr-warmup) | Warmup steps, Warmup ratio, Starting LR ratio |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| LR curve | `training.schedule` | `constant` | **MOSS**　`constant`, `linear`, `cosine`, Cosine restarts `cosine_restarts`, `polynomial`, Two-stage cosine restart `dual_cosine`　·　**Anima Base, Krea 2**　`constant`, `linear`, `cosine`, Cosine restarts `cosine_restarts`, `polynomial` | **MOSS**　Two-stage cosine divides updates 2 to 1. The first stage includes warmup and hold and ends at 8% of peak. The second restarts at 45% and ends at 1%.　·　**Anima Base, Krea 2**　Learning rate schedule. After warmup and the peak hold, decay over the remaining updates. |
| Min LR ratio | `training.min_lr_ratio` | `0` | Number, 0–1 | Final learning rate as a fraction of the peak. For example, 0.1 retains 10%. |
| Cosine cycles | `training.lr_cycles` | `2` | Integer, 1–1000000 | Total cosine restart cycles. Each needs at least two decay steps. The last step reaches the minimum rate. |
| Polynomial power | `training.lr_power` | `1` | Number, 0.01–100 | Polynomial decay exponent. A value of 1 gives linear decay. Larger values decay faster at the start. |
| Peak hold steps | `training.hold_steps` | `0` | Integer, 0–100000000 | Updates at peak learning rate after warmup. Only applies to schedules with decay. |

[Back to node index](#node-index)

### LR warmup

Connect to [LR schedule](#lr-schedule). For 400 updates, a fraction of `0.05` gives 20 warmup updates. Starting at `0.1` of peak gives 14.5% at update 1 and 100% at update 20. Switch to steps to recover a fixed entry. Only the active unit is submitted. A zero warmup keeps the start ratio in the draft. Hold duration, decay and minimum ratio remain on the schedule.

`warmup` · Fields · 3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Warmup** → [LR schedule](#lr-schedule) · Warmup

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| LR warmup · Warmup steps | `training.warmup_steps` | `0` | Integer, 0–100000000 | Linear warmup steps. Set to 0 when using a warmup ratio. |
| LR warmup · Warmup ratio | `training.warmup_ratio` | `0` | Number, 0–1 | Fraction of all updates spent in linear warmup. For example, 0.05 means 5%. Rounds down with at least one step when enabled. Set to 0 to use warmup steps. |
| Starting LR ratio | `training.warmup_start_ratio` | `0` | Number, 0–1 | Starting fraction of the target learning rate. The first update takes one step from this value toward the target. |

[Back to node index](#node-index)

### Decay and clipping

Connect to [Optimizer & LR](#optimizer-and-lr). Decay affects each weight update. Clipping uses the global norm after accumulation. Set the norm limit to 0 to disable clipping independently of decay.

`update_limits` · Fields · 2 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Update limits** → [Optimizer & LR](#optimizer-and-lr) · Update limits

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Weight decay | `training.weight_decay` | `0.01` | Number, 0–1 | Decoupled weight decay. |
| Gradient clipping | `training.max_grad_norm` | `1` | Number, 0–1000 | Maximum gradient norm. Set to 0 to disable clipping. |

[Back to node index](#node-index)

### Timestep sampling

For flow matching, `moss` uses mean, standard deviation, upper cutoff and uniform mix. `logit_normal` uses mean and standard deviation. `uniform` samples uniformly. Pure noise probability applies before the distribution draw and training shift applies afterward. A shift of 1 preserves the distribution.

If preflight reports nearly complete truncation, raise the cutoff or adjust the mean and standard deviation.

`noise` · Fields · 5–11 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Timestep** → [Training task](#training-task) · Timestep

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Timestep sampling | `training.timestep` | MOSS-Image Base → `moss`, MOSS-Image SFT → `moss`, Anima Base → `logit_normal`, Krea 2 → `logit_normal` | **MOSS**　`moss`, `uniform`, `logit_normal`　·　**Anima Base, Krea 2**　`logit_normal`, `uniform` | Method for sampling flow matching timesteps. |
| Training time shift | `training.time_shift` | MOSS-Image Base → `1`, MOSS-Image SFT → `1`, Anima Base → `1`, Krea 2 → `2.5` | Number, 0.01–100 | Training sigma shift. Use 1 to keep the original distribution. |
| Sigma mean | `training.sigma_mu` | MOSS-Image Base → `-1.09`, MOSS-Image SFT → `-1.09`, Anima Base → `0`, Krea 2 → `0` | Number, -10–10 | **MOSS**　Normal mean for MOSS or logit-normal sampling.　·　**Anima Base, Krea 2**　Normal mean for logit-normal sampling. |
| Clean-end sampling | `training.moss_clean_end` | `off` | `off`, By progress `progress`, `adaptive`, Two-epoch cycle `cycle` | Only for MOSS. Increase the share of σ ≤ 0.5 over the run, cycle it up and down every two epochs, or adapt it to band losses. Requires MOSS timesteps. Preserves the pure-noise probability and both conditional distributions. |
| Sigma std. dev. | `training.sigma_std` | MOSS-Image Base → `0.95`, MOSS-Image SFT → `0.95`, Anima Base → `1`, Krea 2 → `1` | Number, 0.01–10 | Standard deviation of the normal distribution. |
| Sigma cutoff | `training.sigma_cutoff` | `0.95` | Number, 0.01–1 | Only for MOSS. Upper cutoff for the MOSS time distribution. Use 1 for no cutoff. |
| Uniform mix | `training.uniform_mix` | `0.01` | Number, 0–1 | Only for MOSS. Probability of mixing uniform sampling into the MOSS timestep distribution. |
| Pure noise probability | `training.full_noise_prob` | `0` | Number, 0–1 | Probability of training directly at the pure noise endpoint. |
| Starting low-noise share | `training.moss_clean_min` | `0.12` | Number, 0–1 | Only for MOSS. Initial low-noise share. Cannot go below the native MOSS share. |
| Maximum low-noise share | `training.moss_clean_max` | `0.38` | Number, 0.01–1 | Only for MOSS. Upper limit for the low-noise share. Its sum with the pure-noise probability must be at most 1. |
| Feedback window (steps) | `training.moss_clean_window` | `64` | Integer, 8–100000 | Only for MOSS. Number of parameter updates per feedback window. Skip feedback if either side has fewer than four samples. |

[Back to node index](#node-index)

### Loss function

`mse` uses squared error, `mae` absolute error and `huber` transitions from a quadratic to a linear region. Only Huber submits `training.huber_delta`. Other modes retain it in the draft.

For noise level σ, `none` leaves the loss unchanged, `x0` multiplies by σ² and `eps` by (1 − σ)². Each [dataset](#dataset) can also scale its contribution.

`loss` · Fields · 3–4 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Loss** → [Training task](#training-task) · Loss

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Loss function | `training.loss` | `mse` | `mse`, `mae`, `huber` | Velocity prediction loss. |
| Loss weighting | `training.weighting` | `none` | `none`, `x0`, `eps` | Weight the loss in velocity, clean sample or noise space. |
| Huber delta | `training.huber_delta` | `1` | Number, 0.000001–1000 | Transition point for Huber loss. |
| Loss by noise level | `training.moss_loss_by_noise` | Off | Toggle | Only for MOSS. Report loss and counts in four bands using the applied noise level σ. Errors are normalized for masks and recorded before loss weights. This leaves the objective unchanged. |

[Back to node index](#node-index)

### EMA smoothing

The exponential moving average window is a fraction of total updates. Zero turns it off. Choose `cpu` for system RAM or `device` for the training device. Select EMA weights in [Image sampling](#image-sampling) and extra EMA files in [Weight export](#weight-export) independently. Check the window on every branch that shares a sampler.

`ema` · Fields · 2 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · EMA** → [Training task](#training-task) · EMA

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| EMA window ratio | `training.ema_window` | `0` | Number, 0–1 | EMA averaging window as a fraction of total updates. Set to 0 to disable. |
| EMA device | `training.ema_device` | `cpu` | `cpu`, Training device `device` | Device for storing EMA weights. |

[Back to node index](#node-index)

### Gradient monitor

Connect to Training task and use a positive interval such as 50. Zero disables per-layer tracking while global norms remain available. When enabled the last update is also recorded. Inspect recorded steps in Metrics. Shorter intervals increase compute and log volume.

- Gradient L2 norms are measured after accumulation before clipping. Weight L2 norms are measured after the update. The difference from the pre-update norm may be negative. Shared modulation has a separate row.
- For each LoRA down projection, channels are ranked using the largest gradient column norm relative to the RMS of all column norms. Zero disables channel details. The first step may have no nonzero channels. LoKr shows only layer statistics. For high activations during initialization see [Channel calibration](#channel-calibration).

`grad_monitor` · Fields · 2–3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Gradient monitor** → [Training task](#training-task) · Gradient monitor

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Log gradients every (steps) | `training.gradient_every` | `0` | Integer, 0–100000000 | Updates between logging per-layer gradient and weight norms. Set to 0 to disable. |
| Top gradient channels | `training.gradient_top_k` | `3` | Integer, 0–16 | Track LoRA down-projection input channels with the most concentrated gradients. At most one per projection. Set to 0 to disable channel statistics. |
| Residual check interval (steps) | `training.moss_residual_interval` | `0` | Integer, 0–1000000 | Only for MOSS. Set to 0 to disable. Inspect image tokens in the first microbatch. Report the layer with the highest peak-to-RMS ratio, its dominant channel and top eight channels’ energy share. |

[Back to node index](#node-index)

## Training kernels

### LoRA and LoKr kernels

Connect to the LoRA / LoKr input on Acceleration or Fused kernels. The controls follow the active branch. Split nodes retain both algorithms’ drafts. The parent restores only settings applicable to the selected compute mode. Shared nodes keep their own settings.

**LoRA.** With INT8 acceleration, forward fusion can add the up projection directly to base output. Backward fusion can accumulate the input gradient directly. Disabling forward fusion also disables dependent backward and gate caching paths. To isolate backward fusion, leave forward on Auto and change only the input gradient to original kernels in a separate run.

**LoKr.** MOSS factor mixing and residual fusion have separate controls. Use factor 8 or 16, zero dropout and Auto or BF16 adapter precision. Mixing works with BF16 or INT8 acceleration. Residual fusion also requires INT8 matrix fusion and enables dependent gate caching. To isolate mixing, disable mixing alone.

**MOSS LoRA down projection.** Use CUDA, BF16, INT8 acceleration, automatic up fusion, Auto or BF16 adapter math and zero dropout. Supported ranks are 16, 32 and 64.

- **Original kernels** are the default. Preserve the original mode for reproduction and resume.
- **Combined BF16 QKV** joins three down projections into one matrix multiplication when at least one trained block has Q, K and V at equal rank. Other projections are unchanged. Accumulation order may differ.
- **Shared INT8** is experimental. It reuses the base model’s row-quantized inputs. Native ConvRot also rotates temporary down weights. Ordinary dynamic INT8 needs no rotation. Backward approximates the derivative with original BF16 input and weights. Exports remain ordinary adapters. Choose Q, K, V, O, `ffn_up_gate` or `ffn_down`. Empty applies to all eligible trained projections. Selecting Q and V alone leaves K in BF16 and prevents the combined QKV path. No additional layers become trainable.

Compare speed, peak VRAM and samples on matching data and seeds. Unused settings remain in the draft. Keep the down projection mode, projection scope and input fusion switch unchanged for resume.

`lora_kernel` · Fields · 4–6 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · LoRA / LoKr** → [Acceleration](#acceleration) · LoRA / LoKr, [Fused kernels](#fused-kernels) · LoRA / LoKr

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Fused up projection | `runtime.lora_forward` | `auto` | `auto`, Legacy kernels `legacy` | In Fast INT8, try fusing LoRA up projection with addition to the base output. Off also disables fused LoRA input gradients and gate caching. LoKr is unaffected. |
| LoRA down projection | `runtime.lora_down` | `legacy` | Legacy kernels `legacy`, Packed BF16 QKV `packed_qkv`, Shared INT8 (experimental) `shared_int8` | Only for MOSS. MOSS LoRA down projection. Packed QKV uses one BF16 matmul and may change gradient summation order. Shared INT8 also reuses row-quantized inputs and matches ConvRot to the base format. Only the forward pass is quantized. Backpropagation approximates derivatives using the original BF16 inputs and weights. Requires Fast INT8, fused up projection, zero dropout and rank 16, 32 or 64. Match the original selection on resume. |
| Fused input gradients | `runtime.lora_backward` | `auto` | `auto`, Legacy kernels `legacy` | With fused LoRA up projection, try accumulating adapter input gradients into the exclusively owned base gradient. Parameter gradients keep their original implementation. |
| LoKr factor mixing | `runtime.lokr_mix` | `auto` | `auto`, Legacy kernels `legacy` | Fuse small factor matrix products for MOSS LoKr in Fast BF16 or Fast INT8. Requires an effective factor of 8 or 16, no dropout and Auto or BF16 adapter precision. Residual fusion remains independently available. |
| Fused LoKr residual | `runtime.lokr_projection` | `auto` | `auto`, Legacy kernels `legacy` | Fuse residual scaling and addition in MOSS LoKr INT8 projections. Requires fused INT8 matmul. Off also disables the dependent FFN gate cache. Factor mixing remains available. |
| LoKr factor backward | `runtime.moss_lokr_backward` | Off | Toggle | Only for MOSS. Fuse gradients for factors 8 and 16 after checking input and factor gradients on CUDA. |
| Shared INT8 projections | `runtime.lora_int8_projections` | Empty list | List | Only for MOSS. LoRA down projections that share INT8. Empty selects every trained joint block projection. Unselected ones stay in BF16. Supports q, k, v, o, ffn_up_gate and ffn_down. Only compute precision changes. No layers are added. |

[Back to node index](#node-index)

### Low precision

Connect to Low precision on Acceleration or Fused kernels. Choosing a kernel does not convert the stored base model.

**INT8 matrix multiplication.** Auto tries to reduce temporaries on tested devices and shapes. Prefer fusion broadens the candidate range and still checks weights, layout and numerical agreement. Unsupported cases use separate operations.

Backward can transpose tiles while reading weights, avoiding a full copy. The logged tiled transpose count is included in matrix fusion totals. Ordinary INT8 and compatible ConvRot both support this. Selecting original kernels disables matrix fusion. FP8 forward and backward mode also attempts tiled transposition.

**LoRA input gradient.** Ordinary INT8 can add the LoRA contribution before writing the result. ConvRot can add it during inverse rotation. Keep INT8 matrix multiplication and both LoRA paths on Auto. The path needs a tested device, eligible sequence length and rank, and a local check. Its calls are part of the tiled transpose count. Short sequences or failed checks still get a full gradient calculation.

**Decoding and rotation.** Fused matrix operations usually need no separate vector dequantization. Only weights with native rotation use ConvRot. Disabling fusion still performs required rotation in separate steps. BF16 acceleration can decode compatible FP8 E4M3 and E5M2 projections.

**Experimental FP8 matrix multiplication.** Select CUDA, BF16 acceleration and automatic or experimental fusion. Use existing FP8 projections or set base storage to FP8 for floating-point shards. Search for `fp8_gemm` or split out Low precision. Requires SM 8.9 or newer.

| Mode | Frozen projection math | Trade-off |
| --- | --- | --- |
| Off, the default | Restore weights to BF16 first | Compatibility and less additional error |
| Forward only | Encode each input row as E4M3, compute input gradients in BF16 | Try forward acceleration first |
| Forward and backward | Also quantize upstream gradients for input gradients | Additional numerical error |

The choice may change training results. Adapter precision, sampling and export stay independent. Short inputs, unusual layouts and failed compile checks fall back to BF16. Check forward, gradient and fallback counts in the log. Preserve the choice for resume.

**Experimental MOSS input fusion.** For MOSS Base or SFT LoRA and LoKr, select CUDA, BF16, INT8 acceleration and experimental fusion. Enable the input switch here or under detailed acceleration. Use INT8 storage for floating-point shards. Turn it off when training shared modulation.

This combines RMSNorm, time modulation, optional ConvRot and row quantization before attention and FFN. The first local check compares outputs, input gradients and quantized encoding. Failure falls back to separate steps. Eligible projections are potential rotation sites. Forward encodings and inverse rotations are actual calls including recomputation. Ordinary INT8 needs no rotation.

**High-value channel separation.** Use MOSS-Image Base LoRA without DoRA, CUDA, BF16, INT8 acceleration and automatic fusion. Choose INT8 storage for local BF16 shards. Enable it in detailed Acceleration settings or the split Low precision node.

Off by default, this keeps two large input channels in layers 35–39 at BF16 to protect other values in the same row from quantization error. Layers are zero-based. It leaves layer selection, adapter format and original model files unchanged. Use only an unrotated standard Base model. Turn it off for ConvRot. Keep the setting consistent on resume.

Inspect separation, matrix fusion and fallback calls. Short tests brought predictions closer to BF16. Compare generated samples on your own data before drawing a visual conclusion.

**Experimental NVFP4 backward.** Use MOSS Base or SFT, CUDA, BF16, INT8 acceleration and automatic fusion. Enable NVFP4 backward in detailed Acceleration settings or this node. Use native INT8 or INT8 storage for floating-point weights.

Off by default, this needs Blackwell with native NVFP4 support. It temporarily quantizes weights and gradients only for input gradients of frozen projections. Forward math, adapter storage precision and exports remain unchanged. Training results can still differ. Compare the same data and seed, then keep the switch consistent on resume.

Startup checks the GPU, PyTorch, CUDA and small matrix results. If a check fails, disable the switch and run preflight again. Look for four-bit calls after training. Very short inputs keep INT8.

`int8_kernel` · Fields · 7–11 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Low precision** → [Acceleration](#acceleration) · Low precision, [Fused kernels](#fused-kernels) · Low precision

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| INT8 matmul | `runtime.int8_gemm` | `auto` | `auto`, Legacy kernels `legacy`, Prefer fusion `fused` | Fast INT8 can fuse matmul and dequantization to avoid a full INT32 temporary. Auto uses verified devices and shapes. The backward pass can transpose tiles on read to save a weight copy, with the original path as fallback. MOSS LoKr can fuse scaling and addition in the output buffer. Prefer fusion tries more shapes subject to local checks. Experimental fusion can choose grouped traversal by matrix size and L2 capacity on supported MOSS devices. |
| Shape-aware INT8 tiles | `runtime.moss_tile_order` | Off | Toggle | Only for MOSS. Choose an INT8 tile traversal order by token count, projection shape and GPU cache size. |
| Fused ConvRot | `runtime.convrot` | `auto` | `auto`, Legacy kernels `legacy` | For INT8 weights with built-in 256-channel rotation, try fused activation encoding and inverse rotation. Plain INT8 needs neither. Off keeps required rotations as separate operations. NVFP4 uses its own backward pass. |
| INT8 vector dequantization | `runtime.int8_decode` | `auto` | `auto`, Legacy kernels `legacy` | Vectorize dequantization when INT8 matmul produces a separate integer result. Already fused dequantization bypasses this path. This setting leaves gradient quantization and ConvRot unchanged. |
| FP8 weight decoding | `runtime.fp8_decode` | `auto` | `auto`, Legacy kernels `legacy` | Try decoding FP8 E4M3 or E5M2 weights directly to BF16 in accelerated modes without changing storage. Off converts in chunks. |
| FP8 matmul (experimental) | `runtime.fp8_gemm` | `off` | `off`, Forward only `forward`, Forward & backward `full` | Experimental. Requires CUDA SM 8.9+, Fast BF16 and FP8 projections from the model or storage setting. Forward only quantizes frozen projection inputs to E4M3 per row. Forward & backward also quantizes upstream gradients for the input gradient. Both may change training. Short sequences or failed layout or compilation checks fall back to BF16. Adapter and sampling precision stay unchanged. |
| Grouped INT8 matmul (experimental) | `runtime.grouped_gemm` | `off` | `off`, Forward only `forward`, Forward & backward `full` | Experimental. Requires CUDA SM 8.0+, Fast BF16 and a W4A8 or W6A8 backbone. Supports G16 and ConvRot 256. Forward only quantizes inputs to INT8. Forward & backward also quantizes upstream gradients, which may increase VRAM for long sequences. Results may change. Fewer than 512 rows, incompatible layouts or failed local checks use BF16. Adapter and sampling precision stay unchanged. |
| Compensated NVFP4 forward (experimental) | `runtime.nvfp4_forward` | Off | Toggle | Experimental. Requires NVFP4 projections, CUDA SM 12.0 or 12.1 and Fast BF16. Use a four-bit file or quantize at load time. Encodes both the input and quantization residual in four bits and accumulates them in a single multiplication with frozen weights. This changes forward results. Short sequences or incompatible layouts use the regular path. Input gradients and sampling still decode to BF16. |
| Outlier split (experimental) | `runtime.moss_int8_split` | Off | Toggle | Only for MOSS-Image Base. Experimental outlier separation for unrotated MOSS-Image Base LoRA. Requires CUDA, Fast INT8 and Auto or experimental fusion. FFN inputs 42 and 1356 in layers 35–39 stay in BF16 and are added back after independent INT8 scaling of other channels. Base weights and LoRA remain intact. Results may change. Match the original setting on resume. |
| MOSS input fusion (experimental) | `runtime.moss_input_fusion` | Off | Toggle | Only for MOSS. Experimental fusion of MOSS RMSNorm, time modulation, optional ConvRot and row-wise INT8 quantization. Eligible FFNs also fuse SiTU gating and row encoding. Failed local numerical checks keep separate operations. Requires experimental fusion, Fast INT8 and a frozen shared modulation layer. Changes reduction order. Match the original setting on resume. |
| NVFP4 backward (experimental) | `runtime.nvfp4_backward` | Off | Toggle | Only for MOSS. Experimental MOSS Fast INT8 backward pass using native four-bit matmul for frozen projection input gradients. Experimental fusion may also combine inverse rotation and LoRA gradient addition on compatible ConvRot weights. Requires NVIDIA Blackwell with NVFP4 and matching PyTorch and CUDA. Preserves forward, adapter and export precision but changes the training trajectory. Match the original setting on resume. Disable on unsupported systems. |

[Back to node index](#node-index)

### FFN chunks and cache

Connect to FFN on Acceleration or Fused kernels. MOSS Base and SFT support gate caching with LoRA and LoKr. LoKr requires a contiguous suffix of FFN projections, INT8 fusion and gradient checkpointing. Factor 8 supports ranks 16, 32 and 64. Factor 16 supports 0 and multiples of 16 from 16 through 192. Rank 0 needs more cache. Disable the gate cache to save VRAM while leaving factor mixing and residual fusion available.

Only LoRA allows manual chunks. For long sequences compare 4096 rows to 2048. Smaller chunks increase calls. A positive limit needs acceleration, gradient checkpointing and zero dropout and `mod_rank`. Microbatches at or below the limit skip chunking and may still cache gates. Preflight checks the row limit.

Chunking applies to the FFN without truncating captions or splitting attention. The gate cache trades activation budget for less recomputation. For a continuous suffix of MOSS LoRA blocks with all projections trained and all gates cached, spare budget may retain attention projections. Read the skipped recomputation count. Automatic offload can increase RAM usage. Reduce the activation cache or turn gate caching off as needed.

`ffn_kernel` · Fields · 2–5 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · FFN** → [Acceleration](#acceleration) · FFN, [Fused kernels](#fused-kernels) · FFN

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| FFN chunk rows | `runtime.ffn_chunk_rows` | `-1` | Integer, ≥ -1 | FFN chunk rows for MOSS LoRA with gradient checkpointing. Use -1 for Auto or 0 to disable. A positive value splits token rows across a microbatch with at least one row per sample. Attention stays intact. Very small chunks cost extra transfers and recomputation. |
| Gate cache | `runtime.ffn_gate_cache` | On | Toggle | Reuse FFN gates in Fast INT8 on MOSS. Requires gradient checkpointing, free activation cache and fused LoRA up projection or LoKr residuals. LoKr must cover the last FFN projections continuously. Factor 8 supports ranks 16/32/64. Factor 16 supports rank 0 or multiples of 16 from 16 to 192. Chunking and activation offload disable reuse. |
| Projection cache policy | `runtime.moss_cache_policy` | `legacy` | Legacy kernels `legacy`, By recompute cost `cost`, Attention first `qkv`, Keep weights resident `resident` | Only for MOSS. Allocate space to gates, QKV, output projections and resident weights by cost or priority. Requires checkpointing and gate caching without activation offload. |
| Frozen FFN fusion | `runtime.moss_frozen_ffn` | Off | Toggle | Only for MOSS. Combine INT8 projection and SiTU on frozen blocks to avoid the wide intermediate. |
| Gate gradient encoding | `runtime.moss_gate_gradient` | Off | Toggle | Only for MOSS. Produce BF16 gradients and INT8 codes together during SiTU backward. Temporarily stores the codes. |

[Back to node index](#node-index)

### Attention backend

Connect to Attention on Acceleration or Fused kernels. Flash Attention, cuDNN, memory-efficient and math settings express a preference. Logs sample up to 16 shape signatures. Actual calls may exceed that. The math option can raise peak VRAM considerably on long sequences.

In tested RTX 50-series environments, MOSS INT8 with automatic attention can choose different implementations for short and long sequences. Long sequences pad query rows and crop extra outputs while retaining image and text tokens. Experimental fusion can combine padding on one image. With two to eight unequal caption lengths it can skip padded keys per image. Low VRAM mode and activation offload disable variable-length segmentation. An explicit backend bypasses this adjustment.

`attention_kernel` · Fields · 1–3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Attention** → [Acceleration](#acceleration) · Attention, [Fused kernels](#fused-kernels) · Attention

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Attention priority | `runtime.attention_backend` | `auto` | `auto`, Flash Attention `flash`, `cudnn`, Memory efficient `efficient`, `math` | Preferred PyTorch attention backend in accelerated training. Unsupported devices, types or masks fall back automatically. Compatible MOSS devices using Auto, Fast INT8 and experimental fusion may combine single-image query padding or skip padding keys per image for variable-length text. Math can use more VRAM for long sequences. |
| Flash Varlen attention | `runtime.moss_flash_varlen` | Off | Toggle | Only for MOSS. Pack valid joint image and text tokens for multi-image batches with different caption lengths. Requires CUDA, BF16 and a working Flash kernel. Startup checks forward and gradients. Falls back to regular attention when unavailable. |
| Single-image attention backward | `runtime.moss_single_attention` | Off | Toggle | Only for MOSS. Use a checked backward kernel for unmasked BF16 sequences with 24 heads of width 128. |

[Back to node index](#node-index)

### Norm and position

Connect to normalization and rotation on Acceleration or Fused kernels. Auto tries to combine Q/K normalization with rotary position encoding. Accelerated MOSS and Anima require 128-wide heads, frozen normalization weights and compatible layouts. Original kernels apply both operations separately. Krea 2 keeps its own encoding.

`norm_kernel` · Fields · 1–3 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Norm & RoPE** → [Acceleration](#acceleration) · Norm & RoPE, [Fused kernels](#fused-kernels) · Norm & RoPE

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Q/K norm & RoPE | `runtime.norm_rope` | `auto` | `auto`, Legacy kernels `legacy` | Accelerated MOSS and Anima can fuse Q/K normalization with rotary position encoding for eligible 128-dimensional heads. Off runs the operations separately. |
| Residual fusion | `runtime.moss_residual_fusion` | Off | Toggle | Only for MOSS. Write frozen projections directly to the gated residual and encode gated gradients. Requires BF16 residuals. |
| Online residual rotation (experimental) | `runtime.moss_residual_rotation` | Off | Toggle | Only for MOSS. Experimental online Hadamard rotation. The joint block restores the residual before normalization and rotates the modulated update. Leaves the base files and exported weights in their original basis. Costs extra compute and conflicts with MOSS input fusion. |

[Back to node index](#node-index)

### Weight and activation transfer

**Start with Acceleration.** For accelerated CUDA training, enable automatic offloading and adaptive VRAM, leave gradient checkpointing and weight prefetch on Auto, and turn off activation offload and ultra-low VRAM mode. Allow a positive or automatic activation cache. Leave Blocks to offload blank or set it to 0. Saved MOSS workflows with a value of 36 keep that lower bound until you clear it.

| Preflight placement | Meaning |
| --- | --- |
| Resident | Frozen projections stay on the GPU if the weights and the selected activation plan fit. |
| Mixed | Some blocks stream from host memory while the rest stay on the GPU. Speed first prefers fewer transfers for the same activation plan. |
| Streaming all blocks | Balanced mode may start here when many blocks need offloading and sufficient pinned RAM is available. Fixed weights, trainable parameters, activations and prefetch buffers still need VRAM. |

**Read the training log.** Host data and GPU buffer sizes are separate estimates. Transfers can overlap compute. Below 3% measured waiting time, the engine keeps two buffers. Otherwise it can compare one additional buffer or a resident subset using real updates of similar sizes. It drops the trial copies under pressure, when too few batches match, or when throughput improves by less than 3%. Check the final streamed block count in the kernel report.

Connect to Transfer on Acceleration. With automatic offload, Auto considers free VRAM and system RAM before prefetching frozen weights. Disable weight prefetch to reduce pinned memory or compare overhead. Microbatch prefetch controls dataset reading independently.

For an 8 GB target, select the budget and leave transfer on Auto. Check process RAM and throughput in a short run. If RAM is tight, compare with prefetch off. The preset is a planning input.

For MOSS with gradient checkpointing and activation offload, try asynchronous activation transfers and compare the extra buffer cost with any throughput gain.

`transfer` · Fields · 1–2 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Transfer** → [Acceleration](#acceleration) · Transfer

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Weight prefetch | `runtime.weight_prefetch` | `auto` | `auto`, `off`, Prefer overlap `overlap` | Prefetch frozen weights in accelerated training. With automatic offload, adaptive VRAM and automatic checkpointing, start with two buffers. Use measured GPU wait time to decide whether to try a third buffer or keep more weights resident. Prefer overlap lets MOSS try gate reuse on more devices. Ultra-low VRAM mode can prefetch INT8 projections. Switching this off leaves data prefetch unchanged. |
| Async activation offload | `runtime.async_activation_offload` | Off | Toggle | Only for MOSS. Offload checkpoint inputs asynchronously and prefetch the next layer in backward. Requires CUDA acceleration, activation offload and pinned memory. Allow one extra input buffer, or use regular offload if memory is tight. |

[Back to node index](#node-index)

### Optimizer kernels

Connect to the optimizer kernel port on [Optimizer & LR](#optimizer-and-lr). Standard AdamW can try PyTorch’s fused CUDA update or use the original per-tensor implementation. AdamW8bit and other optimizers use their own paths. The split node retains Muon and standard AdamW settings separately.

With Muon, expand details or split the node. Preflight summarizes non-default combinations. Search for `muon_` in effective parameters to inspect all values.

- **Momentum storage** defaults to FP32. INT8 uses one FP32 scale per block of 32 contiguous elements in each matrix, including a separate scale for the tail. The current step computes the update and direction in FP32. The next step reads the compressed momentum. Small matrices use the same rule and also incur quantization error.
- **Orthogonalization** defaults to BF16. FP32 reduces rounding during normalization and Newton–Schulz iteration at extra compute and scratch cost. It cannot recover information lost in momentum quantization. The default is five iterations.
- **Choosing.** For speed, begin with FP32 momentum and BF16 orthogonalization. Under memory pressure try switching just momentum to INT8. A MOSS test reduced momentum from 216 to 60.75 MiB. Activation caching and other allocations still affect total peak memory.

Equal shapes are grouped by default. With compatible acceleration, Auto tries tall matrices with FP32 momentum and also square and wide ones with INT8. Original kernels still group equal shapes. Disable grouping for individual updates. Both retain the selected precision. Check shared settings across optimizer branches.

Resume inherits unspecified precision from the checkpoint or the defaults for older checkpoints. Preflight flags explicit conflicts. To change precision, initialize a new job from weights to rebuild momentum. Neither setting changes base storage or exported weight precision.

`muon_kernel` · Fields · 5 · Shared with the parent node

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Optimizer kernels** → [Optimizer & LR](#optimizer-and-lr) · Optimizer kernels

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Group by shape | `training.muon_batch` | On | Toggle | Group Muon matrices of the same shape for updates. Disable to update one matrix at a time. |
| Muon update | `training.muon_update` | `auto` | `auto`, Legacy kernels `legacy`, Prefer fusion `fused` | Fuse momentum and weight writes during grouped Muon updates. Auto tries tall matrices with FP32 momentum and also square and wide matrices with INT8. Prefer fusion tries every shape. If validation fails, grouped updates retain the selected precision. |
| Momentum precision | `training.muon_momentum_precision` | `fp32` | `fp32`, `int8` | Muon momentum storage between updates. FP32 keeps full precision. INT8 uses one FP32 scale per 32 elements and restores FP32 for the update. Quantization adds error but leaves export precision unchanged. Match the checkpoint when resuming. |
| Orthogonalization precision | `training.muon_orthogonalization_precision` | `bf16` | `bf16`, `fp32` | Precision for Muon Newton–Schulz normalization and matrix iterations. BF16 is the default. FP32 reduces rounding error but may cost time and temporary VRAM. Match the checkpoint when resuming. |
| Fused AdamW update | `training.adamw_update` | `auto` | `auto`, Legacy kernels `legacy` | Accelerated CUDA modes use PyTorch fused AdamW by default. Legacy kernels update each tensor separately. AdamW8bit uses its own implementation. Keep the original setting for full resume. |

[Back to node index](#node-index)

### Fused kernels

For older groupings, choose Custom in Acceleration and split Fused kernels. This wires Fused kernels → Compute & precision → Acceleration. Split individual components for targeted tuning. For example, use only [Low precision](#low-precision) to tune INT8 multiplication.

Connected sources own their settings. Disconnect to restore local drafts. To write changes back, merge the child into Fused kernels and then into Compute & precision. Deterministic mode retains the selections but skips fusion. Check downstream compute modes before forcing fusion, an attention backend or chunk size. Separate incompatible branches.

**Verify execution.** Candidates are the paths allowed to try. Final kernel measurements show calls, fallbacks and sampled attention. Failed LoRA input gradient checks retain the original implementation and show up to three example shapes with rows, columns and rank. Timing reports up to 32 updates after warmup. A short run may have none. Resume may change timing collection while keeping the original computation policy.

**MOSS measurements.** Transfers include cross-batch prefetch and validation or sampling sharing the weight window. Timing covers up to four microbatches after the first. Copying and computation can overlap. Check how long the compute stream actually waited. The projected activation cache peak covers only that budget. See Metrics for total device use. Gate and Q/K/V/O cache counts accumulate per microbatch. Batches with caching off or over budget are listed separately.

Direct normalization padding reduces query copies on single images. Variable-length attention skips only padding while retaining real captions. Grouped INT8 traversal and factor-16 LoKr counts are subsets of their totals. Inspect actual batch shape, factor and fusion policy if absent.

With MOSS input fusion, compatible FFNs can combine SiTU gating and INT8 encoding. Fused inverse rotation requires native ConvRot, experimental fusion, NVFP4 backward and LoRA input gradient fusion. Ordinary dynamic INT8 has no rotation. Local numerical checks precede both optimizations.

`kernels` · Fields · 17–30 · 15–28 available as components

- **Optional inputs**　Shared parameter ← [Parameter value](#parameter-value) (one source per field)
- **Output · Kernels** → [Compute & precision](#compute-and-precision) · Kernels

**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.

| Input port | Component | Settings |
| --- | --- | --- |
| LoRA / LoKr | [LoRA / LoKr kernels](#lora-and-lokr-kernels) | Fused up projection, LoRA down projection, Shared INT8 projections, Fused input gradients, LoKr factor mixing, Fused LoKr residual, LoKr factor backward |
| Low precision | [Low precision](#low-precision) | INT8 matmul, Shape-aware INT8 tiles, INT8 vector dequantization, Fused ConvRot, FP8 weight decoding, FP8 matmul (experimental), Compensated NVFP4 forward (experimental), Grouped INT8 matmul (experimental), Outlier split (experimental), MOSS input fusion (experimental), NVFP4 backward (experimental) |
| FFN | [FFN chunks & cache](#ffn-chunks-and-cache) | FFN chunk rows, Gate cache, Projection cache policy, Frozen FFN fusion, Gate gradient encoding |
| Attention | [Attention backend](#attention-backend) | Attention priority, Flash Varlen attention, Single-image attention backward |
| Norm & RoPE | [Norm & position](#norm-and-position) | Q/K norm & RoPE, Residual fusion, Online residual rotation (experimental) |

**Settings kept on this node**

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Kernel strategy | `runtime.kernel_mode` | `auto` | `auto`, Legacy kernels `legacy`, Experimental fusion `experimental` | For accelerated modes only. Auto selects compatible Q/K norm and RoPE, INT8 dequantization and LoRA up-projection kernels. MOSS LoKr can fuse mixing at factors 8 or 16 and residuals in Fast INT8. Loading can quantize FP16/BF16 in chunks while retaining existing encodings. Compatible W4A8 and W6A8 text encoders and backbones can use fused decoding with existing grouping and rounding. MOSS verifies CUDA graph replay for enough equal-length short captions and reuses it only for matching output and expected speedup. Fast INT8 supports parallel channel gradient quantization. MOSS can cache FFN results for LoRA and LoKr. ConvRot checks local Tensor Core results for 256 channels. Legacy preserves earlier kernels. Experimental fusion uses a butterfly transform for ConvRot and may change numerical results. Keep the original strategy for full resume. |
| Profile training stages | `runtime.kernel_profile` | Off | Toggle | Time data preparation, forward, backward, optimizer, EMA and other stages for up to 32 updates after warmup. Profiling adds some overhead and can be changed on resume. |

[Back to node index](#node-index)

## Resume

### Resume training

Switch between complete resume and weight initialization on the starting-point connection. The UI retains both paths and submits only the active one. Resume continues an unfinished target with its global step, optimizer and progress. Choose a verified full checkpoint in a historical job’s artifacts, or bind the checkpoint directory manually.

A checkpoint at 60 of 100 updates leaves 40 updates. Keep the original target, mode and compatible settings. From a completed checkpoint, extending by 20 updates starts at 101 and ends at 120. To change the training settings see [Load weights](#load-weights).

`state` · Fields · 2

- **Output · Full state** → [Training task](#training-task) · Start

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Training start · Full checkpoint | `resume.state` | Blank | Path | Full checkpoint folder. Resume the global step and optimizer state. |
| Extra steps to date | `training.extra_steps` | `0` | Integer, 0–100000000 | Cumulative updates added to the original target on full resume. Extensions start at the end of the original plan. |

[Back to node index](#node-index)

### Load weights

Select regular or EMA adapter weights in Artifacts or bind a compatible local `.safetensors` file. The optimizer and update count restart. A 100-step target gives 100 new updates. This node shares the starting-point input with full resume. Check the active path after switching.

Drafts initialized from Artifacts remove SVD and calibration from the target branch. Shared LoRA nodes are copied for the branch, preserving the original workflow and calibration nodes. For manual wiring disconnect incompatible initialization and calibration first. Match the rank, alpha and target projections.

`weights` · Fields · 1

- **Output · Weights** → [Training task](#training-task) · Start

| Control | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Training start · Initial weights | `resume.weights` | Blank | Path | Start a new run using compatible adapter weights only. |

[Back to node index](#node-index)

## Results

### Training plan

Connect Metrics from Training task. The preview calculates updates and exposure counts from the actual dataset, buckets, batches, accumulation and duration. Counts include repeats, flips and the samples used in any partial final epoch. Full resume estimates only remaining updates.

Expand the [training timeline](#review-the-training-timeline) in Overview to see LR, warmup, exports, checkpoints and sampling. Enter a measured update rate from a similar run. The initial 1 it/s is only a reference. This estimate excludes encoding, saving and sampling.

`plan_preview` · No separate training settings

- **Required inputs**　Training task ← [Training task](#training-task)

[Back to node index](#node-index)

### Training curves

Connect Metrics from Training task and select the run to observe on the canvas. Open Metrics from the card. Training steps count optimizer updates. Image denoising steps are separate.

The chart supports training and validation loss, gradient norm, LR, speed, throughput, allocated and reserved VRAM. [Link events and curves](#link-events-and-curves) to locate the matching log. Metrics and Compare runs load the full history in batches. The horizontal axis shows actual updates. Zoom at the pointer with the wheel. Pan with a drag, bottom slider or `Shift` and wheel. Follow the latest step or double-click to reset the range. Retry failed reads of older records.

Hover snaps to the nearest measured point. The vertical scale adds significant figures for small changes. Short lines smooth the measured series. Long overviews preserve local peaks and troughs. LR, validation and comparisons retain line segments. Missing validation ranges stay empty. The canvas card shows recent trends. Layer gradients load up to 1000 recent measurements on demand.

Click a reading with a double arrow to switch it. Each choice is remembered separately.

- **Speed** switches between current and average speed in it/s. Current speed matches the log and covers up to 20 recent optimizer updates. Average speed divides updates in this run by time spent updating. Resumed runs exclude previous updates.
- **Time** switches between elapsed and estimated total time. Elapsed time starts at training setup and excludes queueing and data encoding. The estimate adds remaining update time and excludes future validation, sampling and saves. After training, switch to update time or expand the phase breakdown for details.
- **Loss** switches between the latest training loss and the arithmetic mean of all updates in this run. Validation and updates before a resume are excluded. A dash indicates insufficient historical data.

For MOSS DoRA, dynamic activation caching reserves memory for backward passes according to the trained projections. Memory pressure triggers an immediate reduction. Repeated failures shortly after a promotion increase the wait before retrying that level. See the log for the delay in steps. Cache changes keep the same training layers.

Expand log entries for original events, estimates and artifact paths. Each save reports weights, state or both. Use **Previous 120** and **Next 120** to page through the log. The numbers between the buttons show the visible range and total event count. New events leave the page you are reading in place. **Jump to latest** cancels any pending page request and resumes following the log at the bottom.

Compare image cache, text cache and training completion separately. Encoding stages show their actual device or full reuse. Allocated peaks cover live allocations. Reserved peaks also include allocator-managed cache. Do not add them. Peak process RAM includes resident file mappings and caches for that process alone.

`chart` · No separate training settings

- **Required inputs**　Metrics ← [Training task](#training-task)

[Back to node index](#node-index)

### Compare runs

Connect two tasks’ Metrics outputs, submit them separately and compare their runs. With one target select two historical runs. Comparison leaves jobs and history unchanged.

The rank and validation example shares the model, dataset, validation and gradient monitoring. Ranks 8 and 16 each use matching alpha so the scales agree. To compare learning rates instead, share New LoRA and give each task a separate optimizer.

A is solid and B dashed on shared axes. Submitted snapshots are independent of later draft edits. Refresh active runs manually. Check base, dataset, starting weights, checkpoint, calibration files, validation conditions, seed, step count and loss before interpreting differences. Accelerated runs with the same seed may still differ. For strict comparisons use deterministic mode from the beginning under matching hardware and software.

`comparison` · No separate training settings

- **Required inputs**　Training task ← [Training task](#training-task) (multiple, in order)

[Back to node index](#node-index)

### Compare samples

Open verified training samples from the card. Dimensions appear under each thumbnail. Select two images for a slider or side-by-side comparison. Match prompts, seeds, sizes and steps for a fair comparison. This node never requests image generation. For dataset crops use [Preview preprocessing](#preview-preprocessing).

`gallery` · No separate training settings

- **Required inputs**　Samples ← [Training task](#training-task)

[Back to node index](#node-index)

### Checkpoints and weights

Open Artifacts to see verified full checkpoints, regular adapters and optional EMA files after completion or graceful stop. See [the run guide](#from-queue-to-exported-weights) for copying paths. Use [Resume training](#resume-training) with full state or [Load weights](#load-weights) with exported weights. Removing this viewer leaves saving unchanged.

`artifacts` · No separate training settings

- **Required inputs**　Outputs ← [Training task](#training-task)

[Back to node index](#node-index)

## Parameter dependencies

The engine’s compatibility catalog supplies these conditions. When multiple rows apply, satisfy all of them. Preflight also checks actual dimensions, weights and file contents.

| When | Also required | Reason |
| --- | --- | --- |
| `runtime.compute_mode` = `fast_bf16` | `runtime.device` = `cuda` | Acceleration requires a CUDA device |
| `runtime.compute_mode` = `fast_bf16` | `training.precision` = `bf16` | Acceleration requires BF16 training precision |
| `runtime.compute_mode` = `fast_int8` | `runtime.device` = `cuda` | Acceleration requires a CUDA device |
| `runtime.compute_mode` = `fast_int8` | `training.precision` = `bf16` | Acceleration requires BF16 training precision |
| `runtime.low_vram` = On | `runtime.device` = `cuda` | Ultra-low VRAM mode requires CUDA. Disable this mode on the CPU. |
| `runtime.low_vram` = On | `training.gradient_checkpointing` = On | Ultra-low VRAM mode requires gradient checkpointing |
| `sample.decode_device` = `cuda` | `runtime.device` = `cuda` | CPU training requires CPU or automatic decoding |
| `runtime.activation_offload` = On | `training.gradient_checkpointing` = On | activation_offload requires gradient checkpointing |
| `runtime.auto_checkpoint` = On | `training.gradient_checkpointing` = On | Choose either automatic checkpointing or manual disabling, not both. |
| Anima Base / LoRA, Anima Base / LoKr, Anima Base / LoHa, Anima Base / BOFT · `runtime.compute_mode` = `fast_int8` | `runtime.base_storage` = `int8` | Anima INT8 acceleration requires INT8 base model storage |

### Managed fields

Use this table when checking imported files or native TOML. These fields are handled by the service, connections or compatibility logic and have no ordinary inspector control.

| Managed setting | Native field | Engine default | Type and choices | Purpose |
| --- | --- | --- | --- | --- |
| Format version | `schema_version` | `1` | Required, fixed at `1` | Configuration format version. |
| Legacy architecture | `architecture` | MOSS-Image Base → `moss_image`, MOSS-Image SFT → `moss_image`, Anima Base → `anima`, Krea 2 → `krea2` | `moss_image`, Anima Base `anima`, Krea 2 `krea2` | Legacy architecture selector. The base model now determines this value. |
| Legacy variant | `variant` | MOSS-Image Base → `base`, MOSS-Image SFT → `sft`, Anima Base → `base`, Krea 2 → `k2` | **MOSS**　`base`, `sft`　·　**Anima Base**　`base`　·　**Krea 2**　`k2` | Legacy variant selector. The base model now determines this value. |
| Layer groups (LoRA only) | `lora.groups` | Empty list | List | Ordered groups train only the listed projections. Each projection may appear once. |
| Stages in connection order | `training.stages` | Empty list | List | Up to 32 stages in trainable model connection order. They share weights, base model, batch settings and encoding cache. |
| Ordered datasets | `data.subsets` | Empty list | List | Datasets in connection order. Each has its own image folder, captions, repeats and loss multiplier. |
| Dataset schedule built from stage connections | `data.stages` | Empty list | List | Use either end_step or end_epoch throughout the schedule. Ranges are inclusive, source indices start at 1 and the limit is 32 stages. |
| Run folder | `output.directory` | Blank | Path | An explicit, exclusive run folder that does not exist yet. |

## Troubleshooting

| Symptom | Check first |
| --- | --- |
| Missing component or preview template | Check service capabilities. Older engines expose only the nodes they understand. Offline editing can arrange a workflow but cannot read local assets. |
| Preflight ignores a change | Check the active training target, its upstream connections and component inputs. Inspect the effective parameter source. Disconnected branches are excluded. |
| A parameter is unavailable or conflicts | Check [dependencies](#parameter-dependencies) and [compute mode](#compute-and-precision). Reset the field to remove an explicit override. Resetting a node preserves bindings, output names and connections. |
| Flips increased the step count | Each mirror is an additional sample. Check [Training task](#training-task), buckets and repeats. |
| Data preview works but no samples appear | Connect the Sample output to [Image sampling](#image-sampling) and add [Sample prompts](#sample-prompts). Check the enable switch, prompts, dimensions, timing and log errors. Preview and comparison nodes never trigger sampling. |
| Checkpoint already reached its target | Extend training from the final checkpoint on a compatible engine. With exported weights alone, initialize a new job at step zero. |
| The local model still reports missing files | Run the model-only check from [Base model](#base-model). Check version, authorized folders, tokenizer and chat template before allowing any downloads. |

[Back to node index](#node-index) · [User guide](User-Guide.en.md) · [简体中文](用户节点手册.md)
