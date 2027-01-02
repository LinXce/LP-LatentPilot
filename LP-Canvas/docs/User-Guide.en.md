# LP-LatentPilot User Guide

Train LoRA, DoRA, LoKr, LoHa or BOFT from local images and captions, then use the exported weights in ComfyUI. For a first run, follow [From images to your first weights](#from-images-to-your-first-weights). To change an existing workflow, use the [quick reference](#quick-reference).

This guide covers LP-Canvas 0.4.70 and LP-Trainer 0.6.63 on a single GPU. Click the connection status in the bottom bar to check the engine version. The connected engine and preflight report determine which settings are available.

[简体中文](功能与使用指南.md) · [Node reference](Node-Reference.en.md) · [Engine and CLI](Trainer.en.md)

**Change language**　In the offline handbook, use **English** or **简体中文** in the top bar to keep your place in a section or parameter table. The handbook and the trainer remember their language settings separately.

In the trainer, press `Ctrl + ,` to open Settings → Appearance. In the first row, **界面语言 / Language**, choose **English** or **简体中文**. The change takes effect immediately. New installations start in the language selected during setup. Source builds and the offline editor start in Simplified Chinese. A saved choice in your desktop or browser profile takes priority. If storage is blocked, the choice lasts for this page only. Workflow names, file paths, prompts and training values stay as entered.

## Quick reference

| Goal | Start here | Check |
| --- | --- | --- |
| Install or update | [Install and launch](#install-and-launch) | Connection and version in the bottom bar |
| Use local models or get missing files | [Base models](#choose-a-base-model) | Component paths and origins in preflight |
| Inspect images, captions and crops | [Datasets](#prepare-and-combine-datasets) | Original in the gallery, training frame in the preprocessing preview |
| Test before a long run | [Trial options](#choose-a-trial) | Updates and scheduled exports |
| Edit without wiring nodes | [Quick setup or training panel](#choose-an-editor) | Return to the canvas to see the same connections and values |
| Choose an adapter, specific layers or a slider | [Training methods](#choose-a-training-method) | Layers, projections and parameter count |
| Adjust duration, batches or optimizer | [Training length and learning rate](#set-training-length-and-learning-rate) | Values and sources in Effective parameters |
| Lower VRAM usage or measure speed | [Acceleration](#balance-speed-and-vram) | Preflight estimates, then measured peaks and throughput |
| Export, checkpoint and sample | [Three outputs](#schedule-exports-checkpoints-and-sampling) | Separate event counts on the timeline |
| Reorder jobs, save now or free the GPU | [Training queue](#monitor-and-control-training) | Confirm completed steps and files in the log |
| Find and compare weights | [Outputs and sampling](#use-and-compare-weights) | Same prompt, seed and size |
| Resume, extend or change learning rate | [Resume options](#resume-or-start-again) | Start step, target and restored state |
| Save workflows and reuse settings | [Workflows and history](#save-and-reuse-settings) | Draft, saved file or submitted snapshot |
| Move the project or clean caches | [Storage](#storage-and-migration) · [Troubleshooting](#troubleshooting) | Actual folder, run ID and original error |
| Run commands or use an agent | [CLI and agents](#command-line-and-local-agents) | Offline policy, changes and explicit submission |

The [node index](Node-Reference.en.md#node-index) covers ports, defaults, requirements and limits. Search by control name or native key such as `training.learning_rate`.

## Install and launch

You can reuse local ComfyUI models while ComfyUI is closed. Installation sets up the application and its dependencies. Supply models and datasets separately.

| Starting point | Steps |
| --- | --- |
| Windows x64 lightweight installer | Run `LP-LatentPilot-Install.exe`. Choose a dedicated writable folder. Let setup fetch dependencies or use the matching offline ZIP. Launch `LP-LatentPilot.exe` from the installed folder. |
| Existing Windows installation | Under Settings → Updates, select Check GitHub for updates → Download and prepare update. The app fetches the files. Review the version and wait for jobs to finish before restarting. Hold Shift while launching for checks and repair. |
| Git checkout or source ZIP | Run `python tools/source.py install` and then `python tools/source.py start` in the project root. Copy the check and update commands from Settings → Updates for Git. Extract a new source ZIP to a separate folder. |
| Linux x86_64 installer | As a regular user run `sh ./installer.run`, replacing the file name with your actual installer. The default launcher is `~/LP-LatentPilot/LP-LatentPilot`. For headless use, start the local service and forward its port over SSH. |

The installation targets NVIDIA CUDA GPUs. Click the connection status and choose **Check environment**. The static canvas can edit drafts offline. Local resources, preflight and training require an engine connection. Installer versions may differ from the source tree. See [Windows setup](Windows.en.md) and [Linux setup](Linux.en.md).

## From images to your first weights

This walkthrough uses MOSS-Image Base and a dataset called `sketch`. With another model, choose its matching template and components.

1. **Connect.** Launch the trainer and check the status bar. You can edit the workflow and check paths while the GPU is busy. Wait for an idle device before submitting.
2. **Register your model.** In **Models → Import from ComfyUI**, select the distribution folder or the ComfyUI root. Expand component paths, select the correct variant and choose **Add selected models**. A scan registers paths without copying weights. For missing or scattered components, see [Choose a base model](#choose-a-base-model).
3. **Prepare the dataset.** In **Datasets**, create a new dataset, choose `sketch` and select **Text** as the caption format. Save, then choose **Check images and captions**. Check the image count and matched captions. New datasets include subfolders by default.

   ```text
   sketch/
   ├── 001.jpg
   ├── 001.txt
   ├── 002.png
   └── 002.txt
   ```

   Put each caption next to its image with the same stem. For example, `001.txt` could contain “A white ceramic mug on a wooden table, lit by a window on the left.” If every image shares one description, choose **Fixed prompt** and enter it once.

4. **Create and connect.** Select **New workflow → MOSS-Image → Base → Quick trial**. Name it and choose **Create & configure**. In **Setup**, use **Choose model** and **Choose dataset**. Choose an output folder outside your model and data folders. Set **Output name** to `sketch-test`. The workflow name identifies your settings. The output name identifies the run folder and weights.
5. **Review first.** Choose **Start preflight** or the blue **Preflight** button. Confirm model variant and source, actual image count, 20 updates, GPU, save interval and output location. **Effective parameters** lists values and sources. This check alone leaves downloads and training idle.
6. **Submit.** Choose **Queue run**, then select the job under **Training queue**. Updates start after loading and encoding. Follow **Metrics**, then open **Outputs → Open folder** once the job finishes.
7. **Keep the result.** Look for `exports/sketch-test.safetensors`. Keep the whole run folder for reproducibility. Close Setup and press `Ctrl + S` to save the workflow. For a longer run, start a **Regular training** workflow and reuse the registered resources.

A successful trial reaches 20 updates and produces verified weights in **Outputs**. Its purpose is to check the pipeline. Evaluate visual results with a suitable training plan. The starter leaves automatic sampling off, so an empty Samples view is expected.

## Choose a trial

| Need | Action | Result |
| --- | --- | --- |
| Inspect crops, buckets and captions | New workflow → More examples → Process & preview data → Preview data | Local service and data only. No model, output folder or GPU required. |
| Check whether the current configuration is ready | Blue **Preflight** | A report for manual review |
| Test a configured branch | Setup → Trial run → Create trial copy | New tab. A single-stage trial uses 1–4 real updates, default 3. Constant LR, no warmup, final weights and checkpoint. |
| Test a new model or dataset | New workflow → Quick trial | A 20-step template. Submitting trains and exports at steps 10 and 20. |
| Run a familiar workflow immediately | Green **Check & run** | Queues on successful preflight. Downloads need confirmation. A paused queue still needs to be resumed. |

A trial copy contains only the selected branch and adds `trial-` to the output name. Each stage in a multi-stage copy uses 1–4 steps. Check its destination before submitting. Return to the original tab afterward. To verify a full resume, check the original checkpoint directly. A trial copy with that starting point removed cannot validate restoration.

## Choose a base model

| Template | Required local components to check | Regular LoRA starting point |
| --- | --- | --- |
| MOSS-Image Base or SFT | Match the backbone variant, text encoder, tokenizer and Flux2 VAE. Check provenance even if both variants have similar shapes. | Muon, 50 epochs, export every 4 epochs, layers 10–41, rank 32, alpha 128 |
| Anima Base | Backbone with text adapter, Qwen3-0.6B Base, both Qwen and T5 tokenizers, Qwen-Image VAE | AdamW, 10 epochs, export every 2, attention, rank 32, alpha 32 |
| Krea 2 RAW | Authorized local RAW backbone, Qwen3-VL-4B-Instruct, matching tokenizer and Qwen-Image VAE | AdamW, 10 epochs, export every 2, attention, rank 16, alpha 16 |

These are new template settings. Check **Preflight → Effective parameters** for old workflows, snapshots and overrides.

- **Already have files?** Import from ComfyUI and include configured external paths when relevant. Selecting only `models/` can miss adjacent tokenizers. Use **Scan folders** across drives or **Add manually** for renamed files and multiple path groups.
- **Missing a component?** Choose **Download missing files** in scan results or **Models → Download model**. Review reused files, transfer size and destination. Automatic selection compares Hugging Face, mirrors and ModelScope. You can pin a source. Supply Krea 2 RAW backbone weights locally.
- **Working offline?** Keep **Local models only** enabled in Base model. Choose **Check model only**. Repair missing paths or permissions. After registration, select the model and path group in your workflow.

See [MOSS](MOSS.en.md), [Anima](Anima.en.md), [Krea 2](Krea2.en.md), [file compatibility](Node-Reference.en.md#use-existing-models) and [relinking files](Node-Reference.en.md#repair-moved-paths).

## Prepare and combine datasets

In a Dataset node, open **Data folder → Datasets** and select an entry by name. The node displays the library name. Choose **Replace folder only** to keep the current caption settings. New datasets detect the format per image, so `.txt` files in a single folder can contain MOSS JSON, comma-separated tags or prose. See [formats and priority](Node-Reference.en.md#dataset).

**Train for 1,000 updates at 768, then 1,000 at 1024**

For a new workflow, choose **More examples → Data & resume → Progressive resolution training** to reuse one dataset. To switch datasets, choose **Staged multi-dataset training** and select A and B separately. Both examples save weights every 1,000 steps. To add a schedule to an existing workflow, follow these steps.

1. Set the existing Dataset processing node to 1024. In the training task inspector, click **Schedule resolutions or datasets by steps or epochs**, then choose **Steps**.
2. Set the first size to 768, its end step to 1,000 and total steps to 2,000. Click **Create and connect nodes**.
3. To use other images for one stage, choose **Make independent** in the schedule and select another dataset. Skip this step to reuse the images.
4. Confirm steps 1–1,000 and 1,001–2,000 in preflight. Editing the start of a later Dataset stage updates the previous end. To switch after full passes instead, choose **Epochs** and set each end epoch. The schedule sets the total updates. Optimizer state and learning-rate progress carry over. See [Dataset schedule](Node-Reference.en.md#dataset-schedule).

**Dataset** selects images and captions. **Dataset processing** sets the image sizes, aspect ratio buckets and token limit. Choose **Side** for a single reference side, **MP** for a pixel limit or **Multi** to train each image at multiple sizes. Type `512 768 1024` or select the sizes in the panel. Smaller images stay at or below their original size. Identical output sizes from the same image count only once.

The bucket step follows the model by default. A step of 64 rounds width and height down to multiples of 64. Disable bucketing to crop each size to a square. Check the [preflight counts and examples](Node-Reference.en.md#size-by-resolution-or-mp) before increasing the epoch count.

| Goal | Action |
| --- | --- |
| Read captions | Use Auto-detect or choose Text, Tags, Multi-length JSON, Layout JSON or Fixed prompt. |
| Change a crop or omit an image | Datasets → Edit → Crops, exclusions & tags. Save the rules or apply to a node. Source images and caption files stay intact. |
| Combine datasets in one adapter | Connect several Dataset nodes to one Dataset processing node. Use repeats or switch all participants to shares. Check Dataset use in preflight. |
| Train separate adapters | Setup → Batch training. Select 2–16 datasets, check each and choose Queue all. Each run has its own outputs. |
| Emphasize a region | Use image alpha or separate grayscale PNG masks. Keep masks outside image folders and mirror relative paths and stems. White counts, black is ignored by default. |
| Validate or preserve prior knowledge | Use Validation set or choose Class images or Preserve base model on an auxiliary dataset. Review each group and its use in preflight. |

The gallery shows originals. [Preview preprocessing](Node-Reference.en.md#preview-preprocessing) shows the actual training frames. Token limits include template overhead. Correct overlong captions before starting. See [Token limits and captions](Node-Reference.en.md#token-limits-and-captions) and [Batch settings](Node-Reference.en.md#batch-settings).

## Choose an editor

| View | Best for |
| --- | --- |
| **Quick setup** in the sidebar | Follow Model, Dataset, Adapter method, Training, VRAM & speed and Save. Star frequent settings for Favorites. |
| **Training panel** or **Panel** in the parameter sidebar | See all fields for a branch. Search with `Ctrl + F`. Add connected acceleration, optimizer, checkpoint or sampling nodes under Optional settings. |
| **Canvas** in the sidebar | Work with branches, connections and shared components. A name opens help. Click **+** or drag to add. Expand details on the card to edit in place. |

All three edit one workflow. Use `Enter` to confirm an input or `Esc` to cancel. Click **?** to see its default. For a delegated field, follow the source label. If several targets share a node, select a target and choose **Copy for this branch** first.

**Find a setting quickly.** In the parameter sidebar or training panel, press `Ctrl + F` and type a label or field name. In the search box, press `Enter` to jump to the first match or `Esc` to clear the search and return to your previous position. When a resource list, History or Favorites has focus, `Ctrl + F` searches that list. Press `↓` to browse the results and `Enter` to open the focused item.

| Purpose | Minimum wiring |
| --- | --- |
| Model | Base model → Adapter or New LoRA → Training task |
| Data | Dataset or Slider LoRA → Dataset processing → Training task |
| Export | Training task → Save → Weight export |

Add Optimizer & LR, Acceleration and Batch settings to their matching inputs as needed. In a multi-job workflow, select a target in Setup before preflight. A single submission uses the selected branch.

## Choose a training method

| Goal | Setup |
| --- | --- |
| Standard LoRA | Choose LoRA in Adapter or use New LoRA. Start with the template rank, alpha and scope. |
| LoKr | Switch Adapter to LoKr. If the graph uses New LoRA, replace it with Adapter in a copy. Check factorization before picking the rank. |
| LoHa | Choose LoHa in Adapter. Start with rank 8 and alpha 8. Select projections and review the parameter count in preflight. |
| BOFT | Choose BOFT in Adapter. Leave block size and stages at 0 for automatic selection. Check the actual blocks in the preflight layer map. |
| DoRA | Choose DoRA in Adapter or New LoRA. Adjust the magnitude learning rate multiplier if needed. Weight export defaults to the local ComfyUI convention. [Standard export](Node-Reference.en.md#train-and-export-dora) is also available. |
| LoRA+ | Choose LoRA or DoRA, then turn on LoRA+ below rank and alpha. The initial up projection multiplier is 2. Set it to 1 or switch it off for equal rates. The switch is hidden for the other adapters. |
| Skip layers or train attention or FFN only | Choose zero-based indices and projections in Layer selection. Use Layer group for different ranks, alpha or learning rates. Assign each projection to one group. |
| Cap the number of trainable parameters | Choose Allocate rank by parameter budget, review per-layer ranks and edit rows to lock them. Apply allocation before training. Ranks stay fixed during the run. |
| Change scope over time | Chain Training stage nodes before Training task. Create all needed weights in Adapter, then select subsets and duration per stage. Check LR and optimizer inheritance. |
| Learn a signed visual attribute | Choose Slider LoRA. Use one slider source per branch and the LoRA adapter. |

### Train Slider LoRA with image pairs

1. Choose **Datasets → New image pair set** and select the negative and positive folders. For a lighting slider use `cool/room/01.png` and `warm/room/01.jpg`. Match relative subfolders, stems and dimensions. Keep unrelated features as similar as possible.
2. Choose the model’s Slider LoRA template and **Paired images**. In Setup bind the model, folders and output. Enter a shared neutral caption such as “a potted plant by a window.” Check the pair count and direction in preflight. The starter uses 100 steps and exports every 50.
3. For text-only training choose **Text direction**. Supply neutral, negative and positive descriptions. The negative endpoint could read “a potted plant by a window in cool light” and the positive endpoint “a potted plant by a window in warm light.” Both are learning targets.
4. After training open **Sampling → Compare weights**, choose the adapter and select **Three-way slider**. Use the neutral prompt and one fixed seed to compare −1, the unmodified base model and +1.

See [Slider LoRA](Slider-LoRA.en.md), [LoKr](LoKr.en.md), [Layer selection](Node-Reference.en.md#layer-selection) and [Rank allocation](Node-Reference.en.md#allocate-rank-by-budget).

## Set training length and learning rate

- **Steps or epochs.** In Training task, choose one unit. A step is an optimizer update. An epoch is a planned pass through the training data. With 24 images, one repeat, one bucket, no validation or flips, a batch of 2 and accumulation of 3, each epoch contains 12 microbatches and 4 updates. Ten epochs give 40 steps. For multiple buckets, tail batches and dynamic batching, use the preflight count.
- **Optimizer.** Optimizer & LR offers AdamW, AdamW 8bit, Lion, Lion 8bit, Muon, Adafactor and Prodigy. Muon has separate precision settings for momentum storage and orthogonalization. Review the multiplier when switching to Prodigy. Warmup can use steps or a ratio.
- **Starting settings.** In **Setup → Auto settings**, choose **By model** or a compatible run using the same folder. Review differences, then choose **Apply selected**. Select batch and duration explicitly if wanted. Only the draft changes. Undo with `Ctrl + Z`.
- **Find the actual values.** In **Preflight → Overview**, check training scope, dataset use and the plan. In **Effective parameters**, search `training.optimizer`, `training.learning_rate` or `lora.rank` to see their values and sources. Template values, overrides and engine defaults may differ.

See [Optimizer & LR](Node-Reference.en.md#optimizer-and-lr), [LR schedule](Node-Reference.en.md#lr-schedule), [Timestep sampling](Node-Reference.en.md#timestep-sampling), [Loss function](Node-Reference.en.md#loss-function) and [Gradient monitor](Node-Reference.en.md#gradient-monitor).

## Try optional training features

- **Multi-image batches**　With MOSS and accelerated CUDA BF16, compare Flash variable-length attention in auto-tuning. Unequal lengths provide padding to skip. Check actual kernel hits, then compare images per second.
- **Limited VRAM**　If checkpointing and activation offload are already enabled, try asynchronous prefetch. Test NF4 base storage separately. Either option can add overhead.
- **MOSS projections and attention**　Run local auto-tuning, then check actual hits and peak memory. See [kernel selection and optional schedules](Node-Reference.en.md#optional-moss-acceleration-and-diagnostics). Two-epoch cycles and two-stage cosine restart are opt-in.
- **Observe MOSS training**　Start with loss by noise band. Set a residual diagnostic interval if needed. Clean-end, FP32 residuals and online rotation start off.
- **Multiple captions per image**　Use Auto-detect for long, medium and short captions in a matching `.txt` or `.json` file. See the [node settings and example](Node-Reference.en.md#optional-moss-acceleration-and-diagnostics).

## Balance speed and VRAM

1. **Choose a policy.** Start with **Smart auto** in Acceleration. It considers the model, GPU, available budget and matching local benchmarks. Choose **Speed first** or **VRAM first** for a specific goal. Precision first, Compatibility first and Custom are also available. VRAM tier supports automatic, 24, 16, 8 and 4 GB, or a manual budget. The 16 GB tier plans for 13 GiB. Actual peaks depend on the data and other applications.
2. **Inspect placement.** With adaptive memory scheduling, leave gradient checkpointing on automatic. Review offloading and recomputation during preflight. Set Blocks to offload to 0 with automatic offloading enabled. Balanced mode may stream all blocks to save VRAM. Speed first tends to transfer fewer blocks. Check GPU wait time in the training log and see [Weight and activation transfer](Node-Reference.en.md#weight-and-activation-transfer). Gradient checkpointing reduces activation memory by repeating computation during backward and may slow training. **Resume checkpoints** are a separate feature for saving training state to disk.
3. **Compare on this device.** With the device idle, choose **Acceleration → Benchmark**. This performs real updates without exporting weights. Keep model, data, training scope and effective batch fixed. Compare throughput and peak VRAM before applying changes. This short measurement excludes loading, encoding, sampling, validation and saving.
4. **Verify execution.** **Candidate kernels** in preflight explains the plan. Check **Training queue → Log** for actual calls and fallback reasons. Performance shows update time, throughput and VRAM scheduling. For zero calls, check file format, tensor dimensions and GPU support.

### Which precision setting matters?

| Goal | Control | Effect |
| --- | --- | --- |
| Choose files to download | Models → Download model | Downloads an offered precision for that model |
| Save a compressed copy | Models → path group → Quantized copy | Preview, then save a separate backbone or text encoder. Requires free disk space and an idle queue and device. Keeps originals. |
| Reduce memory during loading | Acceleration → Base weight storage | Choose FP16, BF16, INT8, FP8 or NVFP4 for floating-point projections. Keep existing encodings. See [Training precision](Node-Reference.en.md#training-precision). |
| Change computation and trainable weight precision | Acceleration, or split Compute & precision and Training precision | Changes training math and memory. Some low-precision files still run BF16 computation. |
| Change adapter export precision | Weight export → Export precision | Affects regular and EMA exports. Full resume state is separate. |

Split kernels when you need a specific comparison. Connect LoRA / LoKr kernels, Low precision, FFN chunks & cache, Attention backend, Norm & position and Weight and activation transfer to Acceleration. Connect Optimizer kernels to Optimizer & LR. Older graphs may keep Fused kernels.

For MOSS-Image Base LoRA, outlier channel splitting requires unrotated INT8 and conflicts with ConvRot. For FP8, W4A8, W6A8 or NVFP4 backbones, review the recommendations for native storage and BF16 acceleration. See [Quantized copies](Node-Reference.en.md#quantized-copies), [Low precision](Node-Reference.en.md#low-precision) and [Low VRAM](Node-Reference.en.md#start-with-limited-vram).

## Schedule exports, checkpoints and sampling

Review the timeline under **Preflight → Overview**. Training length has one unit. Each output can use **Steps**, **Epochs** or **Both**. Multiple triggers for the same event at one step produce one action.

| Training task output | Connect to | Configuration |
| --- | --- | --- |
| Save | Weight export, required | Set the output name, folder, interval and precision. With periodic exports off, a normal finish still exports final weights. |
| Checkpoint | Resume checkpoints, optional | By default follows weight intervals and keeps the final state. Connect to customize intervals, timed saves, automatic retention, disk reserve and final saving. |
| Sample | Image sampling, with Sample prompts | Turn on Enable sampling. Enter prompts, sizes and timing. Set guidance above 1 to use a negative prompt. |

For example, export a LoRA every 100 steps, save a full checkpoint every 500 and generate one image at the end. Set the intervals to 100 and 500 steps, keep the final checkpoint, enable sampling, turn off initial and periodic sampling, and leave only final sampling with one prompt. Check all three rows in preflight.

- **EMA weights.** Set a positive window in Training task or EMA smoothing. Enable **Also export EMA** in Weight export to add a `-ema.safetensors` file to each export. Check the export switch independently of smoothing.
- **Reusable prompts.** In **Prompts → New template**, save positive prompts with their own sizes and a shared negative prompt. In Sample prompts open the library and replace or append. Enabling generation is a separate action.
- **One image now.** Enter a one-off prompt in Training controls, check the count and choose **Sample now**. A blank prompt may use every prompt in the plan. Sampling consumes training time.

## Monitor and control training

In **Training queue → Metrics**, click a reading with a double arrow to switch between current and average speed, elapsed and estimated total time, or current and mean loss. Current speed matches the log in it/s over up to 20 recent updates. Averages cover all updates in this run, starting at the resume point. After training, compare the final readings with their averages or view time spent on updates alone.

Use the name and short ID to select a run in **Training queue**. Submission captures the workflow and parameters. Editing the open tab afterward leaves queued jobs unchanged. The engine still checks referenced files when starting.

| Goal | Action | Effect |
| --- | --- | --- |
| Hold later runs | Pause at the top of the queue | The current run continues. Drag waiting jobs under Queued to reorder. |
| Take a short break | Training controls → Pause training | Keeps the model and VRAM. Choose Resume training to continue. |
| Save while running | Training controls → Save now | Writes weights and a checkpoint at an update boundary. Wait for confirmation. |
| Free the GPU | Training controls → Save & pause | Saves, ends the run and holds the queue. Create a resume draft when ready. |
| Finish at a chosen epoch | Training controls → Stop early | Choose this epoch or another. Cancel before it takes effect. |
| Stop this run only | Stop gracefully | Wait for a safe stop and verification. Pause the queue first to hold later jobs. |
| Keep training with less UI overhead | Minimize the Windows app or use Compact monitor | Keeps the service running. Enable completion notifications under Settings → Resources & service. |

**Closing the Windows desktop window with × or Alt + F4 requests service shutdown.** While jobs are active you can cancel, minimize to the tray or confirm the stop. The engine tries to save progress. A stop before the first update may leave no checkpoint. Review waiting jobs after restarting, then resume the queue manually. Closing a browser tab on Windows or Linux leaves the service running.

### Read the metrics

- **Metrics** shows progress and curves. Click the event track to locate a save, sample, validation or memory adjustment. Jump to its log entry to see what actually happened.
- In **Log**, use **Previous 120** and **Next 120** to move in either direction. Choose **Jump to latest** to follow new entries again.
- **Performance** reports optimizer updates per second (`it/s`). Compare samples per second when batch size changes. Preparation, sampling, validation and saving are timed separately. Improvements in update speed may have a smaller effect on total time.
- **Allocated VRAM** holds live tensors. **Reserved VRAM** includes those allocations and the allocator’s unused blocks. **Do not add the two.** The device meter in the status bar covers the entire GPU, including other applications.
- **History → Compare** shows settings, throughput and VRAM. To judge appearance, compare images under fixed conditions. Training loss alone cannot determine which result you prefer.

## Use and compare weights

Open **Training queue → Outputs → Open folder**. The Windows desktop app requests focus for File Explorer. Choose **Show file** to select a specific weight or checkpoint. Runs sharing a name get separate `name-date-sequence` subfolders. Use the ID, actual location and step to identify an export.

| Run folder item | Purpose |
| --- | --- |
| `exports/*.safetensors` | Adapter weights for inference or initialization. EMA exports are separate. |
| `checkpoints/step_XXXXXXXX/` | Full state including optimizer, random state and data cursor. Keep the whole directory and parent run files. |
| `workflow.lpflow.json` | Canvas workflow as submitted. Open with Import workflow. |
| `config.toml` | Native settings for import or command-line use |
| `resolved.json` and `inputs.json` | Effective parameters, sources, buckets and checksums |
| `events.jsonl` and `result.json` | Events and results. Interrupted runs can lack a final result. |
| `samples/*.png` | Images actually generated during training, if any |

**Use in ComfyUI.** Verify the weights in Outputs and copy the desired `.safetensors` into the matching LoRA folder, such as `ComfyUI/models/loras`. Preserve the original file and name for history. For external weights, use the weight inspection tool in Models to check structure, rank and alpha. Save a converted copy if necessary. Renaming layer keys cannot change the base architecture.

**Compare under fixed conditions.** When the device and queue are idle, open **Sampling → Compare weights**. Choose a registered base model and local adapter files. You can also reuse an available training run. Two files, two strengths, one prompt and a base control give `2 × 2 + 1 = 5` images. Confirm the count before generating. Columns compare strengths and rows compare files or steps. Single-image sampling can use the base alone.

For weights from a run, star a result, open Starred and choose the ComfyUI copy action. Select an authorized LoRA folder. Copying preserves the original weights. Set the strength when loading them. If a name already exists at the destination, choose a different name or folder.

## Resume or start again

| What you have | Choose | What carries over |
| --- | --- | --- |
| Full checkpoint before the target | Outputs → Create resume draft or Resume here | Completed steps, weights, optimizer, random state and data cursor. Keep model, data, architecture and compute mode compatible. |
| Full checkpoint at the target | Extend training in Outputs | Add steps or epochs. The new total changes future schedules and may change LR. |
| Only `.safetensors`, or a new optimizer or LR | Initialize with weights or the Load weights node | Compatible weights, new optimizer, step 0 |
| Just the settings | Snapshot → Copy to new workflow or Reuse settings | Configuration. Check whether the old run included a resume or initialization source. |

After an interruption, check recovery advice and the last log entries. If the latest checkpoint is damaged, look for an earlier verified checkpoint and review repeated steps. Recovery creates a draft first. Review preflight, submit and check queue order before resuming a paused queue.

## Save and reuse settings

| Goal | Action |
| --- | --- |
| Save and reopen | Connected, use `Ctrl + S` to save and `Ctrl + O` to open. Offline saves appear in recent drafts. Save to the library after reconnecting. |
| Rename or copy | Double-click the tab or press `F2`, rename and save. `Ctrl + Shift + S` saves a copy. Right-click a saved tab to locate the local file. |
| Keep a restore point | Right-click a saved tab → Versions → Save version. Compare, restore or branch. Save after restoring to change the file. |
| Reuse selected settings | Open your target workflow, select a source in Training queue → History, then Snapshot → Reuse settings. Review differences. For example, apply just optimizer and warmup while keeping new data and outputs. |
| Reuse a group of nodes | Right-click to save a preset. Shift-drag to select several nodes, then create a subworkflow. Restore external links and paths after inserting it in a new tab. |
| Move settings across devices | Export the workflow and import on the other machine. Match resources and path groups. Review missing links, per-image edits and counts. Check names, prompts and notes before sharing. |
| Mark important runs | Star a job. Enter notes and save with `Ctrl + Enter`. |
| Clean up history | In History or Favorites choose Select, then select all results. Selection includes matching finished runs across pages. Confirm the count. Deleting records, snapshots, logs, curves and notes is permanent. Local outputs and saved workflows stay on disk. |

## Storage and migration

The default workspace is inside the project. Setup also supports separate storage. Before moving anything, save edits, wait for jobs to finish and shut down the service normally.

| Location | What to keep |
| --- | --- |
| `user/` | Resources, history, queue, versions, service settings and logs |
| `workflows/` | Saved `.lpflow.json` files. Settings → Storage can select a different folder. |
| `output/` | Weights, checkpoints, samples, workflows and settings per run. Back up custom output folders too. |
| `models/` and external folders | Downloads and quantized copies. Registered external models, images and captions remain in their original locations. |
| `cache/` | Downloaded components and shared encodings. Preview eligible shared encodings in Settings → Storage before cleanup. |

For an installed Windows copy, move the entire installation including `local/` and the workspace. Keep the custom workspace identity file. After a drive letter changes use **Models → Repair paths** and check datasets and workflows separately. A launcher or workflow alone does not include your environment, models or history.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Existing model reported as incomplete | In Base model choose Check model only. Confirm variant, folder access, tokenizer and configuration files. Repair stale explicit paths first. |
| Preflight still shows an old value | Check training target, source component and Effective parameters. Make sure the view is editable. |
| Old workflow reports a version change | Open the bottom notice and choose Check defaults. Review differences, Update version and save. This updates the draft’s version marker. |
| Connection lost during submission | Check the queue before retrying. Use Retry submission or Retry with the same IDs to avoid duplicates. |
| No samples | Check Enable sampling, prompts, triggers and logs. Gallery and preprocessing previews do not generate samples. |
| Out of VRAM | Identify the stage. Reduce encoding batch size during encoding. Review microbatch, checkpointing and offload during updates. Check image size and decoder device during sampling. Change one variable per trial. |
| History visible but files unavailable | Check whether the original folder moved or files were renamed or removed. Restore the files and refresh Outputs. A snapshot can recover settings, but cannot recreate missing weights. |

## Command line and local agents

- **Scripts.** LP-Trainer can use TOML directly. Use `dataset` for data, `plan` for model sources, `verify` for local components and `check` for settings. `run` starts training. Set `model.offline = true` for strict local use. The command line handles missing files differently from the canvas. See [CLI examples](Trainer.en.md).
- **Local agents.** Choose **Copy for agent** on a model, dataset or workflow. Give the reference and your instructions to a configured local tool. Windows includes `lp-agent.cmd`. MCP is optional. Preview changes and verify the revision before saving. Confirm training separately. See [Agent access](Agent.en.md).
- **More reference.** [Node index](Node-Reference.en.md#node-index) · [Workflow templates](Node-Reference.en.md#choose-a-template) · [Parameter dependencies](Node-Reference.en.md#parameter-dependencies) · [Shortcuts](Node-Reference.en.md#workflows-and-settings) · [Recovery](Node-Reference.en.md#recover-an-interrupted-run)

[Back to quick reference](#quick-reference)
