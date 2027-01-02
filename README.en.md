# ![LP-LatentPilot · Local diffusion model fine-tuning](docs/assets/readme-header.en.svg)

<div align="center">

[简体中文](README.md)　·　**English**

**[Download installers · GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases)**　·　**[Install and update from source](#run-from-source)**

Train **LoRA, DoRA, LoKr, LoHa and BOFT** adapters locally on **MOSS-Image, Anima and Krea 2**.  
Quick setup, the training panel and the node canvas all edit the same workflow.

[Windows](LP-Canvas/docs/Windows.en.md) · [Linux](LP-Canvas/docs/Linux.en.md) · [First run](#first-run) · [User guide](LP-Canvas/docs/User-Guide.en.md) · [Node reference](LP-Canvas/docs/Node-Reference.en.md#node-index) · [Run from source](#run-from-source)

</div>

[![MOSS-Image Base LoRA workflow. The model, data, optimizer and acceleration feed a training task with separate outputs for weights, checkpoints and sampling.](docs/assets/readme/canvas-en.png)](docs/assets/readme/canvas-en.png)

*This 50-epoch example exports weights every 4 epochs and saves a full checkpoint every 5 epochs. Image sampling is connected but switched off. Click any screenshot to enlarge it.*

## First run

Already have models in ComfyUI? Register their paths. Scanning leaves the weights in place, and you can keep ComfyUI closed during training. The installers target a **single NVIDIA CUDA GPU**. Supply your own base model and images.

**v0.6.63** includes installers for Windows and Linux. You can also [download the source ZIP](https://github.com/LinXce/LP-LatentPilot/archive/refs/tags/v0.6.63.zip) or [install with Git](#run-from-source). Both installers fetch training dependencies on first use. Allow 12 GiB plus space for models and outputs.

- **[Windows x64 · Download EXE](https://github.com/LinXce/LP-LatentPilot/releases/download/v0.6.63/LP-LatentPilot-Install.exe)**　Run `LP-LatentPilot-Install.exe` and follow the [setup wizard](LP-Canvas/docs/Windows.en.md). After installation, open `LP-LatentPilot.exe` in the installation folder.
- **[Linux x86_64 · Download RUN](https://github.com/LinXce/LP-LatentPilot/releases/download/v0.6.63/LP-LatentPilot-0.6.63-linux-x86_64.run)**　Follow the [Linux guide](LP-Canvas/docs/Linux.en.md) and run `sh ./LP-LatentPilot-0.6.63-linux-x86_64.run` as a regular user. The default launch command is `~/LP-LatentPilot/LP-LatentPilot`.

**Choose your language**　Select English in the new installer to open the canvas in English on first launch. Older installations and source builds may open in Chinese. Press `Ctrl + ,` and choose **外观 → 界面语言 / Language → English** to switch immediately. The offline handbook has its own language button in the top bar.

1. **Register a model.** In **Models**, import from ComfyUI, scan local folders or add a model manually. Check the variant and components before [downloading missing files or repairing paths](LP-Canvas/docs/User-Guide.en.md#choose-a-base-model).
2. **Add a dataset.** In **Datasets**, choose your image folder. Put `001.png` beside `001.txt` and use **Check images and captions** to verify the pairs. If one description fits every image, choose **Fixed prompt**.
3. **Create a workflow.** Choose **New workflow**, select the matching base model and **Quick trial**, then click **Create & configure**. In **Setup**, select the model, dataset and a separate output folder. The [walkthrough](LP-Canvas/docs/User-Guide.en.md#from-images-to-your-first-weights) uses the output name `sketch-test`.
4. **Review and run.** Click the blue **Preflight** button. Check the image count, 20 updates, VRAM plan and save location. Select **Queue run** when ready. After training, open **Training queue → Outputs → Open folder** and look for `exports/sketch-test.safetensors`.

> **To inspect settings only, choose Preflight.** It leaves downloads and training idle. The green **Check & run** button queues the job on success. A quick trial trains real weights with automatic sampling off by default.

## Interface preview

| [Quick setup](LP-Canvas/docs/Node-Reference.en.md#quick-setup) | [Layer rank budget](LP-Canvas/docs/Node-Reference.en.md#allocate-rank-by-budget) |
| --- | --- |
| [![Quick setup with the local model, image directory, captions and resolution](docs/assets/readme/setup-en.png)](docs/assets/readme/setup-en.png) | [![Preview at 75% of the original parameter budget with layers 10 and 11 locked and later layers favored](docs/assets/readme/rank-en.png)](docs/assets/readme/rank-en.png) |
| Choose a model and dataset, then set one or more resolutions or an MP limit. Open the training panel for more controls. | Set a total parameter budget and preview each layer’s rank. Lock specific layers and redistribute the remaining budget. |
| **[Training plan](LP-Canvas/docs/Node-Reference.en.md#review-the-training-timeline)** | **[Curves and events](LP-Canvas/docs/Node-Reference.en.md#link-events-and-curves)** |
| [![Learning rate warmup, 13 weight exports and 10 full checkpoints on the training timeline](docs/assets/readme/plan-en.png)](docs/assets/readme/plan-en.png) | [![Loss curve with the weight export and checkpoint events selected at step 480](docs/assets/readme/curve-en.png)](docs/assets/readme/curve-en.png) |
| Check warmup and save intervals. In this example both saves fall on epoch 40. | Zoom the step axis and select step 480. Jump to the log entry for either the export or the checkpoint. |

Screenshots use example paths and settings. The timeline and chart show simulated events and loss values for this walkthrough.

## Choose a training method

| Base model | Regular LoRA template | Default optimizer |
| --- | --- | --- |
| [MOSS-Image Base / SFT](LP-Canvas/docs/MOSS.en.md) | Layers 10–41, rank 32, alpha 128 | Muon |
| [Anima Base](LP-Canvas/docs/Anima.en.md) | Attention projections, rank 32, alpha 32 | AdamW |
| [Krea 2 RAW](LP-Canvas/docs/Krea2.en.md) | Attention projections, rank 16, alpha 16 | AdamW |

All four variants support LoRA, [LoKr](LP-Canvas/docs/LoKr.en.md), [LoHa and BOFT](LP-Canvas/docs/Adapters.en.md). LoRA also supports [DoRA](LP-Canvas/docs/Node-Reference.en.md#train-and-export-dora), LoRA+ and [Slider LoRA](LP-Canvas/docs/Slider-LoRA.en.md). To steer one attribute in either direction with the same adapter, train a slider on paired images or describe the two directions in text.

- **Target specific layers.** Select [attention or FFN projections](LP-Canvas/docs/Advanced.en.md) and set a rank and learning rate for each group. Keep recurring combinations as [presets or subworkflows](LP-Canvas/docs/Node-Reference.en.md#presets-and-subworkflows).
- **Balance VRAM and speed.** Choose a VRAM tier and policy under [Acceleration](LP-Canvas/docs/Node-Reference.en.md#acceleration). Preflight shows how many blocks to offload and whether to use gradient checkpointing. Actual peaks depend on the model and batch.
- **Reuse a setup.** [Copy selected settings](LP-Canvas/docs/Node-Reference.en.md#reuse-part-of-a-configuration) from a previous run or let a [local agent](LP-Canvas/docs/Agent.en.md) preview and save edits to workflows, models and datasets. Queued jobs keep the snapshot you submitted.

<details>
<summary>How to choose acceleration settings when VRAM is limited</summary>

1. Start with **Smart auto** in Acceleration. Choose an [automatic budget or a 24, 16, 8 or 4 GB tier](LP-Canvas/docs/Node-Reference.en.md#start-with-limited-vram). The 16 GB tier, for example, plans for 13 GiB to leave some headroom.
2. In Preflight, review block offloading, gradient checkpointing and candidate kernels. **Gradient checkpointing** saves VRAM by repeating computation during backpropagation and can slow training. **Resume checkpoints** save state to disk for a future run.
3. [Benchmark this device](LP-Canvas/docs/Node-Reference.en.md#benchmark-this-device) performs real updates without exporting weights. Keep the model, data and effective batch fixed. Compare samples per second and peak VRAM. After training, check **Kernel usage** in the log to see which kernels ran.

If memory peaks during loading, you can create a [quantized copy](LP-Canvas/docs/Node-Reference.en.md#quantized-copies) of the backbone or text encoder. [Storage, computation and export precision](LP-Canvas/docs/User-Guide.en.md#which-precision-setting-matters) have separate controls.

</details>

## Use the weights or resume training

Each run gets its own output folder, even when you reuse a name. **You can export inference weights and save resumable checkpoints on different schedules.**

- **Generate images.** Copy the chosen `.safetensors` file from `exports/` to `models/loras/` in ComfyUI. Keep the original for verification. EMA export is optional.
- **[Resume training.](LP-Canvas/docs/User-Guide.en.md#resume-or-start-again)** Keep the full state under `checkpoints/` to restore the optimizer and training progress. Initializing from exported weights starts a new run.
- **Reuse settings.** Open `workflow.lpflow.json` to restore the submitted canvas. Use `config.toml` for native settings and `resolved.json` to see the values that took effect.
- **View samples.** Open `samples/` for images generated during training. To [compare strengths](LP-Canvas/docs/Node-Reference.en.md#compare-weights) independently, choose a local model and adapters in Sampling. No training record is required.

**Minimize the Windows desktop app to keep training.** Closing its window requests service shutdown and prompts you when jobs are active. Closing a browser tab leaves the service running. [Queue controls and compact monitoring](LP-Canvas/docs/User-Guide.en.md#monitor-and-control-training)

<details>
<summary>Save workflows, move a workspace and use Windows launch options</summary>

Use `Ctrl + S` to save locally, `Ctrl + O` to reopen and `Ctrl + Shift + S` to save a copy. Right-click a tab to rename it, manage versions or reveal its file. To share a file, choose **Workflow → Export workflow**.

The workspace defaults to the project folder. Named workflows live in `workflows/`, results in `output/`, resource records, drafts and history in `user/`, and model components and encodings in `cache/`. Downloads normally go in `models/`. Change the workflow directory under **Settings → Storage**.

Stop the service before [moving the workspace](LP-Canvas/docs/User-Guide.en.md#storage-and-migration). Keep `local/` and any custom workspace with the Windows installation. Recheck external model and data paths after moving drives. If you used `.lp-trainer` previously, see the [migration notes in Chinese](LP-Trainer/docs/14-安装与迁移.md#portable-home).

| Windows command | Purpose |
| --- | --- |
| `.\LP-LatentPilot.exe --monitor` | Open the native compact monitor. |
| `.\LP-LatentPilot.exe --no-open` | Start or check the local service without opening the UI. |
| `.\LP-LatentPilot.exe --home "D:\LP-Data" --port 7360` | Choose a service folder and port. Each port keeps separate desktop drafts. |
| `.\LP-LatentPilot.exe --gpu-ui` | Enable WebView2 hardware acceleration. The default leaves more VRAM available for training. |

The service defaults to `127.0.0.1:7357`. Launching again reuses a matching service. For startup problems, inspect `startup-*.log` in the service folder or hold Shift while opening the launcher to run checks and repairs.

</details>

## Run from source

On Windows x64 or Linux x86_64, use 64-bit Python 3.12, uv, Node.js 22.18+ and npm. Training needs an NVIDIA driver compatible with CUDA 13.0. On Linux, use `python3.12` in place of `python` if needed.

Cloning with Git enables fast-forward updates. If you [downloaded the source ZIP](https://github.com/LinXce/LP-LatentPilot/archive/refs/tags/v0.6.63.zip), extract it, open the directory containing `tools/source.py` and run only the last two commands. Both methods start the browser interface without installing the EXE or RUN.

```sh
git clone https://github.com/LinXce/LP-LatentPilot.git
cd LP-LatentPilot
python tools/source.py install
python tools/source.py start
```

Setup checks the platform dependency lock, tries mirrors first and verifies training wheels before preparing a project environment. It builds the canvas in a temporary directory and leaves your development `node_modules` alone. Subsequent runs reuse matching builds and dependencies. Closing the browser tab leaves the service running. Use `start --no-open` to skip opening the browser.

### Updates and local edits

| Installation | Update steps |
| --- | --- |
| Git checkout | Run `python tools/source.py check` from the root to fetch and inspect upstream. Exit the trainer and stop the service, then run `python tools/source.py update` and launch with `start` |
| Source ZIP | Extract into a new directory and run `install`. Keep the old directory until you have verified the workspace migration |
| Windows installer | Check for updates in Settings → Updates. In-app updates require an `…-Update.zip` release asset. v0.6.63 provides installers and source only. For an older installed version, select its folder in the new EXE to upgrade |
| Linux installer | Install the new `.run` in a separate folder. Keep the previous installation and workspace |

**Local changes**　Inspect `git status` first. The helper only fast-forwards a clean branch tracking `origin/main`. It stops on staged or unstaged edits, divergence, hidden index entries and collisions with new upstream files. It never runs stash, reset or clean. Keep long-lived customizations on a personal branch, integrate upstream manually and run `install` to rebuild. A manual `git pull` bypasses these checks. [Git can overwrite ignored files by default](https://git-scm.com/docs/git-merge).

The helper leaves `user/`, `workflows/`, `output/`, `cache/` and model directories alone. Save custom `LP-Canvas/dist` edits separately and keep permanent changes in the source. If the dependency check fails, use system Python with `install --renew-env` or `update --renew-env`. Replaced environments and canvas builds go to `local/source-backups/`. Rebuild a custom desktop executable separately.

Run `python tools/source.py download` to download a stable installer only. Specify `--platform windows` or `--platform linux` to override the platform. The command verifies the release asset, writes it to `local/downloads/` by default and never executes the file or replaces different content.

<details>
<summary>Manual Windows development setup and desktop launcher</summary>

For a manual setup in PowerShell 7, follow [Install and check](LP-Canvas/docs/Trainer.en.md#install-and-check) inside `LP-Trainer` to install CUDA 13.0 dependencies and the editable engine. Run these commands from the **project root**. They rebuild `node_modules` and `dist`.

```powershell
uv pip install --python .\LP-Trainer\.venv\Scripts\python.exe -r .\LP-Trainer\requirements-service-win-cu130.txt
npm --prefix .\LP-Canvas ci
npm --prefix .\LP-Canvas run build
.\LP-Trainer\.venv\Scripts\python.exe -B tools\maintain.py check --live
.\LP-Canvas\Start-Canvas.ps1
```

For offline editing, open `LP-Canvas/dist/index.html` after building. Local file access, preflight and training require the engine service. To build the standalone desktop launcher, install MSVC x64 with C++20 and the Windows 11 SDK, then run `python -B tools\launcher\build.py` from the root. The first build fetches the WebView2 SDK. See the [launcher notes in Chinese](CONTRIBUTING.md#launcher).

</details>

## Components and documentation

| Component | Version | Role |
| --- | --- | --- |
| [LP-Canvas](LP-Canvas/README.md) | 0.4.70 | Canvas, Quick setup, training panel and monitor. [57 node types and 251 configurable fields](LP-Canvas/docs/Node-Reference.en.md#node-index). |
| [LP-Trainer](LP-Trainer/README.md) | 0.6.63 | Local engine, [CLI](LP-Canvas/docs/Trainer.en.md) and API. Can train directly from a TOML file. |

Engine **v0.6.63** · Local API v1 · Workflow format 1 · Configuration format 1. Installed versions may differ. Click the connection status in the bottom bar to check yours.

- **Help**　[Troubleshooting](LP-Canvas/docs/User-Guide.en.md#troubleshooting) · [Recover an interrupted run](LP-Canvas/docs/Node-Reference.en.md#recover-an-interrupted-run) · [Training performance](LP-Canvas/docs/Node-Reference.en.md#training-performance)
- **Model guides in Chinese**　[MOSS](LP-Trainer/docs/05-MOSS训练指南.md) · [Anima](LP-Trainer/docs/17-Anima.md) · [Krea 2](LP-Trainer/docs/18-Krea2.md)
- **Development in Chinese**　[Contributing](CONTRIBUTING.md) · [Architecture](LP-Trainer/docs/10-双项目架构.md) · [Local API](LP-Trainer/docs/12-本地服务与任务协议.md) · [Canvas changes](LP-Canvas/CHANGELOG.md) · [Engine changes](LP-Trainer/CHANGELOG.md)

Original code and documentation use the [MIT license](LICENSE). Models, data and third-party materials have their own terms. See the [canvas notices](LP-Canvas/THIRD_PARTY.md) and [engine and model sources](LP-Trainer/THIRD_PARTY.md). Permission to redistribute the [idle sidebar illustration](LP-Canvas/THIRD_PARTY.md#界面插图) remains unconfirmed.
