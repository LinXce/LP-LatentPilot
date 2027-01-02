# LP-LatentPilot · Install and update on Windows

[简体中文](../../docs/Windows安装.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

Look for `LP-LatentPilot-Install.exe` under Assets on [GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases). If it is unavailable, see [source installation](https://github.com/LinXce/LP-LatentPilot/blob/main/README.en.md#run-from-source). Use separate directories for the installer and a source checkout.

This release includes LP-Trainer 0.6.63 and LP-Canvas 0.4.70, Windows revision r3. The wizard estimates download size based on your cache. Check the running version in the bottom bar. Models, datasets, workflows and training history stay separate.

| File | When to use it |
| --- | --- |
| `LP-LatentPilot-Install.exe` | Install for the first time or upgrade an installed version. Keep the installation separate from source checkouts. |
| Installed `LP-LatentPilot.exe` | Double-click to start. Hold Shift while opening it for setup and repair. Keep its folder together. |
| `LP-LatentPilot-…-r…-Update.zip` | For releases with an update asset. v0.6.63 has no update ZIP. To upgrade an installed version, run the EXE and select the existing folder containing `suite.json`. |
| Older `…-Windows-x64.zip` | A complete offline distribution. Keep the original ZIP intact to reuse it. |

Download from the project’s [GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases). In PowerShell, run `Get-FileHash -Algorithm SHA256 .\LP-LatentPilot-Install.exe` and compare the result with the matching `.sha256` file. Do not run the installer if the hashes differ.

## First installation

**Language**　The bilingual installer follows the Windows display language. Select **English** or **简体中文** in the top right, or pass `--lang en` or `--lang zh-CN`. Switching keeps your folder, source and selected models. Setup stores the initial preference in `local/setup-language.json`. A saved editor preference takes priority in the canvas and monitor. With older installers, press `Ctrl + ,` in the app and choose **外观 → 界面语言 / Language → English**.

1. Run the installer. Select a dedicated, writable empty directory such as `D:\LP-LatentPilot`. Click **Check folder**, review the location and click **Install and continue**. Allow at least 12 GiB plus space for models, caches, results and any previous runtime backup.
2. Choose a dependency source. Online installation needs about 1.88 GiB for the example build. You can pause and resume by reopening the installed launcher. Offline installation imports compatible dependencies from an existing full Windows ZIP. An offline failure does not start an online download.
3. The installer includes private Python 3.12 and a prebuilt canvas. It stages and verifies files and checks the engine and service. You do not need system Python, Node.js or PATH changes. The desktop uses WebView2 Runtime. The example PyTorch 2.13.0+cu130 build needs a compatible NVIDIA GPU and driver.
4. Leave storage blank to keep `user`, `workflows`, `output` and `cache` under the project. Alternatively, choose a dedicated empty external folder for the first setup. Existing workspaces are retained.
5. Model setup is optional. Select the outer ComfyUI distribution or its root to include tokenizers. Selecting only `models` excludes sibling tokenizer directories. For Krea 2 you can also select Qwen3-VL-4B-Instruct. Scanning neither downloads nor copies weights. Choose only the models you want to register. Access is granted per selected folder. Matching configurations are reused. The same name with a different configuration creates a separate entry.
6. Open the matching starter workflow, bind model and dataset, review export location and run **Preflight**. Setup checks paths, configuration and weight headers. Training preflight checks file contents as well. If multiple variants share a weight file, confirm the actual variant.

Use [Models](Node-Reference.en.md#models) to import external ComfyUI paths, scan several folders or download missing components. Check precision, remaining bytes and available space. The default download location is `models/`. Repair paths after moving a disk.

Online setup uses pinned files, 52 in the reference distribution. It estimates the remaining download from complete and partial files. Even when the estimate is 0 MiB, setup checks the files and may need to download damaged ones again.

Setup tries mirrors first. To skip them, select **Use official sources only** or add `--official` to the installer’s `--deploy PATH --online` command. Setup downloads up to three small files at once. If a resumed download from the official source fails verification, setup retries once from byte zero. pip checks the local SHA-256 values again before installation. After activation, setup clears the files it used and leaves changed or unrelated files in place.

Move the entire installation, including `local/installer`, `local/runtime` and workspace pointers. The standalone installer and original offline ZIP can be stored separately after installation.

## Update inside the trainer

These steps apply to releases containing an update ZIP. GitHub’s automatic source archives are only for installing from source.

Release notes follow the interface language when both versions are supplied. If the package includes only one translation, the app shows that text.

1. Press `Ctrl + ,` and open **Updates**. **Check GitHub for updates** queries the latest stable release. Review the revision and size, then choose **Download and prepare update**. The trainer fetches the files, shows progress and checks the size, SHA-256 and package manifest. Opening the app or settings never triggers a remote update check.
2. Check the current version, target revision, notes and size. Package revisions such as `r1` and `r2` are independent of the engine and canvas versions. The updater rejects older or identical revisions.
3. Online updates are staged automatically when the environment is compatible. For a trusted local `…-Update.zip`, use **Select update ZIP** and **Prepare update**. If the dependencies have changed, review the notice before choosing **Download & prepare environment**. Otherwise the trainer reuses the existing runtime. You may install the staged files later.
4. Finish all active and queued work. Choose **Install & restart**, then **Confirm restart**. The app saves drafts, checks the queue again, exits the service cleanly, replaces managed files and reopens the same workspace. A paused queue can still contain pending jobs. Updates never request a training stop on their own.
5. Verify the revision. Previous changed files are under `local/update-backup-…`. Failed installs try to restore the prior version. After interruption reopen the launcher, or use the installer against the original root if the launcher is unavailable. Back up local modifications first. Modified or conflicting unmanaged files can block replacement.

If an old version only offers **Select update ZIP**, get the application ZIP from Releases manually. If it lacks the update page, exit the app and service normally. Select the original installation containing `suite.json` in the lightweight installer, verify the version and update. Compatible environments are reused. The updater excludes source checkouts and unrelated nonempty folders. Application updates require an installed desktop distribution.

## Use a complete offline distribution

Extract a full Windows ZIP to a new writable directory. Open the launcher and choose the bundled offline dependencies. After installation follow the older-distribution upgrade procedure above for in-app updates.

## Check and repair

- Click the connection status to inspect environment versions. Regular checks do not train. CUDA checks and full file verification require explicit actions.
- Exit the trainer first. Hold Shift when opening the launcher or run `.\LP-LatentPilot.exe --setup`. Wait for any services or CLI tasks sharing the environment. Reinstallation keeps the prior runtime in `local/runtime-backup-…` and leaves `LP-Trainer/.venv` alone.
- Export diagnostics to a new JSON file. The summary excludes model paths, prompts, logs, user directories and training data.
- When moving, copy the installation with `local` and the workspace. Rebind external paths if needed. If a custom storage drive changes, use Shift during launch and choose the folder containing the original `.latentpilot-home.json`. Retain that identifier and `local/workspace.json`. The launcher avoids creating an empty workspace for an invalid path.
- Reopen the installer to resume an interrupted first setup. After successful installation a regular double-click opens the desktop.

## Command line

`--deploy` alone places the application. Add `--online` to fetch dependencies, or `--offline-zip` with an absolute path to the full ZIP.

```powershell
$installer = Start-Process -FilePath .\LP-LatentPilot-Install.exe -ArgumentList '--deploy "D:\LP-LatentPilot" --online' -WindowStyle Hidden -Wait -PassThru
$installer.ExitCode
```

Run these checks from the installation root. The environment will report as unprepared before the first installation.

```powershell
$bootstrap = '.\local\installer\python\python.exe'
& $bootstrap -I -B -X utf8 tools/setup.py --check
& $bootstrap -I -B -X utf8 tools/setup.py --check --files --cuda
& .\local\runtime\python.exe -I -B -X utf8 -m lp_trainer doctor
```

For `--check --report` use an absolute path to a new JSON file. Explicit installation uses `--install --source online` or `--install --source offline` for a complete offline bundle. Stop the service first. Before the first service run, `--storage` selects an empty workspace. A service-level `--home` overrides storage for that process.

The hashes in `suite.json` cover the application and bootstrap files. Run only complete files from trusted builds.
