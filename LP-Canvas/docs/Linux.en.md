# LP-LatentPilot · Install on Linux

[简体中文](../../docs/Linux安装.md) · [User guide](User-Guide.en.md) · [Node reference](Node-Reference.en.md)

Look for `LP-LatentPilot-…-linux-x86_64.run` under Assets on [GitHub Releases](https://github.com/LinXce/LP-LatentPilot/releases). If it is unavailable, see [source installation](https://github.com/LinXce/LP-LatentPilot/blob/main/README.en.md#run-from-source). Install upgrades in a new directory. Keep the previous installation and workspace. The Git updater is for source checkouts only.

For Linux x86_64 with an NVIDIA GPU. The installer includes LP-Canvas, LP-Trainer and a private Python 3.12. It installs the CUDA 13.0 environment. Supply your own base models, data and workflows.

## Requirements

- Use glibc 2.28 or later, libstdc++, common GNU tools, tar, gzip and system CA certificates. Standard Ubuntu 22.04 or 24.04 desktop and server installations are suitable. There are no ARM, Alpine or AMD ROCm packages.
- Run `nvidia-smi` to check GPU visibility. The packaged runtime expects an R580 or later driver and a GPU supported by its PyTorch build. See the [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) and [PyTorch build list](https://pytorch.org/get-started/previous-versions/).
- The reference download is approximately 2.65 GiB. Allow at least 12 GiB on the installation disk, plus models, cache and outputs. The temporary directory needs execution permission and roughly 400 MiB of free space.
- Use your regular training account. No sudo, system Python, Node.js or global pip is required. The installer leaves the system driver and CUDA installation alone.

## Install and launch

Use the file names supplied with your build. The example uses 0.6.63. Verify the checksum first if available. Obtain both files from a trusted source.

```sh
sha256sum -c LP-LatentPilot-0.6.63-linux-x86_64.run.sha256
sh ./LP-LatentPilot-0.6.63-linux-x86_64.run
~/LP-LatentPilot/LP-LatentPilot
```

The bilingual installer follows your system locale. Use `--lang en` or `--lang zh-CN` to set the installation language and the initial canvas language. A saved browser preference takes priority. Online setup estimates the remaining download from the local cache and checks each pinned SHA-256 value again before installing.

The default is `~/LP-LatentPilot`. For another disk, use `--prefix "/mnt/ssd/LP-LatentPilot"` with a new or empty folder. Existing nonempty directories remain intact. The installer checks the driver and verifies the runtime before placing the project in the target directory.

On a desktop, the installer adds an application menu entry for the current user. Chromium or Chrome opens an app window with GPU acceleration disabled by default. The system browser is a fallback. You can also visit `http://127.0.0.1:7357/`. Folder pickers prefer Zenity or use Tk under X11 or XWayland. Revealing a file needs FileManager1 and gdbus.

Import ComfyUI models, scan folders or add a base model manually. Create a dataset. Open the quick trial for your base model and run Preflight. See the [node reference](Node-Reference.en.md).

### Installation options

| Option | Effect |
| --- | --- |
| `--help` | Show installation options. |
| `--lang en` or `--lang zh-CN` | Select the language for setup and first launch. Also works with `--verify` or `--help`. |
| `--verify` | Verify embedded SHA-256 values without installing or downloading. Use the separate checksum for the whole installer. |
| `--official` | Skip mirrors and use PyTorch and PyPI directly. The default tries mirrors first. |
| `--wheel-dir /mnt/wheels` | Only use pinned files in this folder. Missing files, size or hash mismatches stop installation. The directory is read-only. |
| `--prepare` | Prepare the same CUDA environment before attaching the GPU. Run `--diagnose` once attached. |
| `--no-desktop` | Skip the application menu entry. |
| `--start` | Launch after installation. |

Repeat the command to resume interrupted downloads. The sibling folder `.lp-latentpilot-cu130` holds locks and downloads. Verified downloads are removed after success. Only manifest entries with matching digests are accepted.

If `/tmp` disallows execution, create a private executable directory with `mkdir -p "$HOME/.cache/lp-tmp"` and run `TMPDIR="$HOME/.cache/lp-tmp" sh ./LP-LatentPilot-0.6.63-linux-x86_64.run`. For a proxy, set `https_proxy` in the installer shell and include `127.0.0.1,localhost` in `no_proxy`. Check the system clock and CA certificates on TLS errors. HTTPS verification stays enabled.

## Run and stop

Run these commands from the installation directory.

| Command | Effect |
| --- | --- |
| `./LP-LatentPilot` | Start or connect to this project's service and open the canvas. |
| `./LP-LatentPilot --no-open` | Run the local service without opening a window. |
| `./LP-LatentPilot --monitor` | Open the lightweight monitor. |
| `./LP-LatentPilot --status` | Check service identity and status. |
| `./LP-LatentPilot --diagnose` | Check packages, driver visibility and GPU details. |
| `./LP-LatentPilot --stop` | Stop this project’s idle service. Training, queued jobs, quantization, benchmarking and sampling block this command. For an intentional interruption, confirm service exit in the canvas. |
| `./LP-LatentPilot --shortcut` | Rebuild the application entry after moving folders. |

Closing the Linux canvas leaves the service and training running. Supply the same custom `--port` and `--home` for status and stop operations. The server listens on loopback by default. Storage uses project folders or specified local paths. Stop the service before moving, retain permissions and symlinks, then check absolute resource paths.

### Headless server

Grant only the existing directories needed for training. The directory options are repeatable.

```sh
~/LP-LatentPilot/LP-LatentPilot --serve --no-picker --models /mnt/models --data /mnt/datasets
```

In another terminal on your own computer, replace `user@server` with your SSH account and host.

```sh
ssh -N -L 127.0.0.1:7357:127.0.0.1:7357 user@server
```

Open `http://127.0.0.1:7357/` locally. Keep the service and tunnel running. Use tmux on the server if needed across sessions. Keep the training API private.

## Runtime sources

CPython comes from [Python Build Standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215). See `tools/linux/THIRD_PARTY.txt` for the runtime notice, `tools/linux/wheels.json` for pinned dependencies and hashes, and the third-party notices in both component directories. Linux and Windows packages are separate. Windows update ZIPs are incompatible with Linux.
