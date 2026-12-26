# Building Jasna for Windows

How to set up Jasna on Windows and run it **from source**.

> **Branch and base.** This guide covers `0.13.2+modi` (upstream `187a28a1` = the v0.13.2 tag). The GPU stack follows upstream's pins (the versions are in [Section 5.3](#53-install-jasna-itself)). What this branch changes on top of upstream, and why, is in [changes_vs_upstream.md](changes_vs_upstream.md).
>
> **Verification.** `0.13.2+modi` is verified on Windows 11 (RTX 5060 Ti, driver 621.40, 2026-12-20, updating from `0.13.1+modi`) and on Linux (2026-12-20). The steps for a fresh workspace (S2 to S8) and Section 5.4 were last run on Windows for `0.13.0+modi` (2026-12-06, RTX 5080). What was run, and the record of the earlier bases, are in [Appendix B](#appendix-b-history-of-this-setup).
>
> **Updating from `0.13.1+modi`?** [Section 9](#9-updating-from-0131modi) is all you need to read.
>
> **VALI is required.** You build Kruk2's VALI fork (`python_vali` 4.8.8) yourself and install it (Section 5.2). 4.8.8 is not on PyPI, and jasna's VALI decoder uses an API only the fork has. This makes the VS Build Tools and the CUDA Toolkit prerequisites.
>
> **Packaging.** This fork runs from source. An experimental Nuitka script (`scripts\build_nuitka.py`) can build a standalone distribution from this guide's venv ([frozen_build.md](frozen_build.md), Section 8). The released LTX weights (they are encrypted) and the supporter models (UNet 4x, SD 1.5) work only in upstream's official release. Plaintext safetensors LTX weights (the [kukkiri weights](ltx_kukkiri.md), a [model you train yourself](ltx_lora_training.md)) run when this fork is run from source (not in a frozen build).

---

## 0. How to use this guide

The guide follows these conventions, so that a person can read it top to bottom and an AI agent can be given the steps to run and check one by one.

- **There are eight steps, S1 to S8**, run in the order of the table below. Each step is a pair of commands and an acceptance check. Do not go on to the next step until the check's commands print what is expected. When a step fails, look up the matching item (T1 to T16) under [Troubleshooting](#troubleshooting).
- **Every code block runs on its own** (PowerShell 7 or newer). Each block starts by setting `$Workspace` again (`C:\jasna-dev` when the environment variable `WORKSPACE` is not set) and by a `Set-Location`. The venv is never activated: the blocks name `.venv\Scripts\python.exe` and call `uv pip --python`. No block relies on the session state a block before it left behind.
- **There are only two variables**: the environment variables `WORKSPACE` (the work root, default `C:\jasna-dev`; keep it a short ASCII path) and `CUDA_PATH` (where the CUDA Toolkit is; its installer sets it).
- **Steps can be run again** (a step that is already done changes nothing). Exceptions are noted in the table.
- **At the end `scripts\check_setup.py` checks the whole setup** (S7): the dependency pins, the VALI fork's API, the GPU and its driver, ffprobe and the model files, in one run. For every failed check it names the section that fixes it, and it exits with code 1 when a check failed. After any repair, running it again is enough.

| Step | What | Kind | Time | Acceptance check |
|---|---|---|---|---|
| S1 | Prerequisites ([Section 1](#1-prerequisites)) | **manual** (installers, administrator rights) | 20 to 40 min | `ffprobe -version` is 8.x, `nvcc --version` is 13.x |
| S2 | Clone the repository ([Section 2](#2-clone-the-repository)) | automatic | 1 min | `git branch --show-current` prints `modi` |
| S3 | Python 3.13 venv ([Section 3](#3-create-the-python-virtual-environment)) | automatic | 1 min | `.venv\Scripts\python.exe --version` is 3.13.x |
| S4 | Build the VALI fork wheel ([5.1](#51-install-the-build-packages), [5.2](#52-build-the-vali-fork-wheel)) | automatic (needs network) | 5 to 15 min | `vali\dist\python_vali-4.8.8-*.whl` exists |
| S5 | Install jasna ([5.3](#53-install-jasna-itself)) | automatic (downloads about 6 GB) | 5 to 15 min | `.venv\Scripts\python.exe -m jasna --version` prints `0.13.2+modi` |
| S6 | Place the model weights ([Section 6](#6-place-the-model-weights-and-assets)) | **manual** (taken from upstream's release) | 5 min | the two required files are in `model_weights\` |
| S7 | Check the whole setup ([7.1](#71-checking-the-whole-setup)) | automatic | 10 s | `check_setup.py` exits with code 0 |
| S8 | Smoke run ([7.2](#72-smoke-run)) | automatic (uses the GPU) | 15 to 60 min the first time, under 1 min after that | the output has 300 frames |

The table holds the required steps. If you use LTX ([Section 6.4](#64-optional-kukkiris-ltx-weights)), also run [Section 6.5](#65-optional-build-the-native-ltx-block-ahead-of-time) (prebuilding the native block; automatic, one to two minutes) after S8 passes. Without it LTX runs the slower torch.compile path.

Notes for handing the guide to an AI agent:

- **S1 and S6 are manual.** S1 includes installers and steps that need administrator rights (VS Build Tools, CUDA Toolkit, NVIDIA driver, unpacking ffmpeg and the junction). The models of S6 come from upstream's release package; no command of this guide fetches them.
- **The first run of S8 compiles TensorRT engines for 15 to 60 minutes.** A log that stands still for minutes is not a fault. Use a timeout of 90 minutes or more.
- **Never run two GPU steps at once** (part of S7, and S8).
- **A person judges whether the output video is restored correctly.** The checks of this guide end at frame counts and exit codes.
- Where the console code page is cp932, setting `$env:PYTHONUTF8 = "1"` is the safe choice for anything that reads a subprocess's output.
- Add the optional features (Sections 6.1 to 6.5) after S1 to S8 pass.
- Sample skills that make an agent run this guide are in `scripts\agent_skills\` ([README](../../scripts/agent_skills/README.md)). They say how to run the guide's blocks from an agent shell, where to ask a person first and what to report.

---

## 1. Prerequisites

| Kind | Requirement | winget ID / source | Notes |
|---|---|---|---|
| OS | Windows 10/11 x64 | n/a | PowerShell 7 or newer |
| Git | Git for Windows | `Git.Git` | To fetch the repositories |
| uv | latest | `astral-sh.uv` | Includes automatic Python management |
| Python | 3.13 | n/a (managed by uv) | `requires-python` is `>=3.12`, but this guide is verified with 3.13 only (3.14 is untested with the cu130 GPU stack) |
| NVIDIA driver | **610+** | NVIDIA's site or the NVIDIA App | The startup check requires 610 or newer on Windows. The GPU needs compute capability 7.5+ |
| ffmpeg / ffprobe | **v8** shared build | `ffmpeg-n8.1-latest-win64-gpl-shared-*.zip` from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) | The runtime CLI (the startup check requires major version 8 of `ffprobe`) and the `include\` / `lib\` / `bin\` of the VALI build |
| VS Build Tools | 2022 (Desktop development with C++) | `Microsoft.VisualStudio.2022.BuildTools` | For building the VALI fork wheel (Section 5.2). Also used by the Nuitka bundle ([frozen_build.md](frozen_build.md)) |
| CUDA Toolkit | 13.x (verified with 13.2) | NVIDIA's installer | For `nvcc` in the VALI build. Not used at runtime |

The only thing compiled is the VALI fork wheel (Section 5.2). The torch / tensorrt wheels bundle the CUDA runtime, and PyAV installs as a wheel too.

### 1.1 Installing

**S1 (manual).** Four things to do.

1. Install Git, uv and the VS Build Tools with winget.

   ```powershell
   winget install --id Git.Git       -e --source winget
   winget install --id astral-sh.uv  -e --source winget
   winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --silent `
     --override "--wait --quiet --add ProductLang En-us --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```

2. Install the NVIDIA driver (610 or newer) and the CUDA Toolkit 13.x with NVIDIA's installers (CUDA's default location is `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v<version>`; the installer sets the environment variable `CUDA_PATH`).
3. Download `ffmpeg-n8.1-latest-win64-gpl-shared-*.zip` from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) and unpack it to `<work root>\ffmpeg-n8.1-shared` (so that `bin\`, `include\` and `lib\` sit directly under it). The release page lists `n9.1` and `master` builds as well; take the one with **`n8.1`** in its name. Add `bin\` to the user environment variable `Path`.
4. In a PowerShell with administrator rights, create a junction to the unpacked folder. vali's CMake hardcodes `FFMPEG_ROOT` to `C:\Program Files\ffmpeg8` (`src\CMakeLists.txt`).

   ```powershell
   $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
   if (-not (Test-Path "C:\Program Files\ffmpeg8")) {
     New-Item -ItemType Junction -Path "C:\Program Files\ffmpeg8" -Target "$Workspace\ffmpeg-n8.1-shared"
   }
   ```

**Acceptance check** (open a new PowerShell for it; changes to environment variables take effect in new sessions):

```powershell
git --version
uv --version
ffprobe -version | Select-Object -First 1                 # -> ffprobe version n8.1...
& "$env:CUDA_PATH\bin\nvcc.exe" --version | Select-String release    # -> release 13.x
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader     # -> driver 610 or newer
Test-Path "C:\Program Files\ffmpeg8\include\libavcodec\avcodec.h"    # -> True
Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"   # -> True
```

> For the CLI alone (`ffmpeg.exe` / `ffprobe.exe`), gyan.dev's release-full build would do as well (it is what the startup check's error message points to). The BtbN shared build is used because one unpacked folder then serves both the runtime CLI and the VALI build (`include\`, `lib\`, and the DLLs of `bin\` that go into the wheel).

---

## 2. Clone the repository

**S2.** This clones `jasna`. The VALI fork is cloned in Section 5.2.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
New-Item -ItemType Directory -Force $Workspace | Out-Null; Set-Location $Workspace
if (-not (Test-Path jasna\.git)) { git clone -b modi https://github.com/sh202603/jasna.git }
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
git -C "$Workspace\jasna" branch --show-current                             # -> modi
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> Keep the workspace path short and ASCII. Building in a deep folder (a vali checkout of about 150 characters) makes MSBuild fail with `error FTK1011` (T8). With a non-ASCII character in the install path jasna refuses to start.

---

## 3. Create the Python virtual environment

**S3.** Create `.venv` inside the `jasna` repository. uv's managed Python is fine (uv fetches it when it is not installed).

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
if (-not (Test-Path .venv\Scripts\python.exe)) { uv venv --python 3.13 .venv }
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
& "$Workspace\jasna\.venv\Scripts\python.exe" --version       # -> Python 3.13.x
```

> Do not use `uv run` (it can rebuild the venv).

---

## 4. PyAV

Nothing to build. `pyproject.toml` pins `av==18.1.1`, which the install of Section 5.3 takes from PyPI. That wheel bundles an FFmpeg 8 built with recent enough nv-codec-headers and has nothing to do with the BtbN build on PATH. The self-build steps from the time before `av` was published are kept in [Appendix B.1](#b1-interim-pyav-wheel-build-2026-07-to-2026-08).

---

## 5. Install jasna

The `[nvidia]` extra pins `python_vali==4.8.8`, and 4.8.8 is not on PyPI. So you first build a wheel from Kruk2's fork ([codeberg.org/Kruk2/vali](https://codeberg.org/Kruk2/vali)) and hand it to the jasna install with `--find-links`. The order is 5.1, 5.2, 5.3, 5.4.

### 5.1 Install the build packages

**First half of S4.**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe cmake ninja scikit-build "setuptools<81"
```

A venv made by `uv venv` has no setuptools. vali's `setup.py` imports `pkg_resources`, so pin `setuptools<81`, which still has it (verified with 80.10.2).

### 5.2 Build the VALI fork wheel

**Second half of S4.** Native decoding tries the VALI NVDEC decoder first and escalates to PyAV when it cannot be used (environment variable `JASNA_DECODE_BACKEND` = `auto` / `vali` / `pyav-hw` / `pyav-sw`, default `auto`). jasna's VALI decoder uses `DecodeSingleSurfaceAsyncDetailed`, an API only the fork has.

The build runs `setup.py bdist_wheel` in a cmd session that has the MSVC and CUDA environment variables. The block below writes a bat file for that and runs it.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location $Workspace
if (-not (Test-Path vali\.git)) { git clone https://codeberg.org/Kruk2/vali.git }
Set-Location vali
git fetch --quiet origin; git checkout fc39271      # = the 4.8.8 pin
git submodule update --init --recursive
if (-not (Get-ChildItem dist\python_vali-4.8.8-cp313-*.whl -ErrorAction SilentlyContinue)) {
  if (Test-Path _skbuild) { Remove-Item -Recurse -Force _skbuild }
  $CudaPath = $env:CUDA_PATH     # e.g. C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2
  @"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CL=/utf-8"
set "CUDA_PATH=$CudaPath"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cd /d "$Workspace\vali"
"$Workspace\jasna\.venv\Scripts\python.exe" setup.py bdist_wheel
"@ | Set-Content -Encoding ascii "$Workspace\build_vali.bat"
  cmd /c "$Workspace\build_vali.bat"
}
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Get-ChildItem "$Workspace\vali\dist\python_vali-4.8.8-cp313-*.whl"     # -> one wheel
```

- If `CUDA_PATH` is empty, write the CUDA Toolkit's location straight into the `$CudaPath` line (the folder under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\`).
- The first part of the log shows `Trying 'Ninja (Visual Studio 18 2026 x64 v145)' generator - failure`, `error MSB8020` and `Configuring incomplete, errors occurred!` several times. scikit-build is only trying the generators it knows in turn; all is well if a wheel is in `dist\` at the end.
- CMake downloads pybind11 during the build, so it needs a network connection.
- Unlike on Linux, the Windows wheel bundles the FFmpeg DLLs inside `python_vali\`. delvewheel is not needed.
- An existing wheel is not rebuilt. To rebuild, delete the wheel in `dist\` first.

### 5.3 Install jasna itself

**S5.** The GPU stack of the `nvidia` extra is `torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` / `tensorrt==10.16.1.11` / `torch-tensorrt==2.12.0` / `nvidia-vfx==0.2.0.0` / `comfy-kitchen==0.2.38` / `triton-windows==3.7.1.post27` / `python_vali==4.8.8`. Some of it is not on the default PyPI, so the command names the place of the Section 5.2 wheel and the PyTorch cu130 index.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -m jasna --version                 # -> 0.13.2+modi
.\.venv\Scripts\python.exe -c "import python_vali as v; print(hasattr(v.PyDecoder, 'DecodeSingleSurfaceAsyncDetailed'))"   # -> True
```

Why each flag is there:

- `--find-links "$Workspace\vali\dist"`: where the `python_vali-4.8.8` wheel of Section 5.2 is. Without it `python_vali==4.8.8` cannot be resolved and the install fails (T6).
- `--extra-index-url https://download.pytorch.org/whl/cu130`: where the `torch+cu130` / `torch-tensorrt+cu130` wheels are (T9).
- `--index-strategy unsafe-best-match`: lets `torch-tensorrt==2.12.0` be met by the index's local-version release `2.12.0+cu130` (T10).
- `--prerelease=allow`: a transitive dependency (`nvidia-cuda-runtime-cu13`) is a prerelease.
- Without `[nvidia]` torch is not installed and jasna does not start. `[dev]` installs `nuitka`, `pytest`, `pytest-cov`, `scikit-build`, `cmake` and `ninja`.

If the VALI check prints `False`, a wheel that is not the fork's is installed. Reinstall the Section 5.2 wheel:

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe --force-reinstall --no-deps (Get-Item "$Workspace\vali\dist\python_vali-4.8.8-*.whl")
```

The PyPI entry of `nvidia-vfx` 0.2.0.0 is a shell that fetches the real wheel (436 MB for Windows x64) from `pypi.nvidia.com` during the install, so no extra index is needed.

### 5.4 Optional: reading a BasicVSR++ checkpoint saved by the trainer (mmengine)

**Normally there is nothing to do.** Upstream dropped mmengine from the dependencies in v0.13.1 and deleted the mmengine patch it bundled. The BasicVSR++ weights upstream distributes (Section 6) hold tensors only and load without mmengine.

mmengine is needed only when you pass a checkpoint saved by Lada's trainer (the original Lada releases, a model you trained yourself) as it is: either you pass it to `--restoration-model-path`, or the default file you placed in `model_weights/` is the 287 MB full file. Such a file holds objects of the training log, and loading it uses mmengine's classes. Without mmengine, jasna stops with an error that shows the install command. `check_setup.py` of Section 7.1 tells which format the default file has, in its `restoration model` line.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe mmengine==0.10.7
```

**Pass when:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -c "import mmengine.logging; print(mmengine.__version__)"   # -> 0.10.7
```

> No patch is needed. The (patched) mmengine in a venv of `0.13.0+modi` or older can stay as it is. If you would rather not install it, convert the checkpoint to a file that holds tensors only ([Appendix A of models.md](models.md)).

### 5.5 YOLO detection models need no extra package

For the YOLO detection models (`lada-yolo-*`, `zelefans-vr-yolo-v2`), ultralytics (a regular dependency) exports ONNX before the TensorRT engine is built. No extra package is needed. The RF-DETR models are prebuilt `.onnx` files that TensorRT parses directly.

---

## 6. Place the model weights and assets

**S6 (manual).** Put the following files into `<work root>\jasna\model_weights\` (take them from upstream's release package).

| File | Required | Use |
|---|---|---|
| `lada_mosaic_restoration_model_generic_v1.2.pth` | **required** | BasicVSR++ restoration model (the 78 MB regular file. The 287 MB full file of the same name is in the format the trainer saves and needs mmengine to load, Section 5.4. The difference is in [Appendix A of models.md](models.md#appendix-a-converting-a-restoration-model-that-weights_onlytrue-cannot-load)) |
| `rfdetr-v6.onnx` | **required** | The default detection model |
| `rfdetr-v6-large.onnx`, `rfdetr-vr-v1.onnx` | optional | Detection models for 4K and for VR180 |
| `lada_mosaic_detection_model_v4_fast.pt` | optional | YOLO detection model |
| `lada_vr_mosaic_detection_model_v2_accurate.pt` | optional | YOLO detection model for VR180 (`zelefans-vr-yolo-v2`) |

Detection models are discovered from the files present in `model_weights\`, so everything else works without the optional files. Run from source, Jasna resolves `model_weights\` by itself (Appendix A.1). To keep the files elsewhere, point the environment variable `JASNA_MODEL_WEIGHTS_DIR` at that folder. The two test clips ship with the repository (`assets\test_clip1_1080p.mp4`, `test_clip1_2160p.mp4`).

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
Get-Item model_weights\lada_mosaic_restoration_model_generic_v1.2.pth, model_weights\rfdetr-v6.onnx, assets\test_clip1_1080p.mp4
```

Sections 6.1 to 6.5 below are optional features. Add them after S1 to S8 pass.

### 6.1 Optional: RIFE frame interpolation model (for `--frame-generation`)

Needed only for frame generation (`--frame-generation {2x,4x}`) with the `rife` backend (`--frame-generation-backend rife`). The default `rtx` backend runs on RTX 40 series and newer GPUs and needs no weights. The RIFE weights are not bundled (non-commercial clause), so make a TorchScript checkpoint with `scripts\make_rife_torchscript.py`.

1. Clone Practical-RIFE and download a 4.x model package (v4.25 is verified) as its README says, so that `<repo>\train_log\` holds `RIFE_HDv3.py`, `IFNet_HDv3.py` and `flownet.pkl` (`git clone https://github.com/hzwer/Practical-RIFE`).
2. Convert it to TorchScript with jasna's venv.

   ```powershell
   $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
   Set-Location "$Workspace\jasna"
   .\.venv\Scripts\python.exe scripts\make_rife_torchscript.py `
       --rife-repo C:\path\to\Practical-RIFE `
       --output model_weights\rife.pth --validate
   ```

**Acceptance check:** `Get-Item model_weights\rife.pth`. Details are in [frame_generation.md](frame_generation.md).

### 6.2 Optional: SwiftVR secondary restoration and SwiftVR distill (experimental)

SwiftVR (`--secondary-restoration swiftvr-inline`, `--upscale swiftvr`) needs a checkout of the fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR) (branch `modi`) with its own `uv sync` venv and about 20 GB of checkpoints. Nothing goes into jasna's venv. The small distilled model (`--secondary-restoration swiftvr-distill`) only needs `swiftvr-distill.pt` from [okatti/swiftvr-distill](https://huggingface.co/okatti/swiftvr-distill) in `model_weights\`. The setup steps and the notes for Windows are in [swiftvr.md](swiftvr.md#requirements).

### 6.3 Optional: RelayVSR (whole-frame upscaling and redrawing LTX windows)

RelayVSR can be used in two places: `--upscale relayvsr` (whole-frame upscaling) and `--secondary-restoration relayvsr` with an LTX model (redrawing the windows), both CLI only. It needs a checkout of the fork [`sh202603/RelayVSR`](https://github.com/sh202603/RelayVSR) (branch `windows-support`) with its own `uv sync --locked --extra cu128` venv and the weights of each scale; pass the checkout with `--relayvsr-repo`. Nothing goes into jasna's venv. The setup steps are in ["What RelayVSR needs" in worker_upscale.md](worker_upscale.md#what-relayvsr-needs), the use on LTX windows in [Section 3.4 of changes_vs_upstream.md](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr). Update a checkout you already have with `git pull`: weight streaming, which lowers the VRAM the worker takes (`--relayvsr-wan-offload`, on by default on a GPU with less than 20 GB), is in the fork since `d21ecae` of 2026-12-06, and the faster INT8 settings (`--relayvsr-fast`, on by default where the checkout has them) since `a2e5896` of 2026-12-26. Neither changed the dependencies, so `uv sync` need not be run again.

### 6.4 Optional: kukkiri's LTX weights

The LTX-2.5 weights for mosaic restoration that [kukkiri](https://github.com/treehog2/kukkiri) publishes as plaintext safetensors (`kiyo-ltx-v1.2`, `kiyo-ltx-v1.1` and `kiyo-ltx-v1`) run on jasna's LTX path once the bundled script `scripts\ltx_lora_training\convert_kukkiri_ltx.py` has converted them (CLI: `--restoration-model-name ltx --restoration-model-path <converted folder>`; GUI: convert into `model_weights\ltx-restore\`). The weights are not part of jasna; get them from their publisher (16.1 GB each for v1.2 and v1.1, 14.8 GB for v1, plus 13.4 GB for the converted transformer). Verified on a 16 GB GPU; not usable in a frozen build. The steps are in [ltx_kukkiri.md](ltx_kukkiri.md).

### 6.5 Optional: build the native LTX block ahead of time

When LTX runs from source (with kukkiri's weights of Section 6.4, for example), the transformer blocks take one of two paths: the C++/CUDA native block, or torch.compile. The native block is built on first use, but on Windows only from a shell with `cl` on PATH (a Visual Studio developer shell). In a plain shell the log says `LTX native blocks off (no C++ compiler (cl) found to build it)` and the run takes the torch.compile path. That path is slower (RTX 5060 Ti, kukkiri 2-step NVFP4, second run of the bundled test clip: LTX 61.6 s against 39.1 s with the native block), and the first use of every window length compiles for minutes.

The script below builds the native block for this PC's GPU and puts it in `jasna\ltx\native\prebuilt\`. From then on it loads without a compiler, whatever shell starts jasna. It needs the VS Build Tools and the CUDA Toolkit of Section 1 and the `[dev]` extra of Section 5.3 (ninja); nothing more is installed.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\build_ltx_native.py; "exit=$LASTEXITCODE"
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\build_ltx_native.py --status   # -> current: jasna_ltx_native.pyd matches the sources, ...
```

- The build takes one to two minutes (68 seconds on the RTX 5060 Ti PC). nvcc prints a long stream of warnings; the build succeeded when the last line is `exit=0`.
- The script finds `vcvars64.bat` with `vswhere` and reads its environment into its own process, so it does not have to be started from a developer shell. When nothing is found, pass `--vcvars <path to vcvars64.bat>`.
- The script also works around two points that fail a plain build from a developer shell: torch reads the output of a Japanese `cl` as cp932 and raises `UnicodeDecodeError`, and the headers of CUDA 13.2 refuse MSVC's traditional preprocessor (an `#error` in `glue.cu`; the script passes `/Zc:preprocessor`).
- **Run it again after updating the code or torch, or changing the GPU.** The block in `prebuilt\` fits the sources, the torch and the GPU architecture of the moment it was built, and keeps being loaded when it is old. `scripts\check_setup.py` (Section 7.1) prints `[WARN] ltx native block` when the record (`jasna_ltx_native.build.json`) no longer matches.
- To stop using it, delete `jasna\ltx\native\prebuilt\` (not tracked by git).
- LTX also runs without the native block. Upstream raised torch.compile's recompile limit to 512 in v0.13.1 (`0.13.0+modi` had raised it to 256 on its own), so material that mixes the short windows no longer stops with `FailOnRecompileLimitHit` ([T16](#runtime)).
- Upstream took this script in with v0.13.1 (in `0.13.0+modi` it was the fork's own). How it is used did not change.

---

## 7. Run from source / check the setup

### 7.1 Checking the whole setup

**S7.** Check the whole setup in one run.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe scripts\check_setup.py; "exit=$LASTEXITCODE"
```

**Acceptance check:** the last line is `exit=0` (no `[FAIL]` line at all). A `[FAIL]` line names the section that fixes it after `->`. `[WARN]` means it works, but something optional is missing or an old setting is left. `[INFO]` is for reference. Add `--json` for machine-readable output. An example of the output is in [Section 7.1 of the Linux guide](building_linux.md#71-checking-the-whole-setup).

### 7.2 Smoke run

**S8 (uses the GPU).** Process the bundled test clip (1080p, 300 frames).

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
New-Item -ItemType Directory -Force "$Workspace\out" | Out-Null
.\.venv\Scripts\python.exe -m jasna --input assets\test_clip1_1080p.mp4 --output "$Workspace\out\smoke.mp4" --log-level info
"exit=$LASTEXITCODE"
```

**Acceptance check:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$Workspace\out\smoke.mp4"   # -> 300
```

If the log shows `Using VALI NVDEC decoder for ...`, decoding goes through the fork's VALI.

> **The first processing run is slow.** On first use the TensorRT engines are compiled for your GPU (15 to 60 minutes). They are cached next to the weights in `model_weights\` (`<model>_sub_engines\` and the like) and reused afterwards. The engine file names carry the GPU architecture (`.sm120.win.engine` on the RTX 50 series).

### 7.3 Starting it next time

Not a step: examples of use (the third line opens the GUI window).

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
.\.venv\Scripts\python.exe -m jasna --help
.\.venv\Scripts\python.exe -m jasna --input in.mp4 --output out.mp4     # CLI
.\.venv\Scripts\python.exe -m jasna                                     # GUI (no arguments)
```

> **The GUI starts with `python -m jasna` (no arguments).** The `jasna` console script is wired straight to `jasna.main:main` and does not pass through the GUI dispatch (`jasna\__main__.py`), not even without arguments. Starting the CLI with `python -m jasna` is recommended as well: the console script skips what `__main__.py` sets up first (`CUDA_MODULE_LOADING=LAZY`, `OMP_WAIT_POLICY=passive`, the guard that stops multiprocessing children).
>
> `jasna --update` and the GUI's update notice are for upstream's releases and do not apply to this fork. Update with git (at the next rebase, follow the update section of the guide of that time).

`ffmpeg` / `ffprobe` (v8) are taken from `PATH`. The NVIDIA driver must be 610 or newer and the install path ASCII only (both are checked at startup).

---

## 8. Packaging / frozen build

This fork ships an experimental Nuitka build script (`scripts\build_nuitka.py`) that produces a standalone distribution from this guide's venv. The steps, the layout of the bundle and its limits are in [frozen_build.md](frozen_build.md). **Neither the build nor the result has been checked with `0.13.0+modi` or later.** Every base bump needs a rebuild and a check on Windows.

Upstream's own packaging tooling (Nuitka-based as well) lives in a private submodule (`jasna/protection`) that this fork does not contain. The features that depend on that submodule (`unet-4x`, SD1.5 inpaint, license activation) do not work in this fork's frozen build.

---

## 9. Updating from `0.13.1+modi`

How to update a setup of `0.13.1+modi` (the upstream v0.13.1 base) to `0.13.2+modi`. A new setup does not need this section. When you update from `0.13.0+modi`, read [Section 9.6](#96-updating-from-0130modi) first; from `0.12.4+modi` or older, read [Section 9.7](#97-updating-from-0124modi-or-older) first.

**Before you update:**

- **Finish interrupted LTX jobs first.** Progress saved by `0.13.1+modi` (`.<output name>.jasna-resume`) cannot be used by `0.13.2+modi`, so after the update such a job starts from the beginning (Section 9.3).
- **Nothing has to be built again.** The venv is updated in place with the command of Section 9.2. The VALI wheel, the TensorRT engines, the model weights, converted kukkiri folders and the RelayVSR and SwiftVR checkouts stay as they are. A native LTX block built in Section 6.5 keeps working too (building it again clears a warning of `check_setup.py`, Section 9.2).
- **No feature and no option was removed.** Section 9.3 lists where the same command now gives a different result: read it before you update.
- **If `modi` carries your own commits**, the `git pull --ff-only` of Section 9.1 stops without changing anything. Bring the update in with `git merge origin/modi` then.
- **If you installed the agent skills**, install them again after Section 9.1. The skills of `0.13.1+modi` are written on the assumption that the code update is a `git reset --hard` (["Updating an installed copy" in the README](../../scripts/agent_skills/README.md#updating-an-installed-copy)).

When an AI agent does the update, first see the [notes in Section 0](#0-how-to-use-this-guide) and the sample skills in `scripts\agent_skills\` ([README](../../scripts/agent_skills/README.md)). The skills cover the order of this section and the operations that need a person's yes first (the `git reset --hard` of Section 9.6, deleting `.venv`, renaming model files).

### 9.1 Update the code

`0.13.2+modi` is `0.13.1+modi` with upstream v0.13.2 merged in. The history was not rebuilt, so a fast-forward `git pull` updates the checkout. `origin` is assumed to be the fork cloned in Section 1.1 (`sh202603/jasna`). If `git remote -v` shows `origin` pointing elsewhere (upstream, for example), use the name of the remote that points to the fork instead.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git status --short --untracked-files=no      # your own changes, if any, show up here
git fetch origin --tags
git checkout modi
git pull --ff-only origin modi
```

**Pass when:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> `git pull --ff-only` stops with `Not possible to fast-forward` when `modi` carries your own commits. Nothing has changed at that point: bring the update in with `git merge origin/modi`, or move your commits to another branch and run it again. When uncommitted changes touch a file the update changes, git also stops without changing anything. The last state of `0.13.1+modi` can always be taken from the tag `modi-v0131-final`.

### 9.2 Update the venv

Run the install command of Section 5.3 again as it is. Neither the pins of the GPU stack nor any other dependency changed. What is replaced is jasna itself (the version it shows).

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

- **No VALI rebuild** (the fork is still pinned at `fc39271`).
- **If you built the native block in Section 6.5**, `check_setup.py` prints `[WARN] ltx native block`. Every source file gained a license notice, so the sources no longer match the record of the build. What the code does is unchanged, so the block is still loaded and works. Running Section 6.5 again clears the warning.
- TensorRT engines are not rebuilt (the engine names did not change).
- mmengine, if installed, stays.

### 9.3 Bring commands and settings in line

Where the same command now gives a different result or behaves differently. The full list is in [Appendix E of changes_vs_upstream.md](changes_vs_upstream.md#appendix-e-changes-since-0131modi).

- **Saved LTX progress** (`.<output name>.jasna-resume`) is not carried over: the progress records the version that saved it and is not used by another one. Running the command of a job interrupted under the previous version prints `Saved progress no longer matches the input, settings or app version`. In a terminal, jasna then asks whether to discard the saved part and start over (the GUI asks the same). A run from a script or with redirected output stops with the error instead: delete that folder and run again.
- **The LTX output does not match the previous version's pixel for pixel.** Upstream now joins the places where a mosaic track splits or merges with a 12-frame fade, and takes the VRAM limit for decoding windows from the memory plan. LTX output also varies slightly from run to run within one version. Over 8 configurations with the kukkiri weights, the difference from the output of `0.13.1+modi` was 46.6 to 62.3 dB (mean luma PSNR); none was below the difference between two runs of one version (46 to 50 dB; Linux, RTX 5080).
- **The BasicVSR++ output** changes where one mosaic splits into two partway (an upstream fix: the crop stays one after the split). Material without such a scene is unaffected: the output of 13 configurations without LTX, on the bundled test clip and others, matched that of `0.13.1+modi` bit for bit on every frame (Linux, RTX 5080).
- **`--upscale-order before`**: the VRAM limit for decoding LTX windows (the memory plan's `decode budget`) is now computed for the frame size after the upscale. The upscale has ended before LTX is on the GPU, so no upscaler is counted. In a job that upscales 720x480 to 1620x1080, the video decoder and the frames in flight the plan counts go from 34 MiB to 173 MiB, and the limit drops by that much (`plan=` in the log of an RTX 5080 16 GB is 11,964 to 12,256 MiB). The command and the order of the stages are unchanged.
- **New options** (upstream): `--scan-interval` (with `--scan-output`, the interval in seconds at which detection runs). The GUI gained a scan over a chosen range, an output file name pattern per preset, and v1 / v2 labels in the list of LTX models. A preset saved with `0.13.1+modi` loads as it is (its file name pattern is empty, so the queue's setting applies as before).
- **kukkiri weights and the RelayVSR and SwiftVR checkouts** are used as they are. Nothing is converted again and no checkout needs an update.

### 9.4 Check

Run Section 7.1 (`check_setup.py`) and Section 7.2 (the test clip). After a finished update:

- **`check_setup.py` exits with 0** and its `jasna` line shows `0.13.2+modi`. Unless Section 6.5 was run again, `[WARN] ltx native block` is printed (a warning does not change the exit code).
- **Section 7.2 starts without compiling TensorRT engines and ends within a minute** (the first run after the update took 24 seconds on Windows with an RTX 5060 Ti; 5 seconds on Linux with an RTX 5080). If a compilation does start, let it finish.
- **If you use LTX**: the first LTX job after the update takes longer. The trial run of the bundled test clip took 80 seconds on Windows with an RTX 5060 Ti, then 41 to 46 seconds from the second run on (47 and 20 seconds on Linux with an RTX 5080).
- **The LTX speed record also starts over with each version**: jasna records how fast LTX runs in `model_weights\ltx-speed-profile.json` and uses it for the time left and for arranging the encode stage. The record is made by the first video of 2,090 frames or more, and that one video gets a speed test added (39 seconds on an RTX 5060 Ti, once). Until then, LTX takes 1 to 3 seconds longer on short videos (measured on clips of about 900 frames).

### 9.5 Going back

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git checkout modi-v0131-final
uv pip install --python .venv\Scripts\python.exe -e ".[dev,nvidia]" `
    --find-links "$Workspace\vali\dist" `
    --extra-index-url https://download.pytorch.org/whl/cu130 `
    --index-strategy unsafe-best-match `
    --prerelease=allow
```

The dependencies are the same, so this command alone brings the venv back. If you ran Section 6.5 again after the update, the old version prints `[WARN] ltx native block` (nothing behaves differently). To use both versions side by side, do not move one venv back and forth: check the old version out into a directory of its own with `git worktree add ..\jasna-0131 modi-v0131-final` and give it its own venv.

### 9.6 Updating from `0.13.0+modi`

The `modi` branch was rebuilt on top of v0.13.1 at `0.13.1+modi`, so a fast-forward cannot update a checkout of `0.13.0+modi`. In place of Section 9.1, reset to `origin/modi` with the block below, then run Sections 9.2 and 9.4.

**Save your own changes to `modi` first.** The block removes your own commits and uncommitted changes from the working tree.

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Set-Location "$Workspace\jasna"
git status --short --untracked-files=no      # must print nothing; if it does, save your changes first
git fetch origin --tags
git branch -f modi-before-v0131 modi         # to be safe, give the current state a name
git checkout modi
git reset --hard origin/modi
```

**Pass when:**

```powershell
$Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
Select-String -Path "$Workspace\jasna\jasna\__init__.py" -Pattern "^__version__"   # -> "0.13.2+modi"
```

> `git reset --hard` removes your own commits on `modi` and your uncommitted changes from the working tree. Keep what you need on `modi-before-v0131` above or on another branch before you run it. The last state of `0.13.0+modi` can always be taken from the tag `modi-v0130-final`.

On top of Section 9.3, the following changed. The full list is in [Appendix D of changes_vs_upstream.md](changes_vs_upstream.md#appendix-d-changes-since-0130modi).

- **The venv**: besides jasna itself, the command of Section 9.2 installs `ruff`, which the `dev` extra gained.
- **mmengine is no longer a dependency.** The mmengine of an existing venv is not removed; it stays. Keeping it lets you go on reading BasicVSR++ checkpoints saved by the trainer (Section 5.4). If you do not use them, remove it with `uv pip uninstall --python .venv\Scripts\python.exe mmengine`. If the default restoration model in `model_weights/` is the 287 MB full file, however, removing mmengine stops every default run. Look at the `restoration model` line of `check_setup.py` first (no such line means the 78 MB regular file, and mmengine can go).
- **If you built the native block in Section 6.5, run Section 6.5 again.** The sources of the native block changed, so the old block no longer matches (`check_setup.py` prints `[WARN] ltx native block`).
- **`--ltx-auto-split` is now on by default** (an upstream change: mosaics lower than 9% of the frame height are restored by BasicVSR++). A command that restored with LTX alone takes the same path as before with `--ltx-auto-split 0`. In the GUI this is the "LTX only for big mosaics" setting, and its new default is on. A preset saved with `0.13.0+modi` loads with the value it was saved with.
- **Redrawing LTX windows** (an LTX model with `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`) does not go with auto split. When `--ltx-auto-split` is not written, it is turned off for the job and one line says so. A value above 0 is an error. Earlier commands run as they are.
- **`--ltx-previous-models` is gone.** Use the model names `--restoration-model-name ltx-v1` (2-step) or `ltx-4step-v1` (4-step) instead. A kukkiri folder that still has the `alpha1` names is renamed or read as `ltx-v1` ([ltx_kukkiri.md](ltx_kukkiri.md#using-a-folder-converted-with-0124modi)).
- **If you run jasna from scripts**, two more things change. A run with `--restoration-model-name none` alone no longer ends with an error: it re-encodes the video. An LTX job with a `--temporal-overlap` other than the default prints a warning that it has no effect (the run goes on).
- **kukkiri weights**: a converted folder (one with the `alpha2` names) works without converting again. Only if you want the newer `kiyo-ltx-v1.2`, which kukkiri recommends, download the files you lack (with only v1 at hand, two files of 14.7 GB together; with the source files of v1.1, just the LoRA of 1.3 GB) and convert them into a folder of their own with `--kiyo v1.2` ([ltx_kukkiri.md](ltx_kukkiri.md)). Folders you converted before can stay.
- **If you use RelayVSR**: a RelayVSR checkout at `d21ecae` (2026-12-06) or newer needs no update. Updated to `a2e5896` (2026-12-26) or newer, it runs with the INT8 settings by default (faster, with slightly different frames; `--relayvsr-fast off` behaves as before). Update a checkout older than `d21ecae` with `git pull` ([worker_upscale.md](worker_upscale.md)).
- **`check_setup.py`**: the `[INFO] trainer checkpoints` line says whether mmengine is still installed.

To go back to `0.13.0+modi`, use the tag `modi-v0130-final` in the command of Section 9.5. If you removed mmengine, this command installs it again. `0.13.0+modi` uses mmengine with a patch, so run Section 5.4 of this guide as it is at the tag `modi-v0130-final`. If you built the native block, run Section 6.5 again as well. To use both versions side by side, do not move one venv back and forth: check the old version out into a directory of its own with `git worktree add ..\jasna-0130 modi-v0130-final` and give it its own venv.

### 9.7 Updating from `0.12.4+modi` or older

`0.13.0+modi` removed several of the fork's features (SeedVR2, FlashVSR, the offline three-phase SwiftVR mode, `--ltx-crop-vsr`, the torchcodec backend, `--fp8-recon`, the TensorRT-RTX flavor, A/B model comparison, `jasna-postprocess`), so first check in [Appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi) that the features you use are still there. If you need a removed feature, do not update: stay on the tag `modi-v0124-final` ([C.4](changes_vs_upstream.md#c4-staying-on-0124modi)).

To update, do the following on top of Section 9.6 (which sends you on to Sections 9.2 and 9.4).

- **A venv made with the `nvidia-rtx` extra (the TensorRT-RTX flavor) cannot be used.** Create it again from Section 3 (delete `.venv`). In any other venv the command of Section 9.2 replaces `av` (18.1.0 to 18.1.1) and `opencv-python` (4.13 to 5.1.x). `torchcodec` and `nvidia-cudnn-frontend` do no harm if they stay.
- Delete `.venv\Scripts\jasna-postprocess.exe` if it is left (it no longer works).
- **Converted kukkiri folders**: the file name of the 2-step transformer changed from `alpha1` to `alpha2`. Rename it, or read the folder with `--restoration-model-name ltx-v1`.

  ```powershell
  $Workspace = if ($env:WORKSPACE) { $env:WORKSPACE } else { "C:\jasna-dev" }
  Set-Location "$Workspace\jasna\model_weights"
  Get-ChildItem ltx-kukkiri, ltx-restore -Filter "ltx-restore-alpha1-distill2-*.safetensors" -ErrorAction SilentlyContinue |
    Where-Object { -not (Test-Path ($_.FullName -replace "alpha1", "alpha2")) } |
    Rename-Item -NewName { $_.Name -replace "alpha1", "alpha2" }
  ```

- **TensorRT-RTX engines**: the files with `.rtx` in their names in `model_weights\` (the `.jitcache` files too) are no longer used. You may delete them.
- **Replacing commands**: see the [mapping table in Appendix C.2](changes_vs_upstream.md#c2-mapping-of-old-commands) and [C.3](changes_vs_upstream.md#c3-changes-in-default-behavior).
- **GUI presets** load as they are. The values of removed settings are dropped on load.

`check_setup.py` also reports kukkiri folders that are not renamed, leftover `.rtx` engines and old console scripts.

---

## Troubleshooting

Each item reads "symptom, cause, fix". The numbers are referred to from the step table.

### PyAV / FFmpeg

- **T1: `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']` right after encoding starts**
  The av wheel links against an FFmpeg built with old nv-codec-headers (an old self-built wheel is left). Run the install of Section 5.3 again.
- **T2: `import av` fails with `ImportError: DLL load failed while importing _core`, or the encoder or decoder fails at init with a `TypeError` about `current_ctx`**
  A self-built av wheel or av 18.0.0 is left. Run the install of Section 5.3 again.
- **T3: Jasna refuses to start: wrong ffprobe version**
  The startup check requires major version 8 of `ffprobe`. Add the `bin\` of a v8 build to `PATH` (Section 1.1). `n9.1` and `master` builds do not work.

### Environment

- **T4: A command is not found although the environment variable was set**
  Changes to `Path` or `CUDA_PATH` take effect in a new PowerShell. Open a new one.
- **T5: Reading a subprocess's output fails on a Japanese system (cp932)**
  Set `$env:PYTHONUTF8 = "1"` before running.

### jasna install

- **T6: `uv pip install -e .[dev,nvidia]` cannot resolve `python_vali==4.8.8`**
  4.8.8 is not on PyPI. Build the wheel in Section 5.2 and run again with `--find-links "$Workspace\vali\dist"`.
- **T7: The VALI build fails with `ModuleNotFoundError: No module named 'pkg_resources'`**
  setuptools 81 or newer is installed. Run Section 5.1 again.
- **T8: The VALI build fails with `error FTK1011`**
  The path is too long. Move the workspace to a short path, or map it to a short drive with `subst`.
- **T9: The install fails with `no version of torch==2.12.1+cu130`**
  `--extra-index-url https://download.pytorch.org/whl/cu130` is missing.
- **T10: The install fails with `torch-tensorrt==2.12.0+cu130 ... unsatisfiable`**
  `--index-strategy unsafe-best-match --prerelease=allow` is missing.
- **T11: The BasicVSR++ weights stop with `holds objects of the 'mmengine' module, which is not installed`**
  The file being loaded is a checkpoint saved by the trainer (one you passed to `--restoration-model-path`, or the 287 MB full file placed as the default model). mmengine is no dependency from the v0.13.1 base on: install it with the command of Section 5.4, or convert the file to one that holds tensors only ([Appendix A of models.md](models.md)).

### Runtime

- **T12: Jasna raises `FileNotFoundError` for a `.pth` / `.onnx` / `.pt`**
  A file is missing from `model_weights\`, or the resolver looks elsewhere. Put the weights of Section 6 into `model_weights\`, or set `JASNA_MODEL_WEIGHTS_DIR` to the folder that holds them.
- **T13: The LTX model files are not found (a kukkiri folder converted with `0.12.4+modi`)**
  The file name of the 2-step transformer changed to `alpha2`. Rename it as in Section 9.6, or read the folder with `--restoration-model-name ltx-v1`.
- **T14: The startup check rejects the NVIDIA driver version**
  The minimum on Windows is 610. Update the driver from NVIDIA's site.
- **T15: `--frame-generation-backend rtx` is not available**
  The effect needs an RTX 40 series or newer GPU. On other GPUs use `--frame-generation-backend rife` (Section 6.1).
- **T16: LTX stops with `torch._dynamo.exc.FailOnRecompileLimitHit`**
  The run took the path without the native block (the log says `LTX native blocks off`) and passed torch.compile's recompile limit. Upstream v0.13.0's limit of 64 is passed by material whose tracks use all five short window lengths (cut-heavy anime, for example). The v0.13.1 base sets the limit to 512 (`jasna/tensor_utils.py`; `0.13.0+modi` had 256), so update the code first. If it still happens, build the native block (Section 6.5).

A warning `holds more than tensors ... loading it without the weights-only check` while BasicVSR++ loads is the fork's fallback for a checkpoint saved by a trainer (the 287 MB full file, for example) and is normal (it needs mmengine, Section 5.4).

---

## Appendix A: branch changes this setup relies on

The following changes are already in the branch's source. No patch is applied to the venv (upstream deleted the mmengine patch in v0.13.1). All of the branch's changes are in [changes_vs_upstream.md](changes_vs_upstream.md).

### A.1 Automatic resolution of the `model_weights\` directory

`jasna/model_weights_resolver.py` looks for `model_weights\` in this order: the environment variable `JASNA_MODEL_WEIGHTS_DIR`, next to the executable (frozen builds only), the current directory, next to the `jasna` package (the source tree). It uses the first one it finds, and logs which one at startup with `--log-level info`. The CLI, the detection model registry, the engine paths and the GUI go through it, so the CLI runs from any directory and Section 6 only has to place files.

---

## Appendix B: history of this setup

How the from-source steps changed with each base, and when this guide was verified on Windows (newest first). Steps that are no longer needed are kept as a summary only; their full text is in this file's git history. Older entries name features that `0.13.0+modi` removed (torchcodec, FP8, FlashVSR, SeedVR2, `--ltx-crop-vsr`, TensorRT-RTX, `jasna-postprocess`, `jasna-framegen`) and refer to the Appendix A.2 of their time (DLL search paths for torchcodec, which no longer exists).

- **v0.13.2 base (verified 2026-12-20: Linux, and Windows 11, RTX 5060 Ti 16 GB, driver 621.40, Python 3.13.9)**: no pin change, no VALI rebuild (`fc39271`), no engine recompilation. The setup steps are unchanged. Section 9 was rewritten as the update from `0.13.1+modi`. The history was not rewritten at this base, so the code is updated with `git pull --ff-only`. The update from `0.13.0+modi` moved to Section 9.6 and the one from older bases to Section 9.7. The sources of the native LTX block gained license headers, so where the block was built ahead of time with Section 6.5, `scripts\check_setup.py` prints `[WARN] ltx native block` after the update (the block keeps working, and running Section 6.5 again clears the warning). What was checked on Linux is in [Appendix B of building_linux.md](building_linux.md#appendix-b-history-of-this-setup). **The Windows update (Section 9)**: Sections 9.1 to 9.4 were run on a `0.13.1+modi` setup. On this machine `origin` points to upstream, so only the name of the remote was changed; everything else passed as written. `git pull --ff-only` fast-forwarded, and `uv pip install` replaced only jasna itself. Right after the update `check_setup.py` exited with 0 and one warning, `[WARN] ltx native block`, and the LTX trial completed in that state. Section 6.5 exited with 0 after 63 seconds, and `check_setup.py` then reported 0 failed and 0 warnings. Section 7.2 took 24 seconds, wrote 300 frames through VALI, and compiled no engine. **Tests** (GUI tests included, `PYTHONUTF8=1`): modi 7 failed / 7210 passed / 199 skipped, plain v0.13.2 (same venv) 10 failed / 6612 passed / 199 skipped / 57 errors. The one failure that is modi's alone is the known display difference of the GUI. Plain v0.13.2 alone failed what plain v0.13.1 did: the 57 tests of `test_ltx_native_gpu.py` and 4 tests that cannot load the full restoration model. The CLI, LTX, kukkiri and GUI checks and the speed comparison with `0.13.1+modi` are in [Appendix B of changes_vs_upstream.md](changes_vs_upstream.md#the-v0132-base-merged-2026-12-20). The fresh-workspace steps S2 to S8 and Section 5.4 were not run on Windows for this base.
- **v0.13.1 base (verified 2026-12-14: Linux, and Windows 11, RTX 5060 Ti 16 GB, driver 621.40, Python 3.13.9, CUDA 13.2, VS 2022 Build Tools)**: no pin change, no VALI rebuild (`fc39271`), no engine recompilation (as seen on Linux). Upstream dropped mmengine from the dependencies and deleted the bundled patch, so Section 5.4 (the mmengine patch) became an optional step (plain `mmengine==0.10.7`, only for people who load checkpoints saved by the trainer), and GNU patch left the table of S1. ruff joined the `dev` extra. Section 9 was rewritten as the update from `0.13.0+modi`. `scripts\check_setup.py` no longer checks the mmengine patch; it fails only when the default restoration model is in the format the trainer saves (the 287 MB full file) and mmengine is missing. The table of Section 6 said the full file "loads too" and now says that it needs mmengine. Upstream took `scripts\build_ltx_native.py` and added handling that avoids Visual Studio 2026 (Section 6.5). What was checked on Linux is in [Appendix B of building_linux.md](building_linux.md#appendix-b-history-of-this-setup). **The Windows update (Section 9)**: Sections 9.1 to 9.4 were run on a `0.13.0+modi` setup (`9f895f0b`). On this machine `origin` pointed to upstream, so Section 9.1 was run with the name of the remote that points to the fork (Section 9.1 now says so). The other blocks passed as written. `uv pip install` replaced only jasna itself and added ruff 0.17.7; no VALI build ran and mmengine 0.10.7 stayed. Right after the update `check_setup.py` printed `[WARN] ltx native block`; after Section 6.5 was run again it reported 0 failed and 0 warnings. `build_ltx_native.py` exited with 0 after 67 seconds from a plain shell and picked the `vcvars64.bat` of VS 2022 Build Tools. The default restoration model is the 287 MB full file, and with mmengine still installed `check_setup.py` prints `[INFO] restoration model ... loads because mmengine is installed`. Section 7.2 took 36 seconds, wrote 300 frames through VALI, and compiled no engine. Only the first LTX job after the update takes longer, while torch.compile rebuilds its cache (Section 9.4 now says so). **Tests** (GUI tests included, `PYTHONUTF8=1`): modi 10 failed / 6939 passed / 186 skipped, plain v0.13.1 (same venv) 12 failed / 6386 passed / 57 errors. Two failures were modi's alone: the known display difference of the GUI, and a new v0.13.1 test (`test_gui_update_check.py`, the next start telling that an in-app update did not install) that failed because the fork's version `0.13.1+modi` does not have the form of the versions an update attempt records. The fork never reaches an in-app update, so the test now runs with a release version. The `test_ltx_vae.py` failure added to the known differences on the v0.13.0 base passed this time. Plain v0.13.1 alone failed the 57 tests of `test_ltx_native_gpu.py` (that checkout has no block from Section 6.5 and `cl` is not on PATH) and 4 tests that cannot load the full restoration model weights-only. The CLI, LTX, kukkiri and GUI checks are in [Appendix B of changes_vs_upstream.md](changes_vs_upstream.md#the-v0131-base-merged-2026-12-14). The fresh-workspace steps S2 to S8 and Section 5.4 were not run on Windows for this base.
- **v0.13.0 base (verified 2026-12-06: Windows 11, RTX 5080 16 GB, driver 621.40, Python 3.13.9 and 3.13.12, CUDA 13.2)**: two pin changes, `av` 18.1.0 to 18.1.1 (18.1.0 was yanked from PyPI) and `opencv-python` 4.13 to 5.1.x. No native code change, no VALI rebuild (`fc39271`). The bundled mmengine patch is now the same file as upstream's (an existing venv needs no re-patching). On this base the fork's features were consolidated ([Appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi)); the FlashVSR and SeedVR2 sections, what this guide said about torchcodec, FP8 and the TensorRT-RTX flavor, and Appendix A.2 are gone. The guide was restructured as well: the steps are numbered S1 to S8 and each has an acceptance check, every code block runs on its own, and the whole-setup check `scripts\check_setup.py` (Section 7.1) and the update steps from `0.12.4+modi` (Section 9) were added. The optional sections were renumbered 6.1 to 6.4. The rewritten parts (calling `uv pip --python .venv\Scripts\python.exe` and `.venv\Scripts\python.exe` instead of activating the venv, writing the bat of Section 5.2 from PowerShell and running it with `cmd /c`, the existence checks that keep a step from running twice, and the rename command of Section 9.4) ran on Windows with no change to any code block. **Update (Section 9)**: Sections 9.2 to 9.4 were run on a `0.12.4+modi` setup (`810d8f4b`). `uv pip install` replaced only `av`, `opencv-python` and jasna itself; no VALI build ran, the mmengine patch stayed applied, and no TensorRT engine was recompiled. `check_setup.py` reported the not yet renamed kukkiri folder as a WARN and exited 0. **New setup (S2 to S8)**: in a fresh workspace, each block of the guide was extracted to a file and run with PowerShell 7, one at a time (following the sample skill in `scripts\agent_skills\`). uv's managed Python was 3.13.12, the VALI wheel built in about 100 s, the conditional patch of Section 5.4 applied to a stock mmengine 0.10.7 (`Hunk #2 succeeded at 34`), `check_setup.py` exited 0 with 12 checks, and Section 7.2 wrote 300 frames through the VALI path. The first engine compilation took about 4 minutes (RTX 5080; one detection engine and the six BasicVSR++ sub-engines). uv's cache served Section 5.3, so the download of about 6 GB was not exercised. FFmpeg on this machine's PATH is the gyan.dev full build, so the check of Section 1.1 prints `ffprobe version 8.1-full_build-www.gyan.dev`. **Tests** (GUI tests included, `--timeout 1800`): modi 35 failed / 4889 passed / 47 errors, plain v0.13.0 34 failed / 4458 passed / 47 errors. The failing sets hold 80 tests upstream and 81 on modi, and two failures are modi's alone. One is the known GUI display difference (`test_gui_settings_sections.py::test_the_gpus_detection_batch_size_does_not_mark_the_preset_modified`). The other is `test_ltx_vae.py::test_releasing_the_cache_between_stages_lowers_the_reserved_peak`: a test that compares two peaks of reserved VRAM gets the same value for both, only in modi's full run on Windows (2 runs out of 2; it passes alone, per file, and in upstream's full run; the cause is not identified, and it was added to the known differences as an order-dependent difference on the test side). Of the failures common to both sides, 46 are `test_ltx_native_gpu.py`, because `cl` is not on PATH (they pass with the block of Section 6.5; see the next entry). One failure is upstream's alone (the Lada restoration model cannot be loaded weights-only) and passes on modi. The CLI checks, the GUI and the visual check of the outputs are in [Appendix B of changes_vs_upstream.md](changes_vs_upstream.md#the-v0130-base-merged-2026-12-06). The Linux verification is in Appendix B of [building_linux.md](building_linux.md).
- **Added to the v0.13.0 base: Section 6.5 and T16 (verified 2026-12-06: Windows 11, RTX 5060 Ti 16 GB, driver 621.40, torch 2.12.1+cu130, CUDA 13.2, VS 2022 Build Tools)**: this was checked on a different machine from the entry above. `scripts\build_ltx_native.py`, run from a plain shell with no `cl` on PATH, exited 0 in 68 seconds. `--status` printed `absent` (exit 1) before the build and `current` (exit 0) after it. `check_setup.py` reported 0 failed in 14 checks, with `[PASS] ltx native block`. From then on the log of an LTX run from a plain shell (kukkiri's 2-step NVFP4, `--ltx-fast`) has no `LTX native blocks off` line. **The failure before the change**: on the torch.compile path without `cl`, 60 seconds of cut-heavy 1080p25 material (14 cuts, 58 tracks) stopped with `FailOnRecompileLimitHit` (2 runs of 2). **After the change**: the same material finished 2 runs of 2, both with the prebuilt native block and with `JASNA_LTX_NATIVE=0` (limit 256). LTX time (the second run of each): the bundled test clip took 41.4 s native and 68.0 s on torch.compile, the 60-second material 176.3 s native and 221.3 s on torch.compile. The outputs were not checked by eye and their quality was not compared. **Tests** (GUI tests included, `--timeout 1800 --continue-on-collection-errors`, after building the block): 34 failed / 4959 passed / 1 collection error. All 46 tests of `test_ltx_native_gpu.py` passed. The collection error is `test_ltx_storage_cleanup.py` (no `jasna.protection`). The other 34 failures are in test files this change does not touch (20 in `test_deinterlace.py`, 6 GUI tests and others), and their number equals the 81 failures of the entry above minus 46. The test names were not compared one by one. The `test_ltx_vae.py` failure of the entry above passed on this machine. The limit of 256 was not measured with the 768 px canvas or with a model that uses STG.
- **v0.12.4 base (verified 2026-11-27: Windows 11, RTX 5060 Ti 16 GB, driver 621.14, Python 3.13.9)**: no pin change, no native code change, no VALI rebuild (`fc39271`). An existing venv works as is (`uv pip install --no-deps -e .` refreshes the reported version). Upstream now puts the GPU architecture in engine file names (`.sm120.win.engine` on the RTX 50 series, `.sm120.rtx.win.engine` for the TensorRT-RTX flavor), so an existing engine is renamed the first time it is used: nothing recompiles, and the log shows `Renamed TensorRT engine <old> to <new>`. Engines of models you do not use keep their old names until then. A TensorRT-RTX `.jitcache` is not renamed but built again under the new name (the old file can be deleted). Upstream loads BasicVSR++ weights with `weights_only=True`, so a checkpoint saved by the trainer (the original Lada releases, for one) logs `holds more than tensors ... loading it without the weights-only check`: that is this fork's fallback and is expected. The Windows verification: the full test suite ran to the end with the GUI tests included and nothing hung: modi 41 failed / 4855 passed / 47 errors, pristine upstream `d59f7e96` 13 / 4016 / 47. What the 31 failures only modi had were, and their fixes, is in [changes_vs_upstream.md](changes_vs_upstream.md) Appendix B (one known display-only difference remains after the fixes). This machine uses cp932, so the suite ran with `PYTHONUTF8=1` (without it three GPU tests that read a subprocess's output fail). 37 CLI cases behave as expected: the v0.12.3 matrix, with `jasna-postprocess` frame generation (RTX, RIFE) and upscaling (`rtx-super-res`, `swiftvr`) in place of `jasna-framegen`. An LTX pause and resume completes. The LTX part of an LTX trial (1080p, 10 s, 13 windows) took 110 s. Converting and running [kukkiri's LTX weights](ltx_kukkiri.md) (three CLI runs and the GUI) completes too. The GUI was checked with the user at the controls: startup, the two parts of the Upscale tab, the frame generation rows and a 2x (RTX) run (600 frames), the FP8 row in the Expert view of the Model tab, the segment editor's A/B compare, and LTX on kukkiri's weights. A base run in a TensorRT-RTX venv completes as well. A self-trained LTX model, `span` / `realplksr` / `dlss5` and the frozen build are not verified on this base. What was verified on Linux: [changes_vs_upstream.md](changes_vs_upstream.md) Appendix B.
- **v0.12.3 base (verified 2026-11-15 and 16: Windows 11, RTX 5080, driver 621.24, Python 3.13.9)**: no pin change, no native code change, no engine recompilation, no VALI rebuild (`fc39271`). An existing venv works as is (`uv pip install --no-deps -e .` refreshes the reported version); this machine went straight from the v0.12.1-base venv, and `uv pip install -e .[dev,nvidia]` added `pystray` 0.19.5. Of upstream's whole-video upscaling (`--upscale`), `span` and `realplksr` need their weights (`span-nomosuni-2x.safetensors`, `realplksr-nomoswebphoto-4x.safetensors`; sources in `assets/THIRD_PARTY_MODELS.md`) in `model_weights/`; `rtx-super-res` needs none. The Windows verification: the existing `.win` engines were used without recompilation. The full test suite ran to the end with the GUI tests included and nothing hung: modi 8 failed / 4545 passed / 46 errors, pristine upstream `f652800a` 8 / 3831 / 46, and the 54-entry failure sets are identical (`pytest-timeout` is not part of `.[dev,nvidia]`; install it separately to use `--timeout`). 32 CLI cases behave as expected: the v0.12.2 matrix (base, FP8, torchcodec, rtx-super-res, SwiftVR distill and offline, SeedVR2, RTX frame generation at 2x and 4x, RIFE, 2x with the torchcodec encoder, `--segments` with a LUT, the mid-GOP cut through VALI and PyAV (122 frames each), both `--ltx-crop-vsr` backends (all 1391 audio packets kept), the `--ltx-trial` variants, `jasna-framegen`) plus `--upscale rtx-super-res --upscale-height 1440` (1080p to 2560x1440) alone, with the `rtx-super-res` secondary step, with RTX and RIFE frame generation (600 frames), with torchcodec, with LTX, and the four refused combinations (offline `swiftvr`, `seedvr2`, `swiftvr-inline`, `--ltx-crop-vsr`; each stops without writing an output). RIFE warns that fp16 inference failed and falls back to fp32; its output is correct. An LTX pause (Ctrl-C) and resume, and a plain-safetensors self-trained LTX model alone, with `rtx-super-res` and with whole-video upscaling (2560x1440), complete. The GUI was checked with the user at the controls: startup, the two parts of the Upscale tab, whole-video upscaling (RTX Super Res at 2160p; output 3840x2160, 300 frames), the same with 2x RTX frame generation (3840x2160, 600 frames, 60 fps), the restored queue, modi's rows in the Simple / Advanced / Expert views, and the A/B compare. `span` / `realplksr` / `dlss5` and the frozen build are not verified on this base. What was verified on Linux: [changes_vs_upstream.md](changes_vs_upstream.md) Appendix B.
- **v0.12.2 base (Linux verified 2026-11-07; not verified on Windows, where the run of the v0.12.3 base covers its items)**: two new runtime dependencies, `jeepney` on Linux and `pystray` on Windows (the tray icon): `uv pip install -e .[dev,nvidia]` adds them to an existing venv. No other pin change, no native code change, no engine recompile and no VALI rebuild (`fc39271`). The optional torchcodec extra was tried at 0.17.0+cu130 (`uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 torchcodec==0.17.0`; 0.14 and later run on torch 2.11+). modi's torchcodec flags are now `--video-decode-backend` / `--video-encode-backend`, and frame generation is `--frame-generation` with `--frame-generation-backend` (see [frame_generation.md](frame_generation.md)).
- **v0.12.1 base (verified 2026-11-03: Windows 11, RTX 5080, driver 617.42, Python 3.13.9, CUDA 13.2)**: the only venv changes are `safetensors>=0.6` (the existing venv already had 0.8.0rc0) and the VALI fork wheel swapped for `fc39271` (`--reinstall --no-deps`); this machine went straight from the v0.11.2-base venv. The existing `.win` engines were used without recompilation. The full test suite's failure set is identical to pristine upstream `1242b947` (63 entries: protection, Linux-only tests, display-dependent Tk tests, and the native LTX block build, which needs `cl` on PATH). Twelve CLI cases behave as expected: base, rtx-super-res, swiftvr-distill, RTX frame generation, `--segments` with a LUT (the LUT reaches the copied span), an MP4 cut mid-GOP through VALI and PyAV (122 frames each), `--ltx-crop-vsr rtx-super-res`, `--ltx-trial`, `--ltx-trial` with `rtx-super-res` (`deblur=low`, `512x512 -> 1024x1024`, profile key `decode free VRAM+rtx`), the `--rtx-scale 4` refusal, and `jasna-framegen`. An LTX pause (Ctrl-C in denoise) and resume, and a plain-safetensors self-trained LTX model (8-step slot) with and without `rtx-super-res`, complete, the LTX time matching Linux. The GUI was checked with the user at the controls: startup, RTX Super Res as an LTX job's secondary restoration (deblur none maps to low), the modi settings widgets, the A/B compare and the player's model selection. The GUI logs INFO to its log panel only.
- **v0.11.3 base (verified 2026-10-22: Windows 11, RTX 5060 Ti 16 GB, driver 617.42, Python 3.13.9, CUDA 13.2)**: no pin change and no native code change; the venv of the v0.11.2 base (on this machine the one built for the v0.11.1 verification) and the existing `.win` engines were reused without recompilation. The full-suite failure set matched pristine upstream `cf8a968c` exactly (125 entries, the same number as on Linux). The tests new in v0.11.3 (threaded software decoders stopping early after the PyAV log hook removal, VC-1 bypassing VALI, non-UTF-8 tags, the rtx backend's per-side chains, the GUI's close-while-processing dialog) all passed. Fifteen CLI runs (base / `--fp8-recon` / torchcodec / `--fmp4` / rtx-super-res / swiftvr-distill / frame-gen with rife and rtx / `--segments` / `--ltx-crop-vsr` with swiftvr-distill and rtx-super-res / `--ltx-trial` / two refusals) completed with the expected frame and window counts, and a source with non-UTF-8 tags completed too. The GUI was checked, with the user at the controls, for start-up, a queued job, the stop confirmation and the close-while-processing dialog (minimize keeps the job running; the Japanese script font on Windows). The Linux verification is in the Linux guide's Appendix B.
- **v0.11.2 base (verified 2026-10-18: Windows 11, RTX 5080, driver 617.42, Python 3.13.9, CUDA 13.2)**: the only pin change is `comfy-kitchen` 0.2.36 to 0.2.38 (the PyPI abi3 wheel installs on Windows too and its CUDA backend is available); upstream adds the LTX less-overlap mode and a hard-disk install warning whose Windows side queries the volume's seek penalty through `IOCTL_STORAGE_QUERY_PROPERTY`. A v0.10.0-era venv was updated in one step with Section 5 (the VALI fork wheel `0e5c01e` rebuilt on this machine, mmengine reset and the bundled diff reapplied), and the existing `.win` engines were reused. The full-suite failure set matched pristine upstream `b623466f` exactly. Fifteen CLI runs (secondary restorers, SeedVR2, frame generation, `--segments`, torchcodec, `--fmp4`, `--ltx-trial` at hop 104 and 88, the LTX/frame-gen refusal), two `--ltx-crop-vsr` runs (9 windows at hop 104, 11 at hop 88, frame count and timestamps matching the source) and the GUI (start-up, preset migration, saving the less-overlap setting, queue processing) passed. The hard-disk warning stays silent on an SSD and appears for an install on an HDD that reports a seek penalty; an HDD whose query fails outright (here a SATA WD20EFRX answering `ERROR_GEN_FAILURE`, which Windows itself lists as MediaType Unspecified) counts as undecidable and gets no warning. The Linux verification of this base is in [building_linux.md](building_linux.md).
- **v0.11.1 base (verified 2026-10-16: Windows 11, RTX 5060 Ti, driver 617.42, Python 3.13.9, CUDA 13.2)**: upstream pins torch 2.12.1 / torchvision 0.27.1, adds `comfy-kitchen==0.2.36` and `ultralytics>=8.4.96` (whose YOLO export needs neither onnxruntime nor onnxslim, so Section 5.5 shrank to a note), pins `av==18.1.0` exactly, and selects the decode backend only through `JASNA_DECODE_BACKEND` (the in-code `DECODE_BACKEND` toggle is gone). On Linux this base is verified ([building_linux.md](building_linux.md)), including the VALI fork wheel rebuilt at Kruk2's `0e5c01e` (4.8.8 with the ASF/VC-1 timestamp fixes and the decoder-open GIL release). On Windows a v0.10.0-era venv was updated with the Section 5 command (`[dev,nvidia,torchcodec]` with `--find-links`) and the `0e5c01e` wheel reinstalled with `--force-reinstall --no-deps`; what changed was torch / torchvision, the new `comfy-kitchen` and `nvidia-ml-py`, `nvidia-vfx` 0.2.0.0 and ultralytics 8.4.178, while TensorRT stayed and the existing `.win` engines were reused. The full-suite failure set matched pristine upstream (the two modi-only failures were test defects, since fixed); fifteen CLI runs of the modi features (secondary restorers, SeedVR2, frame generation, `--segments`, `--ltx-trial`, the LTX/frame-gen refusal), four `--ltx-crop-vsr` runs and the GUI (start-up, migration of v0.10.0-era presets, queue processing, the visual check of the player and the rest) passed. `--ltx-trial` builds its native block only when `cl` is on PATH and otherwise runs through torch.compile (a session with vcvars64 applied, such as a Developer PowerShell, attempts the native build). The same day VALI became a required step on Windows and Section 5 was reordered: build packages (including setuptools<81), the VALI wheel build, the jasna install with `--find-links`, then the mmengine patch. For the mmengine patch, the version upstream changed to `weights_only=True` in `7c64105` was found to break loading the full `v1.2.pth` in a source run, so the fork keeps shipping it with `False`; the section now describes all four files, and the tool changed from the Python `patch` package (which silently skips the `model/__init__.py` hunk) to the GNU patch of Git for Windows.
- **nvidia-vfx 0.2.0.0 pin (2026-10-03, verified on Windows: RTX 5080, driver 616.92)**: the branch pins `nvidia-vfx==0.2.0.0` (upstream leaves it unpinned) for the `VideoFrameGeneration` effect behind `--frame-generation-backend rtx`. 0.2.0.0 bundles no TensorRT (which ended the `libnvinfer` clash that mattered on Linux) and ships its own `cudart64_12.dll`. Venvs created earlier hold 0.1.0.1: `uv pip install nvidia-vfx==0.2.0.0`.
- **PyAV from PyPI (2026-08-24; verified on Windows 2026-10-16)**: av 18.1.0 reached PyPI with the current_ctx API and the explicit CUDA stream support the encoder uses, ending the interim self-built wheel of B.1. That interim wheel reports `18.0.0`, so the Section 5 install replaces it (or `uv pip install "av>=18.1"` at once); if `python -c "import av; print(av.__version__)"` prints `18.0.0`, the interim wheel is still installed. The PyPI Windows wheel (tag `cp311-abi3-win_amd64`) is delvewheel-repaired too and carries `av.libs`, so the presence of `av.libs` tells nothing. The official wheel is verified on Linux and Windows; the last Windows-verified setup (v0.10.0, 2026-08-13) used the interim wheel built from commit `f6f0a5e`, which is contained in 18.1.0.
- **v0.10.0 base (verified 2026-08-13: Windows 11, RTX 5060 Ti, driver 610.88, Python 3.13.9, CUDA 13.2, ffmpeg 8.1)**: the full-pytest failure set matched the bare v0.10.0 baseline; fifteen CLI runs (including `--cq`, chapter/subtitle preservation, `JASNA_DECODE_BACKEND`, post-export commands, near-lock retarget and streaming restart) and the GUI smoke (restored-video player on the VLC and SoftwareClock paths, queue right-click actions, A/B comparison, Segment Editor) passed; the VALI fork wheel 4.8.8 (`f4a67f8`) was built and verified (now Section 5.2). New at this base: the `JASNA_DECODE_BACKEND` environment variable, and the `python_vali==4.8.8` pin, which on Windows made the self-built fork wheel a prerequisite of the `[nvidia]` resolve (Section 5).
- **v0.9.1 base (verified 2026-07-30, RTX 5080)**: the VALI NVDEC decode backend returned as an optional, self-built fork wheel (fork commit `3ad0d54` = 4.8.7; both decode paths through VALI, output bitstream-md5-identical to the PyAV run, coexistence with the av wheel and torchcodec confirmed). The encoder started passing a CUDA stream via `CudaContext(cuda_stream=...)`, which until av 18.1.0 required the interim PyAV wheel. All TensorRT engines recompiled once.
- **v0.8.1 base (verified 2026-07-19)**: the GPU stack moved into the `nvidia` / `amd` extras (hence `.[dev,nvidia]`), `requires-python` relaxed to `>=3.12`.
- **v0.8.0 base (verified 2026-07-18, Windows 11, RTX 5080)**: upstream moved the media layer to PyAV (NVDEC/NVENC) and removed `python_vali` / `PyNvVideoCodec` from the runtime. With their C++ builds went every prerequisite the earlier guide needed: CUDA Toolkit 13.2 and the pinned `CUDA_PATH`, VS Build Tools 2022, the ffmpeg dev build under `C:\Program Files\ffmpeg8\` with its junction workaround (the `FFMPEG_ROOT` hardcode belonged to vali), the build environment variables (`DISTUTILS_USE_SDK`, `CMAKE_GENERATOR`, `CL=/utf-8`, `FFMPEG_DIR`) and `setup-build-env.ps1`, the `setuptools<80` pin, and MKVToolNix. Of these, VS Build Tools, the CUDA Toolkit and `C:\Program Files\ffmpeg8` are needed again since the v0.10.0 base made the VALI fork build a prerequisite of the `[nvidia]` resolve (Section 5.2). Leftovers of these do no harm (`CUDA_PATH` is even consulted by Appendix A.2). The NVIDIA driver minimum rose to 610. The FP8 backend was first verified on Windows here.

### B.1 Interim PyAV wheel build (2026-07 to 2026-08)

Required while av 18.1.0 was unpublished; kept in case a source build is ever needed again. The link target must be an FFmpeg 8 built with nv-codec-headers 12.2+ (the BtbN shared build qualifies; with an older one every encode fails at startup with `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']`). Run inside a Developer PowerShell for VS 2022. Three Windows-specific points: PyAV's setup.py never calls pkg-config on Windows, so FFmpeg's headers and libraries reach the compiler only through the MSVC `INCLUDE` / `LIB` variables (without them: `fatal error C1083: libavcodec/avcodec.h`); Python 3.8+ does not search `PATH` for an extension module's DLL dependencies, so the FFmpeg DLLs must be vendored into the wheel with delvewheel (otherwise `ImportError: DLL load failed while importing _core`); and the resulting wheel reports `18.0.0`, which the `av==18.1.0` pin replaces on the next Section 5 install unless you reinstall it afterwards.

```powershell
cd $Workspace
git clone https://github.com/PyAV-Org/PyAV.git
cd PyAV
git checkout f6f0a5e                 # verified on Linux and Windows; contained in v18.1.0
$env:INCLUDE = "$env:INCLUDE;$Workspace\ffmpeg-n8.1-shared\include"
$env:LIB     = "$env:LIB;$Workspace\ffmpeg-n8.1-shared\lib"
uv build --wheel                     # -> dist\av-18.0.0-cp311-abi3-win_amd64.whl
uv pip install delvewheel
delvewheel repair dist\av-18.0.0-cp311-abi3-win_amd64.whl `
    --add-path $Workspace\ffmpeg-n8.1-shared\bin -w dist\repaired
uv pip install --reinstall (Get-Item dist\repaired\av-*.whl)
python -c "import av; from av.video.frame import CudaContext; print(av.ffmpeg_version_info); print(hasattr(CudaContext, 'current_ctx'))"
```

delvewheel vendors the DLLs under mangled names in `av.libs\`, a separate in-process copy from the FFmpeg DLLs torchcodec loads; that is fine on Windows, where each DLL has its own symbol namespace.

