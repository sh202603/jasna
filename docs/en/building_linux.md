# Building Jasna for Linux

How to set up Jasna on Linux and run it **from source**.

> **Branch and base.** This guide covers `0.13.2+modi` (upstream `187a28a1` = the v0.13.2 tag). The GPU stack follows upstream's pins (the versions are in [Section 5.3](#53-install-jasna-itself)). What this branch changes on top of upstream, and why, is in [changes_vs_upstream.md](changes_vs_upstream.md).
>
> **Verified** on Ubuntu 26.04 LTS with an RTX 5080 on 2026-12-20 (`0.13.2+modi`). What was run, and the earlier bases, are in [Appendix B](#appendix-b-history-of-this-setup). Other distributions work too, but package names and the ffmpeg install steps differ.
>
> **Updating from `0.13.1+modi`?** [Section 9](#9-updating-from-0131modi) is all you need to read.
>
> **VALI is required.** You build Kruk2's VALI fork (`python_vali` 4.8.8) yourself and install it (Section 5.2). 4.8.8 is not on PyPI, and jasna's VALI decoder uses an API only the fork has. This makes the CUDA Toolkit and the FFmpeg dev packages prerequisites.
>
> **Run from source.** There is no frozen Linux binary of this fork. The released LTX weights (they are encrypted) and the supporter models (UNet 4x, SD 1.5) work only in upstream's official release. Plaintext safetensors LTX weights (the [kukkiri weights](ltx_kukkiri.md), a [model you train yourself](ltx_lora_training.md)) do run in this fork.

---

## 0. How to use this guide

The guide follows these conventions, so that a person can read it top to bottom and an AI agent can be given the steps to run and check one by one.

- **There are eight steps, S1 to S8**, run in the order of the table below. Each step is a pair of commands and an acceptance check. Do not go on to the next step until the check's commands print what is expected. When a step fails, look up the matching item (T1 to T14) under [Troubleshooting](#troubleshooting).
- **Every code block runs on its own.** Each block starts by setting `WORKSPACE` again (`$HOME/jasna-dev` when it is unset) and by a `cd`. The venv is never activated: the blocks name `.venv/bin/python` and call `uv pip` with `VIRTUAL_ENV`. No block relies on the shell state a block before it left behind (working directory, environment variables).
- **There are only two variables**: `WORKSPACE` (the work root, default `$HOME/jasna-dev`) and `CUDA_HOME` (where the CUDA Toolkit is, default `/usr/local/cuda-13.3`). To use other places, `export` them before you start.
- **Steps can be run again** (a step that is already done changes nothing). Exceptions are noted in the table.
- **At the end `scripts/check_setup.py` checks the whole setup** (S7): the dependency pins, the VALI fork's API, the GPU and its driver, ffprobe and the model files, in one run. For every failed check it names the section that fixes it, and it exits with code 1 when a check failed. After any repair, running it again is enough.

| Step | What | Kind | Time | Acceptance check |
|---|---|---|---|---|
| S1 | System packages, uv ([Section 1](#1-prerequisites)) | **needs sudo** | 2 to 5 min | `ffprobe -version` is 8.x, `nvcc --version` is 13.x |
| S2 | Clone the repository ([Section 2](#2-clone-the-repository)) | automatic | 1 min | `git -C "$WORKSPACE/jasna" branch --show-current` prints `modi` |
| S3 | Python 3.13 venv ([Section 3](#3-create-the-python-virtual-environment)) | automatic | seconds | `.venv/bin/python --version` is 3.13.x |
| S4 | Build the VALI fork wheel ([5.1](#51-install-the-build-packages), [5.2](#52-build-the-vali-fork-wheel)) | automatic (needs network) | 3 to 10 min | `vali/dist/python_vali-4.8.8-*.whl` exists |
| S5 | Install jasna ([5.3](#53-install-jasna-itself)) | automatic (downloads about 6 GB) | 5 to 15 min | `.venv/bin/python -m jasna --version` prints `0.13.2+modi` |
| S6 | Place the model weights ([Section 6](#6-place-the-model-weights-and-assets)) | **manual** (taken from upstream's release) | 5 min | the two required files are in `model_weights/` |
| S7 | Check the whole setup ([7.1](#71-checking-the-whole-setup)) | automatic | 10 s | `check_setup.py` exits with code 0 |
| S8 | Smoke run ([7.2](#72-smoke-run)) | automatic (uses the GPU) | 15 to 60 min the first time, under 1 min after that | the output has 300 frames |

Notes for handing the guide to an AI agent:

- **S1 needs sudo and S6 is manual.** Have the agent show the commands; a person runs them, or grants the permission first. The models of S6 come from upstream's release package; no command of this guide fetches them.
- **The first run of S8 compiles TensorRT engines for 15 to 60 minutes.** A log that stands still for minutes is not a fault. Use a timeout of 90 minutes or more.
- **Never run two GPU steps at once** (part of S7, and S8).
- **A person judges whether the output video is restored correctly.** The checks of this guide end at frame counts and exit codes.
- Add the optional features (Sections 6.1 to 6.4) after S1 to S8 pass.

---

## 1. Prerequisites

| Category | Requirement | Source | Notes |
|---|---|---|---|
| OS | Ubuntu 26.04 x64 (or equivalent) | n/a | Verified on 26.04, whose `apt` has ffmpeg 8 |
| Build tools | `build-essential`, `pkg-config` | apt | For building the VALI fork wheel (Section 5.2) |
| Python | **3.13 + 3.13-dev + 3.13-tk** | apt | `requires-python` is `>=3.12`, but this guide is verified with 3.13 only (Ubuntu 26.04's default `python3` = 3.14 is untested with the cu130 GPU stack). `python3.13-dev` is needed to build the VALI wheel, `python3.13-tk` to run the GUI |
| uv | latest | [astral.sh/uv](https://docs.astral.sh/uv/) | Manages the venv |
| NVIDIA driver | **580+** | distribution / NVIDIA | The startup check requires 580 or newer on Linux. The GPU needs compute capability 7.5+ |
| ffmpeg / ffprobe | **v8** (runtime CLI) | apt | The startup check requires major version 8 of `ffprobe` |
| FFmpeg 8 dev | `libavcodec-dev` and others | apt | The VALI build links against them (the runtime uses the distribution's FFmpeg libraries too) |
| CUDA Toolkit | 13.x (verified at `/usr/local/cuda-13.3`) | NVIDIA | For `nvcc` in the VALI build. Not used at runtime |

The only thing compiled is the VALI fork wheel (Section 5.2). Every other GPU package, PyAV included, installs as a wheel.

### 1.1 Install the system packages

**S1 (needs sudo).** Install the CUDA Toolkit and the NVIDIA driver separately, following NVIDIA's instructions.

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential pkg-config \
  python3.13 python3.13-dev python3.13-tk \
  ffmpeg \
  libavcodec-dev libavformat-dev libavutil-dev libswresample-dev libswscale-dev
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Acceptance check:**

```bash
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.3}"
/usr/bin/python3.13 --version                       # -> Python 3.13.x
ffprobe -version | head -1                          # -> ffprobe version 8.x
"$CUDA_HOME/bin/nvcc" --version | grep release      # -> release 13.x
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader   # -> driver 580 or newer
uv --version
```

> Right after installing `uv`, open a new shell or run `export PATH="$HOME/.local/bin:$PATH"`. apt's ffmpeg is used as a CLI only (the av wheel from PyPI bundles its own FFmpeg). The `libav*-dev` packages are there so that the VALI build can link against the distribution's FFmpeg.

---

## 2. Clone the repository

**S2.** This clones `jasna`. The VALI fork is cloned in Section 5.2.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; mkdir -p "$WORKSPACE"; cd "$WORKSPACE"
[ -d jasna/.git ] || git clone -b modi https://github.com/sh202603/jasna.git
```

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
git -C "$WORKSPACE/jasna" branch --show-current     # -> modi
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

---

## 3. Create the Python virtual environment

**S3.** Create `.venv` inside the `jasna` repository from the system's `python3.13`.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
[ -x .venv/bin/python ] || uv venv --python /usr/bin/python3.13 .venv
```

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
"$WORKSPACE/jasna/.venv/bin/python" --version       # -> Python 3.13.x
```

> **Pass `--python` as a path (`/usr/bin/python3.13`).** With a version request (`--python 3.13`) or without the option, uv may fetch a managed CPython or pick Ubuntu 26.04's default `python3` (3.14). If the venv turned out to be 3.14, `rm -rf .venv` and create it again (T5). Do not use `uv run` (it can rebuild the venv).

---

## 4. PyAV

Nothing to build. `pyproject.toml` pins `av==18.1.1`, which the install of Section 5.3 takes from PyPI. That wheel bundles an FFmpeg 8 built with recent enough nv-codec-headers and never links against the distribution's FFmpeg.

---

## 5. Install jasna

The `[nvidia]` extra pins `python_vali==4.8.8`, and 4.8.8 is not on PyPI. So you first build a wheel from Kruk2's fork ([codeberg.org/Kruk2/vali](https://codeberg.org/Kruk2/vali)) and hand it to the jasna install with `--find-links`. The order is 5.1, 5.2, 5.3, 5.4.

### 5.1 Install the build packages

**First half of S4.**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install cmake ninja scikit-build "setuptools<81"
```

A venv made by `uv venv` has no setuptools. vali's `setup.py` imports `pkg_resources`, so pin `setuptools<81`, which still has it.

### 5.2 Build the VALI fork wheel

**Second half of S4.** Native decoding tries the VALI NVDEC decoder first and escalates to PyAV when it cannot be used (environment variable `JASNA_DECODE_BACKEND` = `auto` / `vali` / `pyav-hw` / `pyav-sw`, default `auto`). jasna's VALI decoder uses `DecodeSingleSurfaceAsyncDetailed`, an API only the fork has.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.3}"; cd "$WORKSPACE"
[ -d vali/.git ] || git clone https://codeberg.org/Kruk2/vali.git
cd vali
git fetch --quiet origin && git checkout fc39271      # = the 4.8.8 pin
git submodule update --init --recursive
if ! ls dist/python_vali-4.8.8-cp313-*.whl >/dev/null 2>&1; then
  rm -rf _skbuild
  CUDACXX="$CUDA_HOME/bin/nvcc" \
  CUDAToolkit_ROOT="$CUDA_HOME" \
  CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc" \
  VIRTUAL_ENV="$WORKSPACE/jasna/.venv" \
    uv build --wheel --no-build-isolation
fi
```

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
ls "$WORKSPACE"/vali/dist/python_vali-4.8.8-cp313-*.whl     # -> one wheel
```

- The distribution's `/usr/bin/nvcc` alone does not satisfy CMake's `FindCUDAToolkit`, hence the explicit toolkit paths.
- `--no-build-isolation` makes the build use the setuptools installed into the venv in Section 5.1.
- CMake downloads pybind11 during the build, so it needs a network connection.
- The wheel links against the distribution's FFmpeg and bundles nothing.
- An existing wheel is not rebuilt. To rebuild, delete the wheel in `dist/` first.

### 5.3 Install jasna itself

**S5.** The GPU stack of the `nvidia` extra is `torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` / `tensorrt==10.16.1.11` / `torch-tensorrt==2.12.0` / `nvidia-vfx==0.2.0.0` / `comfy-kitchen==0.2.38` / `python_vali==4.8.8`. Some of it is not on the default PyPI, so the command names the place of the Section 5.2 wheel and the PyTorch cu130 index.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -m jasna --version                 # -> 0.13.2+modi
.venv/bin/python -c "import python_vali as v; print(hasattr(v.PyDecoder, 'DecodeSingleSurfaceAsyncDetailed'))"   # -> True
```

Why each flag is there:

- `--find-links "$WORKSPACE/vali/dist"`: where the `python_vali-4.8.8` wheel of Section 5.2 is. Without it `python_vali==4.8.8` cannot be resolved and the install fails (T6).
- `--extra-index-url https://download.pytorch.org/whl/cu130`: where the `torch+cu130` / `torch-tensorrt+cu130` wheels are (T8).
- `--index-strategy unsafe-best-match`: lets `torch-tensorrt==2.12.0` be met by the index's local-version release `2.12.0+cu130` (T9).
- `--prerelease=allow`: a transitive dependency (`nvidia-cuda-runtime-cu13`) is a prerelease.
- Without `[nvidia]` torch is not installed and jasna does not start. `[dev]` installs `nuitka`, `pytest`, `pytest-cov`, `scikit-build`, `cmake` and `ninja`.

If the VALI check prints `False`, a wheel that is not the fork's is installed. Reinstall the Section 5.2 wheel:

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install --force-reinstall --no-deps "$WORKSPACE"/vali/dist/python_vali-4.8.8-*.whl
```

The PyPI entry of `nvidia-vfx` 0.2.0.0 is a 4 KB shell that fetches the real wheel (443 MB) from `pypi.nvidia.com` during the install, so no extra index is needed.

### 5.4 Optional: reading a BasicVSR++ checkpoint saved by the trainer (mmengine)

**Normally there is nothing to do.** Upstream dropped mmengine from the dependencies in v0.13.1 and deleted the mmengine patch it bundled. The BasicVSR++ weights upstream distributes (Section 6) hold tensors only and load without mmengine.

mmengine is needed only when you pass a checkpoint saved by Lada's trainer (the original Lada releases, a model you trained yourself) as it is: either you pass it to `--restoration-model-path`, or the default file you placed in `model_weights/` is the 287 MB full file. Such a file holds objects of the training log, and loading it uses mmengine's classes. Without mmengine, jasna stops with an error that shows the install command. `check_setup.py` of Section 7.1 tells which format the default file has, in its `restoration model` line.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install mmengine==0.10.7
```

**Pass when:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -c "import mmengine.logging; print(mmengine.__version__)"   # -> 0.10.7
```

> No patch is needed. The (patched) mmengine in a venv of `0.13.0+modi` or older can stay as it is. If you would rather not install it, convert the checkpoint to a file that holds tensors only ([Appendix A of models.md](models.md)).

### 5.5 YOLO detection models need no extra package

For the YOLO detection models (`lada-yolo-*`, `zelefans-vr-yolo-v2`), ultralytics (a regular dependency) exports ONNX before the TensorRT engine is built. No extra package is needed. The RF-DETR models are prebuilt `.onnx` files that TensorRT parses directly.

---

## 6. Place the model weights and assets

**S6 (manual).** Put the following files into `$WORKSPACE/jasna/model_weights/` (take them from upstream's release package).

| File | Required | Use |
|---|---|---|
| `lada_mosaic_restoration_model_generic_v1.2.pth` | **required** | BasicVSR++ restoration model (the 78 MB regular file. The 287 MB full file of the same name is in the format the trainer saves and needs mmengine to load, Section 5.4. The difference is in [Appendix A of models.md](models.md#appendix-a-converting-a-restoration-model-that-weights_onlytrue-cannot-load)) |
| `rfdetr-v6.onnx` | **required** | The default detection model |
| `rfdetr-v6-large.onnx`, `rfdetr-vr-v1.onnx` | optional | Detection models for 4K and for VR180 |
| `lada_mosaic_detection_model_v4_fast.pt` | optional | YOLO detection model |
| `lada_vr_mosaic_detection_model_v2_accurate.pt` | optional | YOLO detection model for VR180 (`zelefans-vr-yolo-v2`) |

Detection models are discovered from the files present in `model_weights/`, so everything else works without the optional files. Run from source, Jasna resolves `model_weights/` by itself (Appendix A.1). To keep the files elsewhere, point the environment variable `JASNA_MODEL_WEIGHTS_DIR` at that folder. The two test clips ship with the repository (`assets/test_clip1_1080p.mp4`, `test_clip1_2160p.mp4`).

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
ls -l model_weights/lada_mosaic_restoration_model_generic_v1.2.pth model_weights/rfdetr-v6.onnx assets/test_clip1_1080p.mp4
```

Sections 6.1 to 6.4 below are optional features. Add them after S1 to S8 pass.

### 6.1 Optional: RIFE frame interpolation model (for `--frame-generation`)

Needed only for frame generation (`--frame-generation {2x,4x}`) with the `rife` backend (`--frame-generation-backend rife`). The default `rtx` backend runs on RTX 40 series and newer GPUs and needs no weights. The RIFE weights are not bundled (non-commercial clause), so make a TorchScript checkpoint with `scripts/make_rife_torchscript.py`.

1. Clone Practical-RIFE and download a 4.x model package (v4.25 is verified) as its README says, so that `<repo>/train_log/` holds `RIFE_HDv3.py`, `IFNet_HDv3.py` and `flownet.pkl` (`git clone https://github.com/hzwer/Practical-RIFE`).
2. Convert it to TorchScript with jasna's venv.

   ```bash
   WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
   .venv/bin/python scripts/make_rife_torchscript.py \
       --rife-repo /path/to/Practical-RIFE \
       --output model_weights/rife.pth --validate
   ```

**Acceptance check:** `ls -l model_weights/rife.pth`. Details are in [frame_generation.md](frame_generation.md).

### 6.2 Optional: SwiftVR secondary restoration and SwiftVR distill (experimental)

SwiftVR (`--secondary-restoration swiftvr-inline`, `--upscale swiftvr`) needs a checkout of the fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR) (branch `modi`) with its own `uv sync` venv and about 20 GB of checkpoints. Nothing goes into jasna's venv. The small distilled model (`--secondary-restoration swiftvr-distill`) only needs `swiftvr-distill.pt` from [okatti/swiftvr-distill](https://huggingface.co/okatti/swiftvr-distill) in `model_weights/`. The setup steps are in [swiftvr.md](swiftvr.md#requirements).

### 6.3 Optional: RelayVSR (whole-frame upscaling and redrawing LTX windows)

RelayVSR can be used in two places: `--upscale relayvsr` (whole-frame upscaling) and `--secondary-restoration relayvsr` with an LTX model (redrawing the windows), both CLI only. It needs a checkout of the fork [`sh202603/RelayVSR`](https://github.com/sh202603/RelayVSR) (branch `windows-support`) with its own `uv sync --locked --extra cu128` venv and the weights of each scale; pass the checkout with `--relayvsr-repo`. Nothing goes into jasna's venv. The setup steps are in ["What RelayVSR needs" in worker_upscale.md](worker_upscale.md#what-relayvsr-needs), the use on LTX windows in [Section 3.4 of changes_vs_upstream.md](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr). Update a checkout you already have with `git pull`: weight streaming, which lowers the VRAM the worker takes (`--relayvsr-wan-offload`, on by default on a GPU with less than 20 GB), is in the fork since `d21ecae` of 2026-12-06, and the faster INT8 settings (`--relayvsr-fast`, on by default where the checkout has them) since `a2e5896` of 2026-12-26. Neither changed the dependencies, so `uv sync` need not be run again.

### 6.4 Optional: kukkiri's LTX weights

The LTX-2.5 weights for mosaic restoration that [kukkiri](https://github.com/treehog2/kukkiri) publishes as plaintext safetensors (`kiyo-ltx-v1.2`, `kiyo-ltx-v1.1` and `kiyo-ltx-v1`) run on jasna's LTX path once the bundled script `scripts/ltx_lora_training/convert_kukkiri_ltx.py` has converted them (CLI: `--restoration-model-name ltx --restoration-model-path <converted folder>`; GUI: convert into `model_weights/ltx-restore/`). The weights are not part of jasna; get them from their publisher (16.1 GB each for v1.2 and v1.1, 14.8 GB for v1, plus 13.4 GB for the converted transformer). Verified on a 16 GB GPU. The steps are in [ltx_kukkiri.md](ltx_kukkiri.md).

---

## 7. Run from source / check the setup

### 7.1 Checking the whole setup

**S7.** Check the whole setup in one run.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python scripts/check_setup.py; echo "exit=$?"
```

**Acceptance check:** the last line is `exit=0` (no `[FAIL]` line at all). A `[FAIL]` line names the section that fixes it after `->`. `[WARN]` means it works, but something optional is missing or an old setting is left. `[INFO]` is for reference. Add `--json` for machine-readable output.

```
[PASS] python                 3.13.18
[PASS] jasna                  0.13.2+modi
[PASS] dependencies           every pin of the [nvidia] extra is installed (torch 2.12.1+cu130)
[PASS] python_vali            4.8.8 with the fork API
[INFO] trainer checkpoints    mmengine is not installed: BasicVSR++ checkpoints saved by the trainer cannot be loaded (the published weights need no mmengine)
       -> only for such checkpoints: uv pip install mmengine==0.10.7 (docs/en/building_linux.md section 5.4)
[PASS] gpu                    NVIDIA GeForce RTX 5080, compute capability 12.0, 15 GiB
[PASS] nvidia driver          620.70.10
[PASS] ffprobe                ffprobe version 8.1.2 Copyright (c) 2007-2026 the FFmpeg developers
[PASS] tkinter                available (GUI)
[PASS] model_weights          model_weights
[INFO] rife.pth               absent (optional, for --frame-generation-backend rife)
[INFO] swiftvr-distill.pt     absent (optional, for --secondary-restoration swiftvr-distill)
[INFO] ltx native block       not prebuilt; LTX builds it on first use with the compiler on PATH
Result: 0 failed, 0 warning(s), 13 checks
```

### 7.2 Smoke run

**S8 (uses the GPU).** Process the bundled test clip (1080p, 300 frames).

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
mkdir -p "$WORKSPACE/out"
.venv/bin/python -m jasna --input assets/test_clip1_1080p.mp4 --output "$WORKSPACE/out/smoke.mp4" --log-level info
echo "exit=$?"
```

**Acceptance check:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$WORKSPACE/out/smoke.mp4"   # -> 300
```

If the log shows `Using VALI NVDEC decoder for ...`, decoding goes through the fork's VALI.

> **The first processing run is slow.** On first use the TensorRT engines are compiled for your GPU (15 to 60 minutes). They are cached next to the weights in `model_weights/` (`<model>_sub_engines/` and the like) and reused afterwards. The engine file names carry the GPU architecture (`.sm120.linux.engine` on the RTX 50 series).

### 7.3 Starting it next time

Not a step: examples of use (the third line opens the GUI window).

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
.venv/bin/python -m jasna --help
.venv/bin/python -m jasna --input in.mp4 --output out.mp4     # CLI
.venv/bin/python -m jasna                                     # GUI (no arguments)
```

> **The GUI starts with `python -m jasna` (no arguments).** The `jasna` console script is wired straight to `jasna.main:main` and does not pass through the GUI dispatch (`jasna/__main__.py`), not even without arguments. Starting the CLI with `python -m jasna` is recommended as well: the console script skips what `__main__.py` sets up first (`CUDA_MODULE_LOADING=LAZY`, the guard that stops multiprocessing children).
>
> `jasna --update` and the GUI's update notice are for upstream's releases and do not apply to this fork. Update with git (at the next rebase, follow the update section of the guide of that time).

`ffmpeg` / `ffprobe` (v8) are taken from the system `PATH`. The install path must be ASCII only (enforced at startup).

---

## 8. Packaging / frozen build

For now there is **no public way to produce a packaged, frozen Linux binary from this fork.** Upstream's packaging tooling lives in a private submodule (`jasna/protection`) that this public fork does not contain. The fork's own experimental Nuitka script (`scripts/build_nuitka.py`, [frozen_build.md](frozen_build.md)) is Windows-only. If you need a packaged binary, use the official release of upstream Kruk2/jasna.

---

## 9. Updating from `0.13.1+modi`

How to update a setup of `0.13.1+modi` (the upstream v0.13.1 base) to `0.13.2+modi`. A new setup does not need this section. When you update from `0.13.0+modi`, read [Section 9.6](#96-updating-from-0130modi) first; from `0.12.4+modi` or older, read [Section 9.7](#97-updating-from-0124modi-or-older) first.

**Before you update:**

- **Finish interrupted LTX jobs first.** Progress saved by `0.13.1+modi` (`.<output name>.jasna-resume`) cannot be used by `0.13.2+modi`, so after the update such a job starts from the beginning (Section 9.3).
- **Nothing has to be built again.** The venv is updated in place with the command of Section 9.2. The VALI wheel, the TensorRT engines, the model weights, converted kukkiri folders and the RelayVSR and SwiftVR checkouts stay as they are.
- **No feature and no option was removed.** Section 9.3 lists where the same command now gives a different result: read it before you update.
- **If `modi` carries your own commits**, the `git pull --ff-only` of Section 9.1 stops without changing anything. Bring the update in with `git merge origin/modi` then.

### 9.1 Update the code

`0.13.2+modi` is `0.13.1+modi` with upstream v0.13.2 merged in. The history was not rebuilt, so a fast-forward `git pull` updates the checkout.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git status --short --untracked-files=no      # your own changes, if any, show up here
git fetch origin --tags
git checkout modi
git pull --ff-only origin modi
```

**Pass when:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

> `git pull --ff-only` stops with `Not possible to fast-forward` when `modi` carries your own commits. Nothing has changed at that point: bring the update in with `git merge origin/modi`, or move your commits to another branch and run it again. When uncommitted changes touch a file the update changes, git also stops without changing anything. The last state of `0.13.1+modi` can always be taken from the tag `modi-v0131-final`.

### 9.2 Update the venv

Run the install command of Section 5.3 again as it is. Neither the pins of the GPU stack nor any other dependency changed. What is replaced is jasna itself (the version it shows).

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

- **No VALI rebuild** (the fork is still pinned at `fc39271`).
- **The native LTX block is rebuilt automatically by the next LTX run.** Every source file gained a license notice; what the code does is unchanged. As on the first run, this needs the compiler on PATH.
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

- **`check_setup.py` exits with 0** and its `jasna` line shows `0.13.2+modi`.
- **Section 7.2 starts without compiling TensorRT engines and ends within a minute** (as seen on Linux: 5 seconds on an RTX 5080). If a compilation does start, let it finish.
- **If you use LTX**: the first LTX job after the update takes longer, because the native block and the kernels are built again (on an RTX 5080 the trial run of the bundled test clip took 47 seconds, then 20 seconds from the second run on).

### 9.5 Going back

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git checkout modi-v0131-final
VIRTUAL_ENV="$PWD/.venv" uv pip install -e '.[dev,nvidia]' \
    --find-links "$WORKSPACE/vali/dist" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    --prerelease=allow
```

The dependencies are the same, so this command alone brings the venv back. To use both versions side by side, do not move one venv back and forth: check the old version out into a directory of its own with `git worktree add ../jasna-0131 modi-v0131-final` and give it its own venv.

### 9.6 Updating from `0.13.0+modi`

The `modi` branch was rebuilt on top of v0.13.1 at `0.13.1+modi`, so a fast-forward cannot update a checkout of `0.13.0+modi`. In place of Section 9.1, reset to `origin/modi` with the block below, then run Sections 9.2 and 9.4.

**Save your own changes to `modi` first.** The block removes your own commits and uncommitted changes from the working tree.

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna"
git status --short --untracked-files=no      # must print nothing; if it does, save your changes first
git fetch origin --tags
git branch -f modi-before-v0131 modi         # to be safe, give the current state a name
git checkout modi
git reset --hard origin/modi
```

**Pass when:**

```bash
WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"
grep -n '^__version__' "$WORKSPACE/jasna/jasna/__init__.py"   # -> "0.13.2+modi"
```

> `git reset --hard` removes your own commits on `modi` and your uncommitted changes from the working tree. Keep what you need on `modi-before-v0131` above or on another branch before you run it. The last state of `0.13.0+modi` can always be taken from the tag `modi-v0130-final`.

On top of Section 9.3, the following changed. The full list is in [Appendix D of changes_vs_upstream.md](changes_vs_upstream.md#appendix-d-changes-since-0130modi).

- **The venv**: besides jasna itself, the command of Section 9.2 installs `ruff`, which the `dev` extra gained.
- **mmengine is no longer a dependency.** The mmengine of an existing venv is not removed; it stays. Keeping it lets you go on reading BasicVSR++ checkpoints saved by the trainer (Section 5.4). If you do not use them, remove it with `VIRTUAL_ENV="$PWD/.venv" uv pip uninstall mmengine`. If the default restoration model in `model_weights/` is the 287 MB full file, however, removing mmengine stops every default run. Look at the `restoration model` line of `check_setup.py` first (no such line means the 78 MB regular file, and mmengine can go).
- **The native LTX block is rebuilt automatically by the next LTX run** (its sources changed; as on the first run, this needs the compiler on PATH).
- **`--ltx-auto-split` is now on by default** (an upstream change: mosaics lower than 9% of the frame height are restored by BasicVSR++). A command that restored with LTX alone takes the same path as before with `--ltx-auto-split 0`. In the GUI this is the "LTX only for big mosaics" setting, and its new default is on. A preset saved with `0.13.0+modi` loads with the value it was saved with.
- **Redrawing LTX windows** (an LTX model with `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`) does not go with auto split. When `--ltx-auto-split` is not written, it is turned off for the job and one line says so. A value above 0 is an error. Earlier commands run as they are.
- **`--ltx-previous-models` is gone.** Use the model names `--restoration-model-name ltx-v1` (2-step) or `ltx-4step-v1` (4-step) instead. A kukkiri folder that still has the `alpha1` names is renamed or read as `ltx-v1` ([ltx_kukkiri.md](ltx_kukkiri.md#using-a-folder-converted-with-0124modi)).
- **If you run jasna from scripts**, two more things change. A run with `--restoration-model-name none` alone no longer ends with an error: it re-encodes the video. An LTX job with a `--temporal-overlap` other than the default prints a warning that it has no effect (the run goes on).
- **kukkiri weights**: a converted folder (one with the `alpha2` names) works without converting again. Only if you want the newer `kiyo-ltx-v1.2`, which kukkiri recommends, download the files you lack (with only v1 at hand, two files of 14.7 GB together; with the source files of v1.1, just the LoRA of 1.3 GB) and convert them into a folder of their own with `--kiyo v1.2` ([ltx_kukkiri.md](ltx_kukkiri.md)). Folders you converted before can stay.
- **If you use RelayVSR**: a RelayVSR checkout at `d21ecae` (2026-12-06) or newer needs no update. Updated to `a2e5896` (2026-12-26) or newer, it runs with the INT8 settings by default (faster, with slightly different frames; `--relayvsr-fast off` behaves as before). Update a checkout older than `d21ecae` with `git pull` ([worker_upscale.md](worker_upscale.md)).
- **`check_setup.py`**: the `[INFO] trainer checkpoints` line says whether mmengine is still installed.

To go back to `0.13.0+modi`, use the tag `modi-v0130-final` in the command of Section 9.5. If you removed mmengine, this command installs it again. `0.13.0+modi` uses mmengine with a patch, so run Section 5.4 of this guide as it is at the tag `modi-v0130-final`. To use both versions side by side, do not move one venv back and forth: check the old version out into a directory of its own with `git worktree add ../jasna-0130 modi-v0130-final` and give it its own venv.

### 9.7 Updating from `0.12.4+modi` or older

`0.13.0+modi` removed several of the fork's features (SeedVR2, FlashVSR, the offline three-phase SwiftVR mode, `--ltx-crop-vsr`, the torchcodec backend, `--fp8-recon`, the TensorRT-RTX flavor, A/B model comparison, `jasna-postprocess`), so first check in [Appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi) that the features you use are still there. If you need a removed feature, do not update: stay on the tag `modi-v0124-final` ([C.4](changes_vs_upstream.md#c4-staying-on-0124modi)).

To update, do the following on top of Section 9.6 (which sends you on to Sections 9.2 and 9.4).

- **A venv made with the `nvidia-rtx` extra (the TensorRT-RTX flavor) cannot be used.** Create it again from Section 3 (`rm -rf .venv`). In any other venv the command of Section 9.2 replaces `av` (18.1.0 to 18.1.1) and `opencv-python` (4.13 to 5.1.x). `torchcodec` and `nvidia-cudnn-frontend` do no harm if they stay.
- **Converted kukkiri folders**: the file name of the 2-step transformer changed from `alpha1` to `alpha2`. Rename it, or read the folder with `--restoration-model-name ltx-v1`.

  ```bash
  WORKSPACE="${WORKSPACE:-$HOME/jasna-dev}"; cd "$WORKSPACE/jasna/model_weights"
  for d in ltx-kukkiri ltx-restore; do
    for f in "$d"/ltx-restore-alpha1-distill2-*.safetensors; do [ -e "$f" ] && mv -n "$f" "${f/alpha1/alpha2}"; done
  done
  ```

- **TensorRT-RTX engines**: the files with `.rtx` in their names in `model_weights/` are no longer used. You may delete them.
- **Replacing commands**: see the [mapping table in Appendix C.2](changes_vs_upstream.md#c2-mapping-of-old-commands) and [C.3](changes_vs_upstream.md#c3-changes-in-default-behavior).
- **GUI presets** load as they are. The values of removed settings are dropped on load.

`check_setup.py` also reports kukkiri folders that are not renamed, leftover `.rtx` engines and old console scripts.

---

## Troubleshooting

Each item reads "symptom, cause, fix". The numbers are referred to from the step table and from `check_setup.py`'s hints.

### PyAV / FFmpeg

- **T1: `ValueError: hevc_nvenc did not accept encoder option(s): ['lookahead_level']` right after encoding starts**
  The av wheel links against an FFmpeg built with old nv-codec-headers (an old self-built wheel is left). Run the install of Section 5.3 again.
- **T2: The encoder or decoder fails at init with a `TypeError` about `current_ctx` or similar**
  av is still 18.0.0. Run the install of Section 5.3 again.
- **T3: Jasna refuses to start: wrong ffprobe version**
  The startup check requires major version 8 of `ffprobe`. Install ffmpeg 8 from `apt` (Section 1.1).

### Environment / Python

- **T4: `ModuleNotFoundError: No module named 'tkinter'` when the GUI starts**
  `sudo apt-get install -y python3.13-tk` (`python3-tk` is for another interpreter). The CLI works without it.
- **T5: The venv's Python is 3.14**
  `rm -rf .venv` and redo Section 3 (pass `--python /usr/bin/python3.13` as a path).

### jasna install

- **T6: `uv pip install -e .[dev,nvidia]` cannot resolve `python_vali==4.8.8`**
  4.8.8 is not on PyPI. Build the wheel in Section 5.2 and run again with `--find-links "$WORKSPACE/vali/dist"`.
- **T7: The VALI build fails with `ModuleNotFoundError: No module named 'pkg_resources'`**
  setuptools 81 or newer is installed. Run Section 5.1 again.
- **T8: The install fails with `no version of torch==2.12.1+cu130`**
  `--extra-index-url https://download.pytorch.org/whl/cu130` is missing.
- **T9: `torch-tensorrt==2.12.0+cu130 ... unsatisfiable`**
  `--index-strategy unsafe-best-match --prerelease=allow` is missing.
- **T10: The BasicVSR++ weights stop with `holds objects of the 'mmengine' module, which is not installed`**
  The file being loaded is a checkpoint saved by the trainer (one you passed to `--restoration-model-path`, or the 287 MB full file placed as the default model). mmengine is no dependency from the v0.13.1 base on: install it with the command of Section 5.4, or convert the file to one that holds tensors only ([Appendix A of models.md](models.md)).

### Runtime

- **T11: Jasna raises `FileNotFoundError` for a `.pth` / `.onnx` / `.pt`**
  A file is missing from `model_weights/`, or the resolver looks elsewhere. Put the weights of Section 6 into `$WORKSPACE/jasna/model_weights/`, or set `JASNA_MODEL_WEIGHTS_DIR` to the folder that holds them.
- **T12: The LTX model files are not found (a kukkiri folder converted with `0.12.4+modi`)**
  The file name of the 2-step transformer changed to `alpha2`. Rename it as in Section 9.6, or read the folder with `--restoration-model-name ltx-v1`.
- **T13: `--frame-generation-backend rtx` is not available**
  The effect needs an RTX 40 series or newer GPU and driver 570.190 or newer / 580.82 or newer / 590.44 or newer. On other GPUs use `--frame-generation-backend rife` (Section 6.1).
- **T14: After a fatal CUDA error, running again fails at CUDA initialization (`Error 807` under MPS)**
  After a crash the main process can stay behind and keep its CUDA context. Kill the leftover jasna process, then run again.

---

## Appendix A: branch changes this setup relies on

The following changes are already in the branch's source. No patch is applied to the venv (upstream deleted the mmengine patch in v0.13.1). All of the branch's changes are in [changes_vs_upstream.md](changes_vs_upstream.md).

### A.1 Automatic resolution of the `model_weights/` directory

`jasna/model_weights_resolver.py` looks for `model_weights/` in this order: the environment variable `JASNA_MODEL_WEIGHTS_DIR`, next to the executable (frozen builds only), the current directory, next to the `jasna` package (the source tree). The CLI, the detection model registry, the engine paths and the GUI go through it, so the CLI runs from any directory and Section 6 only has to place files.

### A.2 The first-run wizard on Linux/X11

The first-run wizard calls upstream's `grab_modal()` 250 ms late (`jasna/gui/wizard.py`). A modal grab that comes before the widgets are drawn leaves a non-resizable `CTkToplevel` blank under some X11 window managers.

---

## Appendix B: history of this setup

How the from-source steps changed with each base, and when this guide was verified (newest first). Steps that are no longer needed are kept as a summary only; their full text is in this file's git history. Older entries name features that `0.13.0+modi` removed (torchcodec, FP8, FlashVSR, SeedVR2, `--ltx-crop-vsr`, `jasna-postprocess`) and refer to the Appendix A.3 of their time (the TensorRT runtime preload of RTX Super Res, which is upstream's implementation again and no longer a difference).

- **v0.13.2 base (Linux verified 2026-12-20, RTX 5080, Ubuntu 26.04, driver 620.70.10)**: no pin change, no VALI rebuild (`fc39271`), no engine recompilation. The setup steps (Sections 2 to 7) are unchanged. Section 9 was rewritten as the update from `0.13.1+modi`. The history was not rewritten at this base, so the code is updated with `git pull --ff-only`. The update from `0.13.0+modi` moved to Section 9.6 and the one from older bases to Section 9.7. Verified: in a clone at `0.13.1+modi` the command of Section 9.1 fast-forwards, stops with `Not possible to fast-forward` when the clone has a commit of its own, and stops without changing anything when a file the update touches has an uncommitted change. The command of Section 9.2 on an existing venv (`0.13.1+modi`) replaced only jasna itself. After the update, `check_setup.py` of Section 7.1 exits 0 (`[PASS] jasna 0.13.2+modi`) and Section 7.2 writes 300 frames in 5 s. The sources of the native LTX block gained license headers, so the first LTX job after the update builds it again (47 s for a trial, 20 s from the second one). Progress of an LTX job interrupted under `0.13.1+modi` cannot be used (Section 9.3). A setup in a new working folder (Sections 2 to 7.2) and Section 1.1 were not run at this base. The full tests and the CLI checks are in Appendix B of [changes_vs_upstream.md](changes_vs_upstream.md).
- **v0.13.1 base (Linux verified 2026-12-14, RTX 5080, Ubuntu 26.04, driver 620.70.10)**: no pin change, no VALI rebuild (`fc39271`), no engine recompilation. Upstream dropped mmengine from the dependencies and deleted the bundled patch, so Section 5.4 (the mmengine patch) became an optional step (plain `mmengine==0.10.7`, only for people who load checkpoints saved by the trainer). ruff joined the `dev` extra. Section 9 was rewritten as the update from `0.13.0+modi`. `scripts/check_setup.py` no longer checks the mmengine patch; it fails only when the default restoration model is in the format the trainer saves (the 287 MB full file) and mmengine is missing. The table of Section 6 said the full file "loads too" and now says that it needs mmengine. Verification: in a new working folder, the code blocks of Sections 2 to 5.3 were run in order as they are and every pass check held (the VALI wheel build and the install; the resulting venv has no mmengine). The default restoration model in this machine's `model_weights/` is the full file, so at that point `check_setup.py` of Section 7.1 reports `[FAIL] restoration model` and points to Section 5.4, and Section 7.2 stops with the error that names the install command. After Section 5.4, `check_setup.py` exits 0 and Section 7.2 writes 300 frames through the VALI path (the full file loads with an unpatched mmengine 0.10.7 on torch 2.12.1). With a folder holding a file in the format of the 78 MB regular one, `check_setup.py` exits 0 without mmengine (the sample output of Section 7.1). Running the command of Section 9.2 on an existing venv (`0.13.0+modi`) replaces only jasna itself (checked with `--dry-run`; ruff had been installed before). Section 1.1 (apt, sudo) was not run. Progress saved by an LTX job interrupted under `0.13.0+modi` cannot be used (Section 9.3). The full test run and the CLI checks are in Appendix B of [changes_vs_upstream.md](changes_vs_upstream.md).
- **v0.13.0 base (Linux verified 2026-12-06, RTX 5080, Ubuntu 26.04)**: two pin changes, `av` 18.1.0 to 18.1.1 (18.1.0 was yanked from PyPI) and `opencv-python` 4.13 to 5.1.x. No native code change, no VALI rebuild (`fc39271`), no engine recompilation. The bundled mmengine patch is now the same file as upstream's (an existing venv needs no re-patching). On this base the fork's features were consolidated ([Appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi)); the FlashVSR and SeedVR2 sections and what this guide said about the `nvidia-rtx` extra and torchcodec are gone. The guide was restructured as well: the steps are numbered S1 to S8 and each has an acceptance check, every code block runs on its own, and the whole-setup check `scripts/check_setup.py` (Section 7.1) and the update steps from `0.12.4+modi` (Section 9) were added. The optional sections were renumbered 6.1 to 6.4. Verification: in a fresh workspace the code blocks of Sections 2 to 7.2 were run in order exactly as written, and every acceptance check passed (the VALI wheel build, the install, the mmengine patch, `check_setup.py` exiting with 0, 300 frames from the test clip, `Using VALI NVDEC decoder` in the log; the model weights were an existing folder, so no engine was compiled). Running the same blocks a second time changes nothing and ends in 6 s. Section 1.1 (apt, sudo) and Section 9 (the update) were not run. The full test suite and the CLI verification are in Appendix B of [changes_vs_upstream.md](changes_vs_upstream.md).
- **v0.12.4 base (Linux verified 2026-11-27, RTX 5080)**: no pin change, no native code change, no VALI rebuild (`fc39271`); an existing venv only needs `uv pip install --no-deps -e .` for the version. TensorRT engine names now carry the GPU architecture (`.sm120.linux`); existing engines are renamed on first use when they still load, so nothing recompiles on a single-GPU PC.
- **v0.12.3 base (Linux verified 2026-11-15, RTX 5080, Ubuntu 26.04)**: no pin change, no native code change, no engine recompilation, no VALI rebuild (`fc39271`). An existing venv works as is (`uv pip install --no-deps -e .` refreshes the reported version). Of upstream's whole-video upscaling (`--upscale`), `span` and `realplksr` need their weights (`span-nomosuni-2x.safetensors`, `realplksr-nomoswebphoto-4x.safetensors`; sources in `assets/THIRD_PARTY_MODELS.md`) in `model_weights/`; `rtx-super-res` needs none. What was verified: [changes_vs_upstream.md](changes_vs_upstream.md) Appendix B.
- **v0.12.2 base (Linux verified 2026-11-07, RTX 5080, Ubuntu 26.04)**: two new runtime dependencies, `jeepney` on Linux and `pystray` on Windows (the tray icon): `uv pip install -e .[dev,nvidia]` adds them to an existing venv. No other pin change, no native code change, no engine recompile and no VALI rebuild (`fc39271`). The optional torchcodec extra was tried at 0.17.0+cu130 (`uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 torchcodec==0.17.0`; 0.14 and later run on torch 2.11+). modi's torchcodec flags are now `--video-decode-backend` / `--video-encode-backend`, and frame generation is `--frame-generation` with `--frame-generation-backend` (see [frame_generation.md](frame_generation.md)).
- **v0.12.1 base (verified 2026-11-02, RTX 5080, Ubuntu 26.04)**: one new dependency floor, `safetensors>=0.6` (an existing venv with an older one needs `uv pip install 'safetensors>=0.6'`; the venv here already had 0.8.0rc0); the other pins are unchanged, so no engine recompile. The VALI fork moves to `fc39271` (Section 5.2): rebuild the wheel and reinstall it with `--reinstall`, since its version stays 4.8.8. Upstream's delta is large (437 commits; details in [changes_vs_upstream.md](changes_vs_upstream.md), Appendix B). Verified 2026-11-02: the full test suite fails where pristine upstream fails, apart from display-dependent Tk layout tests that flip either way; the CLI e2e matrix of every modi feature (23 cases, including the mid-GOP-cut MP4 through VALI and PyAV) completes; the LTX GPU tests pass.
- **v0.11.3 base (verified 2026-10-22, RTX 5080, Ubuntu 26.04)**: no pin change (`pyproject.toml` differs from v0.11.2 only in the version), no native code change, no engine recompile and no VALI rebuild: a `0.11.2+modi` venv runs it as is. Upstream's delta is the LTX 2-step / 4-step models with faster VAE passes, the scene-cut detector's repeated-frame handling, PyAV's FFmpeg log hook left off and tolerant metadata decoding (details in [changes_vs_upstream.md](changes_vs_upstream.md), Appendix B). Verified 2026-10-22: the full test suite fails in the same 125 tests as pristine upstream (none modi-only), the CLI e2e matrix of every modi feature completes, and the `--ltx-crop-vsr` GPU test passes.
- **v0.11.2 base (verified 2026-10-18, RTX 5080, Ubuntu 26.04)**: the only pin change is `comfy-kitchen` 0.2.36 to 0.2.38 (kernel changes below SM 8.9 only; `uv pip install comfy-kitchen==0.2.38` in an existing venv is enough); upstream adds the LTX less-overlap mode and a hard-disk install warning. No VALI rebuild (still `0e5c01e`) and no engine recompile. Verification (Linux, RTX 5080, 2026-10-18): the full test suite from a checkout with the model weights, compared with pristine upstream `b623466f` under the same deselect and timeout, fails only where upstream fails (protection, the native LTX build with gcc-15, the display environment, ultralytics); a CLI run of every modi feature on the 10 s test clip (BasicVSR++ with and without FP8, torchcodec, fMP4, RTX Super Res, SwiftVR distill, SwiftVR offline, SeedVR2, RIFE and RTX frame generation, `--segments`, `--ltx-crop-vsr swiftvr-distill` on the 30 s probe clip, `--ltx-trial` with both hops, and the LTX + frame-gen rejection); the hard-disk check returns False on this NVMe install; and `comfy-kitchen` 0.2.38 installed into the existing venv with the kitchen-related tests passing. Known trap: the full suite from a checkout **without** `model_weights/` aborts the pytest process at `tests/test_fp8_upsample.py::test_fp8_forward_parity_small` (`cudnn.create_handle()` aborts; exit 134); it is not new (the v0.11.1 base does the same) and does not reproduce in isolation.
- **v0.11.1 base (verified 2026-10-16, RTX 5080, Ubuntu 26.04)**: upstream pins torch 2.12.1 / torchvision 0.27.1, adds `comfy-kitchen==0.2.36` and `ultralytics>=8.4.96` (whose YOLO export needs neither onnxruntime nor onnxslim, so Section 5.5 shrank to a note), pins `av==18.1.0` exactly, and selects the decode backend only through `JASNA_DECODE_BACKEND` (the in-code `DECODE_BACKEND` toggle is gone). The VALI fork wheel was rebuilt at Kruk2's `0e5c01e` (4.8.8 with the ASF/VC-1 timestamp fixes and the decoder-open GIL release). Verification: the full pytest suite compared with pristine upstream under the same deselect and timeout (every remaining failure also fails upstream), end-to-end CLI runs of the modi features (native and torchcodec backends, FP8, frame generation, SeedVR2, FlashVSR inline, SwiftVR inline / offline / distill, `--ltx-crop-vsr`, segments, streaming), and the VALI fork wheel active on both decode passes. The same day, since `python_vali==4.8.8` is not on PyPI (a fresh venv cannot resolve `[nvidia]`), VALI became a required step and Section 5 was reordered: build packages (including setuptools<81), the VALI wheel build, the jasna install with `--find-links`, then the mmengine patch. For the mmengine patch, the version upstream changed to `weights_only=True` in `7c64105` was found to break loading the full `v1.2.pth` in a source run, so the fork keeps shipping it with `False` (the section now describes all four files). The new Section 5 was then run end to end from an empty venv and a fresh vali clone: `[nvidia]` resolved through `--find-links`, `DecodeSingleSurfaceAsyncDetailed` was `True`, and after the mmengine patch `load_model()` read `v1.2.pth`.
- **nvidia-vfx 0.2.0.0 pin (2026-10-03)**: the branch pins `nvidia-vfx==0.2.0.0` (upstream leaves it unpinned) for the `VideoFrameGeneration` effect behind `--frame-generation-backend rtx`. 0.2.0.0 no longer bundles TensorRT, which ends the `libnvinfer.so.10` clash of Appendix A.3, and its Linux wheel shrinks from about 1.1 GB to 443 MB. Venvs created earlier hold 0.1.0.1: `uv pip install nvidia-vfx==0.2.0.0`.
- **PyAV from PyPI (2026-08-24)**: av 18.1.0 reached PyPI with the current_ctx API and the explicit CUDA stream support the encoder uses, ending the interim procedure of building a wheel from PyAV main (commit `f6f0a5e`, linked against a BtbN FFmpeg 8.1 shared build and vendored with auditwheel). That interim wheel reports `18.0.0`; the Section 5 install replaces it, or `uv pip install "av>=18.1"` does so at once. Verified with the official wheel on Linux: the media-layer suite and the full-pipeline e2e including NVDEC decode and NVENC encode.
- **v0.10.0 base (2026-08-13)**: the `JASNA_DECODE_BACKEND` environment variable (`auto` / `vali` / `pyav-hw` / `pyav-sw`); `python_vali` pinned at 4.8.8 (fork commit `f4a67f8`).
- **v0.9.1 base (verified 2026-07-30)**: the VALI NVDEC decode backend returned as an optional, self-built fork wheel (now Section 5.2; fork commit `3ad0d54` = 4.8.7 at the time). The encoder started passing a CUDA stream via `CudaContext(cuda_stream=...)`, which until av 18.1.0 required the PyAV-main wheel above. All TensorRT engines recompiled once.
- **d7a99bd base (verified 2026-07-23)**: upstream's per-language docs, locale split and composition root; no change to the setup.
- **v0.8.1 base (verified 2026-07-19)**: the GPU stack moved into the `nvidia` / `amd` extras (hence `.[dev,nvidia]`), `requires-python` relaxed to `>=3.12`, Linux driver minimum 580.
- **v0.8.0 base (verified 2026-07-18)**: upstream moved the media layer to PyAV (NVDEC/NVENC) and removed `python_vali` / `PyNvVideoCodec` from the runtime. With their native builds went every prerequisite the earlier guide needed: the CUDA Toolkit, cmake / ninja, the `libav*-dev` packages, the `FFMPEG_DIR` prefix, the `setuptools<80` pin and `mkvmerge` (the CUDA Toolkit, cmake / ninja and `libav*-dev` are needed again now that the VALI fork build is a prerequisite, Section 5.2). The Linux GUI fix of Appendix A.2 dates from this era (the `wait_visibility()` handling is upstream's; the 250 ms deferral is the branch's).

