# Building the frozen distribution (Windows, experimental)

This fork can produce a standalone frozen distribution at `dist_nuitka\jasna\` with a single `jasna.exe`: run it **with arguments** for the CLI, **without arguments** for the GUI (the console window is detached automatically). End users need no Python installation. The separate post-processing executable that sat next to it up to `0.12.4+modi` was retired in `0.13.0+modi`; `jasna.exe --restoration-model-name none` takes its place (the old commands are mapped in [appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi), and retired features remain available at the git tag `modi-v0124-final`).

Background: upstream switched its packaging from PyInstaller to Nuitka, but its packaging tooling lives in a private submodule (`jasna/protection`) and is not part of this fork. `scripts\build_nuitka.py` is this fork's own, self-contained replacement. It is currently Windows-only. The frozen build has not been verified since the rebase onto v0.13.0 (`0.13.0+modi`); the Windows verification is pending.

> **The bundle is for use on your own machines (or within your organization) — do not redistribute it to third parties.** jasna itself is AGPL-3.0, so passing the bundle on would obligate you to provide the complete corresponding source including your modifications. More restrictively, the bundle contains NVIDIA proprietary components (the TensorRT runtime libraries, `nvvfx`) whose license terms do not cleanly permit passing them on as part of this bundle. RIFE weights (`model_weights\rife*`) carry a non-commercial license and are therefore **excluded from the bundle by default**; pass `--bundle-rife` only for a build you use yourself.

---

## 1. Prerequisites

- A working **from-source setup** per [building_windows.md](building_windows.md): the venv with all runtime dependencies installed, plus the `[dev]` extra (`uv pip install -e .[dev,nvidia]`), which provides `nuitka>=2.4`. Visual Studio Build Tools (MSVC) must be available — Nuitka compiles jasna to C.
- The required model weights in `model_weights\`:
  `lada_mosaic_restoration_model_generic_v1.2.pth`, `rfdetr-v6.onnx`, `lada_mosaic_detection_model_v4_fast.pt` (every other file in `model_weights\`, such as `rfdetr-v6-large.onnx`, `rfdetr-vr-v1.onnx`, the VR YOLO weights or `swiftvr-distill.pt`, is copied too; TensorRT engines are not).
- Optional: `ffmpeg` / `ffprobe` (major version 8) and `mkvmerge` on `PATH` (`mkvmerge` has not been needed at runtime since v0.8.0; the script still bundles it when present). If found, they are bundled into `tools\` and `mkvtoolnix\` (for a shared-build ffmpeg, the DLLs in the same directory are copied to `tools\` too); if not, the build warns and the frozen app falls back to the end user's `PATH` at runtime.
- Disk: the finished distribution is **~8 GB** (torch + CUDA stack dominate).

## 2. Building

From the project root, in the venv:

```powershell
.\.venv\Scripts\python.exe scripts\build_nuitka.py               # full build
.\.venv\Scripts\python.exe scripts\build_nuitka.py --skip-nuitka # reuse the compiled exe, redo only the bundle steps
.\.venv\Scripts\python.exe scripts\build_nuitka.py --bundle-rife # also bundle RIFE weights (personal-use builds only)
```

The first build takes noticeably longer (MSVC compiles ~150 C files; results are cached by clcache, so rebuilds compile only what changed). Most of the wall-clock time is the ~8 GB copy of third-party packages.

The script ends with an automatic smoke test (`jasna.exe --version` must print the project version, `--help` must print the CLI usage). Output: `dist_nuitka\jasna\`.

## 3. How the build works

The design principle: **only jasna's own code is compiled; every third-party package is copied verbatim.**

- Nuitka runs in standalone mode on `jasna\__main__.py` with `--include-package=jasna` (jasna loads several of its own modules via `importlib`, which static analysis cannot see, so the whole package is force-included). Every third-party top-level package found in site-packages is excluded from compilation via `--nofollow-import-to` and instead copied as-is onto the distribution root.
- This works because a Nuitka standalone binary's `sys.path` is exactly its own directory: flat-copied packages import normally. The flat layout is also the contract expected by `jasna\packaging\windows_dll_paths.py`, which registers `torch\lib`, `tensorrt_libs`, `nvvfx`, `torch_tensorrt\lib`, `tools`, the top-level `*.libs` directories and a few more for DLL search at startup.
- The exe is built **console-subsystem** (`--windows-console-mode=force`) so the CLI blocks the shell and stdout/stderr work; a GUI launch calls `FreeConsole()` itself (`os_utils.drop_console_window`).
- `--deployment` is set because jasna relaunches `sys.executable` (engine-compilation subprocess, multiprocessing spawn); Nuitka's non-deployment self-execution guard would break that.

Three pitfalls the script handles — keep them in mind when touching it:

1. **Stdlib on Nuitka's no-auto-inclusion list.** Nuitka only bundles stdlib modules that *compiled* code imports. Imports made at runtime by the flat-copied packages (e.g. torch importing `unittest.mock` and `uuid`) are invisible to it, and a large blacklist (`unittest`, `uuid`, `logging`, `socket`, `ssl`, ...) is never auto-included. The script therefore includes everything on that list that exists on the platform, minus obvious junk (see `STDLIB_INCLUDE_SKIP`).
2. **`python3.dll`.** Nuitka ships `python313.dll` but not the stable-ABI forwarder `python3.dll`. Extensions built against the limited API (e.g. psutil's `_psutil_windows.pyd`) link `python3.dll` and fail to load without it. The script copies it from the base CPython installation.
3. **Non-Python files of the compiled package.** `--include-package=jasna` compiles `.py` modules only; data files and scripts inside `jasna\` are silently dropped. The script therefore copies them explicitly: every `jasna\media\*.fatbin` (the precompiled CUDA kernels: resize/normalize, YUV↔RGB, CAS, LUT, denoise, deinterlace, LTX compose; read from the dist root when frozen, and without them every decode fails on the first frame), the SwiftVR and RelayVSR worker scripts into `jasna\restorer\` (`swiftvr_inline_worker.py`, `swiftvr_frame_worker.py`, `relayvsr_frame_worker.py`; they are handed as real `.py` files to the external venv's Python), and the logo files into `assets\`.

TensorRT engines (`*.engine`, `*_sub_engines\`) are **deliberately not bundled**: they are specific to the GPU and TensorRT version and are regenerated into `model_weights\` on the end user's first run (the usual 15–60 min first-run compilation).

## 4. Distribution layout

```
dist_nuitka\jasna\
├── jasna.exe               # main entry point (args → CLI, no args → GUI)
├── python313.dll, python3.dll, vcruntime140*.dll
├── *.fatbin                # precompiled CUDA kernels (read from the dist root when frozen)
├── torch\, torchvision\, tensorrt_libs\, nvvfx\, ...
├── numpy.libs\, scipy.libs\, av.libs\    # must stay at the root (DLL search contract)
├── *.dist-info\            # kept for importlib.metadata version lookups
├── tcl\, tk\               # tkinter data (tk-inter plugin)
├── jasna\restorer\         # SwiftVR / RelayVSR worker scripts (run by the external venvs)
├── model_weights\          # weights, no engines
├── assets\                 # test clips + logos
├── tools\                  # bundled ffmpeg/ffprobe (if found at build time)
└── mkvtoolnix\             # bundled mkvmerge (if found at build time)
```

## 5. Constraints of the frozen build

- **`unet-4x`, SD1.5 inpaint and license activation do not work** — they need the private `jasna/protection` submodule, which is empty in this fork. This matches running from source; the default pipeline (detection + BasicVSR++ + rtx-super-res/tvai secondaries) is unaffected.
- **SwiftVR and RelayVSR are not bundled**: `--secondary-restoration swiftvr-inline` / `relayvsr` and `--upscale swiftvr` / `relayvsr` require the respective checkout with its own virtualenv on the end user's machine (`--swiftvr-repo`, `--relayvsr-repo`; see [swiftvr.md](swiftvr.md#requirements) and [worker_upscale.md](worker_upscale.md)), exactly as when running from source. The bundle only ships jasna's orchestration side (including the worker scripts under `jasna\restorer\`).
- **Upstream's in-place updater does not apply to a fork build.** Upstream added it in v0.13.0 (`jasna\updater.py`, `--update`, the update notice in the GUI). Its update packages are matched against the exact upstream version, so none applies to `0.13.0+modi`. The CLI's `--update` exits with `Jasna <version> is a fork build, which upstream's updates are not made for. Update it with git.` The GUI may show a notice about a newer upstream release, but it offers no in-place update. Update a fork build by rebuilding from the updated checkout.
- **Decoding goes through PyAV's NVDEC path.** The script leaves `python_vali` out of the distribution (bundling it together with its FFmpeg DLLs is untested), so the default `auto` backend skips VALI and falls back to PyAV. `JASNA_DECODE_BACKEND=vali` fails in the bundle, and VALI's corruption-tolerant decode of a source install is not used.
- The distribution must be extracted to a **user-writable, ASCII-only path** (TRT engines are written into `model_weights\` next to the exe; the ASCII requirement is the same RTX Super-Res limitation as for source installs).
- End users still need an NVIDIA GPU (compute ≥ 7.5) and driver ≥ 610 (the startup check rejects older Windows drivers). `ffmpeg`/`ffprobe` are only needed on their `PATH` if they were not bundled at build time (`mkvmerge` is not used at runtime).

## 6. Verifying a build

```powershell
cd dist_nuitka\jasna
.\jasna.exe --version                 # -> 0.13.0+modi (the script asserts the version of the installed package)
.\jasna.exe --input assets\test_clip1_1080p.mp4 --output %TEMP%\out.mkv
.\jasna.exe --input %TEMP%\out.mkv --output %TEMP%\out2x.mkv --restoration-model-name none --frame-generation 2x   # the default rtx backend needs an RTX 40 series or newer GPU; rife needs --bundle-rife weights
```

The first processing run also exercises the engine-compilation subprocess path (`jasna.exe --compile-engines ...` relaunches itself). Then double-click `jasna.exe`: the console window must disappear and the GUI appear. For a realistic end-user test, run on a machine (or shell) whose `PATH` contains neither the venv nor a CUDA Toolkit — the bundled DLLs must be picked up.

## 7. Troubleshooting

- **`Error: No compatible GPU was found for this Jasna build.` although the GPU works**: this message can be misleading. `system_requirements.check_supported_gpu()` returns the same result for a torch `ImportError`, so a torch import failure inside the frozen app (typically a missing stdlib module) is reported as a missing GPU. Check for a genuinely missing module first (see next item) before suspecting the GPU stack.
- **`ModuleNotFoundError: <stdlib module>`** — the module is on Nuitka's no-auto-inclusion list and got skipped. Remove it from `STDLIB_INCLUDE_SKIP` (or extend the include logic) in `scripts\build_nuitka.py` and rebuild; only jasna recompiles, so this is quick.
- **`ImportError: DLL load failed while importing <ext>`** — inspect the extension's imports (e.g. with `pefile`). If it links `python3.dll`, the forwarder is missing from the dist root. Otherwise a dependent DLL is not on the frozen app's search path (dist root, `torch\lib`, `*.libs`, `tools\`, System32).
- **`Missing precompiled GPU kernel`**: a `*.fatbin` file is missing from the dist root; rerun the bundle steps (`--skip-nuitka` suffices).
- **Silent wrong behavior after changing the nofollow logic** — check `build\nuitka\report.xml`: the script warns if any module was compiled from site-packages (it should never happen; third-party code must be copied, not compiled — `cv2` and friends break when compiled).
