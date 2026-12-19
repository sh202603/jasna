#!/usr/bin/env python3
# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: check a from-source setup of this fork against the build guide.

Run it with the venv's interpreter, from anywhere::

    .venv/bin/python scripts/check_setup.py            # Linux
    .venv\\Scripts\\python scripts\\check_setup.py       # Windows

Each line is one check: PASS, FAIL (the setup is broken; the hint names the guide section that
fixes it), WARN (works, but something optional is missing or stale) or INFO. The exit code is 1
when a check failed, so a script or an AI agent can loop "run, fix what failed, run again".
``--json`` prints the same results as a JSON list.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

GUIDE = "docs/en/building_windows.md" if sys.platform == "win32" else "docs/en/building_linux.md"
MIN_DRIVER = 610 if sys.platform == "win32" else 580
RESTORATION_MODEL = "lada_mosaic_restoration_model_generic_v1.2.pth"
DEFAULT_DETECTION_MODEL = "rfdetr-v6.onnx"
VALI_FORK_API = "DecodeSingleSurfaceAsyncDetailed"


@dataclass
class Result:
    check: str
    status: str  # PASS / FAIL / WARN / INFO
    detail: str
    fix: str = ""


def unmet_requirements(requirements: list[str], extra: str, installed: dict[str, str]) -> list[str]:
    """The requirements of ``extra`` (and the unconditional ones) that ``installed`` does not satisfy."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    unmet = []
    for line in requirements:
        requirement = Requirement(line)
        if requirement.marker is not None and not (
            requirement.marker.evaluate({"extra": ""}) or requirement.marker.evaluate({"extra": extra})
        ):
            continue
        version = installed.get(canonicalize_name(requirement.name))
        if version is None:
            unmet.append(f"{requirement.name} is not installed (needs {requirement.specifier or 'any version'})")
        elif not requirement.specifier.contains(version, prereleases=True):
            unmet.append(f"{requirement.name} {version} (needs {requirement.specifier})")
    return unmet


def ffprobe_major(version_output: str) -> int | None:
    """The major version in the first line of ``ffprobe -version`` (``n8.1``, ``8.0.1-0ubuntu1``, ``N-123-g..`` builds)."""
    match = re.search(r"ffprobe version n?(\d+)\.", version_output)
    return int(match.group(1)) if match else None


def _installed() -> dict[str, str]:
    from packaging.utils import canonicalize_name

    return {canonicalize_name(dist.metadata["Name"]): dist.version for dist in importlib.metadata.distributions()}


def _check_python() -> Result:
    version = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] == (3, 13):
        return Result("python", "PASS", version)
    return Result("python", "WARN", f"{version}: the guide is verified with Python 3.13 only", f"{GUIDE} section 3")


def _check_jasna() -> Result:
    try:
        version = importlib.metadata.version("jasna")
    except importlib.metadata.PackageNotFoundError:
        return Result("jasna", "FAIL", "not installed in this interpreter", f"{GUIDE} section 5.3")
    if not version.endswith("+modi"):
        return Result("jasna", "WARN", f"{version}: not a +modi build of this fork")
    return Result("jasna", "PASS", version)


def _check_requirements() -> Result:
    try:
        requirements = importlib.metadata.requires("jasna") or []
    except importlib.metadata.PackageNotFoundError:
        return Result("dependencies", "FAIL", "jasna is not installed", f"{GUIDE} section 5.3")
    installed = _installed()
    extra = "amd" if "+rocm" in installed.get("torch", "") else "nvidia"
    unmet = unmet_requirements(requirements, extra, installed)
    if unmet:
        return Result("dependencies", "FAIL", f"[{extra}] " + "; ".join(unmet), f"{GUIDE} section 5.3 (rerun the install command)")
    return Result("dependencies", "PASS", f"every pin of the [{extra}] extra is installed (torch {installed.get('torch')})")


def _check_vali() -> Result:
    if "+rocm" in _installed().get("torch", ""):
        return Result("python_vali", "INFO", "not used on AMD")
    try:
        import python_vali
    except Exception as error:  # an ImportError, or a missing FFmpeg shared library
        return Result("python_vali", "FAIL", f"import failed: {error}", f"{GUIDE} section 5.2")
    if not hasattr(python_vali.PyDecoder, VALI_FORK_API):
        return Result(
            "python_vali", "FAIL", f"this wheel lacks {VALI_FORK_API}: it is not the fork's build", f"{GUIDE} section 5.2 and 5.3"
        )
    return Result("python_vali", "PASS", f"{importlib.metadata.version('python_vali')} with the fork API")


def _check_trainer_checkpoints() -> Result:
    """mmengine is no dependency since upstream v0.13.1; only checkpoints saved by the trainer need it."""
    name = "trainer checkpoints"
    if importlib.util.find_spec("mmengine") is None:
        return Result(
            name, "INFO",
            "mmengine is not installed: BasicVSR++ checkpoints saved by the trainer cannot be loaded "
            "(the published weights need no mmengine)",
            f"only for such checkpoints: uv pip install mmengine==0.10.7 ({GUIDE} section 5.4)",
        )
    return Result(name, "INFO", f"mmengine {importlib.metadata.version('mmengine')} is installed: checkpoints saved by the trainer load")


def saved_by_trainer(path: Path) -> bool:
    """Whether a checkpoint holds more than tensors, which is what the Lada / mmengine trainer writes
    (the 287 MB "full" file of the original Lada release is one). The weights-only loader refuses
    such a file, and Jasna then loads it the way mmengine did, which needs mmengine."""
    import pickle

    import torch

    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        if "Unsupported global" not in str(error):
            raise  # no checkpoint at all, which the loader reports the same way
        return True
    return False


def restoration_model_result(path: Path, mmengine_installed: bool) -> Result | None:
    """The default restoration model is loaded by every default run, so a trainer-saved file without
    mmengine is a broken setup and not the optional case of ``_check_trainer_checkpoints``."""
    name = "restoration model"
    try:
        trainer_file = saved_by_trainer(path)
    except Exception as error:
        return Result(name, "FAIL", f"{path.name} cannot be read ({error})", f"{GUIDE} section 6")
    if not trainer_file:
        return None
    if mmengine_installed:
        return Result(name, "INFO", f"{path.name} is a checkpoint saved by the trainer; it loads because mmengine is installed")
    return Result(
        name, "FAIL",
        f"{path.name} is a checkpoint saved by the trainer (the 287 MB full file) and mmengine is not installed: "
        "the default restoration model cannot be loaded",
        f"uv pip install mmengine==0.10.7 ({GUIDE} section 5.4), or replace the file with the 78 MB one ({GUIDE} section 6)",
    )


def _check_gpu() -> list[Result]:
    results = []
    try:
        import torch
    except Exception as error:
        return [Result("torch", "FAIL", f"import failed: {error}", f"{GUIDE} section 5.3")]
    if not torch.cuda.is_available():
        return [Result("gpu", "FAIL", "torch sees no CUDA device", f"{GUIDE} section 1 (driver) and 5.3")]
    capability = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    status = "PASS" if capability >= (7, 5) else "FAIL"
    results.append(Result("gpu", status, f"{name}, compute capability {capability[0]}.{capability[1]}, {memory:.0f} GiB"))
    if shutil.which("nvidia-smi"):
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True
        )
        driver = query.stdout.strip().splitlines()[0] if query.returncode == 0 and query.stdout.strip() else ""
        major = int(driver.split(".")[0]) if driver.split(".")[0].isdigit() else None
        if major is None:
            results.append(Result("nvidia driver", "WARN", "nvidia-smi gave no driver version"))
        elif major < MIN_DRIVER:
            results.append(Result("nvidia driver", "FAIL", f"{driver}: jasna needs {MIN_DRIVER} or newer", f"{GUIDE} section 1"))
        else:
            results.append(Result("nvidia driver", "PASS", driver))
    return results


def _check_ffmpeg() -> list[Result]:
    results = []
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            results.append(Result(tool, "FAIL", "not on PATH", f"{GUIDE} section 1"))
    if shutil.which("ffprobe"):
        output = subprocess.run(["ffprobe", "-version"], capture_output=True, text=True).stdout
        major = ffprobe_major(output)
        first_line = output.splitlines()[0] if output else ""
        if major == 8:
            results.append(Result("ffprobe", "PASS", first_line))
        elif major is None:
            results.append(Result("ffprobe", "WARN", f"could not read a version from: {first_line}"))
        else:
            results.append(Result("ffprobe", "FAIL", f"major version {major}: jasna needs 8", f"{GUIDE} section 1"))
    return results


def _check_tk() -> Result:
    try:
        import tkinter  # noqa: F401
    except Exception as error:
        return Result("tkinter", "WARN", f"the GUI will not start ({error}); the CLI works", f"{GUIDE} section 1")
    return Result("tkinter", "PASS", "available (GUI)")


def _check_model_weights() -> list[Result]:
    try:
        from jasna.model_weights_resolver import resolve_model_weights_dir

        directory = resolve_model_weights_dir()
    except Exception as error:
        return [Result("model_weights", "FAIL", f"cannot resolve the folder: {error}", f"{GUIDE} section 6")]
    if not directory.is_dir():
        return [Result("model_weights", "FAIL", f"{directory} does not exist", f"{GUIDE} section 6")]
    results = [Result("model_weights", "PASS", str(directory))]
    if not (directory / RESTORATION_MODEL).is_file():
        results.append(Result("restoration model", "FAIL", f"{RESTORATION_MODEL} is missing", f"{GUIDE} section 6"))
    else:
        result = restoration_model_result(directory / RESTORATION_MODEL, importlib.util.find_spec("mmengine") is not None)
        if result is not None:
            results.append(result)
    if not (directory / DEFAULT_DETECTION_MODEL).is_file():
        results.append(Result("detection model", "WARN", f"{DEFAULT_DETECTION_MODEL} (the default detector) is missing", f"{GUIDE} section 6"))
    optional = {"rife.pth": "--frame-generation-backend rife", "swiftvr-distill.pt": "--secondary-restoration swiftvr-distill"}
    for name, use in optional.items():
        present = "present" if (directory / name).is_file() else "absent"
        results.append(Result(name, "INFO", f"{present} (optional, for {use})"))
    results.extend(_check_leftovers(directory))
    return results


def _check_leftovers(directory: Path) -> list[Result]:
    """What a ``0.12.4+modi`` setup leaves behind that ``0.13.0+modi`` and later no longer use or find."""
    results = []
    for folder in sorted(path for path in directory.iterdir() if path.is_dir()):
        old = sorted(folder.glob("ltx-restore-alpha1-distill2-*.safetensors"))
        if old and not list(folder.glob("ltx-restore-alpha2-distill2-*.safetensors")):
            results.append(Result(
                f"ltx model {folder.name}", "WARN",
                "holds the 2-step transformer under its 0.12 name (alpha1) only",
                "rename alpha1 to alpha2 in the file names, or pass --restoration-model-name ltx-v1 (docs/en/ltx_kukkiri.md)",
            ))
    rtx_engines = [path.name for path in directory.iterdir() if ".rtx." in path.name]
    if rtx_engines:
        results.append(Result(
            "TensorRT-RTX engines", "INFO",
            f"{len(rtx_engines)} file(s) with an .rtx tag are no longer used and can be deleted (e.g. {rtx_engines[0]})",
        ))
    return results


def _build_ltx_native():
    """``scripts/build_ltx_native.py`` as a module (``scripts`` is not a package)."""
    spec = importlib.util.spec_from_file_location("build_ltx_native", Path(__file__).with_name("build_ltx_native.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ltx_native_result(status: str, detail: str, compiler_on_path: bool) -> Result:
    """The check line for the prebuilt native LTX block in ``status`` (``build_ltx_native.prebuilt_status``)."""
    build = "run scripts/build_ltx_native.py" + (f" ({GUIDE} section 6.5)" if sys.platform == "win32" else "")
    if status == "current":
        return Result("ltx native block", "PASS", detail)
    if status in ("stale", "unknown"):
        return Result("ltx native block", "WARN", f"{detail}; LTX still loads this block, which may not fit the code", build)
    if compiler_on_path:
        return Result("ltx native block", "INFO", "not prebuilt; LTX builds it on first use with the compiler on PATH")
    return Result(
        "ltx native block", "INFO",
        "not prebuilt and no C++ compiler on PATH: LTX runs the slower torch.compile path (optional, for LTX only)", build,
    )


def _check_ltx_native() -> list[Result]:
    try:
        import torch
        from torch.utils.cpp_extension import get_cxx_compiler

        if not torch.cuda.is_available() or "+rocm" in torch.__version__:
            return []
        builder = _build_ltx_native()
        status, detail = builder.prebuilt_status(builder.PREBUILT, builder.current_build())
        return [ltx_native_result(status, detail, shutil.which(get_cxx_compiler()) is not None)]
    except Exception as error:
        return [Result("ltx native block", "WARN", f"could not be checked: {error}")]


def _check_stale_scripts() -> list[Result]:
    scripts = Path(sys.executable).parent
    stale = [name for name in ("jasna-postprocess", "jasna-postprocess.exe", "jasna-framegen", "jasna-framegen.exe") if (scripts / name).exists()]
    if stale:
        return [Result(
            "console scripts", "WARN", f"{', '.join(stale)} is left from an older install and no longer works",
            f"delete it from {scripts}",
        )]
    return []


def run_checks() -> list[Result]:
    results = [_check_python(), _check_jasna()]
    try:
        import packaging  # noqa: F401
    except ImportError:
        results.append(Result("dependencies", "WARN", "the packaging module is missing; pins not checked"))
    else:
        results.append(_check_requirements())
        results.append(_check_vali())
    results.append(_check_trainer_checkpoints())
    results.extend(_check_gpu())
    results.extend(_check_ffmpeg())
    results.append(_check_tk())
    results.extend(_check_model_weights())
    results.extend(_check_ltx_native())
    results.extend(_check_stale_scripts())
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the results as a JSON list")
    args = parser.parse_args()
    results = run_checks()
    failed = sum(result.status == "FAIL" for result in results)
    warned = sum(result.status == "WARN" for result in results)
    if args.json:
        print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2))
    else:
        for result in results:
            line = f"[{result.status}] {result.check:<22} {result.detail}"
            print(line + (f"\n       -> {result.fix}" if result.fix and result.status != "PASS" else ""))
        print(f"Result: {failed} failed, {warned} warning(s), {len(results)} checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
