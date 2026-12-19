# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: the pure parts of scripts/check_setup.py (the from-source setup check of the build guides)."""
import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_setup", Path(__file__).resolve().parents[1] / "scripts" / "check_setup.py"
)
check_setup = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = check_setup  # dataclasses looks the module up while it is being executed
_SPEC.loader.exec_module(check_setup)

REQUIREMENTS = [
    "av==18.1.1",
    "numpy",
    'torch==2.12.1+cu130; platform_machine != "ARM64" and extra == "nvidia"',
    'torch-tensorrt==2.12.0; extra == "nvidia"',
    'torch==2.14.0+rocm10.1.0; extra == "amd"',
    'pytest; extra == "dev"',
]


def test_a_complete_install_has_no_unmet_requirement():
    installed = {"av": "18.1.1", "numpy": "2.3.0", "torch": "2.12.1+cu130", "torch-tensorrt": "2.12.0+cu130"}

    assert check_setup.unmet_requirements(REQUIREMENTS, "nvidia", installed) == []


def test_an_old_pin_and_a_missing_package_are_reported_and_other_extras_are_ignored():
    installed = {"av": "18.1.0", "torch": "2.12.1+cu130", "torch-tensorrt": "2.12.0+cu130"}

    unmet = check_setup.unmet_requirements(REQUIREMENTS, "nvidia", installed)

    assert unmet == ["av 18.1.0 (needs ==18.1.1)", "numpy is not installed (needs any version)"]


@pytest.mark.parametrize(
    ("output", "major"),
    [
        ("ffprobe version 8.1.2 Copyright (c) 2007-2026 the FFmpeg developers", 8),
        ("ffprobe version n8.1-12-gabcdef Copyright", 8),
        ("ffprobe version 7.1.1-1ubuntu1 Copyright", 7),
        ("ffprobe version N-121234-gabcdef Copyright", None),
    ],
)
def test_the_major_version_is_read_from_release_and_tagged_builds(output, major):
    assert check_setup.ffprobe_major(output) == major


@pytest.mark.parametrize(
    ("status", "compiler_on_path", "expected"),
    [
        ("current", False, "PASS"),
        ("stale", True, "WARN"),
        ("unknown", True, "WARN"),
        ("absent", True, "INFO"),
        ("absent", False, "INFO"),
    ],
)
def test_a_stale_native_ltx_block_warns_and_a_missing_one_does_not(status, compiler_on_path, expected):
    result = check_setup.ltx_native_result(status, "detail", compiler_on_path)

    assert result.status == expected
    assert bool(result.fix) == (status != "current" and not (status == "absent" and compiler_on_path))


def test_the_native_ltx_block_check_loads_the_build_script():
    builder = check_setup._build_ltx_native()

    assert builder.prebuilt_status(Path("no-such-folder"), {})[0] == "absent"


def test_an_ltx_folder_with_only_the_old_two_step_name_is_flagged(tmp_path):
    old = tmp_path / "ltx-kukkiri"
    old.mkdir()
    (old / "ltx-restore-alpha1-distill2-int8.safetensors").touch()
    renamed = tmp_path / "ltx-new"
    renamed.mkdir()
    (renamed / "ltx-restore-alpha2-distill2-int8.safetensors").touch()
    (tmp_path / "rfdetr-v6.bs1-4.fp16.rtx.linux.engine").touch()

    results = check_setup._check_leftovers(tmp_path)

    assert [(result.check, result.status) for result in results] == [
        ("ltx model ltx-kukkiri", "WARN"),
        ("TensorRT-RTX engines", "INFO"),
    ]


def _trainer_checkpoint(path: Path) -> Path:
    import torch

    torch.save({"state_dict": {"weight": torch.zeros(1)}, "meta": {"work_dir": Path("run")}}, path)
    return path


def _tensor_checkpoint(path: Path) -> Path:
    import torch

    torch.save({"state_dict": {"weight": torch.zeros(1)}}, path)
    return path


def test_a_checkpoint_holding_only_tensors_needs_no_mmengine(tmp_path):
    path = _tensor_checkpoint(tmp_path / "model.pth")

    assert check_setup.saved_by_trainer(path) is False
    assert check_setup.restoration_model_result(path, mmengine_installed=False) is None


def test_a_trainer_checkpoint_as_the_default_model_fails_without_mmengine(tmp_path):
    path = _trainer_checkpoint(tmp_path / "model.pth")

    result = check_setup.restoration_model_result(path, mmengine_installed=False)

    assert result.status == "FAIL"
    assert "mmengine==0.10.7" in result.fix and "section 5.4" in result.fix


def test_a_trainer_checkpoint_is_only_noted_when_mmengine_is_installed(tmp_path):
    path = _trainer_checkpoint(tmp_path / "model.pth")

    assert check_setup.restoration_model_result(path, mmengine_installed=True).status == "INFO"


def test_a_file_that_is_no_checkpoint_fails(tmp_path):
    path = tmp_path / "model.pth"
    path.write_bytes(b"not a checkpoint")

    assert check_setup.restoration_model_result(path, mmengine_installed=True).status == "FAIL"
