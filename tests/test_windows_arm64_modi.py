# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: the Windows on ARM (GB10 / RTX Spark) source-build path of PR #8, kept from breaking.

The GB10 launch config is chosen by the platform, the detection backends and the torch kernels by
an environment variable; the tests force each switch on here (x64) and check that it is off by
default. The plain file reader of the model files runs on every Windows since 2026-12-17 (a mapped
transformer file took its size in RAM and commit while it loaded) and is off on other systems.

modi 独自。上流のファイルには追記しない。GPU が要るのは 1 件だけ（無ければ skip）。
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from jasna.ltx import model_files

WINDOWS_ARM64 = sys.platform == "win32" and platform.machine().lower() in ("arm64", "aarch64")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "ltx_lora_training"


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    torch.manual_seed(0)
    tensors = {
        "b.weight": torch.randn(3, 5, dtype=torch.float32),
        "a.weight": torch.randn(4, 2, 2).to(torch.bfloat16),
        "c.codes": torch.randint(-128, 127, (7,), dtype=torch.int8),
        "d.half": torch.randn(2, 3).to(torch.float16),
    }
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path), metadata={"made_by": "test"})
    return path


def _read(path: Path) -> dict[str, object]:
    with model_files._PlaintextHandle(path) as handle:
        names = list(handle.keys())
        specs = handle.tensor_specs()
        into = {name: torch.empty(shape, dtype=dtype) for name, (dtype, shape) in specs.items()}
        for name, destination in into.items():
            handle.get_tensor_into(name, destination)
        return {
            "keys": sorted(names),
            "offset_keys": list(handle.offset_keys()),
            "metadata": handle.metadata(),
            "specs": specs,
            "tensors": {name: handle.get_tensor(name).clone() for name in names},
            "into": into,
        }


def test_the_plain_file_reader_is_the_default_on_windows_only():
    assert model_files._PlaintextHandle._PURE_IO is (sys.platform == "win32")


@pytest.mark.skipif(sys.platform != "win32", reason="the mapped reader is the default elsewhere")
def test_model_files_are_not_mapped_on_windows(checkpoint, monkeypatch):
    import safetensors

    def refuse(*args, **kwargs):
        raise AssertionError("the model file was mapped")

    monkeypatch.setattr(safetensors, "safe_open", refuse)
    with model_files.open_tensors(checkpoint) as handle:
        destination = torch.empty(3, 5)
        handle.get_tensor_into("b.weight", destination)
    torch.manual_seed(0)
    assert torch.equal(destination, torch.randn(3, 5))


@pytest.mark.skipif(WINDOWS_ARM64, reason="the mapped reader can crash there")
def test_the_plain_file_reader_reads_what_the_mapped_reader_reads(checkpoint, monkeypatch):
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", False)
    mapped = _read(checkpoint)
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", True)
    plain = _read(checkpoint)

    assert plain["keys"] == mapped["keys"] and plain["offset_keys"] == mapped["offset_keys"]
    assert plain["metadata"] == mapped["metadata"] == {"made_by": "test"}
    assert plain["specs"] == mapped["specs"]
    for name in mapped["keys"]:
        for read in ("tensors", "into"):
            assert plain[read][name].dtype == mapped[read][name].dtype
            assert torch.equal(plain[read][name].view(torch.uint8), mapped[read][name].view(torch.uint8)), (read, name)


def test_the_plain_file_reader_refuses_a_destination_of_another_size(checkpoint, monkeypatch):
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", True)
    with model_files._PlaintextHandle(checkpoint) as handle:
        with pytest.raises(ValueError, match="does not match"):
            handle.get_tensor_into("b.weight", torch.empty(3, 4))


def test_the_plain_file_reader_fills_a_destination_with_gaps(checkpoint, monkeypatch):
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", True)
    with model_files._PlaintextHandle(checkpoint) as handle:
        destination = torch.zeros(3, 10)[:, ::2]
        handle.get_tensor_into("b.weight", destination)
        assert torch.equal(destination, handle.get_tensor("b.weight"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_plain_file_reader_fills_a_gpu_destination(checkpoint, monkeypatch):
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", True)
    with model_files._PlaintextHandle(checkpoint) as handle:
        destination = torch.zeros(3, 5, device="cuda")
        handle.get_tensor_into("b.weight", destination)
        assert torch.equal(destination.cpu(), handle.get_tensor("b.weight"))


def test_the_plain_file_reader_refuses_a_file_cut_short(checkpoint, monkeypatch):
    monkeypatch.setattr(model_files._PlaintextHandle, "_PURE_IO", True)
    whole = checkpoint.read_bytes()
    with model_files._PlaintextHandle(checkpoint) as handle:
        last = handle.offset_keys()[-1]
        dtype, shape = handle.tensor_specs()[last]
        checkpoint.write_bytes(whole[:-1])  # cut after it was opened
        with pytest.raises(OSError, match="read .* of the .* bytes"):
            handle.get_tensor_into(last, torch.empty(shape, dtype=dtype))
    with pytest.raises(ValueError, match="is incomplete"):
        model_files._PlaintextHandle(checkpoint)


def _safetensors_io():
    spec = importlib.util.spec_from_file_location("safetensors_io", SCRIPTS / "safetensors_io.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_training_scripts_map_their_source_checkpoint_except_on_windows_arm64(checkpoint, monkeypatch):
    safetensors_io = _safetensors_io()
    if not WINDOWS_ARM64:
        with safetensors_io.open_checkpoint(checkpoint) as mapped:
            assert not isinstance(mapped, safetensors_io.IoSafeOpen)
            expected = {name: mapped.get_tensor(name).clone() for name in mapped.keys()}
    monkeypatch.setattr(safetensors_io, "WINDOWS_ARM64", True)
    with safetensors_io.open_checkpoint(checkpoint) as plain:
        assert isinstance(plain, safetensors_io.IoSafeOpen)
        assert plain.metadata() == {"made_by": "test"}
        if not WINDOWS_ARM64:
            assert sorted(plain.keys()) == sorted(expected)
            for name, tensor in expected.items():
                assert torch.equal(plain.get_tensor(name).view(torch.uint8), tensor.view(torch.uint8)), name


class TestGb10Launch:
    @pytest.fixture
    def triton_kernels(self, monkeypatch):
        pytest.importorskip("triton")
        from jasna.models.ltx_vae import diffusion_triton

        diffusion_triton._is_windows_spark.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 1))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GB10")
        monkeypatch.setattr(diffusion_triton, "gpu_architecture", lambda device: (12, 1))
        yield diffusion_triton
        diffusion_triton._is_windows_spark.cache_clear()

    def test_gb10_takes_its_own_launch_on_windows_arm64_only(self, triton_kernels, monkeypatch):
        device = torch.device("cuda", 0)
        monkeypatch.setattr(triton_kernels, "WINDOWS_ARM64", False)
        # Linux (DGX Spark) keeps upstream's lookup: no (12, 1) entry, so the default launch
        assert triton_kernels.nvidia_launch(device) is triton_kernels.NVIDIA_DEFAULT_LAUNCH

        monkeypatch.setattr(triton_kernels, "WINDOWS_ARM64", True)
        launch = triton_kernels.nvidia_launch(device)
        assert launch is triton_kernels.NVIDIA_SPARK_LAUNCH
        # half the Q/K/V rows of the default, so the slab fits 99 KB of shared memory per block
        assert launch.qkv == {
            width: (rows // 2, warps) for width, (rows, warps) in triton_kernels.NVIDIA_DEFAULT_LAUNCH.qkv.items()
        }
        assert launch.fp16_accumulate is False

    def test_another_gpu_on_windows_arm64_keeps_the_table(self, triton_kernels, monkeypatch):
        monkeypatch.setattr(triton_kernels, "WINDOWS_ARM64", True)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GeForce RTX 5090")
        monkeypatch.setattr(triton_kernels, "gpu_architecture", lambda device: (12, 0))
        assert triton_kernels.nvidia_launch(torch.device("cuda", 0)) is triton_kernels.NVIDIA_LAUNCH[(12, 0)]

    def test_an_amd_gpu_is_looked_up_by_its_architecture_name(self, triton_kernels, monkeypatch):
        """``gpu_architecture`` gives the gfx name on AMD, whatever capability ROCm reports."""
        monkeypatch.setattr(triton_kernels, "WINDOWS_ARM64", False)
        monkeypatch.setattr(triton_kernels, "gpu_architecture", lambda device: "gfx1201")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
        assert triton_kernels.nvidia_launch(torch.device("cuda", 0)) is triton_kernels.NVIDIA_DEFAULT_LAUNCH


def test_the_torch_kernels_are_an_opt_in(monkeypatch):
    from jasna import accelerator

    monkeypatch.setattr(accelerator, "is_amd_device", lambda device=None: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    monkeypatch.delenv("JASNA_LTX_KERNELS", raising=False)
    assert accelerator.kernel_backend("cuda:0") is accelerator.KernelBackend.NVIDIA
    monkeypatch.setenv("JASNA_LTX_KERNELS", "torch")
    assert accelerator.kernel_backend("cuda:0") is accelerator.KernelBackend.CPU


class TestDetectionBackends:
    @pytest.mark.parametrize("backend", ["onnxruntime", "torch", "ONNXRuntime "])
    def test_a_chosen_backend_needs_no_tensorrt_engine(self, tmp_path, monkeypatch, backend):
        from jasna import engine_compiler
        from jasna.mosaic import rfdetr

        monkeypatch.setenv("JASNA_RFDETR_BACKEND", backend)
        weights = tmp_path / "rfdetr-v6.onnx"
        assert engine_compiler._detection_engine_exists("rfdetr-v6", str(weights), 4, True, "sm120")
        compiled = rfdetr.compile_rfdetr_engine(
            weights, torch.device("cuda", 0), batch_size=4, dynamic_batch=True, fp16=True
        )
        assert compiled == weights

    def test_a_yolo_model_still_looks_for_its_engine(self, tmp_path, monkeypatch):
        from jasna import engine_compiler

        monkeypatch.setenv("JASNA_RFDETR_BACKEND", "onnxruntime")
        weights = tmp_path / "lada_mosaic_detection_model_v4_fast.pt"
        assert not engine_compiler._detection_engine_exists("lada-yolo-v4", str(weights), 4, True, "sm120")

    def test_without_the_variable_the_engine_is_looked_for(self, tmp_path, monkeypatch):
        from jasna import engine_compiler
        from jasna.mosaic import rfdetr

        monkeypatch.delenv("JASNA_RFDETR_BACKEND", raising=False)
        assert rfdetr._rfdetr_backend_override() == ""
        assert not engine_compiler._detection_engine_exists(
            "rfdetr-v6", str(tmp_path / "rfdetr-v6.onnx"), 4, True, "sm120"
        )

    def test_onnx_types_and_dynamic_axes(self):
        from jasna.mosaic.onnxruntime_runner import _dtype_from_ort, _stand_in

        assert _dtype_from_ort("tensor(float)") is torch.float32
        assert _dtype_from_ort("tensor(float16)") is torch.float16
        assert _dtype_from_ort("tensor(int64)") is torch.int64
        with pytest.raises(ValueError, match="tensor\\(string\\)"):
            _dtype_from_ort("tensor(string)")
        # a named axis, an unnamed one (None) and a fixed batch all leave an empty stand-in of the right rank
        assert _stand_in(["batch", 200, 4], torch.float32).shape == (0, 200, 4)
        assert _stand_in([None, 200, None, "width"], torch.float16).shape == (0, 200, 0, 0)
        assert _stand_in([4, 32, 192, 192], torch.float32).shape == (0, 32, 192, 192)

    def test_the_runner_feeds_the_models_own_dtype(self, tmp_path):
        pytest.importorskip("onnxruntime")
        onnx = pytest.importorskip("onnx")
        from onnx import TensorProto, helper

        from jasna.mosaic.onnxruntime_runner import OnnxRuntimeRunner

        graph = helper.make_graph(
            [helper.make_node("Add", ["input", "input"], ["dets"])],
            "double",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT16, ["batch", 3, None, 4])],
            [helper.make_tensor_value_info("dets", TensorProto.FLOAT16, ["batch", 3, None, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        path = tmp_path / "double.onnx"
        onnx.save(model, str(path))

        runner = OnnxRuntimeRunner(str(path))
        assert runner.input_dtypes == {"input": torch.float16}
        assert runner.outputs["dets"].shape == (0, 3, 0, 4) and runner.outputs["dets"].dtype is torch.float16
        frames = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)  # the caller's dtype is converted
        doubled = runner.infer({"input": frames})["dets"]
        assert doubled.dtype is torch.float16 and torch.equal(doubled.float(), frames * 2)
        runner.close()
