# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""ONNX Runtime runner (CPU EP) as a drop-in replacement for TrtRunner.

Used on platforms where TensorRT engine building is unavailable (e.g. Windows
on ARM: NVIDIA ships no Myelin resource DLLs for win_arm64, so every engine
build fails — NVIDIA/TensorRT#4904). Activated by setting the environment
variable ``JASNA_RFDETR_BACKEND=onnxruntime``.

Implements the same runner contract as ``TrtRunner`` and
``RfDetrTorchRunner``: ``input_names`` / ``input_dtypes`` / ``output_names`` /
``outputs`` / ``infer`` / ``close``.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
import torch

log = logging.getLogger(__name__)


_ORT_DTYPES = {
    "tensor(float)": torch.float32,
    "tensor(float16)": torch.float16,
    "tensor(double)": torch.float64,
    "tensor(int64)": torch.int64,
    "tensor(int32)": torch.int32,
    "tensor(uint8)": torch.uint8,
    "tensor(bool)": torch.bool,
}


def _dtype_from_ort(ort_type: str) -> torch.dtype:
    """The torch dtype of an ONNX Runtime type string (``NodeArg.type``, e.g. ``tensor(float16)``)."""
    try:
        return _ORT_DTYPES[ort_type]
    except KeyError:
        raise ValueError(f"unsupported ONNX tensor type {ort_type!r}") from None


def _stand_in(shape, dtype: torch.dtype) -> torch.Tensor:
    """An empty tensor with an output's rank and its fixed axes after the batch: consumers read ``ndim`` and
    the last axis. The batch axis and every dynamic axis (a name or None in ONNX Runtime) are 0, so it holds no data."""
    return torch.empty((0, *(axis if isinstance(axis, int) else 0 for axis in shape[1:])), dtype=dtype)


class OnnxRuntimeRunner:
    def __init__(self, model_path: str, *, intra_threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if intra_threads:
            opts.intra_op_num_threads = int(intra_threads)
            opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()
        self.input_names = [i.name for i in self._session.get_inputs()]
        self.input_dtypes = {
            i.name: _dtype_from_ort(i.type) for i in self._session.get_inputs()
        }
        self.output_names = [o.name for o in self._session.get_outputs()]
        # Shape-compatible stand-ins so consumers can read .ndim/.shape/.dtype.
        self.outputs = {o.name: _stand_in(o.shape, _dtype_from_ort(o.type)) for o in self._session.get_outputs()}
        # Real per-run shapes are reported lazily via _infer; most consumers
        # only need ndim and the last axis, so stash first-call shapes too.
        self._shape_cache: dict[str, torch.Size] = {}
        log.info(
            "OnnxRuntimeRunner loaded %s (inputs=%s outputs=%s)",
            model_path,
            self.input_names,
            self.output_names,
        )

    def _report_shape(self, name: str, shape: tuple[int, ...]) -> None:
        self._shape_cache[name] = torch.Size(shape)

    def infer(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = next(iter(inputs.values())).device
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names:
            tensor = inputs[name]
            want = self.input_dtypes.get(name, torch.float32)
            feed[name] = tensor.detach().to("cpu", dtype=want).contiguous().numpy()
        with self._lock:
            out_arrays = self._session.run(self.output_names, feed)
        result: dict[str, torch.Tensor] = {}
        for name, arr in zip(self.output_names, out_arrays):
            self._report_shape(name, tuple(arr.shape))
            result[name] = torch.from_numpy(np.ascontiguousarray(arr)).to(device)
        return result

    def close(self) -> None:
        self._session = None
