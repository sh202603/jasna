# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: a window the GPU's free memory does not hold in one pass is encoded in chunks, also on
the encoder heads whose convs run on ``conv_triton``."""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from jasna.models.ltx_vae import video_encoder, window_encode_modi
from jasna.models.ltx_vae.loader import encoder_kwargs
from jasna.models.ltx_vae.video_encoder import CausalConv3d, VideoEncoder

ENCODER_CONFIG = {"encoder": {
    "dims": 3, "in_channels": 3, "out_channels": 8, "patch_size": 4, "norm_layer": "pixel_norm",
    "latent_log_var": "constant", "spatial_padding_mode": "zeros",
    "blocks": [
        ["res_x", {"num_layers": 1}],
        ["compress_space_res", {"multiplier": 2}],
        ["compress_time_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 1}],
    ],
}}
CUDA = torch.device("cuda")
"""Only names the device: the tests' tensors stay on the CPU and the free memory is patched in."""


def _encoder() -> VideoEncoder:
    torch.manual_seed(0)
    return VideoEncoder(**encoder_kwargs(ENCODER_CONFIG)).eval().double()


def _window(frames: int = 41) -> torch.Tensor:
    return (torch.rand(3, frames, 64, 96) * 255).round().to(torch.uint8)


def _prepare(pixels: torch.Tensor) -> torch.Tensor:
    return (pixels.double() / 127.5 - 1.0).unsqueeze(0)


def _padding_kernel(calls: list):
    """``jasna::causal_conv3d`` as its doc says, in float64: the first frame twice in front of ``x``."""
    def kernel(x, weight, bias, residual, launch):
        calls.append(x.shape[2])
        padded = torch.cat((x[:, :, :1],) * 2 + (x,), dim=2)
        out = F.conv3d(padded.double(), weight.double(), bias.double(), padding=(0, 1, 1))
        return (out if residual is None else out + residual.double()).to(x.dtype)

    return kernel


@pytest.mark.parametrize("chunk", (8, 16))
def test_convs_on_a_kernel_that_pads_the_window_start_itself_continue_a_chunked_encode(monkeypatch, chunk) -> None:
    encoder = _encoder()
    pixels = _prepare(_window())
    calls = []
    monkeypatch.setattr(torch.ops.jasna, "causal_conv3d", _padding_kernel(calls), raising=False)
    convs = [module for module in encoder.modules() if isinstance(module, CausalConv3d)]
    with torch.inference_mode():
        reference = encoder(pixels)
        encoder.half()  # the kernel branch is for fp16 weights; the CPU convolves them only through the stand-in
        for conv in convs:
            conv.triton_launch = video_encoder.ConvLaunch(64, 8, 8, 4, 2, 1)
        whole = encoder(pixels.half())
        whole_calls = len(calls)
        chunked = encoder(pixels.half(), chunk_frames=chunk)

    assert whole_calls == len(convs)
    assert max(calls[whole_calls:]) <= chunk + 1 + 2  # a chunk, and the two carried frames in front of it
    torch.testing.assert_close(whole.double(), reference.double(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(chunked.float(), whole.float(), atol=2e-3, rtol=2e-3)
    assert all(conv.carried is None for conv in convs)


def test_a_chunk_shorter_than_the_carried_frames_keeps_the_frames_before_it() -> None:
    conv = CausalConv3d(2, 2)
    carried = video_encoder.CarriedFrames()
    frames = [torch.full((1, 2, count, 1, 1), float(value)) for value, count in ((1, 3), (2, 1), (3, 1))]

    assert carried.carried_into(conv, frames[0]) is None
    assert carried.carried_into(conv, frames[1])[0, 0, :, 0, 0].tolist() == [1, 1]
    assert carried.carried_into(conv, frames[2])[0, 0, :, 0, 0].tolist() == [1, 2]
    assert carried.carried_into(conv, frames[2])[0, 0, :, 0, 0].tolist() == [2, 3]


def _stub_free(monkeypatch, free: int) -> None:
    monkeypatch.setattr(window_encode_modi, "_free_bytes", lambda device: free)


def test_a_window_the_free_memory_holds_is_encoded_in_one_pass(monkeypatch) -> None:
    encoder, window = _encoder(), _window()
    _stub_free(monkeypatch, window_encode_modi.one_pass_bytes(window))
    chunks = []
    monkeypatch.setattr(video_encoder, "encode_chunks", lambda *args: chunks.append(args))

    with torch.inference_mode():
        latent = window_encode_modi.encode_window(encoder, window, _prepare, CUDA)
        expected = encoder(_prepare(window))

    assert chunks == [] and torch.equal(latent, expected)


def test_a_window_the_free_memory_does_not_hold_is_encoded_in_chunks_prepared_one_by_one(monkeypatch) -> None:
    encoder, window = _encoder(), _window()
    _stub_free(monkeypatch, window_encode_modi.one_pass_bytes(window) - 1)
    prepared = []

    def prepare(pixels):
        prepared.append(pixels.shape[1])
        return _prepare(pixels)

    with torch.inference_mode():
        expected = encoder(_prepare(window))
        latent = window_encode_modi.encode_window(encoder, window, prepare, CUDA)

    assert prepared == [17, 16, 8]  # never the 41 frames at once
    assert torch.allclose(latent.double(), expected.double(), rtol=0.0, atol=1e-9)


def test_a_refused_one_pass_encode_is_retried_in_chunks_and_remembered(monkeypatch, caplog) -> None:
    encoder, window = _encoder(), _window()
    room = 2 * window_encode_modi.one_pass_bytes(window)
    _stub_free(monkeypatch, room)
    passes = []
    encode_cropped = video_encoder.encode_cropped

    def refusing_whole_windows(encoder, sample):
        passes.append(sample.shape[2])
        if sample.shape[2] == 41:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return encode_cropped(encoder, sample)

    monkeypatch.setattr(video_encoder, "encode_cropped", refusing_whole_windows)
    with torch.inference_mode(), caplog.at_level("WARNING", logger=window_encode_modi.logger.name):
        first = window_encode_modi.encode_window(encoder, window, _prepare, CUDA)
        second = window_encode_modi.encode_window(encoder, window, _prepare, CUDA)
        _stub_free(monkeypatch, room + 1)  # more is free than was refused: one pass is tried again
        third = window_encode_modi.encode_window(encoder, window, _prepare, CUDA)

    # the second window goes straight to the chunks
    assert passes == [41, 17, 16, 8, 17, 16, 8, 41, 17, 16, 8]
    assert torch.equal(first, second) and torch.equal(first, third)
    assert "Retrying 16 frames at a time" in caplog.text


def test_refused_chunks_halve_down_to_the_time_factor_and_then_fail(monkeypatch) -> None:
    encoder, window = _encoder(), _window()
    _stub_free(monkeypatch, 0)
    chunks = []

    def refusing(encoder, sample, frames, prepare):
        chunks.append(frames)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(video_encoder, "encode_chunks", refusing)
    with torch.inference_mode(), pytest.raises(torch.OutOfMemoryError):
        window_encode_modi.encode_window(encoder, window, _prepare, CUDA)

    assert chunks == [16, 8]


def test_an_encode_error_that_is_not_a_refusal_is_not_retried(monkeypatch) -> None:
    encoder, window = _encoder(), _window()
    _stub_free(monkeypatch, 1 << 40)
    calls = []

    def broken(encoder, sample):
        calls.append(None)
        raise RuntimeError("not an allocation")

    monkeypatch.setattr(video_encoder, "encode_cropped", broken)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="not an allocation"):
        window_encode_modi.encode_window(encoder, window, _prepare, CUDA)

    assert calls == [None]


@pytest.mark.parametrize("case", ("stand-in encoder", "fp32 chunks", "cpu"))
def test_other_encoders_and_devices_encode_as_before(monkeypatch, case) -> None:
    window = _window(9)
    _stub_free(monkeypatch, 0)
    seen = []
    if case == "stand-in encoder":
        encoder, device = (lambda pixels: seen.append(tuple(pixels.shape)) or "latent"), CUDA
    else:
        encoder, device = _encoder(), CUDA if case == "fp32 chunks" else torch.device("cpu")
        if case == "fp32 chunks":
            encoder.encode_in_chunks(8)

    with torch.inference_mode():
        latent = window_encode_modi.encode_window(encoder, window, _prepare, device)

    if case == "stand-in encoder":
        assert latent == "latent" and seen == [(1, 3, 9, 64, 96)]
    else:
        assert torch.equal(latent, encoder(_prepare(window)))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or importlib.util.find_spec("triton") is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="needs an NVIDIA GPU of SM 8.0 or newer and Triton",
)
@pytest.mark.parametrize("chunk", (8, 16))
def test_a_chunked_encode_on_the_triton_head_gives_the_latents_of_the_whole_window(chunk) -> None:
    # every head conv but conv_in has 64 channels in and out, so conv_triton takes them; conv_in stays on kitchen
    pytest.importorskip("comfy_kitchen")
    config = {"encoder": {"in_channels": 3, "out_channels": 64, "patch_size": 4, "dims": 3, "norm_layer": "pixel_norm",
                          "latent_log_var": "constant", "spatial_padding_mode": "zeros",
                          "blocks": [["res_x", {"num_layers": 2}], ["compress_time_res", {"multiplier": 1}],
                                     ["res_x", {"num_layers": 1}], ["compress_all_res", {"multiplier": 2}],
                                     ["res_x", {"num_layers": 1}]]}}
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(config)).cuda().eval()
    encoder.bfloat16().to_fp16_head(3).run_fp16_convs_on_kitchen()
    encoder.run_fp16_convs_on_triton({(64, 64): video_encoder.ConvLaunch(64, 64, 32, 4, 2, 1)})
    encoder.to(memory_format=torch.channels_last_3d)
    pixels = (torch.rand(1, 3, 41, 64, 96, device="cuda") * 2 - 1).bfloat16()
    with torch.inference_mode():
        whole = video_encoder.encode_cropped(encoder, pixels.half())
        chunked = video_encoder.encode_chunks(encoder, pixels, chunk)

    assert sum(conv.triton_launch is not None for conv in encoder.modules() if isinstance(conv, CausalConv3d)) == 6
    torch.testing.assert_close(chunked.float(), whole.float(), atol=1e-2, rtol=1e-2)
