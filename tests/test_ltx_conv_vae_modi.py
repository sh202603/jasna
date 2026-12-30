# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: LTX-2.5's conv VAE (``CausalVideoAutoencoder``) loads beside the diffusion VAE."""

from __future__ import annotations

import json

import pytest
import torch

from jasna.models.ltx_vae import conv_video_decoder, loader
from jasna.models.ltx_vae.conv_video_decoder import ConvVideoDecoder

CONV_VAE_CONFIG = {
    "_class_name": "CausalVideoAutoencoder",
    "dims": 3,
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 8,
    "encoder_blocks": [["res_x", {"num_layers": 1}], ["compress_all_res", {"multiplier": 2}]],
    "decoder_blocks": [
        ["res_x", {"num_layers": 1}],
        ["compress_space", {"multiplier": 2}],
        ["compress_time", {"multiplier": 2}],
        ["compress_all", {"multiplier": 1}],
    ],
    "norm_layer": "pixel_norm",
    "patch_size": 4,
    "causal_decoder": False,
    "timestep_conditioning": False,
    "decoder_base_channels": 8,
    "spatial_padding_mode": "zeros",
}


class _Reader:
    def __init__(self, vae_config: dict) -> None:
        self._metadata = {"config": json.dumps({"vae": vae_config})}

    def metadata(self) -> dict[str, str]:
        return self._metadata


def test_read_vae_config_accepts_the_conv_vae() -> None:
    assert loader.read_vae_config(_Reader(CONV_VAE_CONFIG))["_class_name"] == "CausalVideoAutoencoder"


def test_read_vae_config_still_rejects_other_classes() -> None:
    with pytest.raises(ValueError, match="not supported"):
        loader.read_vae_config(_Reader({"_class_name": "AutoencoderKL"}))


def test_encoder_kwargs_of_the_conv_vae_come_from_its_flat_config() -> None:
    assert loader.encoder_kwargs(CONV_VAE_CONFIG) == {
        "in_channels": 3,
        "out_channels": 8,
        "encoder_blocks": CONV_VAE_CONFIG["encoder_blocks"],
        "patch_size": 4,
    }


def test_conv_decoder_kwargs() -> None:
    assert loader.conv_decoder_kwargs(CONV_VAE_CONFIG) == {
        "in_channels": 8,
        "out_channels": 3,
        "decoder_blocks": CONV_VAE_CONFIG["decoder_blocks"],
        "patch_size": 4,
        "base_channels": 8,
    }


@pytest.mark.parametrize("key, value", [("causal_decoder", True), ("timestep_conditioning", True), ("norm_layer", "group_norm")])
def test_conv_decoder_kwargs_reject_variants_that_are_not_ported(key, value) -> None:
    with pytest.raises(ValueError):
        loader.conv_decoder_kwargs({**CONV_VAE_CONFIG, key: value})


@pytest.mark.parametrize(
    "blocks",
    [
        [["res_x", {"num_layers": 1, "inject_noise": True}]],
        [["compress_all", {"multiplier": 1, "residual": True}]],
        [["attn_res_x", {"num_layers": 1}]],
    ],
)
def test_conv_decoder_rejects_blocks_that_are_not_ported(blocks) -> None:
    with pytest.raises(ValueError):
        ConvVideoDecoder(8, 3, blocks, patch_size=4, base_channels=8)


def test_conv_decoder_output_shape_and_scale_factors() -> None:
    torch.manual_seed(0)
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    scale = decoder.video_downscale_factors
    assert (scale.time, scale.height, scale.width) == (4, 16, 16)

    with torch.no_grad():
        video = decoder(torch.randn(1, 8, 3, 2, 2))

    assert video.shape == (1, 3, scale.time * (3 - 1) + 1, 2 * scale.height, 2 * scale.width)
    assert torch.isfinite(video).all()


def test_decode_latent_runs_the_conv_decoder_whole() -> None:
    torch.manual_seed(0)
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 2, 2, 2)

    with torch.no_grad():
        video = loader.decode_latent(decoder, latent, 0, torch.Generator(), limit_cache=False)
        expected = decoder(latent)

    assert video.dtype == latent.dtype
    assert torch.equal(video, expected)


def test_conv_decoder_compiles_once_with_static_shapes(monkeypatch) -> None:
    monkeypatch.setattr(conv_video_decoder, "_decode_whole", conv_video_decoder.decode_whole)
    monkeypatch.setattr(conv_video_decoder, "compile_static", lambda fn, **kwargs: calls.append(kwargs) or (lambda *a: fn(*a)))
    calls = []

    conv_video_decoder.compile_conv_video_decoder(torch.device("cuda"), torch.bfloat16)
    conv_video_decoder.compile_conv_video_decoder(torch.device("cuda"), torch.bfloat16)

    assert calls == [{"mode": "default", "device": torch.device("cuda"), "dtype": torch.bfloat16}]


def test_conv_decoder_cpu_input_stays_eager(monkeypatch) -> None:
    def compiled(decoder, sample):
        raise AssertionError("a CPU input took the compiled decode")

    monkeypatch.setattr(conv_video_decoder, "_decode_whole", compiled)
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 2, 2, 2)

    with torch.no_grad():
        assert torch.equal(conv_video_decoder.decode_window(decoder, latent), decoder(latent))


@pytest.mark.parametrize(("half", "compiled"), ((torch.bfloat16, True), (torch.float16, False)))
def test_load_conv_decoder_compiles_only_in_bf16(monkeypatch, half, compiled) -> None:
    calls = []
    monkeypatch.setattr(loader, "half_dtype", lambda device: half)
    monkeypatch.setattr(loader, "compile_conv_video_decoder", lambda device, dtype: calls.append(dtype))
    source = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    checkpoint = {f"decoder.{name}": tensor.clone() for name, tensor in source.state_dict().items()}

    decoder = loader._load_conv_video_decoder(CONV_VAE_CONFIG, checkpoint, torch.device("cpu"))

    assert calls == ([torch.bfloat16] if compiled else [])
    assert decoder.conv_in.conv.weight.dtype == (torch.bfloat16 if compiled else torch.float32)


KUKKIRI_DECODER_BLOCKS = [
    ["res_x", {"num_layers": 4}],
    ["compress_space", {"multiplier": 2}],
    ["res_x", {"num_layers": 6}],
    ["compress_time", {"multiplier": 2}],
    ["res_x", {"num_layers": 4}],
    ["compress_all", {"multiplier": 1}],
    ["res_x", {"num_layers": 2}],
    ["compress_all", {"multiplier": 2}],
    ["res_x", {"num_layers": 2}],
]
"""The block layout of the published conv VAE (``ltx-2.5-video-vae-conv``)."""


def _float64_decoder(blocks) -> ConvVideoDecoder:
    torch.manual_seed(0)
    decoder = ConvVideoDecoder(8, 3, blocks, patch_size=4, base_channels=4).eval().double()
    for parameter in decoder.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return decoder


@pytest.mark.parametrize("frames", (1, 2, 3, 5, 16))
@pytest.mark.parametrize("chunk", (1, 2, 3, 7, 16, 200))
def test_time_chunks_decode_the_pixels_of_one_pass(frames, chunk) -> None:
    decoder = _float64_decoder(KUKKIRI_DECODER_BLOCKS)
    latent = torch.randn(1, 8, frames, 2, 3, dtype=torch.float64)

    with torch.no_grad():
        whole = decoder(latent)
        chunked = conv_video_decoder.decode_in_time_chunks(decoder, latent, chunk)

    assert chunked.shape == whole.shape == (1, 3, 8 * (frames - 1) + 1, 64, 96)
    assert torch.allclose(chunked, whole, rtol=0.0, atol=1e-10 * float(whole.abs().max()))


def test_time_chunks_keep_a_layer_to_its_chunk(monkeypatch) -> None:
    """No convolution sees more than a chunk and its context, which is what bounds the memory."""
    decoder = _float64_decoder(KUKKIRI_DECODER_BLOCKS)
    seen = []
    conv3d = torch.nn.Conv3d.forward
    monkeypatch.setattr(torch.nn.Conv3d, "forward", lambda self, x: seen.append(x.shape[2]) or conv3d(self, x))

    with torch.no_grad():
        conv_video_decoder.decode_in_time_chunks(decoder, torch.randn(1, 8, 16, 1, 1, dtype=torch.float64), 4)

    # A chunk of 4 with a residual block's 2 context frames a side; a tail shorter than the context joins it.
    assert max(seen) <= 4 + 2 + 2 + 1


ROOM = 1 << 30
"""A decode budget that holds the one-pass decode of the small test windows."""


def _refusing(times: int, calls: list):
    def decode(decoder, sample, *chunk):
        calls.append(chunk[0] if chunk else None)
        if len(calls) <= times:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return conv_video_decoder.decode_whole(decoder, sample)

    return decode


def test_decode_latent_retries_a_refused_conv_window_in_time_chunks(monkeypatch, caplog) -> None:
    torch.manual_seed(0)
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 3, 2, 2)
    whole = []
    monkeypatch.setattr(loader, "decode_window", _refusing(1, whole))

    with torch.no_grad(), caplog.at_level("WARNING", logger=loader.logger.name):
        video = loader.decode_latent(decoder, latent, ROOM, torch.Generator(), limit_cache=False)
        expected = decoder(latent)

    assert whole == [None]
    assert torch.allclose(video, expected, atol=1e-5)
    assert decoder.refused_budgets == {(3, 2, 2): ROOM}
    assert "Retrying 16 frames at a time" in caplog.text


def test_a_refused_budget_sends_the_next_conv_windows_straight_to_the_chunks(monkeypatch) -> None:
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    decoder.refused_budgets[(3, 2, 2)] = 2 * ROOM
    latent = torch.randn(1, 8, 3, 2, 2)
    whole, chunked = [], []
    monkeypatch.setattr(loader, "decode_window", _refusing(0, whole))
    monkeypatch.setattr(loader, "decode_in_time_chunks", _refusing(0, chunked))

    with torch.no_grad():
        for budget in (2 * ROOM, ROOM, 2 * ROOM + 1):
            loader.decode_latent(decoder, latent, budget, torch.Generator(), limit_cache=False)
        loader.decode_latent(decoder, torch.randn(1, 8, 2, 2, 2), ROOM, torch.Generator(), limit_cache=False)

    assert chunked == [16, 16]  # at the refused budget and under it
    assert whole == [None, None]  # with more free than was refused, and for another shape
    assert decoder.refused_budgets == {(3, 2, 2): 2 * ROOM}


def test_refused_time_chunks_halve_down_to_the_smallest_and_then_fail(monkeypatch) -> None:
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 3, 2, 2)
    chunked = []
    monkeypatch.setattr(loader, "decode_window", _refusing(1, []))
    monkeypatch.setattr(loader, "decode_in_time_chunks", _refusing(99, chunked))

    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        loader.decode_latent(decoder, latent, ROOM, torch.Generator(), limit_cache=False)

    assert chunked == [16, 8, 4, 2]


def test_a_conv_decode_error_that_is_not_a_refusal_is_not_retried(monkeypatch) -> None:
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    calls = []

    def broken(decoder, sample):
        calls.append(None)
        raise RuntimeError("not an allocation")

    monkeypatch.setattr(loader, "decode_window", broken)

    with torch.no_grad(), pytest.raises(RuntimeError, match="not an allocation"):
        loader.decode_latent(decoder, torch.randn(1, 8, 3, 2, 2), ROOM, torch.Generator(), limit_cache=False)

    assert calls == [None]
    assert decoder.refused_budgets == {}


def test_a_window_the_free_memory_does_not_hold_decodes_in_chunks_without_a_one_pass_try(monkeypatch) -> None:
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 3, 2, 2)
    whole, chunked = [], []
    monkeypatch.setattr(loader, "decode_window", _refusing(0, whole))
    monkeypatch.setattr(loader, "decode_in_time_chunks", _refusing(0, chunked))
    needs = conv_video_decoder.one_pass_bytes(latent)

    with torch.no_grad():
        loader.decode_latent(decoder, latent, needs - 1, torch.Generator(), limit_cache=False)
        loader.decode_latent(decoder, latent, needs, torch.Generator(), limit_cache=False)

    assert (chunked, whole) == ([16], [None])
    assert decoder.refused_budgets == {}  # nothing was refused: the estimate chose the chunks


def test_the_chunks_are_the_largest_the_free_memory_holds() -> None:
    decoder = _float64_decoder(KUKKIRI_DECODER_BLOCKS)
    latent = torch.randn(1, 8, 16, 2, 3, dtype=torch.float64)
    sizes = {chunk: conv_video_decoder.chunk_bytes(decoder, latent, chunk) for chunk in (2, 4, 8, 16)}

    assert sizes[2] < sizes[4] < sizes[8] < sizes[16]
    # the last stage's 121 frames once, five chunks and fourteen frames beside them
    last_stage_frame = decoder.conv_out.conv.in_channels * (2 * 8) * (3 * 8) * 8
    assert sizes[16] == last_stage_frame * (121 + 5 * 16 + 14)
    assert [conv_video_decoder.chunk_frames_within(decoder, latent, room) for room in
            (sizes[16], sizes[16] - 1, sizes[8] - 1, sizes[4] - 1, 0)] == [16, 8, 4, 2, 2]


def test_a_layers_frames_are_read_in_runs_and_freed_piece_by_piece() -> None:
    pieces = [torch.arange(start, stop, dtype=torch.float64).view(1, 1, -1, 1, 1) for start, stop in ((0, 4), (4, 6), (6, 11))]
    frames = conv_video_decoder._Frames(list(pieces))

    assert frames.frames == 11
    assert frames.run(1, 3).flatten().tolist() == [1, 2] and frames.run(1, 3).data_ptr() == pieces[0][:, :, 1:].data_ptr()
    assert frames.run(3, 8).flatten().tolist() == [3, 4, 5, 6, 7]
    frames.release_before(5)  # frame 5 is still to be read: only the first piece goes
    assert len(frames._pieces) == 2 and frames.run(4, 11).flatten().tolist() == list(range(4, 11))
    frames.release_before(6)
    assert len(frames._pieces) == 1 and frames.run(9, 11).flatten().tolist() == [9, 10]


def test_time_chunks_free_a_layers_input_while_the_next_layer_is_computed(monkeypatch) -> None:
    """What bounds the memory: by a layer's last run all but the end of its input is gone."""
    decoder = _float64_decoder(KUKKIRI_DECODER_BLOCKS)
    left = []
    release = conv_video_decoder._Frames.release_before

    def released(self, frame):
        release(self, frame)
        left.append(sum(piece.shape[2] for piece in self._pieces))

    monkeypatch.setattr(conv_video_decoder._Frames, "release_before", released)

    with torch.no_grad():
        conv_video_decoder.decode_in_time_chunks(decoder, torch.randn(1, 8, 16, 1, 1, dtype=torch.float64), 4)

    # the last stage has 121 frames in pieces of 4: after its last run but one, a piece or two are left
    assert left[-2] <= 8 and max(left) <= 121


@pytest.mark.parametrize("chunk", (2, 16))
def test_finish_turns_every_run_of_pixels_into_what_the_caller_keeps(chunk) -> None:
    decoder = _float64_decoder(KUKKIRI_DECODER_BLOCKS)
    latent = torch.randn(1, 8, 5, 2, 3, dtype=torch.float64)
    runs = []

    def finish(video):
        runs.append(video.shape[2])
        return (video * 2).float()

    with torch.no_grad():
        finished = conv_video_decoder.decode_in_time_chunks(decoder, latent, chunk, finish)
        whole = decoder(latent)

    assert sum(runs) == 33 and max(runs) <= chunk + 1
    assert finished.dtype == torch.float32
    assert torch.allclose(finished.double(), whole * 2, rtol=0.0, atol=1e-6 * float(whole.abs().max()))


@pytest.mark.parametrize("room", (ROOM, 1))
def test_decoded_frames_of_the_conv_decoder_are_those_of_one_whole_window_pass(room) -> None:
    from jasna.ltx.inference import decoded_frames
    from jasna.pixels import to_uint8

    torch.manual_seed(0)
    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.randn(1, 8, 5, 2, 2)

    with torch.no_grad():
        frames = decoded_frames(decoder, latent, 7, room, latent.device, limit_cache=False)
        expected = to_uint8(((decoder(latent) + 1.0) / 2.0)[0].float()).permute(1, 0, 2, 3)

    assert frames.dtype == torch.uint8 and frames.shape == expected.shape and frames.is_contiguous()
    assert int((frames.int() - expected.int()).abs().max()) <= (0 if room == ROOM else 1)


def test_non_finite_conv_pixels_stop_the_decode() -> None:
    from jasna.ltx.inference import decoded_frames

    decoder = ConvVideoDecoder(**loader.conv_decoder_kwargs(CONV_VAE_CONFIG)).eval()
    latent = torch.full((1, 8, 3, 2, 2), float("nan"))

    with torch.no_grad(), pytest.raises(RuntimeError, match="non-finite decoder input"):
        decoded_frames(decoder, latent, 7, ROOM, latent.device, limit_cache=False)
