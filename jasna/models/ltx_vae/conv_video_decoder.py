"""Convolutional video VAE decoder of the LTX-2.5 ``CausalVideoAutoencoder`` checkpoint (modi).

Ported from ``ltx_core/model/video_vae/conv_video_decoder.py`` (with ``convolution.py``,
``resnet.py`` and ``sampling.py``), commit f0f2f8607189c78a72420b2b63cb1975b5eca179, restricted
to what the published conv VAE uses: pixel norm, zero spatial padding, no timestep conditioning,
no noise injection, non-causal temporal padding. The whole window is decoded in one pass;
:func:`decode_in_time_chunks` computes the same pixels a few frames at a time, for a window whose
one pass does not fit the GPU's free memory (:func:`one_pass_bytes`, :func:`chunk_frames_within`).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from jasna.models.ltx_vae.ops import PerChannelStatistics, PixelNorm, unpatchify
from jasna.models.ltx_vae.tiling import SpatioTemporalScaleFactors
from jasna.tensor_utils import compile_static

DECODER_COMPILE_MODE = "default"
"""``max-autotune-no-cudagraphs`` decodes a 512 px window only ~1% faster and its first compile
takes ~95 s longer."""

CHUNK_FRAMES = 16
"""Most frames a layer computes at a time in :func:`decode_in_time_chunks`, at the frame rate of the
layer's result (16 latent frames come out as 121)."""

MIN_CHUNK_FRAMES = 2
"""The two convolutions of a residual block need two frames of context on each side of a cut."""

ONE_PASS_BYTES_PER_VOXEL = 85
"""Activation bytes of the compiled one-pass decode per output pixel and frame (bf16, RTX 5080: 8.55 GiB
for 121 frames of 1280x736, 80.5 bytes each; :func:`one_pass_bytes` adds a margin)."""

_CHUNK_LIVE_CHUNKS = 5
_CHUNK_LIVE_FRAMES = 14
"""Chunks and single frames of the last stage alive in a chunked decode beside the layer's own
frames (:func:`chunk_bytes`), fitted to 121 frames of 1280x736 on an RTX 5080 in bf16: 3.02 GiB in
chunks of 16, 2.46 in 8, 2.19 in 4, 2.04 in 2."""

_UPSAMPLE_STRIDES = {
    "compress_space": (1, 2, 2),
    "compress_time": (2, 1, 1),
    "compress_all": (2, 2, 2),
}


class SymmetricConv3d(nn.Module):
    """3x3x3 conv; time is padded by repeating the first and the last frame."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=(0, 1, 1), padding_mode="zeros")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat((x[:, :, :1], x, x[:, :, -1:]), dim=2))


class ResnetBlock3D(nn.Module):
    """PixelNorm -> SiLU -> conv, twice, plus identity skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = PixelNorm()
        self.non_linearity = nn.SiLU()
        self.conv1 = SymmetricConv3d(channels, channels)
        self.norm2 = PixelNorm()
        self.conv2 = SymmetricConv3d(channels, channels)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv1(self.non_linearity(self.norm1(input_tensor)))
        hidden_states = self.conv2(self.non_linearity(self.norm2(hidden_states)))
        return input_tensor + hidden_states


class UNetMidBlock3D(nn.Module):
    def __init__(self, channels: int, num_layers: int) -> None:
        super().__init__()
        self.res_blocks = nn.ModuleList([ResnetBlock3D(channels) for _ in range(num_layers)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.res_blocks:
            hidden_states = resnet(hidden_states)
        return hidden_states


def depth_to_space(x: torch.Tensor, stride: tuple[int, int, int]) -> torch.Tensor:
    """``b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)``."""
    b, c, d, h, w = x.shape
    p1, p2, p3 = stride
    x = x.reshape(b, c // (p1 * p2 * p3), p1, p2, p3, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c // (p1 * p2 * p3), d * p1, h * p2, w * p3)


class DepthToSpaceUpsample(nn.Module):
    """Conv + depth-to-space; a temporal upsample drops its first frame."""

    def __init__(self, in_channels: int, stride: tuple[int, int, int], reduction: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = SymmetricConv3d(in_channels, math.prod(stride) * in_channels // reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = depth_to_space(self.conv(x), self.stride)
        return x[:, :, 1:] if self.stride[0] == 2 else x


class ConvVideoDecoder(nn.Module):
    """Decodes normalized ``(B, 128, F', H', W')`` latents into ``(B, 3, 8(F'-1)+1, 32H', 32W')``
    pixels in ~[-1, 1]."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        decoder_blocks: list[tuple[str, dict[str, Any]]],
        patch_size: int,
        base_channels: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.video_downscale_factors = SpatioTemporalScaleFactors.from_blocks(decoder_blocks, patch_size)
        self.per_channel_statistics = PerChannelStatistics(latent_channels=in_channels)

        channels = base_channels
        for name, config in decoder_blocks:
            if name in _UPSAMPLE_STRIDES:
                channels *= config.get("multiplier", 1)
        self.conv_in = SymmetricConv3d(in_channels, channels)

        self.up_blocks = nn.ModuleList([])
        for name, config in reversed(decoder_blocks):
            if name == "res_x":
                if config.get("inject_noise", False):
                    raise ValueError("conv VAE decoders with noise injection are not supported")
                self.up_blocks.append(UNetMidBlock3D(channels, config["num_layers"]))
            elif name in _UPSAMPLE_STRIDES:
                if config.get("residual", False):
                    raise ValueError("conv VAE decoders with residual upsampling are not supported")
                reduction = config.get("multiplier", 1)
                self.up_blocks.append(DepthToSpaceUpsample(channels, _UPSAMPLE_STRIDES[name], reduction))
                channels //= reduction
            else:
                raise ValueError(f"unsupported decoder block: {name}")

        self.conv_norm_out = PixelNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = SymmetricConv3d(channels, out_channels * patch_size**2)
        self.refused_budgets: dict[tuple[int, ...], int] = {}
        """Per latent shape, the largest decode budget at which the GPU refused the one-pass decode."""

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.per_channel_statistics.un_normalize(sample)
        sample = self.conv_in(sample)
        for up_block in self.up_blocks:
            sample = up_block(sample)
        sample = self.conv_out(self.conv_act(self.conv_norm_out(sample)))
        return unpatchify(sample, patch_size_hw=self.patch_size)


def decode_whole(decoder: ConvVideoDecoder, sample: torch.Tensor) -> torch.Tensor:
    return decoder(sample)


_decode_whole = decode_whole


def compile_conv_video_decoder(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the decoder's forward (computing in ``dtype``) with static shapes (one graph per
    window shape); CUDA inputs use it from then on. A 512 px window decodes ~26% faster."""
    global _decode_whole
    if _decode_whole is decode_whole:
        _decode_whole = compile_static(decode_whole, mode=DECODER_COMPILE_MODE, device=device, dtype=dtype)


def decode_window(decoder: ConvVideoDecoder, sample: torch.Tensor) -> torch.Tensor:
    """``decoder(sample)``, compiled for CUDA inputs once :func:`compile_conv_video_decoder` ran."""
    return (_decode_whole if sample.is_cuda else decode_whole)(decoder, sample)


_Step = Callable[[torch.Tensor, bool, bool], torch.Tensor]
"""A layer over a run of frames: ``first`` / ``last`` say whether the run starts / ends the window.
At a cut inside the window the run carries the layer's context frames and the result leaves them out."""


def _conv_step(conv: SymmetricConv3d, x: torch.Tensor, first: bool, last: bool) -> torch.Tensor:
    """``conv`` with its edge frame repeated only at the window's own edges; a cut inside the window
    gets no padding, so the result is one frame shorter there."""
    if first or last:
        x = torch.cat(([x[:, :, :1]] if first else []) + [x] + ([x[:, :, -1:]] if last else []), dim=2)
    return conv.conv(x)


def _resnet_step(block: ResnetBlock3D, x: torch.Tensor, first: bool, last: bool) -> torch.Tensor:
    hidden = _conv_step(block.conv1, block.non_linearity(block.norm1(x)), first, last)
    hidden = _conv_step(block.conv2, block.non_linearity(block.norm2(hidden)), first, last)
    return hidden.add_(x[:, :, 0 if first else 2 : x.shape[2] if last else x.shape[2] - 2])


def _upsample_step(up: DepthToSpaceUpsample, x: torch.Tensor, first: bool, last: bool) -> torch.Tensor:
    """The frame a temporal upsample drops is the window's first one, so only the first run drops it."""
    x = depth_to_space(_conv_step(up.conv, x, first, last), up.stride)
    return x[:, :, 1:] if up.stride[0] == 2 and first else x


class _Frames:
    """A layer's frames over time, in the pieces they were computed in. The next layer reads them a
    run at a time and frees each piece once its last frame is read, so a chunked decode holds one
    layer's frames and not two."""

    def __init__(self, pieces: list[torch.Tensor]) -> None:
        self._pieces = deque(pieces)
        self._first = 0
        self.frames = sum(piece.shape[2] for piece in pieces)

    def run(self, start: int, stop: int) -> torch.Tensor:
        """Frames ``start`` to ``stop``: a view inside one piece, a copy across pieces."""
        parts = []
        at = self._first
        for piece in self._pieces:
            end = at + piece.shape[2]
            if end > start and at < stop:
                parts.append(piece[:, :, max(start, at) - at : min(stop, end) - at])
            at = end
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

    def release_before(self, frame: int) -> None:
        while self._pieces and self._first + self._pieces[0].shape[2] <= frame:
            self._first += self._pieces.popleft().shape[2]

    def joined(self) -> torch.Tensor:
        return self._pieces[0] if len(self._pieces) == 1 else torch.cat(list(self._pieces), dim=2)


def _over_time(step: _Step, context: int, x: _Frames, chunk_frames: int, *, doubles_time: bool = False) -> _Frames:
    """``step`` over all of ``x`` in pieces of ``chunk_frames`` result frames: each run is cut with
    ``context`` frames on either side of it, which is all a step's convolutions read, so the frames
    are the ones one pass over ``x`` computes. ``x``'s pieces are freed as the runs pass them: what
    is left of ``x``, the result so far and one run's activations are alive at once."""
    frames = x.frames
    chunk = max(chunk_frames // 2 if doubles_time else chunk_frames, context)
    pieces = []
    start = 0
    while start < frames:
        end = start + chunk
        if frames - end < context:  # a tail shorter than the context has no cut of its own
            end = frames
        first, last = start == 0, end == frames
        pieces.append(step(x.run(start if first else start - context, end if last else end + context), first, last))
        x.release_before(end - context)
        start = end
    return _Frames(pieces)


def one_pass_bytes(sample: torch.Tensor) -> int:
    """Activation bytes the one-pass decode of latent ``sample`` takes, from its pixels and frames."""
    frames, height, width = sample.shape[2:]
    return ((frames - 1) * 8 + 1) * height * 32 * width * 32 * ONE_PASS_BYTES_PER_VOXEL


def chunk_bytes(decoder: ConvVideoDecoder, sample: torch.Tensor, chunk_frames: int) -> int:
    """Activation bytes :func:`decode_in_time_chunks` takes: the last stage's frames once over (the
    input pieces not yet read plus the result so far), and a run's copy, its activations and its
    result beside them."""
    frames, height, width = sample.shape[2:]
    scale = 32 // decoder.patch_size
    frame = decoder.conv_out.conv.in_channels * height * scale * width * scale * sample.element_size()
    return frame * ((frames - 1) * 8 + 1 + _CHUNK_LIVE_CHUNKS * chunk_frames + _CHUNK_LIVE_FRAMES)


def chunk_frames_within(decoder: ConvVideoDecoder, sample: torch.Tensor, free_bytes: int) -> int:
    """The largest chunk whose decode of ``sample`` fits ``free_bytes``; the smallest one when none does."""
    chunk = CHUNK_FRAMES
    while chunk > MIN_CHUNK_FRAMES and chunk_bytes(decoder, sample, chunk) > free_bytes:
        chunk //= 2
    return chunk


def decode_in_time_chunks(
    decoder: ConvVideoDecoder,
    sample: torch.Tensor,
    chunk_frames: int,
    finish: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """``decoder(sample)`` computed layer by layer, each layer ``chunk_frames`` frames at a time
    (:func:`_over_time`): the same pixels as one pass up to the rounding of the convolutions (bf16,
    a restored 1280x736 window: 69 dB and at most 2 of 255 from the eager pass, which is 56 dB and
    up to 21 from the compiled one), at a fraction of its peak memory (:func:`chunk_bytes`), and
    slower (eager, with the context frames computed twice). ``finish`` turns each run of pixels
    into what the caller keeps (uint8), so the window's pixels never exist whole in bf16."""
    sample = decoder.per_channel_statistics.un_normalize(sample)
    frames = _Frames([sample])
    del sample
    frames = _over_time(lambda x, first, last: _conv_step(decoder.conv_in, x, first, last), 1, frames, chunk_frames)
    for up_block in decoder.up_blocks:
        if isinstance(up_block, DepthToSpaceUpsample):
            step = lambda x, first, last, up=up_block: _upsample_step(up, x, first, last)  # noqa: E731
            frames = _over_time(step, 1, frames, chunk_frames, doubles_time=up_block.stride[0] == 2)
            continue
        for resnet in up_block.res_blocks:
            step = lambda x, first, last, block=resnet: _resnet_step(block, x, first, last)  # noqa: E731
            frames = _over_time(step, 2, frames, chunk_frames)

    def pixels(x: torch.Tensor, first: bool, last: bool) -> torch.Tensor:
        x = _conv_step(decoder.conv_out, decoder.conv_act(decoder.conv_norm_out(x)), first, last)
        x = unpatchify(x, patch_size_hw=decoder.patch_size)
        return x if finish is None else finish(x)

    return _over_time(pixels, 1, frames, chunk_frames).joined()
