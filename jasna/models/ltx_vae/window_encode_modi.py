# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""One window's pixels through the VAE encoder in one pass or, when the GPU's free memory does not
hold a pass, in chunks (modi). The compiled one-pass encode keeps the whole window's activations:
7.3 GiB for 121 frames of 1280x736, more than a 16 GB card has for 1920x1088. The encoder's convs
are causal, so chunks that carry their last frames over give the same latents
(``video_encoder.encode_chunks``) with the activations of one chunk."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from weakref import WeakKeyDictionary

import torch

from jasna.gpu_memory import gpu_refused_allocation, log_memory_decision, read_gpu_memory
from jasna.models.ltx_vae.video_encoder import VideoEncoder

logger = logging.getLogger(__name__)

ENCODE_CHUNK_FRAMES = 16
"""Frames per chunk of a chunked encode (the first chunk one more); halved after a refusal, down to
the encoder's time factor."""

ONE_PASS_BASE_BYTES = 640 << 20
ONE_PASS_BYTES_PER_VOXEL = 63
"""Activation bytes of the compiled one-pass encode: a base plus bytes per input pixel and frame
(RTX 5080, fp16 head, 121 frames: 2.46 GiB at 512x512, 4.79 GiB at 768x768, 7.29 GiB at 1280x736)."""

_refused: WeakKeyDictionary[VideoEncoder, dict[tuple[int, ...], int]] = WeakKeyDictionary()
"""Per encoder and window shape, the most free memory at which the GPU refused the one-pass encode."""


def one_pass_bytes(pixels: torch.Tensor) -> int:
    frames, height, width = pixels.shape[1:]
    return ONE_PASS_BASE_BYTES + frames * height * width * ONE_PASS_BYTES_PER_VOXEL


def _free_bytes(device: torch.device) -> int:
    """What this process can still allocate on ``device``: the card's free memory and its own cache."""
    return read_gpu_memory(device).usable + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def encode_window(
    encoder,
    pixels: torch.Tensor,
    prepare: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """``encoder``'s latent of one window's ``pixels`` (uint8 ``[3, F, H, W]``; ``prepare`` turns such
    pixels into the encoder's input ``[1, 3, F, H, W]``). A window whose one-pass encode the free
    memory holds is encoded as before. Otherwise, and after the GPU refused a pass, it is encoded
    in chunks, each prepared on its own; the free memory of a refused pass is kept per window
    shape, so the windows that follow go straight to the chunks until more than that is free."""
    if not isinstance(encoder, VideoEncoder) or encoder.chunk_frames is not None or device.type != "cuda":
        return encoder(prepare(pixels))
    shape = tuple(pixels.shape[1:])
    refused = _refused.setdefault(encoder, {})
    refused_at = refused.get(shape)
    free = _free_bytes(device)
    needs = one_pass_bytes(pixels)
    minimum = encoder.video_scale_factors.time
    chunk = None if free >= needs and (refused_at is None or free > refused_at) else ENCODE_CHUNK_FRAMES
    if chunk is not None:
        log_memory_decision("encode", f"chunks of {chunk}", free=free, needs=needs,
                            **({} if refused_at is None else {"refused_at": refused_at}))
    while True:
        try:
            if chunk is None:
                return encoder(prepare(pixels))
            return encoder(pixels.unsqueeze(0), chunk_frames=chunk, prepare=lambda frames: prepare(frames[0]))
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if not gpu_refused_allocation(error):
                raise
            if chunk is not None and chunk <= minimum:
                raise error from None
        # Out of the handler: the error's traceback held the failed pass's activations.
        if chunk is None:
            refused[shape] = max(free, refused.get(shape, 0))
            chunk = ENCODE_CHUNK_FRAMES
        else:
            chunk = max(minimum, chunk // 2 // minimum * minimum)
        gc.collect()
        torch.cuda.empty_cache()
        logger.warning("LTX could not allocate GPU memory for a window encode. Retrying %d frames at a time.", chunk)
