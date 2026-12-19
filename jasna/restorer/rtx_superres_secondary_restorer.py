# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging

import torch

from jasna.session_config import RtxLevelName, RtxQualityName
from jasna.upscale.nvvfx_effects import SuperResChain

logger = logging.getLogger(__name__)

RTX_SUPERRES_INPUT_SIZE = 256


class RtxSuperresSecondaryRestorer:
    """+modi: ``strength`` and ``highbitrate`` are ``--rtx-strength`` and ``--rtx-highbitrate``
    (see ``SuperResChain``)."""

    name = "rtx-super-res"
    num_workers = 1
    prefers_cpu_input = False

    def __init__(
        self,
        *,
        device: torch.device,
        scale: int,
        quality: RtxQualityName,
        denoise: RtxLevelName,
        deblur: RtxLevelName,
        strength: float = 1.0,
        highbitrate: bool = False,
    ) -> None:
        if not 0.0 <= float(strength) <= 1.0:
            raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")
        self.device = torch.device(device)
        self.strength = float(strength)
        self.highbitrate = bool(highbitrate)
        self.input_size = RTX_SUPERRES_INPUT_SIZE
        self.output_size = self.input_size * scale
        self._stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self._chain = SuperResChain(
            self.device,
            output_size=(self.output_size, self.output_size),
            quality=quality,
            denoise=denoise,
            deblur=deblur,
            strength=self.strength,
            highbitrate=self.highbitrate,
        )
        logger.info("RtxSuperresSecondaryRestorer: scale=%dx quality=%s%s denoise=%s deblur=%s strength=%.2f (%dx%d -> %dx%d)",
                     scale, quality, " (highbitrate)" if self.highbitrate else "", denoise, deblur, self.strength,
                     self.input_size, self.input_size,
                     self.output_size, self.output_size)

    def restore(self, frames: torch.Tensor, *, keep_start: int, keep_end: int) -> list[torch.Tensor]:
        t = int(frames.shape[0])
        if t == 0:
            return []
        if frames.ndim != 4 or tuple(frames.shape[1:]) != (
            3,
            self.input_size,
            self.input_size,
        ):
            raise ValueError(
                f"expected frames shaped (T, 3, {self.input_size}, {self.input_size}), "
                f"got {tuple(frames.shape)}"
            )

        ks = max(0, int(keep_start))
        ke = min(t, int(keep_end))
        if ks >= ke:
            return []
        return [
            self._chain(frame.to(device=self.device, dtype=torch.float32).contiguous(), self._stream_ptr)
            for frame in frames[ks:ke]
        ]

    def close(self) -> None:
        self._chain.close()
