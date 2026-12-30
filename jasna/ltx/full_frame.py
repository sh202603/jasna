# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: LTX restoration of the whole frame (``--ltx-full-frame``).

No mosaic is detected. Every scene is one track whose windows hold the frame at its own
resolution, padded on the bottom and right to the model canvas (``canvas_size``), and compose
replaces every pixel. The scan pass only finds the scene cuts; encode, denoise, decode and compose
are the ordinary ones, which take a rectangular canvas as they are.

A window's ``canvas`` (``Window.canvas``) is the padded height: speed rates, decode budgets and
compiled graphs are keyed by it. A video has one frame size, so within a job the height names one
shape; ``canvas_size`` keeps it off the square canvas sizes, so the code that reads a square
canvas from that number never meets a full frame under the same key.
"""

from __future__ import annotations

import logging
from collections.abc import Collection

import numpy as np

from jasna.ltx.camera import PLAN_CANVAS, WINDOW_FRAMES, CropFrame
from jasna.ltx.plan import BASICVSRPP_CANVAS, LARGE_CANVAS, TrackPlan
from jasna.ltx.windows import LATENT_FRAMES, Window, window_frames, window_starts
from jasna.memory_costs import DENOISE_ACTIVATION_RESERVE

logger = logging.getLogger(__name__)

CANVAS_STEP = 32
"""The VAE shrinks a frame 32x per side, to one transformer token per 32 px square."""

FRAME_TOKEN_MULTIPLE = 8
"""The native block's INT8 kernel takes token counts in multiples of 16 (``native/block.cpp``).
A window holds 2 x latent frames x tokens per frame, and a short window has an odd number of
latent frames, so the tokens of one frame must be a multiple of 8."""

SQUARE_CANVASES = (BASICVSRPP_CANVAS, PLAN_CANVAS, LARGE_CANVAS)

ONE_PASS_CANVAS_PIXELS = 1280 * 736
"""The largest canvas whose windows a 16 GB GPU encodes and decodes in one pass (720p)."""

CHECKED_CANVAS_PIXELS = 1920 * 1088
"""The largest canvas run on a 16 GB GPU (1080p). ``warn_of_large_frame`` names it."""

_EXTRA_STEPS = 8
"""Rows or columns of tokens added at most: 8 more of either always reach a multiple of 8."""


def canvas_size(frame_h: int, frame_w: int) -> tuple[int, int]:
    """``(height, width)`` of the canvas a frame is restored on: the smallest one of whole
    ``CANVAS_STEP`` squares that holds the frame, has a multiple of ``FRAME_TOKEN_MULTIPLE``
    tokens and a height that is none of ``SQUARE_CANVASES``. 1280x720 gives 1280x736, 960x720
    gives 1024x736 and 640x480 gives 768x480."""
    rows, cols = -(-frame_h // CANVAS_STEP), -(-frame_w // CANVAS_STEP)
    best: tuple[int, int] | None = None
    for more_rows in range(_EXTRA_STEPS):
        for more_cols in range(_EXTRA_STEPS):
            height, width = rows + more_rows, cols + more_cols
            if (height * width) % FRAME_TOKEN_MULTIPLE or height * CANVAS_STEP in SQUARE_CANVASES:
                continue
            if best is None or height * width < best[0] * best[1]:
                best = (height, width)
    return best[0] * CANVAS_STEP, best[1] * CANVAS_STEP


def frame_crop(frame_h: int, frame_w: int) -> CropFrame:
    """The whole frame, unscaled, with the canvas's extra rows and columns below and to the right
    of it (``compose.crop_to_canvas`` fills them by reflection; compose cuts them off again)."""
    canvas_h, canvas_w = canvas_size(frame_h, frame_w)
    return CropFrame((0, 0, frame_w, frame_h), (frame_h, frame_w), (0, canvas_h - frame_h, 0, canvas_w - frame_w))


def frame_outline(frame_h: int, frame_w: int) -> np.ndarray:
    """The outline compose fills to the mask of the whole frame."""
    return np.array([(0, 0), (0, frame_h - 1), (frame_w - 1, frame_h - 1), (frame_w - 1, 0)], dtype=np.int32)


def plan_scenes(
    frames: int, cuts: Collection[int], *, frame_h: int, frame_w: int, window_hop: int
) -> list[TrackPlan]:
    """The plan of ``frames`` frames restored whole: one LTX track per scene (``cuts`` are the
    frames that start a new scene), each sliced into windows like any other track. No window
    crosses a cut, so no scene is drawn from another one's frames."""
    crop = frame_crop(frame_h, frame_w)
    polygons = (frame_outline(frame_h, frame_w),)
    starts = sorted({0, *(cut for cut in cuts if 0 < cut < frames)}) if frames else []
    plans: list[TrackPlan] = []
    index = 0
    for track_id, (start, stop) in enumerate(zip(starts, [*starts[1:], frames])):
        length = stop - start
        windows = []
        for local in window_starts(length, window_hop):
            real_frames = min(WINDOW_FRAMES, length - local)
            windows.append(Window(
                index=index,
                track_id=track_id,
                start=start + local,
                real_frames=real_frames,
                crops=(crop,) * real_frames,
                frames=window_frames(real_frames),
            ))
            index += 1
        plans.append(TrackPlan(
            track_id=track_id,
            start=start,
            polygons=(polygons,) * length,
            presence=(1.0,) * length,
            windows=tuple(windows),
            window_hop=window_hop,
            restorer="ltx",
        ))
    return plans


def speed_key(key: str, frame_h: int, frame_w: int) -> str:
    """The speed profile key of a full-frame run: rates are per window of a canvas height, and a
    full frame's windows are as wide as the video, so each canvas keeps a profile of its own and
    none of its rates reach the ordinary runs' estimates."""
    canvas_h, canvas_w = canvas_size(frame_h, frame_w)
    return f"{key} | full frame {canvas_w}x{canvas_h}"


def decode_gib(frame_h: int, frame_w: int) -> float:
    """About what one window's decode allocates with the conv VAE decoder, from an RTX 5080's
    512x512, 768x768, 736x480, 960x736 and 1280x736 windows: 0.8 GiB of weights and 2.4 GiB
    per 512x512 of canvas (PyTorch reserves more than it allocates)."""
    canvas_h, canvas_w = canvas_size(frame_h, frame_w)
    return 0.8 + 2.4 * canvas_h * canvas_w / (PLAN_CANVAS * PLAN_CANVAS)


DENOISE_ACTIVATION_BASE_BYTES = 256 << 20
DENOISE_ACTIVATION_BYTES_PER_TOKEN = 80_000
"""The denoise's activations for one full window: a base plus bytes per token (latent and reference),
from an RTX 5080's INT8 windows of 121 frames (0.77 GiB at 512x512, 1.48 at 768x768, 1.73 at 960x736,
2.24 at 1280x736: 0.2 GiB plus 74 kB a token) with a margin."""


def denoise_activation_bytes(frame_h: int, frame_w: int) -> int | None:
    """VRAM the resident transformer blocks leave for the denoise of a full window of this frame,
    None where the fixed reserve covers it (up to 1280x736). 1920x1088 gets 5.1 GiB: with the fixed
    3 GiB 40 of 48 blocks stayed resident and the first window ran out of memory."""
    canvas_h, canvas_w = canvas_size(frame_h, frame_w)
    tokens = 2 * LATENT_FRAMES * (canvas_h // 32) * (canvas_w // 32)
    needs = DENOISE_ACTIVATION_BASE_BYTES + tokens * DENOISE_ACTIVATION_BYTES_PER_TOKEN
    return needs if needs > DENOISE_ACTIVATION_RESERVE.bytes else None


def warn_of_large_frame(frame_h: int, frame_w: int, total_bytes: int | None) -> None:
    """A warning for a frame above the size a 16 GB GPU handles a window of in one pass: the job goes
    on. A card that does not hold a window's one-pass encode and decode runs them in chunks
    (``window_encode_modi``, ``conv_video_decoder.decode_in_time_chunks``), and the denoise keeps
    fewer blocks resident. Above the largest size that was run, the warning says so."""
    canvas_h, canvas_w = canvas_size(frame_h, frame_w)
    if canvas_h * canvas_w <= ONE_PASS_CANVAS_PIXELS:
        return
    card = "" if total_bytes is None else f" (this GPU has {total_bytes / 2**30:.1f} GiB)"
    unchecked = "" if canvas_h * canvas_w <= CHECKED_CANVAS_PIXELS else " Frames above 1920x1080 have not been run."
    logger.warning(
        "LTX full frame: %dx%d is restored on a %dx%d canvas. One window's one-pass decode takes about %.0f GiB "
        "of VRAM%s; a GPU that cannot hold it encodes and decodes the windows in chunks and streams more "
        "transformer blocks from RAM, which is slower (1920x1080 on a 16 GB GPU takes about 3 times as long a "
        "frame as 1280x720).%s",
        frame_w, frame_h, canvas_w, canvas_h, decode_gib(frame_h, frame_w), card, unchecked,
    )


def check_video(stereo, frame_h: int, frame_w: int, device) -> None:
    """What a full-frame job checks once its video is known: stereo VR is refused (each eye would
    need a plan of its own), and a large frame gets its warning."""
    import torch

    from jasna.media.probe import UnsupportedVideoError

    if stereo is not None:
        raise UnsupportedVideoError("--ltx-full-frame does not restore stereo VR video")
    total_bytes = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
    warn_of_large_frame(frame_h, frame_w, total_bytes)


def restores_without_detector(config, segments) -> bool:
    """Whether a job needs no mosaic detector: ``--ltx-full-frame`` with LTX as the model of the
    whole video or of every range."""
    from jasna.segments import job_models

    return bool(config.ltx_full_frame) and job_models(config.restoration_model_name, segments) == {"ltx"}


def segment_budget(budget, frame_h: int, frame_w: int):
    """``budget`` (a segment's ``FixedDecodeBudget``) with the full frame's canvas, at the 768 px
    canvas's figure: the conv decoder decodes a window whole whatever the budget, and the
    diffusion decoder tiles within it."""
    from jasna.ltx.vram_budget import FixedDecodeBudget

    canvas_h, _ = canvas_size(frame_h, frame_w)
    return FixedDecodeBudget({**budget.bytes_per_canvas, canvas_h: budget.bytes_per_canvas[LARGE_CANVAS]})
