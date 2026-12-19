# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: ``--upscale-order before``: the whole-frame upscale of an LTX job runs before the
restoration instead of after it.

The job then has three steps. The source is upscaled, with its mosaics still in it, into a file in
the job's checkpoint. The LTX scan detects on the frames of the source: an upscaler like RelayVSR
redraws the mosaic blocks, and the detector then loses them (tracks broke into many short ones).
The detections are mapped to the upscaled size, where tracks, crops and canvases are planned, and
the encode and compose passes read the upscaled frames. So LTX restores at the output size and its
result is not upscaled again.

The upscaled file is an intermediate: HEVC at a quality above the usual output's, read back twice.
The frames keep the timestamps of the source, saved beside the file, since a container may round
them."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from jasna.accelerator import AcceleratorVendor
from jasna.job_resume import UPSCALED_DIRECTORY, UPSCALED_FRAMES, read_json, write_json
from jasna.session_config import SessionConfig

if TYPE_CHECKING:
    from jasna.media.frames import FrameSource, FrameWriter
    from jasna.media.probe import VideoMetadata
    from jasna.upscale import Size

log = logging.getLogger(__name__)

VIDEO_NAME = "video.mkv"
"""In ``UPSCALED_DIRECTORY`` of the job's checkpoint; ``UPSCALED_FRAMES`` beside it is written
last, so its presence says the video is complete."""

INTERMEDIATE_CODEC = "hevc"
INTERMEDIATE_QUALITY = {AcceleratorVendor.NVIDIA: 16, AcceleratorVendor.AMD: 16, AcceleratorVendor.CPU: 14}
"""CQ (CRF on the CPU) of the intermediate. NVENC at 16 is what the comparison of the two orders
was viewed with; the other two are untested."""
INTERMEDIATE_BITS_PER_PIXEL = 1.0
"""Bitrate ceiling of the intermediate per pixel and frame (62 Mbit/s at 1080p30), in place of the
ceiling tied to the source's bitrate, which is far too low for a low-bitrate source."""


def saved_pts(directory: Path, size: Size) -> list[int] | None:
    """The timestamps of the finished upscaled video in ``directory``, or None when there is
    none of ``size``."""
    saved = read_json(directory / UPSCALED_FRAMES)
    if saved is None or not (directory / VIDEO_NAME).is_file() or tuple(saved["size"]) != tuple(size):
        return None
    return [int(pts) for pts in saved["pts"]]


def intermediate_encoder_settings(vendor: AcceleratorVendor, size: Size, fps: float) -> dict[str, object]:
    from jasna.media.encoder_settings import resolve_encoder_settings

    maxrate = int(size[0] * size[1] * fps * INTERMEDIATE_BITS_PER_PIXEL)
    return resolve_encoder_settings(
        {"maxrate": maxrate, "bufsize": 2 * maxrate}, cq=INTERMEDIATE_QUALITY[vendor], codec=INTERMEDIATE_CODEC,
        vendor=vendor,
    )


class _PtsLog:
    """``writer``, noting the timestamp of every frame it is given."""

    def __init__(self, writer: FrameWriter) -> None:
        self._writer = writer
        self.pts: list[int] = []

    def write(self, frame: torch.Tensor, pts: int) -> None:
        self.pts.append(int(pts))
        self._writer.write(frame, pts)

    def finish(self) -> None:
        self._writer.finish()

    def close(self) -> None:
        self._writer.close()


def upscaled_frames(
    path: Path, pts: list[int], *, batch_size: int, device: torch.device, decode_backend: str
) -> FrameSource:
    """The frames of the upscaled video ``path`` with the timestamps ``pts`` of the source, in
    batches of ``batch_size``."""
    from jasna.media.frames import video_frames
    from jasna.media.probe import restoration_metadata

    def frames():
        metadata = restoration_metadata(str(path), "off")
        decoded = video_frames(
            path, metadata, batch_size=batch_size, device=device, frame_stride=1, decode_backend=decode_backend,
            deinterlace="off", seek_ts=None, cut=None,
        )
        position = 0
        with closing(decoded()) as batches:
            for batch, _ in batches:
                count = min(len(batch), len(pts) - position)
                if count <= 0:
                    break
                yield batch[:count], pts[position : position + count]
                position += count
        if position != len(pts):
            raise RuntimeError(
                f"The upscaled video {path} holds {position} of the {len(pts)} frames written to it; "
                "delete the job's saved progress to upscale it again"
            )

    return frames


@dataclass(frozen=True)
class UpscaledVideo:
    """What LTX restores in place of the source: ``metadata`` is the source's at the upscaled
    size, ``frames`` the upscaled frames with the source's timestamps."""

    metadata: VideoMetadata
    frames: FrameSource


def upscale_first(
    *,
    config: SessionConfig,
    device: torch.device,
    encoder_vendor: AcceleratorVendor,
    render: Path,
    metadata: VideoMetadata,
    size: Size,
    output_fps,
    frame_ticks: int | None,
    source_frames: FrameSource,
    upscale_writer: Callable[[FrameWriter], FrameWriter],
    release_upscaler: Callable[[], None],
    cancel: threading.Event,
    progress,
) -> UpscaledVideo | None:
    """The source upscaled to ``size`` in the checkpoint ``render``, made now unless a finished
    one is saved there; None when the job was cancelled. ``upscale_writer`` puts the job's
    upscaler in front of a writer; ``release_upscaler`` frees the upscaler's GPU memory once
    the video is written, before LTX loads. ``progress`` counts the source's frames."""
    from jasna.media.video_encoder import VideoEncoder
    from jasna.offline_writer import OfflineFrameWriter, write_decoded_frames
    from jasna.upscale import upscaled_metadata

    directory = render / UPSCALED_DIRECTORY
    path = directory / VIDEO_NAME
    upscaled = upscaled_metadata(metadata, size)
    pts = saved_pts(directory, size)
    if pts is None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / UPSCALED_FRAMES).unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        log.info(
            "Upscaling %dx%d to %dx%d with %s before the restoration", int(metadata.video_width),
            int(metadata.video_height), *size, config.upscale_model,
        )
        started = time.monotonic()
        encoder = VideoEncoder(
            str(path),
            device=device,
            metadata=upscaled,
            encoder_vendor=encoder_vendor,
            codec=INTERMEDIATE_CODEC,
            encoder_settings=intermediate_encoder_settings(encoder_vendor, size, float(output_fps)),
            output_fps=output_fps,
            frame_ticks=frame_ticks,
        )
        writer = _PtsLog(upscale_writer(OfflineFrameWriter(encoder, [time.monotonic()])))
        finished = False
        progress.init()
        try:
            write_decoded_frames(source_frames, writer, progress, cancel)
            finished = not cancel.is_set()
        finally:
            progress.close(ensure_completed_bar=finished)
            release_upscaler()
        if not finished:
            path.unlink(missing_ok=True)
            return None
        pts = writer.pts
        write_json(directory / UPSCALED_FRAMES, {"size": list(size), "pts": pts})
        log.info(
            "[timing] upscale before the restoration: %.1fs, %d frames, %.0f MB kept until the job is done",
            time.monotonic() - started, len(pts), path.stat().st_size / 1e6,
        )
    else:
        log.info("Reusing the upscaled video saved for this job (%d frames)", len(pts))
    return UpscaledVideo(
        upscaled,
        upscaled_frames(
            path, pts, batch_size=config.batch_size, device=device, decode_backend=config.decode_backend
        ),
    )
