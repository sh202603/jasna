"""Shared composition root for the video restoration pipeline.

Builds the heavy restoration session (engine compilation, primary and
secondary restorers, and a detector cached across videos) and per-video
``Pipeline`` instances from one ``SessionConfig``. Consumed by both the CLI (``jasna.main``) and the GUI
(``jasna.gui.video_session`` / ``jasna.gui.processor``).

All heavy imports (torch, restorers, pipeline) stay inside the functions.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, get_args

from jasna.session_config import (
    LTX_WINDOW_RESTORERS,
    RestorationModelName,
    SecondaryRestorationName,
    SessionConfig,
    UpscaleModelName,
    WORKER_UPSCALE_MODELS,
    ltx_unsupported_options,
)

if TYPE_CHECKING:
    import torch

    from jasna.accelerator import AcceleratorVendor

    from jasna.ltx.model_files import LtxModelFiles
    from jasna.ltx.super_res import LtxSuperRes
    from jasna.media.probe import VideoMetadata
    from jasna.media.splice import KeyframeIndex, SplicePlan
    from jasna.mosaic.rfdetr import RfDetrMosaicDetectionModel
    from jasna.mosaic.yolo import YoloMosaicDetectionModel
    from jasna.mosaic_scan import MosaicSamples
    from jasna.pipeline import Pipeline
    from jasna.restorer.restoration_pipeline import RestorationPipeline
    from jasna.restorer.sd15_inpaint_restorer import Sd15InpaintRestorer
    from jasna.segments import SegmentRange
    from jasna.upscale import FrameUpscaler, Size

    DetectionModel = RfDetrMosaicDetectionModel | YoloMosaicDetectionModel


logger = logging.getLogger(__name__)


@dataclass
class RestorationSession:
    device: "torch.device"
    restoration_pipeline: "RestorationPipeline | None"
    log_callback: Callable[[str], None] | None
    ltx_files: "LtxModelFiles | None" = None
    ltx_super_res: "LtxSuperRes | None" = None
    # +modi: the worker of ``--upscale swiftvr`` / ``relayvsr``, kept for the videos of the job.
    upscale_worker: object | None = None
    _detection_key: tuple | None = None
    _detection_model: "DetectionModel | None" = None

    def detection_model_for(self, config: SessionConfig) -> "DetectionModel | None":
        """The detector for ``config``, its engine compiled when missing, reused across videos
        until its settings change; None for restoration model "none", which finds no mosaics."""
        if config.restoration_model_name == "none":
            return None
        key = (
            config.detection_model_name,
            config.detection_model_path,
            config.detection_score_threshold,
            config.batch_size,
            config.fp16,
        )
        if key != self._detection_key:
            if self._detection_model is not None:
                self._detection_model.close()
                self._detection_model, self._detection_key = None, None
            self._detection_model = build_compiled_detection_model(
                config.detection_model_name,
                config.detection_model_path,
                device=self.device,
                batch_size=config.batch_size,
                fp16=config.fp16,
                score_threshold=config.detection_score_threshold,
                log_callback=self.log_callback,
            )
            self._detection_key = key
        return self._detection_model

    def release_detection_model(self) -> None:
        """Free the detector (its VRAM goes to the next model); the next
        ``detection_model_for`` builds it again."""
        if self._detection_model is not None:
            self._detection_model.close()
            self._detection_model = None
        self._detection_key = None

    def close_upscale_worker(self) -> None:
        if self.upscale_worker is not None:
            self.upscale_worker.close()
            self.upscale_worker = None

    def close(self) -> None:
        self.release_detection_model()
        self.close_upscale_worker()
        if self.ltx_super_res is not None:
            self.ltx_super_res.close()
            self.ltx_super_res = None
        if self.restoration_pipeline is not None:
            self.restoration_pipeline.restorer.close()
            if self.restoration_pipeline.secondary_restorer is not None:
                self.restoration_pipeline.secondary_restorer.close()


def build_compiled_detection_model(
    detection_model_name: str,
    detection_model_path: Path,
    *,
    device: "torch.device",
    batch_size: int,
    fp16: bool,
    score_threshold: float,
    log_callback: Callable[[str], None] | None,
) -> "DetectionModel":
    """Compile the detector's TensorRT engine if it is missing, then load the detector."""
    from jasna.engine_compiler import EngineCompilationRequest, ensure_engines_compiled
    from jasna.mosaic.detection_registry import build_detection_model

    ensure_engines_compiled(
        EngineCompilationRequest(
            device=str(device),
            fp16=fp16,
            detection=True,
            detection_model_name=detection_model_name,
            detection_model_path=str(detection_model_path),
            detection_batch_size=batch_size,
        ),
        log_callback=log_callback,
    )
    return build_detection_model(
        detection_model_name,
        detection_model_path,
        batch_size=batch_size,
        device=device,
        score_threshold=score_threshold,
        fp16=fp16,
    )


@dataclass
class ImageSession:
    """The mosaic detector and SD 1.5 inpaint restorer that restore still images."""

    detector: "DetectionModel"
    restorer: "Sd15InpaintRestorer"
    device: "torch.device"
    fp16: bool

    def close(self) -> None:
        self.detector.close()
        self.restorer.close()


def build_image_session(
    detection_model_name: str,
    detection_model_path: Path,
    *,
    device: "torch.device",
    batch_size: int,
    fp16: bool,
    score_threshold: float,
    log_callback: Callable[[str], None] | None,
) -> ImageSession:
    from jasna.engine_paths import SD15_DIR
    from jasna.restorer.sd15_inpaint_restorer import Sd15InpaintRestorer

    detector = build_compiled_detection_model(
        detection_model_name,
        detection_model_path,
        device=device,
        batch_size=batch_size,
        fp16=fp16,
        score_threshold=score_threshold,
        log_callback=log_callback,
    )
    return ImageSession(detector, Sd15InpaintRestorer(SD15_DIR, device, fp16), device, fp16)


def nvvfx_installed() -> bool:
    """Whether the RTX Video Effects runtime (the ``nvidia-vfx`` package) is importable."""
    from importlib.util import find_spec

    try:
        return find_spec("nvvfx") is not None
    except ValueError:  # a module object without a spec (the test suite's fake) is installed
        return True


def _build_secondary_restorer(config: SessionConfig, device: "torch.device"):
    if config.secondary_restoration == "none":
        return None
    if config.secondary_restoration == "tvai":
        from jasna.restorer.tvai_secondary_restorer import TvaiSecondaryRestorer

        tvai_args = f"model={config.tvai_model}:scale={config.tvai_scale}:{config.tvai_args}"
        return TvaiSecondaryRestorer(
            ffmpeg_path=config.tvai_ffmpeg_path,
            tvai_args=tvai_args,
            tvai_denoise=bool(config.tvai_denoise),
            scale=int(config.tvai_scale),
            num_workers=int(config.tvai_workers),
        )
    if config.secondary_restoration == "unet-4x":
        from jasna.restorer.unet4x_secondary_restorer import Unet4xSecondaryRestorer

        return Unet4xSecondaryRestorer(device=device, fp16=bool(config.fp16))
    if config.secondary_restoration == "rtx-super-res":
        from jasna.restorer.rtx_superres_secondary_restorer import RtxSuperresSecondaryRestorer

        return RtxSuperresSecondaryRestorer(
            device=device,
            scale=int(config.rtx_scale),
            quality=config.rtx_quality,
            denoise=config.rtx_denoise,
            deblur=config.rtx_deblur,
            strength=float(config.rtx_strength),
            highbitrate=bool(config.rtx_highbitrate),
        )
    if config.secondary_restoration == "swiftvr-inline":
        from jasna.restorer.swiftvr_common import resolve_swiftvr_paths
        from jasna.restorer.swiftvr_inline_secondary_restorer import SwiftvrInlineSecondaryRestorer

        sv_repo, sv_py, sv_model = resolve_swiftvr_paths(
            config.swiftvr_repo, config.swiftvr_python, config.swiftvr_model_dir,
            mode="swiftvr-inline",
        )
        return SwiftvrInlineSecondaryRestorer(
            repo=sv_repo,
            model_dir=sv_model,
            sv_python=sv_py,
            device=config.device,
            scale=int(config.swiftvr_scale),
            accel=bool(config.swiftvr_accel),
            view_window=int(config.swiftvr_view_window),
            log_level=str(config.swiftvr_log_level),
        )
    if config.secondary_restoration == "swiftvr-distill":
        from jasna.restorer.swiftvr_distill_model import resolve_swiftvr_distill_model_path
        from jasna.restorer.swiftvr_distill_secondary_restorer import SwiftvrDistillSecondaryRestorer

        return SwiftvrDistillSecondaryRestorer(
            model_path=resolve_swiftvr_distill_model_path(config.swiftvr_distill_model),
            device=device,
            view_window=int(config.swiftvr_distill_view_window),
            strength=float(config.swiftvr_distill_strength),
            stabilize_radius=int(config.swiftvr_distill_stabilize),
        )
    if config.secondary_restoration == "relayvsr":
        from jasna.restorer.relayvsr_window_restorer import RelayvsrWindowRestorer

        repo, rv_python, weights_dir = _relayvsr_paths(config)
        return RelayvsrWindowRestorer(
            rv_python=rv_python,
            weights_dir=weights_dir,
            device=config.device,
            window_size=int(config.relayvsr_window_size),
            wan_weights=config.relayvsr_wan_weights,
            kv_cache=config.relayvsr_kv_cache,
            kv_cache_dtype=config.relayvsr_kv_cache_dtype,
            wan_offload=relayvsr_wan_offload(config, device, repo),
        )
    raise ValueError(f"Unsupported secondary restoration: {config.secondary_restoration}")


def _relayvsr_paths(config: SessionConfig) -> tuple[Path, Path, Path]:
    """``(repo, python, weights_dir)`` of ``--secondary-restoration relayvsr``, with the 2x pair
    of checkpoints an LTX window needs in place."""
    from jasna.restorer.relayvsr_common import relayvsr_checkpoints, resolve_relayvsr_paths
    from jasna.restorer.relayvsr_window_restorer import RELAYVSR_WINDOW_SCALE

    paths = resolve_relayvsr_paths(
        config.relayvsr_repo, config.relayvsr_python, config.relayvsr_weights_dir,
        option="--secondary-restoration relayvsr",
    )
    relayvsr_checkpoints(paths[2], RELAYVSR_WINDOW_SCALE)
    return paths


def _wan_offload_verdict(config: SessionConfig, device: "torch.device", repo: Path) -> tuple[bool, str | None]:
    """``(streamed, why auto left the weights on the GPU)`` of ``--relayvsr-wan-offload``; the
    reason is ``None`` where there is nothing to tell the user."""
    from jasna.restorer.relayvsr_common import require_wan_offload, supports_wan_offload

    mode = str(config.relayvsr_wan_offload)
    if mode == "off":
        return False, None
    if device.type != "cuda":
        if mode == "on":
            raise ValueError("--relayvsr-wan-offload on needs a CUDA device")
        return False, None
    if mode == "on":
        require_wan_offload(repo)
        return True, None
    import psutil
    import torch

    if torch.cuda.get_device_properties(device).total_memory >= WORKER_LARGE_CANVAS_MIN_BYTES:
        return False, None
    if not supports_wan_offload(repo):
        return False, (
            "RelayVSR checkout without weight streaming: the Wan weights stay on the GPU (update the "
            "checkout to its current windows-support branch to free that VRAM)"
        )
    fp8 = config.relayvsr_wan_weights == "fp8" and torch.cuda.get_device_capability(device) >= (8, 9)
    host_bytes = RELAYVSR_WAN_HOST_BYTES["fp8" if fp8 else "bf16"]
    available = psutil.virtual_memory().available
    if available < 2 * host_bytes:
        return False, (
            f"RelayVSR Wan weights stay on the GPU: streaming them locks {host_bytes / 2**30:.1f} GiB of host "
            f"memory and {available / 2**30:.1f} GiB are free (--relayvsr-wan-offload on forces it)"
        )
    return True, None


def relayvsr_wan_offload(config: SessionConfig, device: "torch.device", repo: Path) -> bool:
    """+modi: whether the RelayVSR worker keeps its Wan weights in host memory and streams them
    to the GPU (``--relayvsr-wan-offload``). The frames are the same either way. ``auto`` turns
    it on where the worker shares a card under 20 GB with the restoration: it frees the size of
    the weights on the GPU for that much locked host memory."""
    streamed, reason = _wan_offload_verdict(config, device, repo)
    if reason:
        logger.info(reason)
    return streamed


def relayvsr_reserve_bytes(config: SessionConfig, output_size: "Size") -> int:
    """+modi: GPU memory this process still takes after a ``--upscale relayvsr`` video has begun.
    The worker places its K/V cache at the video's first frame, from the memory that is free
    then; with ``--relayvsr-kv-cache auto`` it keeps the cache in host memory when the cache
    does not fit beside these bytes."""
    reserve = RELAYVSR_RESERVE_BASE_BYTES + RELAYVSR_RESERVE_BYTES_PER_OUTPUT_PIXEL * output_size[0] * output_size[1]
    if config.restoration_model_name == "ltx":
        reserve += RELAYVSR_RESERVE_LTX_DECODE_BYTES[bool(config.ltx_large_canvas)]
    return reserve + RELAYVSR_RESERVE_MARGIN_BYTES


def frame_upscale_size(config: SessionConfig, width: int, height: int) -> "Size | None":
    """The size offline exports of a ``width`` x ``height`` video are upscaled to, or ``None``."""
    from jasna.upscale import upscaled_size

    if config.upscale_model == "none":
        return None
    return upscaled_size(width, height, config.upscale_height)


NOTHING_TO_DO = (
    "Nothing to do: turn on Frame Generation, Upscale, LUT, Sharpen, Deinterlace (for interlaced video) "
    "or Reduce 60 FPS to 30 FPS"
)


def nothing_to_do(config: SessionConfig, metadata: "VideoMetadata") -> str:
    """Why a job without a restoration model that does not change the video of ``metadata`` stops."""
    if config.upscale_model != "none":
        return f"Nothing to do: the video is already {int(metadata.video_height)} px tall, so there is nothing to upscale"
    return NOTHING_TO_DO


def changes_whole_video(config: SessionConfig, metadata: "VideoMetadata") -> bool:
    """Whether the job changes the video of ``metadata`` beyond restoring mosaics: frame
    generation, an upscale, a LUT, sharpening, deinterlacing or a frame-rate retarget."""
    return (
        config.frame_generation != "none"
        or frame_upscale_size(config, int(metadata.video_width), int(metadata.video_height)) is not None
        or config.lut_path is not None
        or config.sharpen_strength > 0
        or config.deinterlace_for(metadata) != "off"
        or config.frame_rate(metadata, keeps_source_rate=False).active
    )


def ensure_frame_upscale_engines(
    config: SessionConfig,
    source_size: "Size",
    output_size: "Size",
    *,
    log_callback: Callable[[str], None] | None,
) -> None:
    """Compile the TensorRT engines a network upscaler needs for this source size (NVIDIA)."""
    from jasna.engine_compiler import EngineCompilationRequest, ensure_engines_compiled
    from jasna.upscale.network import UPSCALE_NETWORKS, network_input_sizes

    network = UPSCALE_NETWORKS.get(config.upscale_model)
    if network is None:
        return
    ensure_engines_compiled(
        EngineCompilationRequest(
            device=config.device,
            fp16=bool(config.fp16),
            upscale_model=config.upscale_model,
            upscale_input_sizes=list(network_input_sizes(network, source_size, output_size)),
        ),
        log_callback=log_callback,
    )


def build_frame_upscaler(
    config: SessionConfig, device: "torch.device", source_size: "Size", output_size: "Size"
) -> "FrameUpscaler":
    if config.upscale_model == "dlss5":
        from jasna.upscale.dlss5 import Dlss5FrameUpscaler, dlss5_runtime_dir

        return Dlss5FrameUpscaler(
            device,
            source_size=source_size,
            output_size=output_size,
            preset=config.upscale_dlss5_preset,
            style=config.upscale_dlss5_style,
            intensity=config.upscale_dlss5_intensity,
            strength=config.upscale_strength,
            runtime_dir=dlss5_runtime_dir(),
        )
    if config.upscale_model == "rtx-super-res":
        from jasna.upscale.rtx import RtxFrameUpscaler

        return RtxFrameUpscaler(
            device,
            source_size=source_size,
            output_size=output_size,
            quality=config.upscale_rtx_quality,
            denoise=config.upscale_rtx_denoise,
            deblur=config.upscale_rtx_deblur,
            strength=config.upscale_strength,
        )
    from jasna.upscale.network import UPSCALE_NETWORKS, NetworkFrameUpscaler

    if config.upscale_model in UPSCALE_NETWORKS:
        return NetworkFrameUpscaler(
            UPSCALE_NETWORKS[config.upscale_model],
            device,
            source_size=source_size,
            output_size=output_size,
            fp16=bool(config.fp16),
            strength=config.upscale_strength,
        )
    raise ValueError(f"Unsupported upscale model: {config.upscale_model}")


def worker_upscale_writer(
    config: SessionConfig, session: RestorationSession, writer, source_size: "Size", output_size: "Size"
):
    """+modi: ``writer`` behind ``--upscale swiftvr`` (overlapping windows, crossfaded) or
    ``relayvsr`` (a stream with a delay). The worker starts for the job's first upscaled video and
    stays in ``session`` for the ones after it; one a failed video left unusable is replaced."""
    from jasna.session_config import UPSCALE_SWIFTVR_WINDOW_OVERLAP

    device, strength = session.device, config.upscale_strength
    if session.upscale_worker is not None and not session.upscale_worker.alive:
        session.close_upscale_worker()
    verbose = str(config.swiftvr_log_level).lower() == "debug"
    if config.upscale_model == "swiftvr":
        from jasna.restorer.swiftvr_common import resolve_swiftvr_paths
        from jasna.upscale.clip_writer import ClipUpscaleWriter
        from jasna.upscale.swiftvr import SwiftvrClipUpscaler, SwiftvrWorker, swiftvr_scale

        if session.upscale_worker is None:
            repo, sv_python, model_dir = resolve_swiftvr_paths(
                config.swiftvr_repo, config.swiftvr_python, config.swiftvr_model_dir, option="--upscale swiftvr"
            )
            session.upscale_worker = SwiftvrWorker(
                repo=repo, sv_python=sv_python, model_dir=model_dir, device=str(device),
                warmup_size=source_size, warmup_scale=swiftvr_scale(source_size[1], output_size[1]),
                accel=bool(config.swiftvr_accel), tile_megapixels=float(config.upscale_swiftvr_tile),
                verbose=verbose,
            )
        upscaler = SwiftvrClipUpscaler(
            session.upscale_worker, device, source_size=source_size, output_size=output_size, strength=strength
        )
        return ClipUpscaleWriter(
            writer, upscaler, window=int(config.upscale_swiftvr_window), overlap=UPSCALE_SWIFTVR_WINDOW_OVERLAP
        )
    from jasna.restorer.relayvsr_common import resolve_relayvsr_paths
    from jasna.upscale.relayvsr import HEAVY_MODEL_HEIGHT, RelayvsrStreamUpscaler, RelayvsrWorker, relayvsr_scale
    from jasna.upscale.stream_writer import StreamUpscaleWriter

    scale = relayvsr_scale(source_size[1], output_size[1])
    if source_size[1] * scale > HEAVY_MODEL_HEIGHT:
        logger.warning(
            "RelayVSR generates %dx%d (%dx) and the result is resized to %dx%d: far more memory and time "
            "than %dp output", source_size[0] * scale, source_size[1] * scale, scale, *output_size, HEAVY_MODEL_HEIGHT,
        )
    if session.upscale_worker is None:
        repo, rv_python, weights_dir = resolve_relayvsr_paths(
            config.relayvsr_repo, config.relayvsr_python, config.relayvsr_weights_dir
        )
        session.upscale_worker = RelayvsrWorker(
            rv_python=rv_python, weights_dir=weights_dir, device=str(device), scale=scale,
            window_size=int(config.relayvsr_window_size), wan_weights=str(config.relayvsr_wan_weights),
            kv_cache=str(config.relayvsr_kv_cache), kv_cache_dtype=str(config.relayvsr_kv_cache_dtype),
            wan_offload=relayvsr_wan_offload(config, device, repo), verbose=verbose,
        )
    upscaler = RelayvsrStreamUpscaler(
        session.upscale_worker, device, source_size=source_size, output_size=output_size, strength=strength,
        reserve_bytes=relayvsr_reserve_bytes(config, output_size),
    )
    return StreamUpscaleWriter(writer, upscaler)


def worker_upscale_ltx_warning(config: SessionConfig, device: "torch.device", source_size: "Size", output_size: "Size") -> str | None:
    """+modi: what to tell the user before an LTX job whose RelayVSR upscale is known not to fit:
    with the Wan weights on the GPU, a 16 GB card ran out of memory in the compose pass at
    2560x1920 (4x from 480p) and at 3840x2160 (2x from 1080p). With the weights streamed from
    host memory both finished."""
    if config.upscale_model != "relayvsr" or config.restoration_model_name != "ltx" or device.type != "cuda":
        return None
    import torch

    from jasna.restorer.relayvsr_common import resolve_relayvsr_paths
    from jasna.upscale.relayvsr import relayvsr_scale

    scale = relayvsr_scale(source_size[1], output_size[1])
    generated = (source_size[0] * scale, source_size[1] * scale)
    if generated[0] * generated[1] < RELAYVSR_LTX_TIGHT_PIXELS:
        return None
    if torch.cuda.get_device_properties(device).total_memory >= WORKER_LARGE_CANVAS_MIN_BYTES:
        return None
    repo, _, _ = resolve_relayvsr_paths(config.relayvsr_repo, config.relayvsr_python, config.relayvsr_weights_dir)
    if _wan_offload_verdict(config, device, repo)[0]:
        return None
    return (
        f"--upscale relayvsr generates {generated[0]}x{generated[1]} beside LTX with its Wan weights on the GPU: "
        "on a 16 GB card this ran out of memory in the compose pass. --relayvsr-wan-offload on (a current "
        "RelayVSR checkout and free host memory), a lower --upscale-height, --upscale swiftvr or a second pass "
        "over the LTX output with --restoration-model-name none fits."
    )


def secondary_restorations_for(vendor: "AcceleratorVendor") -> tuple[SecondaryRestorationName, ...]:
    """The secondary restorers a GPU of ``vendor`` can run."""
    from jasna.accelerator import AcceleratorVendor

    if vendor is AcceleratorVendor.NVIDIA:
        return get_args(SecondaryRestorationName)
    if vendor is AcceleratorVendor.AMD:
        return ("none", "unet-4x")
    return ("none",)


def upscale_models_for(vendor: "AcceleratorVendor", platform: str) -> tuple[UpscaleModelName, ...]:
    """The whole-video upscalers a GPU of ``vendor`` can run on ``platform``: the AI networks on
    NVIDIA and AMD, RTX Super Res only on NVIDIA, DLSS 5 only on NVIDIA under Windows."""
    from jasna.accelerator import AcceleratorVendor

    if vendor is AcceleratorVendor.NVIDIA:
        return ("none", "span", "realplksr", "rtx-super-res", *(("dlss5",) if platform == "win32" else ()))
    if vendor is AcceleratorVendor.AMD:
        return ("none", "span", "realplksr")
    return ("none",)


def build_restoration_session(
    config: SessionConfig,
    *,
    log_callback: Callable[[str], None] | None,
) -> RestorationSession:
    import torch

    from jasna.accelerator import is_amd_device, log_amd_backend, supports_frame_generation, vendor_for_device

    device = torch.device(config.device)
    if is_amd_device(device):
        log_amd_backend(device)
    if config.frame_generation != "none" and config.frame_generation_backend == "rtx" and not supports_frame_generation(device):
        raise ValueError(FRAME_GENERATION_NEEDS_RTX_40)
    if config.tvai_denoise and config.secondary_restoration != "tvai":
        raise ValueError("TVAI Denoise requires secondary restoration 'tvai'")
    vendor = vendor_for_device(device)
    if config.secondary_restoration not in secondary_restorations_for(vendor):
        raise ValueError(
            f"Secondary restoration '{config.secondary_restoration}' is not available in the AMD build yet"
        )
    if config.upscale_model == "dlss5":
        from jasna.upscale.dlss5 import dlss5_runtime_dir, dlss5_unavailable_reason

        reason = dlss5_unavailable_reason(device, dlss5_runtime_dir())
        if reason:
            raise ValueError(reason)
    elif config.upscale_model in WORKER_UPSCALE_MODELS:  # +modi
        from jasna.accelerator import AcceleratorVendor

        if vendor is not AcceleratorVendor.NVIDIA:
            raise ValueError(f"--upscale {config.upscale_model} needs an NVIDIA GPU")
    elif config.upscale_model not in upscale_models_for(vendor, sys.platform):
        raise ValueError(UPSCALE_RTX_NEEDS_NVIDIA)
    if config.restoration_model_name == "ltx" and ltx_unsupported_options(
        routing=config.ltx_auto_split_percent is not None,
        secondary_restoration=config.secondary_restoration,
        denoise_strength=config.denoise_strength,
    ):
        raise ValueError(
            "LTX restoration supports only RTX Super Res as secondary restoration, "
            "and denoise only with LTX only for big mosaics, where it applies to the small ones"
        )
    if (
        config.restoration_model_name == "ltx"
        and config.secondary_restoration == "rtx-super-res"
        and not nvvfx_installed()
    ):
        # +modi: refused before anything loads, not when compose first upscales.
        raise ValueError(
            "--secondary-restoration rtx-super-res with LTX needs the RTX Video Effects runtime (the "
            "nvidia-vfx package of the nvidia extra), which is not installed"
        )
    if restores_ltx_windows(config):
        if config.ltx_auto_split_percent is not None:
            # +modi: the routed BasicVSR++ would share the GPU with the window restorer.
            raise ValueError(
                f"LTX restoration cannot combine secondary restoration {config.secondary_restoration} "
                "with LTX only for big mosaics"
            )
        # +modi: a wrong path fails here, not when the compose pass starts.
        _validate_window_restorer(ltx_window_restorer_config(config))
        _check_worker_beside_large_canvas(config, device)
    session = RestorationSession(device=device, restoration_pipeline=None, log_callback=log_callback)
    provide_restoration_models(
        config, session, frozenset({config.restoration_model_name}), log_callback=log_callback
    )
    return session


def ltx_window_restorer_config(config: SessionConfig) -> SessionConfig:
    """The settings a temporal secondary restorer runs with on the windows of an LTX job's
    compose pass: scale 2 and no crop-view smoothing (the LTX camera is smooth already, and the
    windows never go through the frame pipeline)."""
    if config.secondary_restoration == "swiftvr-inline":
        return replace(config, swiftvr_scale=2, swiftvr_view_window=0)
    if config.secondary_restoration == "swiftvr-distill":
        return replace(config, swiftvr_distill_view_window=0)
    if config.secondary_restoration == "relayvsr":
        return config
    raise ValueError(f"Unsupported LTX window restorer: {config.secondary_restoration}")


def restores_ltx_windows(config: SessionConfig) -> bool:
    """Whether the job's secondary restoration runs on LTX windows in the compose pass."""
    return config.restoration_model_name == "ltx" and config.secondary_restoration in LTX_WINDOW_RESTORERS


WORKER_LARGE_CANVAS_MIN_BYTES = 20 << 30
"""GPU memory a restorer in a worker of its own (SwiftVR, RelayVSR) needs beside the decode of a
768 px LTX window: on a 16 GB card the decode or the worker ran out of memory (conv VAE, RTX 5080;
the SwiftVR worker holds 5.5 GB between windows, the RelayVSR worker 5.0 GB with its Wan weights
on the GPU). The RelayVSR worker with streamed weights is exempt."""


RELAYVSR_WAN_HOST_BYTES = {"fp8": int(4.1 * 2**30), "bf16": int(8.1 * 2**30)}
"""Host memory the streamed Wan block weights lock (RelayVSR's own measurement, both factors)."""


RELAYVSR_LTX_TIGHT_PIXELS = 2560 * 1920
"""The smallest frame RelayVSR generated beside LTX when a 16 GB card ran out of memory with the
Wan weights on the GPU (1280x960 fitted)."""

# What the jasna process took on top of its level at a RelayVSR video's first frame (RTX 5080,
# 2026-12-07, ``nvidia-smi`` per process): 0.9 GiB at 1440x1080 output and 2.4 to 2.8 GiB at
# 2880x2160 beside BasicVSR++; 3.7, 5.3 and 5.9 GiB beside LTX with 512 px windows at 1440x1080,
# 2880x2160 and 3840x2160. The decode of a 768 px window took 7.6 GiB.
RELAYVSR_RESERVE_BASE_BYTES = int(0.75 * 2**30)
RELAYVSR_RESERVE_BYTES_PER_OUTPUT_PIXEL = 450
RELAYVSR_RESERVE_LTX_DECODE_BYTES = {False: int(2.5 * 2**30), True: int(7.0 * 2**30)}
"""The decode of an LTX window, by ``--ltx-large-canvas``."""
RELAYVSR_RESERVE_MARGIN_BYTES = 2**30
"""Kept free on top: with the K/V cache on the GPU the same video took as long as with the
cache in host memory, so the GPU is chosen only where the card is not filled by it."""


def _check_worker_beside_large_canvas(config: SessionConfig, device: "torch.device") -> None:
    worker_restorers = ("swiftvr-inline", "relayvsr")
    if config.secondary_restoration not in worker_restorers or not config.ltx_large_canvas or device.type != "cuda":
        return
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    if total >= WORKER_LARGE_CANVAS_MIN_BYTES:
        return
    way_out = "Drop --ltx-large-canvas or use swiftvr-distill."
    if config.secondary_restoration == "relayvsr":
        if _wan_offload_verdict(config, device, _relayvsr_paths(config)[0])[0]:
            # With its weights streamed the worker holds 1.2 GiB between windows (5.0 GiB otherwise):
            # a 16 GB card with 2.9 GiB taken by other programs fitted.
            return
        way_out = (
            "Stream the worker's weights (--relayvsr-wan-offload on: a current RelayVSR checkout and free host "
            "memory), drop --ltx-large-canvas or use swiftvr-distill."
        )
    raise ValueError(
        f"--secondary-restoration {config.secondary_restoration} with an LTX model and --ltx-large-canvas "
        f"needs a GPU with {WORKER_LARGE_CANVAS_MIN_BYTES >> 30} GB or more ({total / 2**30:.0f} GB here): "
        f"its worker does not fit beside the decode of a 768 px window. {way_out}"
    )


def _validate_window_restorer(refined: SessionConfig) -> None:
    if refined.secondary_restoration == "swiftvr-inline":
        from jasna.restorer.swiftvr_common import resolve_swiftvr_paths

        resolve_swiftvr_paths(
            refined.swiftvr_repo, refined.swiftvr_python, refined.swiftvr_model_dir, mode="swiftvr-inline"
        )
    elif refined.secondary_restoration == "relayvsr":
        repo = _relayvsr_paths(refined)[0]
        if refined.relayvsr_wan_offload == "on":
            from jasna.restorer.relayvsr_common import require_wan_offload

            require_wan_offload(repo)
    else:
        from jasna.restorer.swiftvr_distill_model import resolve_swiftvr_distill_model_path

        resolve_swiftvr_distill_model_path(refined.swiftvr_distill_model)


def provide_restoration_models(
    config: SessionConfig,
    session: RestorationSession,
    models: frozenset[RestorationModelName],
    *,
    log_callback: Callable[[str], None] | None,
) -> None:
    """Load each of ``models`` the session does not hold yet; LTX with ``ltx_auto_split_percent``
    also needs BasicVSR++ for the small mosaics."""
    routed = "ltx" in models and config.ltx_auto_split_percent is not None
    if ("basicvsrpp" in models or routed) and session.restoration_pipeline is None:
        session.restoration_pipeline = _build_basicvsrpp_pipeline(config, session.device, log_callback=log_callback)
    if "ltx" in models and session.ltx_files is None:
        session.ltx_files = _ltx_model_files(config, session.device)
    if "ltx" in models and config.secondary_restoration == "rtx-super-res" and session.ltx_super_res is None:
        from jasna.ltx.super_res import LtxSuperRes

        session.ltx_super_res = LtxSuperRes(
            device=session.device,
            quality=config.rtx_quality,
            denoise=config.rtx_denoise,
            deblur=config.rtx_deblur,
            strength=config.rtx_strength,
            highbitrate=config.rtx_highbitrate,
        )
    if "ltx" in models and restores_ltx_windows(config) and session.ltx_super_res is None:
        from jasna.ltx.window_restorer import LtxWindowRestorer

        refined, device = ltx_window_restorer_config(config), session.device
        session.ltx_super_res = LtxWindowRestorer(
            config.secondary_restoration,
            lambda: _build_secondary_restorer(refined, device),
        )


def _build_basicvsrpp_pipeline(
    config: SessionConfig, device: "torch.device", *, log_callback: Callable[[str], None] | None
) -> "RestorationPipeline":
    from jasna.accelerator import is_amd_device
    from jasna.engine_compiler import EngineCompilationRequest, ensure_engines_compiled
    from jasna.restorer.basicvsrpp_mosaic_restorer import BasicvsrppMosaicRestorer
    from jasna.restorer.denoise import DenoiseStrength
    from jasna.restorer.restoration_pipeline import RestorationPipeline

    model_path = config.model_path("basicvsrpp")
    compile_result = ensure_engines_compiled(
        EngineCompilationRequest(
            device=str(device),
            fp16=bool(config.fp16),
            basicvsrpp=config.compile_basicvsrpp and not is_amd_device(device),
            basicvsrpp_model_path=str(model_path),
            detection=True,
            detection_model_name=config.detection_model_name,
            detection_model_path=str(config.detection_model_path),
            detection_batch_size=int(config.batch_size),
            unet4x=(config.secondary_restoration == "unet-4x"),
        ),
        log_callback=log_callback,
    )
    return RestorationPipeline(
        restorer=BasicvsrppMosaicRestorer(
            checkpoint_path=str(model_path),
            device=device,
            max_clip_size=int(config.max_clip_size),
            use_tensorrt=compile_result.use_basicvsrpp_tensorrt,
            fp16=bool(config.fp16),
        ),
        secondary_restorer=_build_secondary_restorer(config, device),
        denoise_strength=DenoiseStrength(config.denoise_strength),
    )


LTX_FAST_NEEDS_BLACKWELL = "The fast LTX model needs an RTX 50-series (Blackwell) GPU"
FRAME_GENERATION_NEEDS_RTX_40 = (
    "Frame generation needs an NVIDIA RTX 40-series or newer GPU for the rtx backend; "
    "--frame-generation-backend rife runs on every GPU"
)
UPSCALE_RTX_NEEDS_NVIDIA = "RTX Super Res upscaling needs an NVIDIA GPU"


def _ltx_model_files(config: SessionConfig, device: "torch.device") -> "LtxModelFiles":
    from jasna.ltx.model_files import LtxModelFiles

    from jasna.accelerator import TRITON_HIP_ARCHITECTURES, amd_gpu_architecture, is_amd_device, supports_nvfp4
    from jasna.ltx.transformer import require_kernels

    if config.ltx_fast and not supports_nvfp4(device):
        raise ValueError(LTX_FAST_NEEDS_BLACKWELL)
    if is_amd_device(device) and (architecture := amd_gpu_architecture(device)) not in TRITON_HIP_ARCHITECTURES:
        raise ValueError(
            f"LTX can't run on this AMD GPU ({architecture}): it needs a Radeon RX 7000 or 9000 series GPU. "
            "Use BasicVSR++ instead."
        )
    require_kernels(device)
    if config.ltx_trial:
        from jasna.ltx.model_files import LTX_TRIAL_NOTICE

        logger.warning(LTX_TRIAL_NOTICE)
        return LtxModelFiles.placeholder(
            config.ltx_model,
            fast=config.ltx_fast,
            previous=config.ltx_previous_models,
            encoder=config.ltx_vae_encoder,
            decoder=config.ltx_vae_decoder,
        )
    return LtxModelFiles.from_dir(
        config.model_path("ltx"),
        config.ltx_model,
        fast=config.ltx_fast,
        previous=config.ltx_previous_models,
        encoder=config.ltx_vae_encoder,
        decoder=config.ltx_vae_decoder,
    )


def segment_job_config(config: SessionConfig, source_codec: str, input_video: Path) -> SessionConfig:
    """A segment job copies the parts it leaves alone, so its output keeps the source codec.
    The CQ and custom encoder settings were chosen for ``config.codec`` (``tune=uhq`` of
    av1_nvenc fails on h264_nvenc), so another codec gets only its own default CQ."""
    if source_codec == config.codec:
        return config
    from jasna.media.encoder_settings import encoder_cq_spec

    cq = encoder_cq_spec(source_codec, config.encoder_vendor).default
    logger.warning(
        "%s: the output keeps the source codec %s so the parts without changes can be copied; "
        "the CQ and custom encoder settings are for %s and are not used (%s CQ %d)",
        input_video.name,
        source_codec.upper(),
        config.codec.upper(),
        source_codec.upper(),
        cq,
    )
    return replace(config, codec=source_codec, encoder_settings={"cq": cq})


@dataclass(frozen=True)
class SpliceSource:
    """A video that can be restored in parts: its metadata, codec and keyframes."""

    metadata: "VideoMetadata"
    codec: str
    index: "KeyframeIndex"


def splice_source(config: SessionConfig, source: Path, output: Path) -> SpliceSource:
    """Raises ``SmartRenderCompatibilityError`` when ``source`` cannot be restored in parts
    into ``output``."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.frame_rate import retarget_requested
    from jasna.media.probe import restoration_metadata
    from jasna.media.splice import (
        SmartRenderCompatibilityError,
        canonical_codec,
        probe_keyframes,
        validate_smart_render,
    )

    if config.frame_generation != "none":
        # Copied parts keep the source frame rate, so they cannot sit next to doubled ones.
        raise SmartRenderCompatibilityError("Smart rendering cannot be combined with frame generation")
    if config.upscale_model != "none":
        # Copied parts keep the source size, so they cannot sit next to upscaled ones.
        raise SmartRenderCompatibilityError("Smart rendering cannot be combined with upscaling")
    metadata = restoration_metadata(str(source), config.deinterlace)
    if metadata.field_rate:
        # Copied parts keep the source frame rate, so they cannot sit next to doubled ones.
        raise SmartRenderCompatibilityError("Smart rendering cannot be combined with double frame rate deinterlacing")
    codec = canonical_codec(metadata.codec_name)
    validate_smart_render(
        metadata,
        output_path=output,
        codec=codec,
        retarget_high_fps=retarget_requested(
            config.retarget_high_fps, config.restoration_model_name, keeps_source_rate=True, field_rate=False
        ),
        encoder_vendor=AcceleratorVendor(config.encoder_vendor),
    )
    return SpliceSource(metadata, codec, probe_keyframes(source, metadata))


@dataclass(frozen=True)
class SegmentJob:
    """A job that restores ranges and copies the rest: its config in the source codec, the
    plan of its ranges and the source's restoration metadata, probed once for both."""

    config: SessionConfig
    splice_plan: "SplicePlan"
    metadata: "VideoMetadata"

    @property
    def reencodes_whole_video(self) -> bool:
        """With the CPU encoder, or past the GPU encoder's B-frame cap, the ranges cannot be cut
        out, so the pipeline re-encodes the whole video with BasicVSR++ and keeps no finished parts."""
        from jasna.accelerator import AcceleratorVendor
        from jasna.media.splice import must_reencode_whole_video

        return must_reencode_whole_video(
            self.config.codec, self.splice_plan.index, AcceleratorVendor(self.config.encoder_vendor)
        )


def _require_ltx_cuts(config: SessionConfig, spliced: SpliceSource) -> None:
    """LTX restores ranges only as cut-out parts, which the CPU encoder cannot make and the GPU
    encoder cannot match past its B-frame cap."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.splice import SmartRenderCompatibilityError, h264_b_frames_over_cap

    if config.encoder_vendor == AcceleratorVendor.CPU:
        raise SmartRenderCompatibilityError(
            "The CPU video encoder cannot cut LTX ranges out of a video; use the GPU encoder, "
            "restore the ranges with BasicVSR++, or clear them to restore the whole video with LTX"
        )
    if h264_b_frames_over_cap(spliced.codec, spliced.index, AcceleratorVendor(config.encoder_vendor)):
        raise SmartRenderCompatibilityError(
            f"This H.264 video uses {spliced.index.max_b_frames} consecutive B-frames, more than the GPU encoder "
            "can match, so LTX ranges cannot be cut out of it; restore the ranges with BasicVSR++, "
            "or clear them to restore the whole video with LTX"
        )


def plan_segment_job(
    config: SessionConfig, source: Path, spliced: SpliceSource, segments: "tuple[SegmentRange, ...]"
) -> SegmentJob:
    from jasna.media.splice import build_splice_plan
    from jasna.segments import job_models

    if "ltx" in job_models(config.restoration_model_name, segments):
        _require_ltx_cuts(config, spliced)
    plan = build_splice_plan(segments, spliced.index, duration=spliced.metadata.duration)
    if config.lut_path is not None or config.sharpen_strength > 0 or config.deinterlace_for(spliced.metadata) != "off":
        logger.info(
            "%s: a color LUT, sharpening or deinterlacing applies, so the parts without ranges are encoded again",
            source.name,
        )
        plan = plan.reencoding_copies()
    job_config = segment_job_config(config, spliced.codec, source)
    if job_config.fmp4:
        logger.warning(
            "Fragmented MP4 is not available with segment processing; the output is assembled after processing finishes"
        )
        job_config = replace(job_config, fmp4=False)
    return SegmentJob(job_config, plan, spliced.metadata)


def scan_video(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    metadata: "VideoMetadata",
    *,
    on_progress: Callable[[float], None],
) -> "MosaicSamples":
    """The mosaic scan of ``--scan-output``: one sample a second, per eye for stereo VR."""
    from jasna.mosaic_scan import scan_mosaic_sizes
    from jasna.vr180 import resolve_vr_mode

    return scan_mosaic_sizes(
        session.detection_model_for(config),
        input_video,
        metadata,
        stereo=resolve_vr_mode(config.vr_mode, metadata, input_video).layout(metadata),
        batch_size=config.batch_size,
        device=session.device,
        decode_backend=config.decode_backend,
        deinterlace=config.deinterlace,
        disable_progress=config.disable_progress,
        on_progress=on_progress,
    )


def find_resume_output(
    config: SessionConfig, source: Path, output: Path, segments: "tuple[SegmentRange, ...]"
) -> Path | None:
    """The output whose saved work continues this job, so it wins over GUI file conflicts
    (idea from #415), including an earlier auto-rename. The job is derived as a run derives
    it; ranges that cannot be restored in parts raise as the run would."""
    from jasna.job_resume import ResumeJob, saved_outputs
    from jasna.media.probe import get_video_meta_data

    candidates = saved_outputs(config, output)
    if not candidates:
        return None
    metadata = get_video_meta_data(str(source))
    for saved in candidates:
        job = plan_segment_job(config, source, splice_source(config, source, saved), segments) if segments else None
        checkpoint = (
            ResumeJob(config, source, saved, metadata, None) if job is None
            else ResumeJob(job.config, source, saved, metadata, job.splice_plan)
        )
        if checkpoint.matches():
            return saved
    return None


def build_pipeline(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    output_video: Path,
    *,
    progress_callback: Callable | None = None,
    segments: "tuple[SegmentRange, ...] | None" = None,
    splice_plan: "SplicePlan | None" = None,
    source_metadata: "VideoMetadata | None" = None,
) -> "Pipeline":
    """A per-video ``Pipeline``; the session first loads any model the segments ask for.
    ``source_metadata`` is the restoration metadata a plan already probed."""
    from jasna.pipeline import Pipeline
    from jasna.segments import job_models

    provide_restoration_models(
        config, session, job_models(config.restoration_model_name, segments), log_callback=None
    )
    return Pipeline(
        config=config,
        session=session,
        input_video=input_video,
        output_video=output_video,
        progress_callback=progress_callback,
        segments=segments,
        splice_plan=splice_plan,
        source_metadata=source_metadata,
    )


def build_job_pipeline(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    output_video: Path,
    segment_job: SegmentJob | None,
    *,
    progress_callback: Callable | None,
) -> "Pipeline":
    """The pipeline of a job: ``segment_job`` when it restores ranges, else the whole video."""
    if segment_job is None:
        return build_pipeline(config, session, input_video, output_video, progress_callback=progress_callback)
    return build_pipeline(
        segment_job.config,
        session,
        input_video,
        output_video,
        progress_callback=progress_callback,
        segments=segment_job.splice_plan.segments,
        splice_plan=segment_job.splice_plan,
        source_metadata=segment_job.metadata,
    )
