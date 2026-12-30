# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The modi fork's part of the ``jasna`` command line: its options, their checks and the
``SessionConfig`` fields they fill.

Upstream keeps the parser in ``jasna.cli_parser`` and the run in ``jasna.main``; both call into
this module at a few marked places (``+modi``), so that an upstream change to those files meets
as little fork code as possible.
"""

from __future__ import annotations

import argparse
import sys

from jasna.cli_help import CLI_HELP
from jasna.session_config import LTX_SHARPEN_RTX_DEBLUR

# Added to upstream's ``--secondary-restoration`` choices.
SECONDARY_RESTORATION_CHOICES = ["swiftvr-inline", "swiftvr-distill", "relayvsr"]

SECONDARY_RESTORATION_HELP = (
    ' "swiftvr-inline" runs SwiftVR in a worker beside the pipeline (no intermediate files); it needs '
    '--swiftvr-repo, see the "SwiftVR" group. "swiftvr-distill" (experimental) runs a small 2x model '
    'distilled from SwiftVR inside the jasna process; it needs swiftvr-distill.pt in model_weights/ (or '
    '--swiftvr-distill-model). With an LTX model, both redraw each LTX window at 2x when it is '
    'composited (after the LTX model has left the GPU). "relayvsr" runs the RelayVSR streaming model '
    'the same way and works with an LTX model only; it needs --relayvsr-repo, see the "RelayVSR" '
    'group. Redrawing LTX windows does not go with --ltx-auto-split: choosing one of the three with '
    'an LTX model turns that routing off when --ltx-auto-split is not given, and a value above 0 is '
    'an error.'
)

FRAME_GENERATION_CHOICES = ["4x"]

# Added to upstream's ``--upscale`` choices (``session_config.WORKER_UPSCALE_MODELS``).
UPSCALE_CHOICES = ["swiftvr", "relayvsr"]

UPSCALE_HELP = (
    ' "swiftvr" runs the SwiftVR diffusion restorer on whole frames, in tiles and overlapping windows; '
    'it needs --swiftvr-repo. "relayvsr" runs the RelayVSR streaming super-resolution model on whole '
    'frames; it needs --relayvsr-repo. Both are far slower than the others, run in a worker beside the '
    'restoration (about 10 GB of VRAM on top of it), and cannot be combined with --secondary-restoration '
    'or --frame-generation.'
)

DETECTION_MODEL_PATH_HELP = (
    " model_weights/ is searched in: $JASNA_MODEL_WEIGHTS_DIR, next to the executable (frozen build), "
    "CWD, then next to the jasna package."
)

LTX_FULL_FRAME_HELP = (
    "With an LTX model: restore the whole frame of every scene instead of the mosaics a detector finds "
    "(no detector runs), for videos whose blur the detector does not find, such as a Gaussian blur. "
    "Every pixel of the output is drawn by the model. The frame is restored at its own resolution, so "
    "it is far slower and needs far more VRAM than restoring detected mosaics: 1280x720 nearly fills a "
    "16 GB GPU; a larger frame logs a warning and is encoded and decoded in chunks where the VRAM does "
    "not hold a window (1920x1080 ran on a 16 GB GPU, about 3 times as long a frame as 1280x720). "
    "Checked with the kiyo-ltx weights. Small mosaics are not routed to BasicVSR++ (as with "
    "--ltx-auto-split 0). Not with --secondary-restoration, --ltx-large-canvas, --segments auto, "
    "--upscale-order before or stereo VR; --segments with ranges restores those ranges whole "
    "(default: off)"
)

RTX_DEBLUR_HELP = (
    "RTX Super Res deblur level, none to disable (default: none; low in an LTX job with "
    "--secondary-restoration rtx-super-res, where the deblur pass is what sharpens the LTX windows)"
)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def add_restoration_arguments(restoration) -> None:
    restoration.add_argument(
        "--ltx-full-frame",
        default=False,
        action="store_true",
        help=LTX_FULL_FRAME_HELP,
    )


def add_rtx_arguments(rtx) -> None:
    rtx.add_argument(
        "--rtx-strength",
        type=float,
        default=1.0,
        help="Strength of every RTX Super Res pass (upscale, denoise, deblur), 0.0-1.0; lower values blend "
             "toward the unprocessed picture. Needs nvidia-vfx 0.2.0.0+ (default: %(default)s)",
    )
    rtx.add_argument(
        "--rtx-highbitrate",
        default=False,
        action="store_true",
        help="Use the RTX Super Res upscale models tuned for clean, high-bitrate sources (HIGHBITRATE_*). "
             "They skip compression-artifact suppression, which may keep more detail on the restored frames. "
             "Experimental (default: off)",
    )


def add_secondary_groups(parser: argparse.ArgumentParser) -> None:
    """The SwiftVR, SwiftVR distill and RelayVSR groups."""
    swiftvr = parser.add_argument_group("SwiftVR")
    from jasna.restorer.swiftvr_common import add_swiftvr_arguments
    add_swiftvr_arguments(swiftvr)

    swiftvr_distill = parser.add_argument_group("SwiftVR distill (experimental)")
    swiftvr_distill.add_argument(
        "--swiftvr-distill-model",
        type=str,
        default="",
        help='Path to the SwiftVR distillation checkpoint for --secondary-restoration '
             'swiftvr-distill. If not set, uses "<model_weights>/swiftvr-distill.pt"; a bare '
             'file name is looked up in model_weights/. The weights are not bundled: download '
             'swiftvr-distill.pt from https://huggingface.co/okatti/swiftvr-distill (AGPL-3.0).',
    )
    swiftvr_distill.add_argument(
        "--swiftvr-distill-view-window",
        type=int,
        default=15,
        metavar="N",
        help="Smooth the placement of the crops the model sees over N frames, like "
             "--swiftvr-view-window (default: %(default)s; 0 disables). On real footage it "
             "lowers the frame-to-frame flicker without costing detail.",
    )
    swiftvr_distill.add_argument(
        "--swiftvr-distill-strength",
        type=float,
        default=0.75,
        metavar="S",
        help="Scale the detail the model adds to its upscaled input (0-2; default: "
             "%(default)s). 0 is the plain bilinear upscale, 1 the model's output; lower "
             "values trade detail for less frame-to-frame flicker. The default keeps the "
             "flicker below that of swiftvr-inline at scale 2.",
    )
    swiftvr_distill.add_argument(
        "--swiftvr-distill-stabilize",
        type=int,
        default=0,
        metavar="N",
        help="Experimental: blend the detail the model adds over N frames on each side "
             "(0-8; default: %(default)s, disabled). A neighbouring frame only contributes "
             "where its input is close to that of the current frame, so moving content is "
             "left alone. On the test footage it traded detail for flicker like a lower "
             "--swiftvr-distill-strength; not measured on real footage.",
    )

    relayvsr = parser.add_argument_group("RelayVSR (--secondary-restoration relayvsr, LTX windows)")
    relayvsr.add_argument(
        "--relayvsr-repo", type=str, default="",
        help="Path to the RelayVSR checkout (fork sh202603/RelayVSR, branch windows-support). Required "
             "for --secondary-restoration relayvsr.",
    )
    relayvsr.add_argument(
        "--relayvsr-python", type=str, default="",
        help="Python of the RelayVSR venv (default: <repo>/.venv/bin/python; on Windows "
             "<repo>/.venv/Scripts/python.exe).",
    )
    relayvsr.add_argument(
        "--relayvsr-weights-dir", type=str, default="",
        help="Directory of the RelayVSR checkpoints (default: <repo>/weights). LTX windows run at 2x, "
             "which needs wan_x2.safetensors and flash_x2.safetensors.",
    )
    relayvsr.add_argument(
        "--relayvsr-window-size", type=int, default=16, metavar="N",
        help="Keyframe interval + 1 (default: %(default)s): the large model restores every (N-1)th frame "
             "and the small one the frames between. Larger is faster and drifts further from the input.",
    )
    relayvsr.add_argument(
        "--relayvsr-wan-weights", type=str, default="fp8", choices=["fp8", "bf16"],
        help="The Wan weights where --relayvsr-fast is not in use. fp8 halves them on the GPU and speeds up "
             "the keyframes; it needs an RTX 40 series or newer GPU and falls back to bf16 (with a warning) "
             "elsewhere (default: %(default)s).",
    )
    relayvsr.add_argument(
        "--relayvsr-kv-cache", type=str, default="auto", choices=["auto", "gpu", "cpu"],
        help="Where the Wan K/V cache of a video (--upscale) or a window lives: auto uses the GPU when it "
             "fits at the start, for --upscale beside what the restoration still takes after that; cpu "
             "keeps it in host memory (default: %(default)s).",
    )
    relayvsr.add_argument(
        "--relayvsr-kv-cache-dtype", type=str, default="native", choices=["native", "int8"],
        help="int8 halves the K/V cache and changes the output slightly (default: %(default)s).",
    )
    relayvsr.add_argument(
        "--relayvsr-wan-offload", type=str, default="auto", choices=["auto", "on", "off"],
        help="Keep the Wan block weights in host memory and stream them to the GPU one block ahead of "
             "the computation: the same frames at about the same speed, with 3.8 GiB (fp8) or 7.5 GiB "
             "(bf16) less VRAM for 4.1 or 8.1 GiB of locked host memory. auto turns it on for a GPU "
             "under 20 GB when the checkout has it and the host memory is free (default: %(default)s).",
    )

    relayvsr.add_argument(
        "--relayvsr-fast", type=str, default="auto", choices=["auto", "on", "off"],
        help="Run RelayVSR with its own --fast options: INT8 weights and attention in both models, attention "
             "windows shared by nearby tokens, and the frame two windows share decoded once. The whole-frame "
             "upscale of a 480p video took 0.44 times as long at 2x and 0.37 times at 4x; the frames differ "
             "slightly from the ones without it. auto uses them where the RelayVSR checkout has them "
             "(a2e5896 or later) and --relayvsr-wan-weights elsewhere; on is an error there; off always "
             "runs with --relayvsr-wan-weights (default: %(default)s).",
    )


def add_upscale_arguments(upscale) -> None:
    from jasna.session_config import (
        UPSCALE_ORDERS,
        UPSCALE_SWIFTVR_DEFAULT_TILE_MEGAPIXELS,
        UPSCALE_SWIFTVR_DEFAULT_WINDOW,
        UPSCALE_SWIFTVR_WINDOW_OVERLAP,
    )

    upscale.add_argument(
        "--upscale-order", choices=UPSCALE_ORDERS, default="after",
        help="--upscale relayvsr with an LTX model: after upscales the restored frames; before upscales the "
             "source first, detects the mosaics on the source and restores them at the output size, so the "
             "restored areas are not upscaled again. The upscaled video is kept beside the job's saved "
             "progress until the job is done (default: %(default)s).",
    )
    upscale.add_argument(
        "--upscale-swiftvr-tile", type=float, default=UPSCALE_SWIFTVR_DEFAULT_TILE_MEGAPIXELS, metavar="MP",
        help="--upscale swiftvr: largest tile SwiftVR restores in one call, in megapixels after upscaling "
             "(default: %(default)s). The frame is divided evenly into the fewest tiles that fit. Larger "
             "tiles need more VRAM (FP8: about 7.5 GiB at 1.05, 9.0 GiB at 1.64).",
    )
    upscale.add_argument(
        "--upscale-swiftvr-window", type=int, default=UPSCALE_SWIFTVR_DEFAULT_WINDOW, metavar="N",
        help="--upscale swiftvr: frames SwiftVR restores per call (default: %(default)s). Neighbouring "
             f"windows share {UPSCALE_SWIFTVR_WINDOW_OVERLAP} frames and are crossfaded there. 4k+1 values "
             "avoid padding.",
    )


def add_frame_generation_arguments(encoding) -> None:
    encoding.add_argument(
        "--frame-generation-backend",
        type=str,
        default="rtx",
        choices=["rife", "rtx"],
        help=CLI_HELP["frame_generation_backend"],
    )
    encoding.add_argument(
        "--frame-generation-rtx-mode",
        type=str,
        default="medium",
        choices=["low", "medium", "high"],
        help=CLI_HELP["frame_generation_rtx_mode"],
    )
    encoding.add_argument(
        "--frame-generation-model-path",
        type=str,
        default="",
        help=CLI_HELP["frame_generation_model_path"],
    )


# ---------------------------------------------------------------------------
# SessionConfig
# ---------------------------------------------------------------------------


def rtx_deblur(args: argparse.Namespace, restoration_models: dict) -> str:
    """``--rtx-deblur`` resolved: off unless given, except where RTX Super Res sharpens LTX
    canvases, where the deblur pass is the one that sharpens: low in an LTX job's compose pass
    (``--secondary-restoration rtx-super-res``)."""
    if args.rtx_deblur is not None:
        return str(args.rtx_deblur).lower()
    return LTX_SHARPEN_RTX_DEBLUR if ltx_sharpens(args, restoration_models) else "none"


def ltx_sharpens(args: argparse.Namespace, restoration_models: dict) -> bool:
    """Whether the job is an LTX model with ``--secondary-restoration rtx-super-res``."""
    model = restoration_models.get(getattr(args, "restoration_model_name", None))
    return model is not None and model[0] == "ltx" and str(args.secondary_restoration).lower() == "rtx-super-res"


def session_config_fields(args: argparse.Namespace, restoration_models: dict) -> dict[str, object]:
    """The ``SessionConfig`` fields the fork's options fill (``rtx_deblur`` replaces upstream's)."""
    return dict(
        rtx_deblur=rtx_deblur(args, restoration_models),
        rtx_strength=float(args.rtx_strength),
        rtx_highbitrate=bool(args.rtx_highbitrate),
        frame_generation_backend=str(args.frame_generation_backend).lower(),
        frame_generation_rtx_mode=str(args.frame_generation_rtx_mode).lower(),
        frame_generation_model_path=str(args.frame_generation_model_path).strip(),
        swiftvr_repo=str(getattr(args, "swiftvr_repo", "") or ""),
        swiftvr_python=str(getattr(args, "swiftvr_python", "") or ""),
        swiftvr_model_dir=str(getattr(args, "swiftvr_model_dir", "") or ""),
        swiftvr_scale=int(getattr(args, "swiftvr_scale", 4)),
        swiftvr_accel=bool(getattr(args, "swiftvr_accel", True)),
        swiftvr_view_window=int(getattr(args, "swiftvr_view_window", 15)),
        swiftvr_log_level=str(getattr(args, "log_level", "error")),
        swiftvr_distill_model=str(getattr(args, "swiftvr_distill_model", "") or ""),
        swiftvr_distill_view_window=int(getattr(args, "swiftvr_distill_view_window", 15)),
        swiftvr_distill_strength=float(getattr(args, "swiftvr_distill_strength", 0.75)),
        swiftvr_distill_stabilize=int(getattr(args, "swiftvr_distill_stabilize", 0)),
        relayvsr_repo=str(getattr(args, "relayvsr_repo", "") or ""),
        relayvsr_python=str(getattr(args, "relayvsr_python", "") or ""),
        relayvsr_weights_dir=str(getattr(args, "relayvsr_weights_dir", "") or ""),
        relayvsr_window_size=int(getattr(args, "relayvsr_window_size", 16)),
        relayvsr_wan_weights=str(getattr(args, "relayvsr_wan_weights", "fp8")),
        relayvsr_kv_cache=str(getattr(args, "relayvsr_kv_cache", "auto")),
        relayvsr_kv_cache_dtype=str(getattr(args, "relayvsr_kv_cache_dtype", "native")),
        relayvsr_wan_offload=str(getattr(args, "relayvsr_wan_offload", "auto")),
        relayvsr_fast=str(getattr(args, "relayvsr_fast", "auto")),
        upscale_swiftvr_tile=float(args.upscale_swiftvr_tile),
        upscale_swiftvr_window=int(args.upscale_swiftvr_window),
        upscale_order=str(getattr(args, "upscale_order", "after")),
        ltx_full_frame=bool(getattr(args, "ltx_full_frame", False)),
    )


# ---------------------------------------------------------------------------
# Checks (no GPU needed)
# ---------------------------------------------------------------------------


def _explicit(option: str) -> bool:
    return any(value == option or value.startswith(option + "=") for value in sys.argv[1:])


def explicit_rtx_scale() -> bool:
    return _explicit("--rtx-scale")


def check_ltx_rtx_scale(
    parser: argparse.ArgumentParser, args: argparse.Namespace, restoration_models: dict, model_option: str
) -> None:
    """With an LTX model RTX Super Res only runs on LTX windows, at 2x (the small mosaics that
    ``--ltx-auto-split`` routes to BasicVSR++ get no secondary restoration)."""
    if (
        ltx_sharpens(args, restoration_models)
        and explicit_rtx_scale()
        and int(args.rtx_scale) != 2
    ):
        parser.error(f"{model_option} runs RTX Super Res at scale 2; --rtx-scale {args.rtx_scale} is not supported")


def default_ltx_auto_split(args: argparse.Namespace, restoration_models: dict) -> None:
    """Upstream routes small mosaics to BasicVSR++ by default since v0.13.1. A window restorer
    (``LTX_WINDOW_RESTORERS``) cannot run beside that routing, so choosing one with an LTX model
    turns the routing off unless ``--ltx-auto-split`` was given: every mosaic goes through LTX and
    its windows are redrawn. A given percentage other than 0 stays and is refused by
    ``check_ltx_window_restorer``."""
    from jasna.session_config import LTX_WINDOW_RESTORERS

    secondary = str(args.secondary_restoration).lower()
    full_frame = bool(getattr(args, "ltx_full_frame", False))
    if restoration_models[args.restoration_model_name][0] != "ltx":
        return
    if secondary not in LTX_WINDOW_RESTORERS and not full_frame:
        return
    if _explicit("--ltx-auto-split") or args.ltx_auto_split == 0:
        return
    args.ltx_auto_split = 0
    if full_frame:
        # The whole frame is one LTX track: there is no small mosaic to route, so nothing to note.
        return
    print(
        f"Note: --secondary-restoration {secondary} redraws LTX windows, so small mosaics are not routed to "
        "BasicVSR++ in this job (as with --ltx-auto-split 0).",
        file=sys.stderr,
    )


def check_ltx_window_restorer(
    parser: argparse.ArgumentParser, args: argparse.Namespace, model_option: str, *, routing: bool
) -> None:
    """SwiftVR, its distill student and RelayVSR run on LTX windows, at 2x, and not with
    ``--ltx-auto-split``: its BasicVSR++ would share the GPU with them, and the small mosaics it
    takes get no secondary restoration anyway."""
    from jasna.session_config import LTX_WINDOW_RESTORERS

    secondary = str(args.secondary_restoration).lower()
    if secondary not in LTX_WINDOW_RESTORERS:
        return
    if routing:
        parser.error(
            f"{model_option} cannot combine --secondary-restoration {secondary} with --ltx-auto-split "
            f"{args.ltx_auto_split:g} (leave --ltx-auto-split out, or pass 0)"
        )
    if secondary == "swiftvr-inline" and _explicit("--swiftvr-scale") and int(args.swiftvr_scale) != 2:
        parser.error(f"{model_option} runs SwiftVR at scale 2; --swiftvr-scale {args.swiftvr_scale} is not supported")
    if secondary == "swiftvr-distill" and bool(args.ltx_large_canvas) and int(args.swiftvr_distill_stabilize) > 0:
        parser.error(
            f"{model_option} cannot combine --ltx-large-canvas and --swiftvr-distill-stabilize "
            "(about 10 GB of VRAM at 768 px)"
        )


def ltx_previous_names_hint(config, directory, missing) -> str | None:
    """What to do when ``directory`` only lacks files because upstream v0.13.0 renamed them.

    A model folder converted for Jasna 0.12 (kukkiri's weights, a self-trained model) holds the 2-step
    and 4-step transformers under their ``alpha1`` names. Without this hint the CLI would go on to the
    download prompt, which needs the official release and says nothing about the names.
    """
    if not missing or config.ltx_previous_models:
        return None
    from jasna.ltx.model_files import missing_downloads

    if missing_downloads(
        directory,
        config.ltx_model,
        fast=config.ltx_fast,
        previous=True,
        encoder=config.ltx_vae_encoder,
        decoder=config.ltx_vae_decoder,
    ):
        return None
    names = ", ".join(file.name.removesuffix(".enc") for file in missing)
    v1_name = {"distilled2": "ltx-v1", "distilled4": "ltx-4step-v1"}.get(config.ltx_model)
    v1_way = f", or pass --restoration-model-name {v1_name}" if v1_name else ""
    return (
        f"the LTX model in {directory} uses the file names of Jasna 0.12 (not found under the current "
        f"names: {names}). Rename the file (alpha1 to alpha2 in its name){v1_way}."
    )


# ---------------------------------------------------------------------------
# Run (called from ``jasna.main._main`` in this order)
# ---------------------------------------------------------------------------


def _check_worker_upscale(args: argparse.Namespace, secondary_name: str) -> None:
    """``--upscale swiftvr`` / ``relayvsr``: the worker shares the GPU with the restoration, so no
    secondary restoration and no frame generation run beside it; its checkout is checked here,
    before the engines compile."""
    from jasna.session_config import UPSCALE_SWIFTVR_WINDOW_OVERLAP

    upscale = str(args.upscale).lower()
    if upscale not in UPSCALE_CHOICES:
        return
    option = f"--upscale {upscale}"
    if secondary_name != "none":
        raise ValueError(
            f"{option} cannot be combined with --secondary-restoration {secondary_name} "
            "(the whole-frame worker takes the VRAM a secondary restoration would use)"
        )
    if args.frame_generation != "none":
        raise ValueError(f"{option} cannot be combined with --frame-generation (run frame generation as a separate pass)")
    if upscale == "swiftvr":
        if int(args.upscale_swiftvr_window) < 2 * UPSCALE_SWIFTVR_WINDOW_OVERLAP + 1:
            raise ValueError(f"--upscale-swiftvr-window must be at least {2 * UPSCALE_SWIFTVR_WINDOW_OVERLAP + 1}")
        if float(args.upscale_swiftvr_tile) <= 0.0:
            raise ValueError("--upscale-swiftvr-tile must be positive")
        from jasna.restorer.swiftvr_common import resolve_swiftvr_paths

        resolve_swiftvr_paths(args.swiftvr_repo, args.swiftvr_python, args.swiftvr_model_dir, option=option)
    else:
        if int(args.relayvsr_window_size) < 2:
            raise ValueError("--relayvsr-window-size must be at least 2")
        from jasna.restorer.relayvsr_common import require_fast, require_wan_offload, resolve_relayvsr_paths

        repo, _, _ = resolve_relayvsr_paths(
            args.relayvsr_repo, args.relayvsr_python, args.relayvsr_weights_dir, option=option
        )
        if str(args.relayvsr_wan_offload) == "on":
            require_wan_offload(repo)  # here, not after the restoration has run
        if str(getattr(args, "relayvsr_fast", "auto")) == "on":
            require_fast(repo)


def _check_full_frame(args: argparse.Namespace, secondary_name: str, restoration_backend: str) -> None:
    """``--ltx-full-frame``: an LTX model restores every scene's whole frame. Nothing is detected, so
    nothing that reads detected mosaics goes with it; the redraws and upscales of LTX windows count on
    the square canvases."""
    option = "--ltx-full-frame"
    if restoration_backend != "ltx":
        raise ValueError(f"{option} needs an LTX model (--restoration-model-name ltx)")
    if args.ltx_auto_split != 0:
        raise ValueError(
            f"{option} cannot be combined with --ltx-auto-split {args.ltx_auto_split:g} "
            "(leave --ltx-auto-split out, or pass 0)"
        )
    if secondary_name != "none":
        raise ValueError(f"{option} cannot be combined with --secondary-restoration {secondary_name}")
    if bool(args.ltx_large_canvas):
        raise ValueError(f"{option} restores the frame at its own resolution; --ltx-large-canvas does not apply")
    if str(args.segments).strip() == "auto":
        raise ValueError(f"{option} cannot be combined with --segments auto (no detector finds the scenes)")
    if str(getattr(args, "upscale_order", "after")) == "before":
        raise ValueError(f"{option} cannot be combined with --upscale-order before")


def check_job_options(args: argparse.Namespace, *, restoration_backend: str) -> None:
    """The fork's checks that run after the system checks and before the session is built."""
    secondary_name = str(args.secondary_restoration).lower()
    _check_worker_upscale(args, secondary_name)
    if bool(getattr(args, "ltx_full_frame", False)):
        _check_full_frame(args, secondary_name, restoration_backend)
    if str(getattr(args, "upscale_order", "after")) == "before":
        if str(args.upscale).lower() != "relayvsr":
            raise ValueError("--upscale-order before needs --upscale relayvsr")
        if restoration_backend != "ltx":
            raise ValueError("--upscale-order before needs an LTX model (--restoration-model-name ltx)")

    if secondary_name == "relayvsr":
        if restoration_backend != "ltx" or args.ltx_auto_split != 0:
            raise ValueError(
                "--secondary-restoration relayvsr works on LTX windows only: it needs an LTX model "
                "(--restoration-model-name ltx) and --ltx-auto-split left out or 0"
            )
        if int(args.relayvsr_window_size) < 2:
            raise ValueError("--relayvsr-window-size must be at least 2")

    if secondary_name in ("swiftvr-inline", "relayvsr"):
        # No clip cap (both are flat in VRAM vs clip length); frame-gen is a separate pass.
        if args.frame_generation != "none":
            raise ValueError(
                f"--secondary-restoration {secondary_name} does not support --frame-generation "
                "(run frame generation as a separate pass)"
            )
        if args.upscale != "none":
            # Untested next to the resident worker (same VRAM budget concern as frame generation).
            raise ValueError(f"--secondary-restoration {secondary_name} does not support --upscale")

    if secondary_name == "swiftvr-distill":
        # Checked here as well as in the session factory: the factory runs after engine
        # compilation, which can take the better part of an hour.
        from jasna.restorer.swiftvr_distill_model import resolve_swiftvr_distill_model_path

        resolve_swiftvr_distill_model_path(str(args.swiftvr_distill_model))
        if int(args.swiftvr_distill_view_window) < 0:
            raise ValueError("--swiftvr-distill-view-window must be >= 0")
        if not 0.0 <= float(args.swiftvr_distill_strength) <= 2.0:
            raise ValueError("--swiftvr-distill-strength must be in [0, 2]")
        if not 0 <= int(args.swiftvr_distill_stabilize) <= 8:
            raise ValueError("--swiftvr-distill-stabilize must be in [0, 8]")
