# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: upstream's whole-video upscaling (``--upscale``, v0.12.3) next to modi's own paths."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from factories import make_pipeline, video_metadata
from jasna import update_check


class _Writer:
    def write(self, frame, pts):
        pass

    def after_write(self, frames_written, stop_event):
        pass

    def finish(self):
        pass

    def close(self):
        pass


@pytest.mark.usefixtures("nvidia_vendor")
@pytest.mark.parametrize("backend", ["rtx", "rife"])
def test_frame_generation_after_upscaling_is_built_at_the_upscaled_size(backend):
    pipeline = make_pipeline(
        device=torch.device("cuda", 0), upscale_model="span", upscale_height=1080,
        frame_generation="2x", frame_generation_backend=backend,
    )
    metadata = video_metadata(video_width=960, video_height=540)

    with patch("jasna.pipeline.build_frame_upscaler"), \
            patch("jasna.frame_generation.build_generator") as build_generator:
        pipeline._frame_writer(_Writer(), metadata, None)

    assert build_generator.call_args.args == (backend,)
    assert (build_generator.call_args.kwargs["width"], build_generator.call_args.kwargs["height"]) == (1920, 1080)


@pytest.mark.usefixtures("nvidia_vendor")
def test_frame_generation_without_upscaling_keeps_the_source_size():
    pipeline = make_pipeline(device=torch.device("cuda", 0), frame_generation="4x", frame_generation_backend="rife")
    metadata = video_metadata(video_width=960, video_height=540)

    with patch("jasna.frame_generation.build_generator") as build_generator:
        pipeline._frame_writer(_Writer(), metadata, None)

    assert (build_generator.call_args.kwargs["width"], build_generator.call_args.kwargs["height"]) == (960, 540)


@pytest.mark.parametrize(
    ("version", "current", "newer"),
    [("0.12.4", "0.12.3+modi", True), ("0.12.3", "0.12.3+modi", False), ("0.12.2", "0.12.3+modi", False)],
)
def test_the_update_check_compares_the_release_part_of_the_fork_version(version, current, newer):
    assert update_check.is_newer(version, current) is newer


# --- --upscale swiftvr / relayvsr in the restoration pipeline, and the 720 px height ---


class _Worker:
    alive = True
    closed = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def close(self):
        self.closed = True


def _worker_pipeline(model, **overrides):
    options = {"upscale_height": 1080, **overrides}
    return make_pipeline(
        device=torch.device("cuda", 0), upscale_model=model, swiftvr_repo="sv", relayvsr_repo="rv", **options,
    )


def test_720p_is_reached_through_upstreams_height_range():
    # The fork's own 720 choice went with the v0.13.0 base, which takes any even height from 480.
    from jasna.cli_parser import build_parser
    from jasna.upscale import upscaled_size

    assert build_parser().parse_args(["--upscale", "swiftvr", "--upscale-height", "720"]).upscale_height == 720
    assert upscaled_size(640, 480, 720) == (960, 720)
    assert upscaled_size(1280, 720, 720) is None


@pytest.mark.parametrize("model", ["swiftvr", "relayvsr"])
def test_the_cli_offers_the_worker_upscalers(model):
    from jasna.cli_parser import build_parser

    args = build_parser().parse_args(["--upscale", model, "--upscale-swiftvr-tile", "0.8", "--upscale-swiftvr-window", "49"])
    assert (args.upscale, args.upscale_swiftvr_tile, args.upscale_swiftvr_window) == (model, 0.8, 49)


@pytest.mark.parametrize("model", ["swiftvr", "relayvsr"])
@pytest.mark.parametrize("secondary", ["unet-4x", "tvai", "rtx-super-res", "swiftvr-inline", "swiftvr-distill"])
def test_a_worker_upscaler_refuses_every_secondary_restoration(model, secondary):
    from factories import session_config

    with pytest.raises(ValueError, match=f"--upscale {model} cannot be combined with --secondary-restoration"):
        session_config(upscale_model=model, secondary_restoration=secondary)


@pytest.mark.parametrize("model", ["swiftvr", "relayvsr"])
def test_a_worker_upscaler_refuses_frame_generation(model):
    from factories import session_config

    with pytest.raises(ValueError, match="cannot be combined with --frame-generation"):
        session_config(upscale_model=model, frame_generation="2x")


def _job_args(*argv):
    from jasna.cli_parser import build_parser

    return build_parser().parse_args(list(argv))


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--upscale", "swiftvr", "--secondary-restoration", "unet-4x"], "cannot be combined with --secondary-restoration unet-4x"),
        (["--upscale", "relayvsr", "--secondary-restoration", "swiftvr-inline"], "cannot be combined with --secondary-restoration"),
        (["--upscale", "relayvsr", "--frame-generation", "2x"], "cannot be combined with --frame-generation"),
        (["--upscale", "swiftvr"], "--swiftvr-repo is required for --upscale swiftvr"),
        (["--upscale", "relayvsr"], "--relayvsr-repo is required for --upscale relayvsr"),
        (["--upscale", "swiftvr", "--swiftvr-repo", "x", "--upscale-swiftvr-window", "32"], "at least 33"),
        (["--upscale", "swiftvr", "--swiftvr-repo", "x", "--upscale-swiftvr-tile", "0"], "must be positive"),
    ],
)
def test_the_job_checks_refuse_what_a_worker_upscaler_cannot_run_beside(argv, message):
    from jasna import cli_modi

    with pytest.raises(ValueError, match=message):
        cli_modi.check_job_options(_job_args(*argv), restoration_backend="basicvsrpp")


def test_swiftvr_upscaling_writes_through_overlapping_windows_of_one_worker_per_job(tmp_path):
    from jasna.upscale.clip_writer import ClipUpscaleWriter

    pipeline = _worker_pipeline("swiftvr", upscale_swiftvr_tile=0.8, upscale_swiftvr_window=49)
    metadata = video_metadata(video_width=640, video_height=480)
    paths = (tmp_path, tmp_path / "py", tmp_path / "ckpt")

    with patch("jasna.restorer.swiftvr_common.resolve_swiftvr_paths", return_value=paths), \
            patch("jasna.upscale.swiftvr.SwiftvrWorker", _Worker), \
            patch("jasna.pipeline.build_frame_upscaler") as build_frame_upscaler:
        first = pipeline._frame_writer(_Writer(), metadata, None)
        worker = pipeline._session.upscale_worker
        second = pipeline._frame_writer(_Writer(), metadata, None)

        assert isinstance(first, ClipUpscaleWriter) and isinstance(second, ClipUpscaleWriter)
        assert (first._window, first._overlap) == (49, 16)
        assert pipeline._session.upscale_worker is worker  # shared by the job's videos
        assert worker.kwargs["tile_megapixels"] == 0.8
        assert (worker.kwargs["warmup_size"], worker.kwargs["warmup_scale"]) == ((640, 480), 2)
        build_frame_upscaler.assert_not_called()

        worker.alive = False  # a video failed in the middle of a window
        pipeline._frame_writer(_Writer(), metadata, None)
        assert worker.closed and pipeline._session.upscale_worker is not worker

    replacement = pipeline._session.upscale_worker
    pipeline._session.close()
    assert replacement.closed and pipeline._session.upscale_worker is None


def test_relayvsr_upscaling_writes_through_a_stream(tmp_path):
    from jasna.upscale.stream_writer import StreamUpscaleWriter

    pipeline = _worker_pipeline("relayvsr", relayvsr_window_size=12)
    metadata = video_metadata(video_width=640, video_height=480)
    paths = (tmp_path, tmp_path / "py", tmp_path / "weights")

    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths), \
            patch("jasna.session_factory.relayvsr_wan_offload", return_value=True) as wan_offload, \
            patch("jasna.upscale.relayvsr.RelayvsrWorker", _Worker):
        writer = pipeline._frame_writer(_Writer(), metadata, None)

    assert isinstance(writer, StreamUpscaleWriter)
    worker = pipeline._session.upscale_worker
    assert (worker.kwargs["scale"], worker.kwargs["window_size"]) == (2, 12)
    assert worker.kwargs["wan_offload"] is True and wan_offload.call_args.args[2] == tmp_path
    assert (worker.kwargs["fast"], worker.kwargs["fast_required"]) == (False, False)  # auto, and no such checkout


@pytest.mark.parametrize(
    ("mode", "has_options", "expected"),
    [
        ("on", True, (True, True)),
        ("auto", True, (True, False)),
        ("auto", False, (False, False)),
        ("off", True, (False, False)),
    ],
)
def test_relayvsr_fast_follows_the_checkout(tmp_path, caplog, mode, has_options, expected):
    pipeline = _worker_pipeline("relayvsr", relayvsr_fast=mode)
    repo = _relayvsr_checkout(tmp_path / "repo", streaming=True, fast=has_options)
    paths = (repo, tmp_path / "py", tmp_path / "weights")

    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths), \
            patch("jasna.session_factory.relayvsr_wan_offload", return_value=True), \
            patch("jasna.upscale.relayvsr.RelayvsrWorker", _Worker), \
            caplog.at_level("INFO", logger="jasna.session_factory"):
        pipeline._frame_writer(_Writer(), video_metadata(video_width=640, video_height=480), None)

    worker = pipeline._session.upscale_worker
    assert (worker.kwargs["fast"], worker.kwargs["fast_required"]) == expected
    assert ("checkout without the --fast options" in caplog.text) == (mode == "auto" and not has_options)


def test_a_worker_upscaler_leaves_a_video_that_is_tall_enough_alone():
    pipeline = _worker_pipeline("swiftvr")

    writer = _Writer()
    assert pipeline._frame_writer(writer, video_metadata(video_width=1920, video_height=1080), None) is writer
    assert pipeline._session.upscale_worker is None


def test_the_settings_tag_records_the_worker_upscaler():
    from factories import session_config
    from jasna.settings_tag import _upscale_settings

    swiftvr = _upscale_settings(session_config(upscale_model="swiftvr", upscale_height=720, upscale_swiftvr_tile=0.8))
    assert (swiftvr["model"], swiftvr["height"], swiftvr["tile"], swiftvr["window"]) == ("swiftvr", 720, 0.8, 89)
    relayvsr = _upscale_settings(session_config(upscale_model="relayvsr"))
    assert (relayvsr["window_size"], relayvsr["wan_weights"], relayvsr["wan_offload"]) == (16, "fp8", "auto")
    assert relayvsr["fast"] is False  # auto with no checkout that has the options


def test_the_settings_tag_records_whether_relayvsr_ran_fast_not_auto(tmp_path):
    from dataclasses import replace

    from factories import session_config
    from jasna.settings_tag import _upscale_settings

    repo = _relayvsr_checkout(tmp_path, streaming=True, fast=True)
    config = session_config(upscale_model="relayvsr", relayvsr_repo=str(repo))
    assert config.relayvsr_fast == "auto" and _upscale_settings(config)["fast"] is True
    assert _upscale_settings(replace(config, relayvsr_fast="off"))["fast"] is False


def test_a_worker_upscale_writer_offers_its_gpu_turn_and_holds_it_while_the_worker_runs():
    from jasna.upscale.clip_writer import ClipUpscaleWriter
    from jasna.upscale.stream_writer import StreamUpscaleWriter

    held = []

    class _Clip:
        def upscale(self, frames):
            held.append(clip.gpu_turn.locked())
            yield from frames

        def close(self):
            pass

    class _Stream:
        def push(self, frame):
            held.append(stream.gpu_turn.locked())
            yield frame

        def finish(self):
            held.append(stream.gpu_turn.locked())
            return iter(())

        def close(self):
            pass

    clip = ClipUpscaleWriter(_Writer(), _Clip(), window=3, overlap=1)
    stream = StreamUpscaleWriter(_Writer(), _Stream())
    for writer in (clip, stream):
        for pts in range(4):
            writer.write(torch.zeros(3, 2, 2, dtype=torch.uint8), pts)
        writer.finish()
        assert not writer.gpu_turn.locked()

    assert held and all(held)


def test_the_ltx_window_decoder_takes_the_writers_gpu_turn():
    from jasna.ltx.compose_pass import _SegmentComposer

    composer = _SegmentComposer.__new__(_SegmentComposer)
    composer._device = torch.device("cuda", 0)
    turn = object()
    composer.share_gpu_turn(turn)
    assert composer._gpu_turn is turn and composer._frees_after_decode


def _gpu_bytes(gib):
    from types import SimpleNamespace

    return patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=gib << 30))


class _Upscaler:
    def __init__(self, worker, device, **kwargs):
        self.kwargs = kwargs


_GIB = 2**30


@pytest.mark.parametrize(
    ("options", "height", "reserve_gib"),
    [
        # 0.75 GiB, 450 bytes per output pixel and 1 GiB kept free; beside LTX the decode of a window on top.
        ({}, 1080, 1.75 + 450 * 1440 * 1080 / _GIB),
        ({}, 2160, 1.75 + 450 * 2880 * 2160 / _GIB),
        ({"restoration_model_name": "ltx", "ltx_large_canvas": False}, 1080, 4.25 + 450 * 1440 * 1080 / _GIB),
        ({"restoration_model_name": "ltx", "ltx_large_canvas": True}, 1080, 8.75 + 450 * 1440 * 1080 / _GIB),
    ],
)
def test_relayvsr_is_told_what_the_restoration_still_takes_when_a_video_begins(tmp_path, options, height, reserve_gib):
    pipeline = _worker_pipeline("relayvsr", upscale_height=height, **options)
    paths = (tmp_path, tmp_path / "py", tmp_path / "weights")

    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths), \
            patch("jasna.session_factory.relayvsr_wan_offload", return_value=False), \
            patch("jasna.upscale.relayvsr.RelayvsrWorker", _Worker), \
            patch("jasna.upscale.relayvsr.RelayvsrStreamUpscaler", _Upscaler):
        writer = pipeline._frame_writer(_Writer(), video_metadata(video_width=640, video_height=480), None)

    assert writer._upscaler.kwargs["reserve_bytes"] == pytest.approx(reserve_gib * _GIB, abs=1)
    # The place of the cache is the worker's to decide: nothing is forced beside LTX.
    assert pipeline._session.upscale_worker.kwargs["kv_cache"] == "auto"


def _relayvsr_checkout(tmp_path, *, streaming, fast=False):
    session = tmp_path / "refvsr_inference" / "runtime" / "session.py"
    session.parent.mkdir(parents=True)
    session.write_text(f"def build_stream({'*, wan_offload=False' if streaming else ''}): ...\n", encoding="utf-8")
    if fast:
        (tmp_path / "refvsr_inference" / "cli.py").write_text('\nFAST = {"wan_weights": "int8"}\n', encoding="utf-8")
    return tmp_path


def _wan_offload(tmp_path, *, gib=16, free_gib=32, streaming=True, fast=False, capability=(12, 0), device="cuda", **config):
    from types import SimpleNamespace

    from factories import session_config
    from jasna.session_factory import relayvsr_wan_offload

    repo = _relayvsr_checkout(tmp_path, streaming=streaming, fast=fast)
    with _gpu_bytes(gib), patch("torch.cuda.get_device_capability", return_value=capability), \
            patch("psutil.virtual_memory", return_value=SimpleNamespace(available=free_gib << 30)):
        return relayvsr_wan_offload(session_config(upscale_model="relayvsr", **config), torch.device(device), repo)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, True),  # a shared 16 GB card, a checkout with the option, free host memory
        ({"gib": 24}, False),
        ({"streaming": False}, False),
        ({"free_gib": 8}, False),  # the fp8 weights lock 4.1 GiB: twice that has to be free
        ({"free_gib": 9}, True),
        ({"free_gib": 16, "relayvsr_wan_weights": "bf16"}, False),  # 8.1 GiB
        ({"free_gib": 16, "capability": (8, 6)}, False),  # no FP8 on this GPU: the weights run as bf16
        # The INT8 weights of --relayvsr-fast lock 4.1 GiB whatever the GPU and --relayvsr-wan-weights.
        ({"free_gib": 9, "capability": (8, 6), "relayvsr_wan_weights": "bf16", "relayvsr_fast": "on", "fast": True}, True),
        ({"free_gib": 9, "capability": (8, 6), "relayvsr_fast": "auto"}, False),  # a checkout without them: bf16
        ({"device": "cpu"}, False),
        ({"relayvsr_wan_offload": "off"}, False),
        ({"relayvsr_wan_offload": "on", "gib": 24, "free_gib": 2}, True),
    ],
)
def test_relayvsr_streams_its_weights_where_it_shares_a_small_card(tmp_path, options, expected):
    assert _wan_offload(tmp_path, **options) is expected


def test_forced_weight_streaming_names_what_it_lacks(tmp_path):
    with pytest.raises(RuntimeError, match="needs a RelayVSR checkout with weight streaming"):
        _wan_offload(tmp_path / "old", relayvsr_wan_offload="on", streaming=False)
    with pytest.raises(ValueError, match="needs a CUDA device"):
        _wan_offload(tmp_path / "cpu", relayvsr_wan_offload="on", device="cpu")


def test_forced_weight_streaming_is_checked_before_the_restoration_runs(tmp_path):
    from jasna import cli_modi

    repo = _relayvsr_checkout(tmp_path / "old", streaming=False)
    paths = (repo, tmp_path / "py", tmp_path / "weights")
    argv = ["--upscale", "relayvsr", "--relayvsr-repo", str(repo), "--relayvsr-wan-offload"]
    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths):
        cli_modi.check_job_options(_job_args(*argv, "auto"), restoration_backend="basicvsrpp")
        with pytest.raises(RuntimeError, match="needs a RelayVSR checkout with weight streaming"):
            cli_modi.check_job_options(_job_args(*argv, "on"), restoration_backend="basicvsrpp")


def test_required_fast_options_are_checked_before_the_restoration_runs(tmp_path):
    from jasna import cli_modi

    repo = _relayvsr_checkout(tmp_path / "old", streaming=True)
    paths = (repo, tmp_path / "py", tmp_path / "weights")
    argv = ["--upscale", "relayvsr", "--relayvsr-repo", str(repo), "--relayvsr-fast"]
    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths):
        cli_modi.check_job_options(_job_args(*argv, "auto"), restoration_backend="basicvsrpp")
        with pytest.raises(RuntimeError, match="needs a RelayVSR checkout with the --fast options"):
            cli_modi.check_job_options(_job_args(*argv, "on"), restoration_backend="basicvsrpp")


@pytest.mark.parametrize(
    ("model", "restoration", "source", "height", "gib", "streaming", "warns"),
    [
        ("relayvsr", "ltx", (640, 480), 2160, 16, False, True),  # 4x: 2560x1920
        ("relayvsr", "ltx", (1920, 1080), 2160, 16, False, True),  # 2x: 3840x2160
        ("relayvsr", "ltx", (640, 480), 1080, 16, False, False),  # 1280x960 fitted
        ("relayvsr", "ltx", (640, 480), 2160, 16, True, False),  # the weights are streamed
        ("relayvsr", "ltx", (1920, 1080), 2160, 16, True, False),
        ("relayvsr", "ltx", (640, 480), 2160, 24, False, False),
        ("relayvsr", "basicvsrpp", (640, 480), 2160, 16, False, False),
        ("swiftvr", "ltx", (640, 480), 2160, 16, False, False),
    ],
)
def test_an_ltx_job_warns_before_a_relayvsr_upscale_known_not_to_fit(
    tmp_path, model, restoration, source, height, gib, streaming, warns
):
    from types import SimpleNamespace

    from factories import session_config
    from jasna.session_factory import worker_upscale_ltx_warning
    from jasna.upscale import upscaled_size

    config = session_config(upscale_model=model, upscale_height=height, restoration_model_name=restoration)
    paths = (_relayvsr_checkout(tmp_path, streaming=streaming), tmp_path / "py", tmp_path / "weights")
    with _gpu_bytes(gib), patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths), \
            patch("torch.cuda.get_device_capability", return_value=(12, 0)), \
            patch("psutil.virtual_memory", return_value=SimpleNamespace(available=32 << 30)):
        warning = worker_upscale_ltx_warning(config, torch.device("cuda", 0), source, upscaled_size(*source, height))

    assert (warning is not None) == warns
    if warns:
        generated = "2560x1920" if source == (640, 480) else "3840x2160"
        assert generated in warning and "--relayvsr-wan-offload on" in warning
