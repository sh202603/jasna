# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: ``--upscale-order before``: an LTX job upscales the source first, detects on the source
and restores on the upscaled frames (``jasna/upscale/first.py``)."""

from __future__ import annotations

import threading
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
import torch

import test_ltx_restore as ltx_tests
import test_yolo_call as yolo_tests
from conftest import requires_nvidia
from factories import make_pipeline, session_config, video_metadata
from jasna import cli_modi
from jasna.accelerator import AcceleratorVendor
from jasna.job_resume import (
    UPSCALED_DIRECTORY, UPSCALED_FRAMES, ResumeJob, ResumeMismatchError, fingerprints, job_inputs, write_json,
)
from jasna.ltx import restore, speed
from jasna.ltx.model_files import bundle_names
from jasna.ltx.tracks import MAX_GAP
from jasna.ltx.windows import WINDOW_HOP
from jasna.media.frame_rate import FrameRateRetarget
from jasna.upscale import first

FIRST = dict(restoration_model_name="ltx", upscale_model="relayvsr", upscale_order="before", relayvsr_repo="rv")


def _args(*argv):
    from jasna.cli_parser import build_parser

    return build_parser().parse_args(list(argv))


# --- the option ---


def test_the_usual_order_is_the_default():
    assert _args().upscale_order == "after"
    assert not session_config(restoration_model_name="ltx", upscale_model="relayvsr", relayvsr_repo="rv").upscales_first
    assert session_config(**FIRST).upscales_first


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"upscale_model": "swiftvr", "swiftvr_repo": "sv"}, "needs --upscale relayvsr"),
        ({"upscale_model": "none"}, "needs --upscale relayvsr"),
        ({"restoration_model_name": "basicvsrpp"}, "needs an LTX model"),
        ({"restoration_model_name": "none", "restoration_model_path": None}, "needs an LTX model"),
        ({"upscale_order": "first"}, "Upscale order must be one of after, before"),
    ],
)
def test_upscaling_first_takes_relayvsr_and_an_ltx_model_only(overrides, message):
    with pytest.raises(ValueError, match=message):
        session_config(**{**FIRST, **overrides})


@pytest.mark.parametrize(
    ("argv", "backend", "message"),
    [
        (["--upscale-order", "before"], "ltx", "needs --upscale relayvsr"),
        (["--upscale-order", "before", "--upscale", "span"], "ltx", "needs --upscale relayvsr"),
        (["--upscale-order", "before", "--upscale", "relayvsr", "--relayvsr-repo", "rv"], "basicvsrpp", "needs an LTX model"),
    ],
)
def test_the_job_checks_refuse_upscaling_first_where_it_cannot_run(tmp_path, argv, backend, message):
    paths = (tmp_path, tmp_path / "py", tmp_path / "weights")
    with patch("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", return_value=paths), \
            pytest.raises(ValueError, match=message):
        cli_modi.check_job_options(_args(*argv), restoration_backend=backend)


def test_the_option_reaches_the_session_config():
    args = _args("--upscale", "relayvsr", "--relayvsr-repo", "rv", "--upscale-order", "before")
    assert cli_modi.session_config_fields(args, {})["upscale_order"] == "before"


# --- the checkpoint ---


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"source")
    detector = tmp_path / "det.onnx"
    detector.write_bytes(b"detector")
    models = tmp_path / "ltx"
    models.mkdir()
    config = session_config(**FIRST, detection_model_path=detector, restoration_model_path=models)
    for name in bundle_names(config.ltx_model, fast=config.ltx_fast):
        (models / name).write_bytes(b"weights")
    return config, source, tmp_path / "output.mp4", video_metadata(fps=30, num_frames=120, video_width=640, video_height=480)


def _digests(config, source, output, metadata):
    return fingerprints(job_inputs(config, source, output, metadata, None))


def test_the_usual_order_keeps_the_fingerprint_it_had_before_the_option(job):
    config, source, output, metadata = job
    inputs = job_inputs(replace(config, upscale_order="after"), source, output, metadata, None)
    assert "upscale_order" not in inputs["settings"] and "upscaled" not in inputs["latents"]


def test_saved_ltx_work_follows_what_the_upscaled_frames_depend_on(job):
    config, source, output, metadata = job
    _, latents = _digests(config, source, output, metadata)

    for change in ({"upscale_height": 1440}, {"relayvsr_window_size": 32}, {"relayvsr_kv_cache_dtype": "int8"}):
        assert _digests(replace(config, **change), source, output, metadata)[1] != latents, change
    # Where the K/V cache and the weights sit does not change the frames.
    for change in ({"relayvsr_kv_cache": "cpu"}, {"relayvsr_wan_offload": "on"}, {"codec": "h264"}):
        assert _digests(replace(config, **change), source, output, metadata)[1] == latents, change
    # RelayVSR's --fast options change the frames; "off" and an "auto" that finds no such
    # checkout leave the fingerprint of jobs saved before the option.
    assert config.relayvsr_fast == "auto"
    assert _digests(replace(config, relayvsr_fast="off"), source, output, metadata) == _digests(config, source, output, metadata)
    checkout = source.parent / "RelayVSR" / "refvsr_inference"
    checkout.mkdir(parents=True)
    (checkout / "cli.py").write_text('\nFAST = {"wan_weights": "int8"}\n', encoding="utf-8")
    fast = replace(config, relayvsr_repo=str(checkout.parent), relayvsr_fast="off")
    job_off, latents_off = _digests(fast, source, output, metadata)
    assert latents_off == latents and "relayvsr_fast" not in job_inputs(fast, source, output, metadata, None)["settings"]
    job_fast, latents_fast = _digests(replace(fast, relayvsr_fast="auto"), source, output, metadata)
    assert latents_fast != latents and job_fast != job_off
    assert _digests(replace(fast, relayvsr_fast="on"), source, output, metadata) == (job_fast, latents_fast)
    # The usual order restores the source: its saved LTX work does not depend on the upscale.
    usual = replace(config, upscale_order="after")
    assert (
        _digests(usual, source, output, metadata)[1]
        == _digests(replace(usual, upscale_height=1440), source, output, metadata)[1]
    )


def _save_upscale(checkpoint: ResumeJob) -> None:
    directory = checkpoint.directory / UPSCALED_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    (directory / first.VIDEO_NAME).write_bytes(b"video")
    write_json(directory / UPSCALED_FRAMES, {"size": [1440, 1080], "pts": [0, 1]})


def test_a_finished_upscale_is_saved_work(job):
    config, source, output, metadata = job
    checkpoint = ResumeJob(config, source, output, metadata, None)
    checkpoint.prepare()
    _save_upscale(checkpoint)

    # An output setting changed: the upscaled video still fits and stays.
    ResumeJob(replace(config, codec="h264"), source, output, metadata, None).prepare()
    assert (checkpoint.directory / UPSCALED_DIRECTORY / UPSCALED_FRAMES).is_file()

    # The upscale changed: only the user may discard the saved video.
    with pytest.raises(ResumeMismatchError):
        ResumeJob(replace(config, upscale_height=1440), source, output, metadata, None).prepare()
    assert (checkpoint.directory / UPSCALED_DIRECTORY / UPSCALED_FRAMES).is_file()


def test_an_unfinished_upscale_is_replaced_without_asking(job):
    config, source, output, metadata = job
    checkpoint = ResumeJob(config, source, output, metadata, None)
    checkpoint.prepare()
    partial = checkpoint.directory / UPSCALED_DIRECTORY / first.VIDEO_NAME
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"half")

    ResumeJob(replace(config, upscale_height=1440), source, output, metadata, None).prepare()

    assert not partial.exists()


# --- the upscaled video ---


class _Encoder:
    made: list[dict] = []

    def __init__(self, file, **kwargs):
        self.file, self.kwargs = file, kwargs
        _Encoder.made.append({"file": file, **kwargs})


class _FileWriter:
    """Stands in for ``OfflineFrameWriter``: writes a file for the encoder's output."""

    def __init__(self, encoder, heartbeat):
        self.encoder, self.frames, self.finished = encoder, [], False

    def write(self, frame, pts):
        self.frames.append(int(pts))

    def finish(self):
        self.finished = True
        open(self.encoder.file, "wb").write(b"video")

    def close(self):
        pass


def _frames(count, batch=4, size=(8, 8), pts_step=10):
    def frames():
        for start in range(0, count, batch):
            numbers = range(start, min(start + batch, count))
            yield torch.zeros(len(numbers), 3, size[1], size[0], dtype=torch.uint8), [n * pts_step for n in numbers]

    return frames


def _upscale_first(tmp_path, *, source=None, cancel=None, release=None, **overrides):
    _Encoder.made = []
    arguments = dict(
        config=session_config(**FIRST),
        device=torch.device("cpu"),
        encoder_vendor=AcceleratorVendor.NVIDIA,
        render=tmp_path,
        metadata=video_metadata(fps=30, num_frames=10, video_width=640, video_height=480),
        size=(1440, 1080),
        output_fps=30,
        frame_ticks=1,
        source_frames=source or _frames(10),
        upscale_writer=lambda writer: writer,
        release_upscaler=release or (lambda: None),
        cancel=cancel or threading.Event(),
        progress=MagicMock(),
    )
    arguments.update(overrides)
    with patch("jasna.media.video_encoder.VideoEncoder", _Encoder), \
            patch("jasna.offline_writer.OfflineFrameWriter", _FileWriter):
        return first.upscale_first(**arguments)


def test_the_source_is_upscaled_into_the_checkpoint_with_its_timestamps(tmp_path):
    released = []

    upscaled = _upscale_first(tmp_path, release=lambda: released.append(True))

    directory = tmp_path / UPSCALED_DIRECTORY
    assert (directory / first.VIDEO_NAME).is_file()
    assert first.saved_pts(directory, (1440, 1080)) == [n * 10 for n in range(10)]
    assert released == [True]
    assert (upscaled.metadata.video_width, upscaled.metadata.video_height) == (1440, 1080)
    assert upscaled.metadata.num_frames == 10
    (encoder,) = _Encoder.made
    assert encoder["file"] == str(directory / first.VIDEO_NAME) and encoder["codec"] == "hevc"
    assert (encoder["metadata"].video_width, encoder["metadata"].video_height) == (1440, 1080)
    assert encoder["encoder_settings"]["cq"] == 16
    assert int(encoder["encoder_settings"]["maxrate"]) == 1440 * 1080 * 30


def test_a_finished_upscale_is_used_again(tmp_path):
    _upscale_first(tmp_path)

    def no_frames():
        pytest.fail("the source was upscaled again")

    released = []
    assert _upscale_first(tmp_path, source=no_frames, release=lambda: released.append(True)) is not None
    assert _Encoder.made == [] and released == []


def test_an_upscale_of_another_size_is_made_again(tmp_path):
    _upscale_first(tmp_path)

    _upscale_first(tmp_path, size=(1920, 1440))

    assert len(_Encoder.made) == 1
    assert first.saved_pts(tmp_path / UPSCALED_DIRECTORY, (1440, 1080)) is None
    assert first.saved_pts(tmp_path / UPSCALED_DIRECTORY, (1920, 1440)) is not None


def test_a_cancelled_upscale_leaves_nothing_to_resume_from(tmp_path):
    cancel = threading.Event()
    released = []

    def source():
        yield from _frames(4)()
        cancel.set()
        yield from _frames(4)()

    assert _upscale_first(tmp_path, source=source, cancel=cancel, release=lambda: released.append(True)) is None
    directory = tmp_path / UPSCALED_DIRECTORY
    assert not (directory / UPSCALED_FRAMES).exists() and not (directory / first.VIDEO_NAME).exists()
    assert released == [True]


def test_the_upscaler_is_released_when_the_upscale_fails(tmp_path):
    released = []

    def source():
        yield from _frames(4)()
        raise RuntimeError("the worker died")

    with pytest.raises(RuntimeError, match="the worker died"):
        _upscale_first(tmp_path, source=source, release=lambda: released.append(True))
    assert released == [True]
    assert not (tmp_path / UPSCALED_DIRECTORY / UPSCALED_FRAMES).exists()


def _read_back(decoded, pts, batch_size=4):
    with patch("jasna.media.probe.restoration_metadata"), \
            patch("jasna.media.frames.video_frames", return_value=decoded) as video_frames:
        frames = first.upscaled_frames(
            "video.mkv", pts, batch_size=batch_size, device=torch.device("cpu"), decode_backend="auto"
        )
        out = [(len(batch), batch_pts) for batch, batch_pts in frames()]
    assert video_frames.call_args.kwargs["frame_stride"] == 1 and video_frames.call_args.kwargs["deinterlace"] == "off"
    return out


def test_upscaled_frames_carry_the_timestamps_of_the_source():
    # The container's own timestamps (here every 33) are not the source's (every 1001).
    pts = [n * 1001 for n in range(10)]
    assert _read_back(_frames(10, pts_step=33), pts) == [(4, pts[:4]), (4, pts[4:8]), (2, pts[8:])]


def test_frames_the_decoder_adds_past_the_end_are_dropped():
    pts = [n * 1001 for n in range(6)]
    assert _read_back(_frames(8), pts) == [(4, pts[:4]), (2, pts[4:])]


def test_an_upscaled_video_that_lost_frames_is_refused():
    with pytest.raises(RuntimeError, match="holds 8 of the 10 frames"):
        _read_back(_frames(8), [n * 1001 for n in range(10)])


# --- the job ---


def _first_pipeline(**overrides):
    return make_pipeline(
        device=torch.device("cuda", 0), upscale_height=1080, disable_progress=True, **{**FIRST, **overrides}
    )


def test_ltx_opens_only_after_the_upscale_when_the_job_upscales_first():
    pipeline = _first_pipeline()
    pipeline._ltx = MagicMock()

    with patch.object(pipeline, "_run_restorations") as run:
        pipeline._run_job()

    run.assert_called_once()
    pipeline._ltx.open.assert_not_called()

    usual = _first_pipeline(upscale_order="after")
    usual._ltx = MagicMock()
    with patch.object(usual, "_run_restorations", side_effect=lambda: usual._ltx.open.assert_called_once()):
        usual._run_job()


def _run_ltx(pipeline, metadata, upscaled, tmp_path):
    """``_run_ltx`` with the upscale, the encoder and LTX replaced; returns the calls in order and
    what LTX was given."""
    calls = []
    pipeline._ltx = MagicMock()
    pipeline._ltx.open.side_effect = lambda **_: calls.append("open ltx")
    pipeline._ltx.whole_video_large_canvas.return_value = False
    pipeline.resume = MagicMock(directory=tmp_path)
    pipeline.vr_resolution = MagicMock()
    frame_rate = FrameRateRetarget(source_fps=30, output_fps=30)

    def upscale_first(**kwargs):
        calls.append("upscale")
        kwargs["release_upscaler"]()
        return upscaled

    with patch("jasna.upscale.first.upscale_first", side_effect=upscale_first) as made, \
            patch.object(pipeline, "_resolve_frame_rate", return_value=frame_rate), \
            patch.object(pipeline, "_job_settings", return_value={}), \
            patch.object(pipeline, "_encoder_vram_bytes", return_value=0), \
            patch.object(pipeline, "_video_encoder", return_value="encoder"), \
            patch.object(pipeline, "decoded_frames", return_value="source frames"), \
            patch.object(pipeline._session, "close_upscale_worker", side_effect=lambda: calls.append("close worker")), \
            patch("jasna.pipeline.empty_cache"):
        pipeline._run_ltx(metadata)
    return calls, made, pipeline._ltx.restore_video


def test_ltx_restores_the_upscaled_frames_and_detects_on_the_source(tmp_path):
    pipeline = _first_pipeline()
    metadata = video_metadata(fps=30, num_frames=10, video_width=640, video_height=480)
    upscaled = first.UpscaledVideo(replace(metadata, video_width=1440, video_height=1080), "upscaled frames")

    calls, made, restore_video = _run_ltx(pipeline, metadata, upscaled, tmp_path)

    assert calls == ["upscale", "close worker", "open ltx"]
    assert made.call_args.kwargs["size"] == (1440, 1080) and made.call_args.kwargs["render"] == tmp_path
    given_metadata, frames, open_writer = restore_video.call_args.args
    assert (given_metadata.video_width, given_metadata.video_height) == (1440, 1080)
    assert frames == "upscaled frames"
    assert restore_video.call_args.kwargs["scan_frames"] == "source frames"
    assert restore_video.call_args.kwargs["writer_adds_frame_work"] is False
    # The frames are upscaled already: the writer hands them to the encoder as they are.
    with patch.object(pipeline, "_frame_writer") as frame_writer:
        writer = open_writer()
    frame_writer.assert_not_called()
    assert writer._encoder_ctx == "encoder"


def test_a_video_that_is_tall_enough_is_restored_as_usual(tmp_path):
    pipeline = _first_pipeline()
    metadata = video_metadata(fps=30, num_frames=10, video_width=1920, video_height=1080)

    calls, made, restore_video = _run_ltx(pipeline, metadata, None, tmp_path)

    made.assert_not_called()
    assert calls == ["open ltx"]
    assert restore_video.call_args.args[0] is metadata and restore_video.call_args.args[1] == "source frames"
    assert restore_video.call_args.kwargs["scan_frames"] is None


def test_a_cancelled_upscale_ends_the_job_before_ltx(tmp_path):
    pipeline = _first_pipeline()
    pipeline._cancel_event.set()
    metadata = video_metadata(fps=30, num_frames=10, video_width=640, video_height=480)

    calls, _, restore_video = _run_ltx(pipeline, metadata, None, tmp_path)

    assert "open ltx" not in calls
    restore_video.assert_not_called()


def test_the_usual_order_hands_ltx_the_source_and_the_upscaling_writer(tmp_path):
    pipeline = _first_pipeline(upscale_order="after")
    metadata = video_metadata(fps=30, num_frames=10, video_width=640, video_height=480)

    calls, made, restore_video = _run_ltx(pipeline, metadata, None, tmp_path)

    made.assert_not_called()
    assert calls == []  # LTX was opened by the job, before the restorations
    assert restore_video.call_args.args[0] is metadata and restore_video.call_args.args[1] == "source frames"
    assert restore_video.call_args.kwargs["scan_frames"] is None
    assert restore_video.call_args.kwargs["writer_adds_frame_work"] is True
    with patch.object(pipeline, "_frame_writer", return_value="upscaling writer") as frame_writer:
        assert restore_video.call_args.args[2]() == "upscaling writer"
    frame_writer.assert_called_once()


def test_the_memory_plan_after_an_upscale_that_ran_first_counts_the_upscaled_frames_and_no_upscaler():
    """The grant of a window decode (``decode_grant``) comes from this plan: LTX reads the upscaled
    frames, and the upscaler has left the GPU."""
    from jasna.gpu_memory import GpuReading
    from jasna.memory_costs import compose_frames_in_flight, video_decoder_vram

    GiB = 1 << 30
    metadata = video_metadata(fps=30, num_frames=10, video_width=640, video_height=480)
    upscaled = first.UpscaledVideo(replace(metadata, video_width=1440, video_height=1080), "upscaled frames")

    def compose(pipeline, *plan_args):
        pipeline._ltx = MagicMock(reading=GpuReading(total=16 * GiB, view=12 * GiB))
        with patch.object(pipeline, "_video_encoder_plan_bytes", return_value=0):
            plan = pipeline._memory_plan(*plan_args)
        return next(p for p in plan.passes if p.name == "compose").record_inputs(), plan.grants["decode budget"].size

    holders, grant = compose(_first_pipeline(batch_size=4), metadata, upscaled)
    assert not [name for name in holders if name.startswith("upscaler")]
    assert holders["video_decoder"] == video_decoder_vram(1440, 1080).bytes
    assert holders["frames_in_flight"] == compose_frames_in_flight((1440, 1080), (1440, 1080), 4).bytes

    usual, usual_grant = compose(_first_pipeline(batch_size=4, upscale_order="after"), metadata)
    assert usual["upscaler_relayvsr"] == "unmeasured"
    assert usual["video_decoder"] == video_decoder_vram(640, 480).bytes
    assert grant < usual_grant  # bigger frames to read leave a window decode less


def test_relayvsr_keeps_no_room_for_ltx_when_it_runs_first():
    from jasna.session_factory import relayvsr_reserve_bytes, worker_upscale_ltx_warning

    size = (1440, 1080)
    beside = relayvsr_reserve_bytes(session_config(**{**FIRST, "upscale_order": "after"}), size)
    alone = relayvsr_reserve_bytes(session_config(**FIRST), size)
    no_restoration = relayvsr_reserve_bytes(
        session_config(
            restoration_model_name="none", restoration_model_path=None, upscale_model="relayvsr", relayvsr_repo="rv"
        ),
        size,
    )
    assert alone == no_restoration < beside
    assert worker_upscale_ltx_warning(session_config(**FIRST), torch.device("cuda", 0), (1920, 1080), (3840, 2160)) is None


# --- the scan ---


def test_the_scan_detects_on_its_own_frames_and_the_restoration_reads_the_others(ltx_model_fakes, tmp_path):
    """The frames LTX restores carry no mosaic mark (the upscaler redrew the mosaics); the frames
    of the source do."""
    clean = ltx_tests._video(12, range(0))
    marked = ltx_tests._video(12, range(2, 10))
    detector = ltx_tests._Detector()
    writer = ltx_tests._Writer()

    restore.restore_video(
        ltx_tests._source(clean), lambda: writer, detector=detector, files=ltx_tests.FILES, frame_h=64, frame_w=64,
        stereo=None, batch_size=4, large_canvas=False, window_hop=WINDOW_HOP, seed=5, device=torch.device("cpu"),
        work_dir=tmp_path, resume_dir=ltx_tests._new_dir(tmp_path), speed_profile=tmp_path / "speed.json",
        progress=ltx_tests._progress(12), cancel=threading.Event(), max_gap=MAX_GAP, min_duration=0, super_res=None,
        vr_projector=None, routing=None, frame_numbers=ltx_tests.TEN_PTS_PER_FRAME, scene_detection=True,
        speed_key=speed.profile_key("Test GPU", "t", ltx_tests.VAES, "free VRAM"), runtime=ltx_tests._runtime(),
        decode_grant=1 << 50, scan_frames=ltx_tests._source(marked),
    )

    assert detector.batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    restored = [pts // 10 for pts, tracks in writer.frames if tracks]
    assert restored == list(range(2, 10))
    assert len(writer.frames) == 12


@requires_nvidia
@pytest.mark.usefixtures("nvidia_vendor")
def test_the_yolo_detector_places_what_it_finds_on_smaller_frames_in_the_target_size():
    """The scan gives the detector the source's frames and asks for regions of the upscaled size.
    The YOLO detector used to answer in the size of the frames, so every region sat in the top
    left of the upscaled frame at half its size and the mosaics stayed."""
    import numpy as np

    model, runner = yolo_tests._build_yolo_model(batch_size=1, imgsz=640)
    runner.infer.return_value = {"pred": yolo_tests._centered_detection(), "proto": torch.ones(1, 32, 160, 160)}
    frames = torch.randint(0, 256, (1, 3, 480, 640), dtype=torch.uint8, device="cuda:0")

    same = model(frames, target_hw=(480, 640))
    doubled = model(frames, target_hw=(960, 1280))

    np.testing.assert_allclose(same.boxes_xyxy[0], [yolo_tests._CENTERED_BOX_IN_480x640], atol=1.0)
    np.testing.assert_allclose(doubled.boxes_xyxy[0], 2 * same.boxes_xyxy[0], atol=1e-3)
    # A mask covers the whole frame in its own grid, so it is the same one for both sizes.
    assert torch.equal(doubled.masks[0], same.masks[0])
