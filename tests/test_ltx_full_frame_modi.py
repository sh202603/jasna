# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: ``--ltx-full-frame``: LTX restores the whole frame of every scene, with no detector
(``jasna/ltx/full_frame.py``)."""

from __future__ import annotations

import logging
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch

import test_ltx_restore as ltx_tests
from factories import NullProgressBar, session_config, video_metadata
from jasna import cli_modi
from jasna.job_resume import fingerprints, job_inputs
from jasna.ltx import compose, encode_pass, full_frame, restore, resume_files
from jasna.ltx import spans as ltx_spans
from jasna.ltx.camera import PLAN_CANVAS, WINDOW_FRAMES, letterbox
from jasna.ltx.plan import LARGE_CANVAS
from jasna.ltx.tracks import MAX_GAP
from jasna.ltx.vram_budget import FixedDecodeBudget, segment_decode_budget
from jasna.ltx.windows import WINDOW_HOP, crossfade_weights, latent_frames, window_hop
from jasna.media.probe import UnsupportedVideoError

FULL = dict(restoration_model_name="ltx", ltx_full_frame=True, ltx_large_canvas=False)


def _args(*argv):
    from jasna.cli_parser import build_parser

    return build_parser().parse_args(list(argv))


# --- the canvas ---


@pytest.mark.parametrize(
    ("frame", "canvas"),
    [
        ((720, 1280), (736, 1280)),
        ((720, 960), (736, 1024)),
        ((480, 640), (480, 768)),
        ((480, 720), (480, 768)),
        ((1080, 1920), (1088, 1920)),
        ((736, 1280), (736, 1280)),
    ],
)
def test_the_canvas_is_the_frame_padded_to_whole_tokens(frame, canvas):
    assert full_frame.canvas_size(*frame) == canvas


@pytest.mark.parametrize("frame_h", range(2, 1200, 37))
@pytest.mark.parametrize("frame_w", (2, 320, 854, 1279, 1920))
def test_every_window_length_gives_the_int8_kernel_a_multiple_of_16_tokens(frame_h, frame_w):
    canvas_h, canvas_w = full_frame.canvas_size(frame_h, frame_w)
    frame_tokens = (canvas_h // 32) * (canvas_w // 32)

    assert canvas_h >= frame_h and canvas_w >= frame_w
    assert canvas_h % 32 == 0 and canvas_w % 32 == 0
    for frames in range(9, WINDOW_FRAMES + 1, 8):
        assert (2 * latent_frames(frames) * frame_tokens) % 16 == 0


@pytest.mark.parametrize("frame_h", (250, 256, 500, 512, 740, 768))
def test_the_canvas_height_is_never_a_square_canvas_size(frame_h):
    assert full_frame.canvas_size(frame_h, 1024)[0] not in (256, PLAN_CANVAS, LARGE_CANVAS)


def test_the_crop_is_the_unscaled_frame_with_the_padding_below_and_right():
    crop = full_frame.frame_crop(720, 960)

    assert crop.crop_box == (0, 0, 960, 720)
    assert crop.resize_hw == (720, 960)
    assert crop.pad == (0, 16, 0, 64)
    assert crop.canvas == 736 and crop.canvas_hw == (736, 1024)


def test_a_square_crop_has_a_square_canvas():
    assert letterbox((0, 0, 300, 200), PLAN_CANVAS).canvas_hw == (PLAN_CANVAS, PLAN_CANVAS)


def test_the_frame_reaches_the_canvas_unscaled_and_comes_back_unchanged():
    frame = torch.randint(0, 256, (3, 40, 50), dtype=torch.uint8)
    crop = full_frame.frame_crop(40, 50)

    canvas = compose.crop_to_canvas(frame, crop, None)

    assert tuple(canvas.shape[1:]) == crop.canvas_hw
    assert torch.equal(canvas[:, :40, :50], frame)
    assert torch.equal(compose.canvas_to_source(canvas, crop, frame, None), frame.float())


# --- the plan ---


def test_each_scene_is_one_track_of_whole_frames():
    plans = full_frame.plan_scenes(300, {130, 131}, frame_h=720, frame_w=1280, window_hop=104)

    assert [(plan.track_id, plan.start, plan.stop, plan.restorer) for plan in plans] == [
        (0, 0, 130, "ltx"), (1, 130, 131, "ltx"), (2, 131, 300, "ltx"),
    ]
    assert [(w.index, w.track_id, w.start, w.real_frames, w.frames) for plan in plans for w in plan.windows] == [
        (0, 0, 0, 121, 121), (1, 0, 104, 26, 33), (2, 1, 130, 1, 9), (3, 2, 131, 121, 121), (4, 2, 235, 65, 65),
    ]
    crop = full_frame.frame_crop(720, 1280)
    for plan in plans:
        assert set(plan.presence) == {1.0} and len(plan.presence) == plan.stop - plan.start
        assert all(len(window.crops) == window.real_frames and set(window.crops) == {crop} for window in plan.windows)
        assert all(window.canvas == 736 for window in plan.windows)
        assert all(window.stop <= plan.stop for window in plan.windows)


def test_cuts_outside_the_frames_and_at_the_first_frame_start_no_track():
    plans = full_frame.plan_scenes(20, {0, 20, 35}, frame_h=64, frame_w=64, window_hop=WINDOW_HOP)

    assert [(plan.start, plan.stop) for plan in plans] == [(0, 20)]
    assert full_frame.plan_scenes(0, set(), frame_h=64, frame_w=64, window_hop=WINDOW_HOP) == []


def test_the_windows_of_a_scene_cover_every_frame_with_weights_that_sum_to_one():
    (plan,) = full_frame.plan_scenes(400, set(), frame_h=64, frame_w=64, window_hop=window_hop(17))
    total = np.zeros(400, dtype=np.float32)
    for window, weights in zip(plan.windows, crossfade_weights(plan.windows)):
        total[window.start : window.stop] += weights

    assert np.allclose(total, 1.0)


def test_the_outline_fills_the_mask_of_the_whole_frame():
    outline = full_frame.frame_outline(48, 80)

    assert compose.polygon_box([outline], (48, 80), (0, 0)) == (0, 0, 80, 48)
    assert bool(compose.polygon_mask([outline], (48, 80), (0, 0), torch.device("cpu")).all())


def test_compose_replaces_every_pixel_of_the_frame():
    frame_h, frame_w = 48, 80
    crop = full_frame.frame_crop(frame_h, frame_w)
    source = torch.randint(0, 256, (3, frame_h, frame_w), dtype=torch.uint8)
    restored = torch.randint(0, 256, (3, *crop.canvas_hw), dtype=torch.uint8)
    candidate = compose.Candidate(
        canvas=restored, crop=crop, weight=1.0, track=0, polygons=(full_frame.frame_outline(frame_h, frame_w),),
        presence=1.0,
    )

    out = compose.composite_on_torch(source, [candidate], feather=2, projector=None)

    assert torch.equal(out, restored[:, :frame_h, :frame_w])


def test_a_plan_is_saved_and_read_back_unchanged():
    plans = full_frame.plan_scenes(300, {130}, frame_h=768, frame_w=1024, window_hop=104)

    arrays = resume_files.plans_to_arrays([plans])
    (read,) = resume_files.plans_from_arrays(arrays)

    assert [(p.track_id, p.start, p.window_hop, p.restorer, p.presence, p.windows) for p in read] == [
        (p.track_id, p.start, p.window_hop, p.restorer, p.presence, p.windows) for p in plans
    ]
    assert all(np.array_equal(a, b) for p, q in zip(read, plans) for a, b in zip(p.polygons[0], q.polygons[0]))
    assert not resume_files.SavedPlans(300, [read]).large_canvas


# --- the passes ---


class _NoDetector:
    def __call__(self, batch, target_hw):
        raise AssertionError("a full-frame scan runs no detector")


def _scan(video, segments, *, scene_detection=True, first=0):
    return restore.scan_span(
        ltx_tests._source(video, first), segments, _NoDetector(), batch_size=4, frame_h=64, frame_w=64, stereo=None,
        large_canvas=False, window_hop=WINDOW_HOP, bar=NullProgressBar(), cancel=threading.Event(), max_gap=MAX_GAP,
        min_duration=5, frame_numbers=ltx_tests.TEN_PTS_PER_FRAME, basicvsrpp_below=None,
        scene_detection=scene_detection, full_frame=True,
    )


def test_the_scan_plans_every_frame_without_a_detector(caplog):
    video = ltx_tests._video(30, range(0))
    with caplog.at_level("DEBUG", logger=restore.logger.name):
        (plans,) = _scan(video, [ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)])

    assert [(plan.start, plan.stop) for plan in plans] == [(0, 30)]
    assert [(w.start, w.real_frames, w.frames, w.crops[0].canvas_hw) for w in plans[0].windows] == [(0, 30, 33, (64, 128))]
    assert [record.getMessage() for record in caplog.records] == [
        "LTX plan: 30 frames, 0 scene cuts, 1 tracks (1 LTX, 0 BasicVSR++), 1 windows: 1 at 64; short windows: 1 of 33 frames",
        "LTX window 1/1: frames 0-29 (track 1, canvas 64)",
    ]


def test_the_scan_keeps_short_scenes_and_ends_tracks_at_scene_cuts():
    video = ltx_tests._video(20, range(0))
    for frame, _ in video[17:]:
        frame[2] = 200
    whole = [ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)]

    assert [(p.start, p.stop) for p in _scan(video, whole)[0]] == [(0, 17), (17, 20)]
    assert [(p.start, p.stop) for p in _scan(video, whole, scene_detection=False)[0]] == [(0, 20)]


def test_the_scan_plans_a_segment_from_its_own_first_frame():
    video = ltx_tests._video(30, range(0))

    (plans,) = _scan(video, [ltx_spans.LtxSegment(50, 150, seed=0)], first=3)

    assert [(plan.start, plan.stop) for plan in plans] == [(0, 10)]


def test_the_window_buffer_is_as_wide_as_the_canvas():
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)

    assert tuple(buffers.take(9, 64, 128).shape) == (3, 9, 64, 128)
    assert tuple(buffers.take(9, 64).shape) == (3, 9, 64, 64)


def test_every_frame_of_a_run_is_composited_from_one_whole_frame_track(ltx_model_fakes, tmp_path):
    video = ltx_tests._video(30, range(0))
    writer = ltx_tests._Writer()
    whole = ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=3)
    render = replace(
        ltx_tests._render(tmp_path), detector=None, full_frame=True,
        budget=full_frame.segment_budget(segment_decode_budget(12 << 30, encoder_bytes=0), 64, 64),
    )

    restore.restore_spans(
        [ltx_spans.LtxSpan(ltx_tests._source(video), (whole,), lambda: writer)], render,
        work_dir=tmp_path, resume_dir=ltx_tests._new_dir(tmp_path), progress=ltx_tests._progress(0),
        cancel=threading.Event(), runtime=ltx_tests._runtime(),
    )

    assert [marker for _, marker in writer.frames] == [1] * 30
    assert writer.closed


def test_a_run_keeps_a_speed_profile_of_its_own_canvas(tmp_path):
    render = replace(ltx_tests._render(tmp_path), full_frame=True, frame_h=720, frame_w=960)

    assert restore._speed_key(render) == render.speed_key + " | full frame 1024x736"
    assert restore._speed_key(replace(render, full_frame=False)) == render.speed_key


def test_a_segment_budget_holds_the_canvas_of_the_frame():
    budget = segment_decode_budget(12 << 30, encoder_bytes=0)

    whole = full_frame.segment_budget(budget, 720, 1280)

    assert isinstance(whole, FixedDecodeBudget)
    assert whole(736) == budget(LARGE_CANVAS) and whole(PLAN_CANVAS) == budget(PLAN_CANVAS)


# --- the video ---


def test_stereo_video_is_refused():
    with pytest.raises(UnsupportedVideoError, match="stereo VR"):
        full_frame.check_video(object(), 1080, 3840, torch.device("cpu"))


def test_a_frame_above_720p_is_warned_about_and_goes_on(caplog):
    with caplog.at_level(logging.WARNING, logger=full_frame.logger.name):
        full_frame.check_video(None, 720, 1280, torch.device("cpu"))
        assert not caplog.records
        full_frame.check_video(None, 1080, 1920, torch.device("cpu"))

    (record,) = caplog.records
    assert "1920x1080 is restored on a 1920x1088 canvas" in record.getMessage()
    assert "about 20 GiB" in record.getMessage()
    assert "have not been run" not in record.getMessage()


def test_a_frame_above_1080p_is_told_that_its_size_was_not_run(caplog):
    with caplog.at_level(logging.WARNING, logger=full_frame.logger.name):
        full_frame.check_video(None, 2160, 3840, torch.device("cpu"))

    (record,) = caplog.records
    assert "3840x2160 is restored on a 3840x2176 canvas" in record.getMessage()
    assert "Frames above 1920x1080 have not been run." in record.getMessage()


# --- the option ---


def test_the_option_is_off_by_default_and_reaches_the_session_config():
    assert not _args().ltx_full_frame
    assert not session_config().ltx_full_frame
    args = _args("--restoration-model-name", "ltx", "--ltx-full-frame")
    assert cli_modi.session_config_fields(args, {})["ltx_full_frame"] is True


def test_the_option_turns_the_routing_of_small_mosaics_off(monkeypatch):
    from jasna.main import CLI_RESTORATION_MODELS

    argv = ["--restoration-model-name", "ltx", "--ltx-full-frame"]
    monkeypatch.setattr("sys.argv", ["jasna", *argv])
    args = _args(*argv)
    assert args.ltx_auto_split != 0

    cli_modi.default_ltx_auto_split(args, CLI_RESTORATION_MODELS)

    assert args.ltx_auto_split == 0


def test_a_given_routing_percentage_stays_and_is_refused(monkeypatch):
    from jasna.main import CLI_RESTORATION_MODELS

    argv = ["--restoration-model-name", "ltx", "--ltx-full-frame", "--ltx-auto-split", "10"]
    monkeypatch.setattr("sys.argv", ["jasna", *argv])
    args = _args(*argv)

    cli_modi.default_ltx_auto_split(args, CLI_RESTORATION_MODELS)

    assert args.ltx_auto_split == 10
    with pytest.raises(ValueError, match="cannot be combined with --ltx-auto-split 10"):
        cli_modi.check_job_options(args, restoration_backend="ltx")


@pytest.mark.parametrize(
    ("argv", "backend", "message"),
    [
        ([], "basicvsrpp", "needs an LTX model"),
        (["--secondary-restoration", "rtx-super-res"], "ltx", "--secondary-restoration rtx-super-res"),
        (["--ltx-large-canvas"], "ltx", "--ltx-large-canvas does not apply"),
        (["--segments", "auto"], "ltx", "--segments auto"),
        (["--upscale-order", "before", "--upscale", "relayvsr", "--relayvsr-repo", "rv"], "ltx", "--upscale-order before"),
    ],
)
def test_the_job_checks_refuse_what_does_not_go_with_the_whole_frame(tmp_path, monkeypatch, argv, backend, message):
    paths = (tmp_path, tmp_path / "py", tmp_path / "weights")
    monkeypatch.setattr("jasna.restorer.relayvsr_common.resolve_relayvsr_paths", lambda *a, **k: paths)
    args = _args("--ltx-full-frame", "--ltx-auto-split", "0", *argv)

    with pytest.raises(ValueError, match=message):
        cli_modi.check_job_options(args, restoration_backend=backend)


def test_the_job_checks_pass_a_plain_full_frame_job_and_one_with_ranges():
    cli_modi.check_job_options(_args("--ltx-full-frame", "--ltx-auto-split", "0"), restoration_backend="ltx")
    cli_modi.check_job_options(
        _args("--ltx-full-frame", "--ltx-auto-split", "0", "--segments", "10-25"), restoration_backend="ltx"
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"restoration_model_name": "basicvsrpp"}, "needs an LTX model"),
        ({"ltx_auto_split_percent": 10.0}, "--ltx-auto-split"),
        ({"secondary_restoration": "rtx-super-res"}, "--secondary-restoration rtx-super-res"),
        ({"ltx_large_canvas": True}, "--ltx-large-canvas does not apply"),
        ({"auto_segments": True}, "--segments auto"),
    ],
)
def test_the_session_config_refuses_the_same_combinations(overrides, message):
    with pytest.raises(ValueError, match=message):
        session_config(**{**FULL, **overrides})


def test_the_job_needs_no_detector_only_when_every_range_is_ltx():
    from jasna.segments import SegmentRange, SegmentRestoration

    config = session_config(**FULL)
    ltx_range = SegmentRange(0.0, 1.0)
    other = SegmentRange(2.0, 3.0, SegmentRestoration("basicvsrpp", None))

    assert full_frame.restores_without_detector(config, None)
    assert full_frame.restores_without_detector(config, (ltx_range,))
    assert not full_frame.restores_without_detector(config, (ltx_range, other))
    assert not full_frame.restores_without_detector(session_config(restoration_model_name="ltx"), None)


# --- the saved progress and the output's tag ---


def _fingerprints(tmp_path, config):
    source = tmp_path / "in.mp4"
    source.write_bytes(b"video")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("jasna.ltx.model_files.bundle_paths", lambda *args, **kwargs: [])
        return fingerprints(job_inputs(config, source, tmp_path / "out.mp4", video_metadata(), None))


def test_saved_plans_of_the_other_mode_are_not_resumed(tmp_path):
    usual = session_config(restoration_model_name="ltx", ltx_large_canvas=False)

    job, latents = _fingerprints(tmp_path, usual)
    full_job, full_latents = _fingerprints(tmp_path, replace(usual, ltx_full_frame=True))

    assert latents != full_latents and job != full_job


def test_the_fingerprint_of_a_job_without_the_option_has_no_trace_of_it(tmp_path):
    source = tmp_path / "in.mp4"
    source.write_bytes(b"video")
    config = session_config(restoration_model_name="basicvsrpp")

    inputs = job_inputs(config, source, tmp_path / "out.mp4", video_metadata(), None)

    assert "ltx_full_frame" not in inputs["settings"] and "full_frame" not in inputs["latents"]


def test_the_denoise_reserve_is_the_fixed_one_up_to_720p_and_grows_with_the_canvas_above() -> None:
    from jasna.memory_costs import DENOISE_ACTIVATION_RESERVE

    fixed = DENOISE_ACTIVATION_RESERVE.bytes
    assert [full_frame.denoise_activation_bytes(h, w) for h, w in ((480, 640), (720, 960), (720, 1280))] == [None] * 3
    tokens_1088p = 2 * 16 * 34 * 60
    assert full_frame.denoise_activation_bytes(1080, 1920) == (256 << 20) + tokens_1088p * 80_000 > fixed
    # the measured 2.24 GiB of a 1280x736 window sits under its estimate, which the fixed reserve covers
    assert 2.24 * 2**30 < (256 << 20) + 2 * 16 * 23 * 40 * 80_000 < fixed


def test_resident_blocks_leave_the_reserve_they_are_given() -> None:
    from jasna.ltx.sampler import resident_block_count

    sizes = [100] * 10
    assert resident_block_count(sizes, lambda limit: min(limit, 800), activation_reserve=300) == 3
    assert resident_block_count(sizes, lambda limit: min(limit, 800), activation_reserve=100) == 5
