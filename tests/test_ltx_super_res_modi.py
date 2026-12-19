# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi's policy on upstream's LTX super resolution (``jasna/ltx/super_res.py``): with a deblur
pass every window is upscaled 2x, not only the ones compose enlarges; the upscalers of the
run load before the first window decodes and are freed after the compose pass; such runs
keep a speed profile of their own (``+rtx``). Without a deblur pass upstream's choice holds.

modi 独自。上流の tests/conftest.py の fixture（``ltx_model_fakes``）、tests/test_ltx_restore.py の helper、
tests/test_ltx_compose.py の ``_frame`` に依存する。上流のファイルには追記しない。
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from factories import LTX_TEST_VAES, NullProgressBar, track_plan
from jasna.ltx import compose_pass, inference, restore, speed
from jasna.ltx.camera import PLAN_CANVAS, CropFrame, letterbox
from jasna.ltx.compose import Candidate, canvas_to_source, composite_frame, crop_to_canvas
from jasna.ltx.spans import WHOLE_VIDEO_PTS, LtxSegment, LtxSpan
from jasna.ltx.super_res import LtxSuperRes, enlarged_windows, upscaled_crop
from jasna.ltx.windows import WINDOW_HOP, Window
from test_ltx_compose import _frame
from test_ltx_restore import (  # noqa: F401
    _RATES, FILES, MAX_GAP, TEN_PTS_PER_FRAME, _Detector, _progress, _render, _runtime, _source, _video, _Writer,
)


class _FakeSuperRes:
    """An ``LtxSuperRes`` that doubles every pixel and records its life."""

    instances: list["_FakeSuperRes"] = []

    def __init__(self, *, sharpens: bool = True):
        self.sharpens = sharpens
        self.prepared: list[list[int]] = []
        self.upscaled: list[tuple[int, ...]] = []
        self.released = 0
        _FakeSuperRes.instances.append(self)

    windows_to_upscale = LtxSuperRes.windows_to_upscale

    def prepare(self, sizes):
        self.prepared.append(list(sizes))

    def upscale(self, canvas):
        self.upscaled.append(tuple(canvas.shape))
        return canvas.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)

    def release(self):
        self.released += 1


def _compose_one_window(monkeypatch, crop: CropFrame, canvas: int, super_res: _FakeSuperRes) -> list:
    candidates_seen = []

    def decode(decoder, latent, seed, canvas_side, budget, device):
        return torch.full((5, 3, canvas, canvas), 100, dtype=torch.uint8)

    def composite(source, candidates, *, feather, projector=None):
        candidates_seen.append([(tuple(c.canvas.shape), c.crop) for c in candidates])
        return source

    plan = track_plan([Window(0, canvas, 0, 5, (crop,) * 5, 0)])
    monkeypatch.setattr(compose_pass, "_decode_window", decode)
    monkeypatch.setattr(compose_pass, "composite_frame", composite)
    decodes = ThreadPoolExecutor(max_workers=1)
    composer = compose_pass._SegmentComposer(
        [plan], None, SimpleNamespace(get=lambda index: index), SimpleNamespace(get=lambda index: index), seed=0, feather=1,
        budget=lambda side: 0,
        device=torch.device("cpu"), bar=NullProgressBar(), decodes=decodes, receives=decodes, latent_reads=decodes,
        stream=None, super_res=super_res, projector=None,
    )
    try:
        for _ in range(5):
            composer.frame(torch.zeros(3, 4, 4, dtype=torch.uint8))
    finally:
        decodes.shutdown()
    return candidates_seen


def test_with_a_deblur_pass_a_window_compose_shrinks_is_upscaled_too(monkeypatch):
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))  # crop side 4 <= canvas 4: compose never enlarges it
    super_res = _FakeSuperRes(sharpens=True)
    seen = _compose_one_window(monkeypatch, crop, 4, super_res)
    assert seen == [[((3, 8, 8), upscaled_crop(crop))]] * 5
    assert super_res.upscaled == [(3, 4, 4)] * 5  # one frame at a time, never the window


def test_without_a_deblur_pass_only_the_windows_compose_enlarges_are_upscaled(monkeypatch):
    shrunk = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    super_res = _FakeSuperRes(sharpens=False)
    assert _compose_one_window(monkeypatch, shrunk, 4, super_res) == [[((3, 4, 4), shrunk)]] * 5
    assert super_res.upscaled == []

    enlarged = CropFrame((0, 0, 8, 8), (4, 4), (0, 0, 0, 0))  # crop side 8 > canvas 4
    super_res = _FakeSuperRes(sharpens=False)
    assert _compose_one_window(monkeypatch, enlarged, 4, super_res) == [[((3, 8, 8), upscaled_crop(enlarged))]] * 5


def _render_with_super_res(tmp_path, super_res):
    for budget in ("segment+rtx", "free VRAM+rtx"):
        # a whole profile: a run without one neither learns nor saves its speed (short videos, upstream v0.13.1)
        speed.save_rates(tmp_path / "speed.json", speed.profile_key("Test GPU", "t", LTX_TEST_VAES, budget), _RATES)
    return replace(_render(tmp_path), super_res=super_res)


def _restore_spans(tmp_path, spans, render):
    restore.restore_spans(
        spans, render, work_dir=tmp_path, resume_dir=tmp_path / "saved",
        progress=_progress(0), cancel=threading.Event(), runtime=_runtime(),
    )


def test_compose_spans_prepares_every_canvas_of_the_run_once_and_releases_it(ltx_model_fakes, monkeypatch, tmp_path):
    video = _video(30, range(3, 28))
    writer = _Writer()
    segments = (LtxSegment(50, 150, seed=100), LtxSegment(200, 260, seed=7))
    super_res = _FakeSuperRes()
    render = _render_with_super_res(tmp_path, super_res)
    saved = []
    monkeypatch.setattr(speed, "save_rates", lambda path, key, rates: saved.append(key))
    _restore_spans(tmp_path, [LtxSpan(_source(video), segments, lambda: writer)], render)
    assert super_res.prepared == [[PLAN_CANVAS]]
    assert super_res.released == 1 and writer.closed
    # The run's profile is kept apart from runs without super resolution (its compose rate holds the x2).
    assert saved == [speed.profile_key("Test GPU", "t", LTX_TEST_VAES, "segment+rtx")]
    assert restore._speed_key(_render(tmp_path)).endswith("decode segment")


def test_compose_spans_releases_the_upscalers_when_a_window_decode_fails(ltx_model_fakes, monkeypatch, tmp_path):
    def decode(decoder, latent, free_bytes, generator, limit_cache):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(inference, "decode_latent", decode)
    super_res = _FakeSuperRes()
    video = _video(12, range(2, 10))
    with pytest.raises(RuntimeError, match="decode failed"):
        _restore_spans(
            tmp_path,
            [LtxSpan(_source(video), (LtxSegment(*WHOLE_VIDEO_PTS, 0),), _Writer)],
            _render_with_super_res(tmp_path, super_res),
        )
    assert super_res.prepared == [[PLAN_CANVAS]] and super_res.released == 1


def test_a_run_without_windows_prepares_nothing(ltx_model_fakes, tmp_path):
    super_res = _FakeSuperRes()
    _restore_spans(
        tmp_path,
        [LtxSpan(_source(_video(12, range(0))), (LtxSegment(*WHOLE_VIDEO_PTS, 0),), _Writer)],
        _render_with_super_res(tmp_path, super_res),
    )
    assert super_res.prepared == [] and super_res.upscaled == []


def test_restore_video_hands_super_res_to_the_compose_pass(ltx_model_fakes, tmp_path):
    speed.save_rates(tmp_path / "speed.json", speed.profile_key("Test GPU", "t", LTX_TEST_VAES, "free VRAM+rtx"), {"denoise/window512": 4.0})
    super_res = _FakeSuperRes()
    restore.restore_video(
        _source(_video(12, range(2, 10))), lambda: _Writer(), detector=_Detector(), files=FILES, frame_h=64, frame_w=64,
        stereo=None, vr_projector=None,
        batch_size=4, large_canvas=False, window_hop=WINDOW_HOP, seed=5, device=torch.device("cpu"),
        work_dir=tmp_path, speed_profile=tmp_path / "speed.json", progress=_progress(12),
        resume_dir=tmp_path / "saved", cancel=threading.Event(), max_gap=MAX_GAP, min_duration=0, super_res=super_res,
        frame_numbers=TEN_PTS_PER_FRAME, runtime=_runtime(), routing=None, scene_detection=True,
        speed_key=speed.profile_key("Test GPU", "t", LTX_TEST_VAES, "free VRAM"), decode_grant=1 << 50,
    )
    assert super_res.prepared == [[PLAN_CANVAS]] and super_res.released == 1
    assert super_res.upscaled


def test_ltx_super_res_loads_one_chain_per_size_with_the_rtx_options_and_releases_them():
    windows = [Window(0, 512, 0, 1, (CropFrame((0, 0, 400, 400), (512, 512), (0, 0, 0, 0)),), 0)]
    with (
        patch("jasna.ltx.super_res.SuperResChain") as chain_cls,
        patch("torch.cuda.default_stream"),
        patch("torch.cuda.stream", return_value=nullcontext()),
    ):
        chain_cls.side_effect = lambda device, **kwargs: MagicMock(kwargs=kwargs)
        super_res = LtxSuperRes(
            device=torch.device("cuda:0"), quality="high", denoise="none", deblur="low", strength=0.75, highbitrate=True
        )
        assert super_res.sharpens and super_res.windows_to_upscale(windows) == {0}
        super_res.prepare([512, 768, 512])
        chains = dict(super_res._chains)
        assert sorted(chains) == [512, 768]
        kwargs = chains[768].kwargs
        assert kwargs["output_size"] == (1536, 1536) and kwargs["quality"] == "high" and kwargs["denoise"] == "none"
        assert kwargs["deblur"] == "low" and kwargs["strength"] == 0.75 and kwargs["highbitrate"] is True
        super_res.release()
        assert super_res._chains == {} and all(chain.close.called for chain in chains.values())
        super_res.prepare([512])  # made again for the next compose pass
        assert sorted(super_res._chains) == [512]

    plain = LtxSuperRes(device=torch.device("cuda:0"), quality="high", denoise="medium", deblur="none")
    assert not plain.sharpens and plain.windows_to_upscale(windows) == enlarged_windows(windows) == set()


def test_an_upscaled_canvas_maps_back_to_the_same_crop():
    """An x2 canvas (here the exact pixel doubling) with the upscaled crop lands on the same
    source box with the same pixels: the x2 padding is skipped and the area shrink undoes
    the doubling."""
    frame = _frame()
    crop = letterbox((0, 0, 200, 100), 200)  # letterboxed: pads above and below
    canvas = crop_to_canvas(frame, crop, None)
    twice = canvas.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    assert upscaled_crop(crop).pad == tuple(2 * p for p in crop.pad) and upscaled_crop(crop).canvas == 400
    assert torch.equal(canvas_to_source(twice, upscaled_crop(crop), frame, None), canvas_to_source(canvas, crop, frame, None))
    assert torch.equal(canvas_to_source(twice, upscaled_crop(crop), frame, None).to(torch.uint8), frame[:, 0:100, 0:200])


def test_an_upscaled_canvas_composites_only_the_feathered_mask():
    source = _frame(1)
    crop = letterbox((200, 100, 456, 356), 256)
    restored = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    polygon = [[300.0, 200.0], [360.0, 200.0], [360.0, 260.0], [300.0, 260.0]]
    out = composite_frame(source, [Candidate(restored, upscaled_crop(crop), 1.0, 0, [polygon], 1.0)], feather=8, projector=None)
    changed = (out != source).any(dim=0)
    ys, xs = torch.nonzero(changed, as_tuple=True)
    assert changed[230, 330] and int(out[0, 230, 330]) == 128
    assert xs.min() >= 300 - 2 * 8 - 1 and xs.max() <= 360 + 2 * 8 + 1
    assert ys.min() >= 200 - 2 * 8 - 1 and ys.max() <= 260 + 2 * 8 + 1
