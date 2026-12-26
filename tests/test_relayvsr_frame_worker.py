# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""relayvsr_frame_worker.py itself, run as the subprocess it is: jasna's ``RelayvsrWorker`` talks
to the real script, which imports a stand-in ``refvsr_inference`` whose stream cuts its windows
the way RelayVSR's ``frames()`` does (CPU, no RelayVSR needed)."""
from __future__ import annotations

import os
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

import jasna.upscale.relayvsr as relayvsr
from jasna.restorer import relayvsr_frame_worker

_FAKE_STREAMING = textwrap.dedent(
    """
    from dataclasses import dataclass
    import torch

    @dataclass(frozen=True)
    class InputFrame:
        index: int
        rgb: torch.Tensor

    @dataclass(frozen=True)
    class OutputFrame:
        index: int
        rgb: torch.Tensor
    """
)

# RelayVSR's ``--fast`` list (a short one); FAKE_FAST=absent is a checkout from before it.
_FAKE_CLI = textwrap.dedent(
    """
    import os

    if os.environ.get("FAKE_FAST") != "absent":
        FAST = {"wan_weights": "int8", "wan_attention": "int8", "flash_overlap": "reuse"}
    """
)

_FAKE_SESSION = textwrap.dedent(
    """
    import os, sys
    from itertools import islice
    from types import SimpleNamespace
    import torch
    from .streaming import OutputFrame

    # A stand-in card: the K/V cache of any video is 4 GiB and FAKE_FREE_GIB are free.
    FREE = os.environ.get("FAKE_FREE_GIB")
    if FREE is not None:
        torch.cuda.mem_get_info = lambda device=None: (int(float(FREE) * 2**30), 16 * 2**30)
        torch.cuda.memory_reserved = torch.cuda.memory_allocated = lambda device=None: 0

        def no_properties(device=None):  # keeps the worker's NVML reading off the real card on Windows
            raise RuntimeError("a stand-in card")

        torch.cuda.get_device_properties = no_properties

    class Stream:
        stride = 2

        def __init__(self, scale, window_size, wan_weights, kv_cache, wan):
            self.scale, self.window_size, self.wan_weights = scale, window_size, wan_weights
            self.resolved_wan_kv_cache = None
            self.wan_kv_cache = kv_cache
            self.wan = wan
            self.device = SimpleNamespace(type="cpu" if FREE is None else "cuda")

        def wan_kv_cache_bytes(self, padded_height, padded_width):
            return 4 * 2**30

        def reset(self):
            print("fake-reset", file=sys.stderr, flush=True)

        def frames(self, source):
            iterator = iter(source)
            first = next(iterator, None)
            if first is None:
                raise ValueError("Cannot infer an empty stream.")
            # RelayVSR's own verdict for "auto": the cache fits the stand-in card, not the CPU run.
            auto = "cpu" if FREE is None else "gpu"
            self.resolved_wan_kv_cache = auto if self.wan_kv_cache == "auto" else self.wan_kv_cache
            shape = tuple(first.rgb.shape)
            start, first_window = first, True
            while True:
                window = [start, *islice(iterator, self.window_size - 1)]
                if len(window) == 1 and not first_window:
                    return
                for offset, packet in enumerate(window):
                    if packet.index != start.index + offset or tuple(packet.rgb.shape) != shape:
                        raise ValueError("Streaming frames must be consecutive with constant dimensions.")
                    if first_window or offset:
                        if int(packet.rgb.max()) == 255:
                            raise RuntimeError("boom")
                        rgb = packet.rgb.repeat_interleave(self.scale, 1).repeat_interleave(self.scale, 2)
                        yield OutputFrame(packet.index, rgb[None].float().div(127.5).sub(1.0))
                first_window = False
                start = window[-1]
                if len(window) < self.window_size:
                    return

    def build_stream(wan, flash, *, device, dtype, window_size, seed, kv_cache, kv_cache_dtype, wan_weights, **extra):
        assert (dtype, seed) == ("bf16", 42)
        fast = {name: extra.pop(name) for name in ("wan_attention", "flash_overlap") if name in extra}
        # A checkout from before weight streaming must never be handed the argument.
        assert extra in ({}, {"wan_offload": True}), extra
        if fast:  # all of the list or none of it, and its weights in place of the ones asked for
            assert (fast, wan_weights) == ({"wan_attention": "int8", "flash_overlap": "reuse"}, "int8")
            if os.environ.get("FAKE_FAST") == "broken":
                raise RuntimeError("no INT8 kernels on this card")
        print("this print must not reach the wire")
        scale = 2 if os.path.basename(wan) == "wan_x2.safetensors" else 4
        assert os.path.basename(flash) == ("flash_x2.safetensors" if scale == 2 else "flash.safetensors")
        model = SimpleNamespace()
        if extra:
            model.block_streamer = SimpleNamespace(pinned=os.environ.get("FAKE_HOST_LOCK") != "refused")
        return Stream(scale, window_size, wan_weights, kv_cache, model)

    def to_uint8(rgb):
        return rgb[0].add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()
    """
)


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """``(weights dir, environment)`` of a stand-in RelayVSR checkout."""
    root = tmp_path_factory.mktemp("relayvsr")
    package = root / "site" / "refvsr_inference" / "runtime"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "streaming.py").write_text(_FAKE_STREAMING, encoding="utf-8")
    (package / "session.py").write_text(_FAKE_SESSION, encoding="utf-8")
    (package.parent / "cli.py").write_text(_FAKE_CLI, encoding="utf-8")
    weights = root / "weights"
    weights.mkdir()
    for name in ("wan.safetensors", "flash.safetensors", "wan_x2.safetensors", "flash_x2.safetensors"):
        (weights / name).touch()

    return weights, dict(os.environ, PYTHONPATH=str(root / "site"))


def _spawn(site, *, env=None, **options):
    weights, base = site
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("jasna.restorer.worker_env.external_worker_env", lambda: dict(base, **(env or {})))
        return relayvsr.RelayvsrWorker(
            rv_python=sys.executable, weights_dir=weights, device="cpu", scale=2, window_size=16,
            wan_weights="bf16", startup_timeout_s=120, **options,
        )


@pytest.fixture(scope="module")
def worker(site):
    worker = _spawn(site)
    yield worker
    worker.close()
    assert worker._proc.poll() == 0  # stdin closed: a clean exit


def _video(worker, frames, scale=2, **options):
    """``(frames answered per pushed frame, frames answered at the end, all output frames)``."""
    height, width = frames.shape[2:]
    upscaler = relayvsr.RelayvsrStreamUpscaler(
        worker, torch.device("cpu"), source_size=(width, height),
        output_size=(width * scale, height * scale), strength=1.0, **options,
    )
    counts, restored = [], []
    for frame in frames:
        emitted = list(upscaler.push(frame))
        counts.append(len(emitted))
        restored += emitted
    tail = list(upscaler.finish())
    upscaler.close()
    return counts, len(tail), restored + tail


def _frames(count, height=6, width=8):
    return torch.randint(0, 255, (count, 3, height, width), dtype=torch.uint8)


@pytest.mark.parametrize(
    "count, answered, tail",
    [
        (1, {}, 1),
        (15, {}, 15),
        (16, {15: 16}, 0),
        (17, {15: 16}, 1),
        (31, {15: 16, 30: 15}, 0),
        (40, {15: 16, 30: 15}, 9),
    ],
)
def test_every_frame_comes_back_in_order_at_relayvsrs_pace(worker, count, answered, tail):
    frames = _frames(count)
    counts, at_end, restored = _video(worker, frames)

    assert counts == [answered.get(index, 0) for index in range(count)] and at_end == tail
    assert len(restored) == count
    expected = frames.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    assert all(torch.equal(got, want) for got, want in zip(restored, expected))


def test_factor_and_frame_size_change_between_videos(worker):
    frames = _frames(18, height=10, width=14)
    _, _, restored = _video(worker, frames, scale=4)
    assert len(restored) == 18 and tuple(restored[0].shape) == (3, 40, 56)
    assert torch.equal(restored[-1], frames[-1].repeat_interleave(4, dim=1).repeat_interleave(4, dim=2))

    _, _, restored = _video(worker, _frames(3), scale=2)
    assert len(restored) == 3 and tuple(restored[0].shape) == (3, 12, 16)


def test_failure_inside_a_video_leaves_the_worker_for_the_next(worker):
    frames = _frames(20)
    frames[17] = 255  # fails in the second window, after 16 frames went out
    with pytest.raises(RuntimeError, match="worker error: RuntimeError: boom"):
        _video(worker, frames)

    counts, at_end, restored = _video(worker, _frames(5))
    assert (sum(counts), at_end, len(restored)) == (0, 5, 5)


def test_weights_stay_on_the_gpu_unless_streaming_is_asked_for(worker):
    assert worker._held == (2, "bf16", False, None, False)


def test_fast_builds_the_stream_with_relayvsrs_own_list(site, caplog):
    with caplog.at_level("INFO", logger=relayvsr.__name__):
        worker = _spawn(site, fast=True, wan_offload=True)
    try:
        assert worker._held == (2, "int8", True, True, True)
        assert "with RelayVSR's --fast options" in caplog.text
        assert "run as int8" not in caplog.text  # not the FP8 fallback
        _, at_end, restored = _video(worker, _frames(3))
        assert (at_end, len(restored)) == (3, 3)
        # The other factor's pair is built the same way.
        _video(worker, _frames(3), scale=4)
        assert worker._held == (4, "int8", True, True, True)
    finally:
        worker.close()


@pytest.mark.parametrize("state", ["broken", "absent"])
def test_a_stream_that_cannot_be_built_fast_is_built_with_the_weights_asked_for(site, caplog, state):
    with caplog.at_level("WARNING", logger=relayvsr.__name__):
        worker = _spawn(site, fast=True, env={"FAKE_FAST": state})
    try:
        assert worker._held == (2, "bf16", False, None, False)
        assert "--fast options are not available" in caplog.text
        _, at_end, restored = _video(worker, _frames(3))
        assert (at_end, len(restored)) == (3, 3)
    finally:
        worker.close()


def test_required_fast_is_an_error_where_the_stream_cannot_be_built_with_it(site):
    with pytest.raises(RuntimeError, match="--relayvsr-fast on: the worker could not build its stream"):
        _spawn(site, fast=True, fast_required=True, env={"FAKE_FAST": "broken"})


@pytest.mark.parametrize(("lock", "pinned"), [("granted", True), ("refused", False)])
def test_streamed_weights_are_reported_with_the_state_of_their_host_memory(site, caplog, lock, pinned):
    with caplog.at_level("INFO", logger=relayvsr.__name__):
        worker = _spawn(site, wan_offload=True, env={"FAKE_HOST_LOCK": lock})
    try:
        assert worker._held == (2, "bf16", True, pinned, False)
        assert "streamed from host memory" in caplog.text
        assert ("pageable host memory" in caplog.text) == (not pinned)
        _, at_end, restored = _video(worker, _frames(3))
        assert (at_end, len(restored)) == (3, 3)
    finally:
        worker.close()


def _placed(worker, caplog, reserve_gib):
    """Where the K/V cache of a video went that began with ``reserve_gib`` reserved by the parent."""
    caplog.clear()
    with caplog.at_level("INFO", logger=relayvsr.__name__):
        _video(worker, _frames(3), reserve_bytes=int(reserve_gib * 2**30))
    return caplog.text.split("K/V cache on the ")[1].split(")")[0]


def test_kv_cache_stays_in_host_memory_when_it_does_not_fit_beside_the_parents_reserve(site, caplog):
    # 8 GiB free, a 4 GiB cache and RelayVSR's 1 GiB of headroom: 3 GiB are left for the parent.
    worker = _spawn(site, env={"FAKE_FREE_GIB": "8"})
    try:
        assert _placed(worker, caplog, 0) == "gpu"
        assert _placed(worker, caplog, 2.9) == "gpu"
        assert _placed(worker, caplog, 3.1) == "cpu"
        assert _placed(worker, caplog, 0) == "gpu"  # the verdict is the video's, not the stream's
    finally:
        worker.close()


def test_a_named_kv_cache_place_ignores_the_parents_reserve(site, caplog):
    worker = _spawn(site, env={"FAKE_FREE_GIB": "8"}, kv_cache="gpu")
    try:
        assert _placed(worker, caplog, 100) == "gpu"
    finally:
        worker.close()


class _Card:
    """A stand-in ``torch`` for ``_kv_cache_beside``: CUDA's view says ``view_gib`` free, nothing cached."""

    def __init__(self, view_gib):
        self.cuda = SimpleNamespace(
            mem_get_info=lambda device: (int(view_gib * 2**30), 16 * 2**30),
            memory_reserved=lambda device: 0,
            memory_allocated=lambda device: 0,
        )


def _stream():
    # A 4 GiB cache; 2x2 pixels keep the headroom at RelayVSR's 1 GiB plus a few bytes.
    return SimpleNamespace(
        device=SimpleNamespace(type="cuda"), stride=2, scale=1, wan_kv_cache_bytes=lambda h, w: 4 * 2**30
    )


@pytest.mark.parametrize(
    ("view_gib", "card_gib", "reserve_gib", "place"),
    [
        (12, None, 0, "auto"),  # no NVML (Linux): RelayVSR decides, as before
        (12, None, 4, "auto"),  # CUDA's view fits the cache beside the reserve
        (12, None, 8, "cpu"),
        (12, 8, 0, "auto"),  # Windows: the card has room even with the parent's use counted
        (12, 4.5, 0, "cpu"),  # Windows: the parent holds what CUDA's view misses, even without a reserve
        (12, 8, 3.5, "cpu"),
    ],
)
def test_the_kv_cache_check_reads_the_whole_cards_free_memory_when_nvml_answers(
    monkeypatch, view_gib, card_gib, reserve_gib, place
):
    monkeypatch.setattr(
        relayvsr_frame_worker, "_nvml_free_bytes",
        lambda torch, device: None if card_gib is None else int(card_gib * 2**30),
    )
    monkeypatch.setattr(relayvsr_frame_worker, "_log", lambda message: None)
    assert relayvsr_frame_worker._kv_cache_beside(_stream(), _Card(view_gib), 2, 2, int(reserve_gib * 2**30)) == place


def test_nvml_is_read_only_on_windows_and_a_failed_reading_is_none(monkeypatch):
    def no_card(device):
        raise AssertionError("no such device")

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=no_card))
    monkeypatch.setattr(relayvsr_frame_worker.sys, "platform", "linux")
    assert relayvsr_frame_worker._nvml_free_bytes(fake_torch, "cuda:0") is None
    monkeypatch.setattr(relayvsr_frame_worker.sys, "platform", "win32")
    assert relayvsr_frame_worker._nvml_free_bytes(fake_torch, "cuda:0") is None


@pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="NVML on a Windows NVIDIA card")
def test_nvml_counts_memory_another_process_holds_on_windows():
    import subprocess

    device = torch.device("cuda:0")
    before = relayvsr_frame_worker._nvml_free_bytes(torch, device)
    assert before is not None
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, torch; x = torch.ones(1 << 30, dtype=torch.uint8, device='cuda'); "
         "print('held', flush=True); sys.stdin.readline()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        during = relayvsr_frame_worker._nvml_free_bytes(torch, device)
    finally:
        holder.communicate("\n", timeout=60)
    assert before - during >= 3 * 2**30 // 4  # the other process's 1 GiB shows (other programs move it a little)


def test_defaults_are_relayvsrs():
    assert relayvsr_frame_worker.DEFAULT_WINDOW_SIZE == 16
    assert relayvsr_frame_worker._SEED == 42
