# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi-only CLI tests (SwiftVR inline, SwiftVR distill, frame generation).

modi 独自。上流の tests/test_main.py が使う factories.py の ``cli_args`` / ``cli_environment``
と conftest の ``nvidia_vendor`` fixture に依存する。上流のファイルには追記しない。
"""
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from factories import cli_args, cli_environment
from jasna.main import build_parser

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


@pytest.fixture(autouse=True)
def _mock_device_context():
    """CLI orchestration tests use mocked models and must not initialize CUDA."""
    with patch("jasna.accelerator.device_context", side_effect=lambda _device: nullcontext()):
        yield


def _make_model_files(tmp_path):
    """The input, output and model paths ``cli_args`` creates in ``tmp_path``."""
    args = cli_args(tmp_path)
    paths = dict(zip(args[::2], args[1::2]))
    return tuple(
        Path(paths[flag])
        for flag in ("--input", "--output", "--restoration-model-path", "--detection-model-path")
    )


def _base_argv(input_path, output_path, restoration_path, detection_path, extra=None):
    return [
        "jasna",
        "--input", str(input_path),
        "--output", str(output_path),
        "--restoration-model-path", str(restoration_path),
        "--detection-model-path", str(detection_path),
        *(extra or []),
    ]


_main_patches = cli_environment


def _run_main(argv):
    with cli_environment() as pipeline_cls, patch.object(sys, "argv", argv):
        from jasna.main import main

        main()
    return pipeline_cls


class TestBuildParserModi:
    def test_frame_generation_defaults_and_rtx_mode(self):
        args = build_parser().parse_args(["--input", "a.mp4", "--output", "b.mp4"])
        assert args.frame_generation == "none"
        assert args.frame_generation_backend == "rtx"
        assert args.frame_generation_rtx_mode == "medium"
        assert args.frame_generation_model_path == ""
        args = build_parser().parse_args([
            "--input", "a.mp4", "--output", "b.mp4",
            "--frame-generation", "4x", "--frame-generation-backend", "rife", "--frame-generation-rtx-mode", "high",
            "--frame-generation-model-path", "/w/rife.pth", "--rtx-strength", "0.5", "--rtx-highbitrate",
        ])
        assert args.frame_generation == "4x"
        assert args.frame_generation_backend == "rife"
        assert args.frame_generation_rtx_mode == "high"
        assert args.frame_generation_model_path == "/w/rife.pth"
        assert args.rtx_strength == 0.5
        assert args.rtx_highbitrate is True

    def test_swiftvr_choice_and_defaults(self):
        args = build_parser().parse_args([
            "--input", "a.mp4", "--output", "b.mp4",
            "--secondary-restoration", "swiftvr-inline",
            "--swiftvr-repo", "/opt/SwiftVR",
        ])
        assert args.secondary_restoration == "swiftvr-inline"
        assert args.swiftvr_repo == "/opt/SwiftVR"
        assert args.swiftvr_python == ""
        assert args.swiftvr_model_dir == ""
        assert args.swiftvr_scale == 4
        assert args.swiftvr_accel is True  # acceleration is the default
        assert args.swiftvr_view_window == 15  # the crop view is smoothed by default

    @pytest.mark.parametrize("choice", ["swiftvr", "flashvsr", "flashvsr-inline"])
    def test_the_retired_secondary_restorations_are_not_choices(self, choice):
        with pytest.raises(SystemExit):
            build_parser().parse_args([
                "--input", "a.mp4", "--output", "b.mp4", "--secondary-restoration", choice,
            ])

    def test_swiftvr_scale_and_accel_flags(self):
        args = build_parser().parse_args([
            "--input", "a.mp4", "--output", "b.mp4",
            "--secondary-restoration", "swiftvr-inline",
            "--swiftvr-repo", "/opt/SwiftVR",
            "--swiftvr-scale", "2", "--no-swiftvr-accel",
        ])
        assert args.swiftvr_scale == 2
        assert args.swiftvr_accel is False
        with pytest.raises(SystemExit):
            build_parser().parse_args([
                "--input", "a.mp4", "--output", "b.mp4",
                "--swiftvr-scale", "3",
            ])


class TestSecondaryRestorersModi:
    def test_swiftvr_distill_secondary(self, tmp_path):
        inp, out, rest, det = _make_model_files(tmp_path)
        model = tmp_path / "distill.pt"
        model.touch()
        mock_distill = MagicMock()
        with patch(
            "jasna.restorer.swiftvr_distill_secondary_restorer.SwiftvrDistillSecondaryRestorer", mock_distill
        ):
            _run_main(_base_argv(inp, out, rest, det, [
                "--secondary-restoration", "swiftvr-distill",
                "--swiftvr-distill-model", str(model),
                "--swiftvr-distill-view-window", "15",
                "--swiftvr-distill-strength", "0.5",
                "--swiftvr-distill-stabilize", "2",
            ]))
        mock_distill.assert_called_once()
        kw = mock_distill.call_args.kwargs
        assert kw["model_path"] == model
        assert kw["view_window"] == 15
        assert kw["strength"] == 0.5
        assert kw["stabilize_radius"] == 2

    def test_swiftvr_distill_defaults_to_model_weights(self, tmp_path, monkeypatch):
        inp, out, rest, det = _make_model_files(tmp_path)
        (tmp_path / "model_weights").mkdir(exist_ok=True)
        model = tmp_path / "model_weights" / "swiftvr-distill.pt"
        model.touch()
        monkeypatch.chdir(tmp_path)
        mock_distill = MagicMock()
        with patch(
            "jasna.restorer.swiftvr_distill_secondary_restorer.SwiftvrDistillSecondaryRestorer", mock_distill
        ):
            _run_main(_base_argv(inp, out, rest, det, ["--secondary-restoration", "swiftvr-distill"]))
        assert mock_distill.call_args.kwargs["model_path"].resolve() == model.resolve()

    def test_swiftvr_distill_needs_an_existing_model(self, tmp_path, monkeypatch, capsys):
        inp, out, rest, det = _make_model_files(tmp_path)
        (tmp_path / "model_weights").mkdir(exist_ok=True)  # no swiftvr-distill.pt: the default file is missing
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):  # a usage error (upstream v0.13.1 reports these through the parser)
            _run_main(_base_argv(inp, out, rest, det, ["--secondary-restoration", "swiftvr-distill"]))
        error = capsys.readouterr().err
        assert "SwiftVR distill checkpoint not found" in error and "huggingface.co/okatti/swiftvr-distill" in error
        with pytest.raises(SystemExit):
            _run_main(_base_argv(inp, out, rest, det, [
                "--secondary-restoration", "swiftvr-distill",
                "--swiftvr-distill-model", str(tmp_path / "missing.pt"),
            ]))
        assert "--swiftvr-distill-model not found" in capsys.readouterr().err

    def test_swiftvr_distill_rejects_a_negative_view_window(self, tmp_path, capsys):
        inp, out, rest, det = _make_model_files(tmp_path)
        model = tmp_path / "distill.pt"
        model.touch()
        with pytest.raises(SystemExit):
            _run_main(_base_argv(inp, out, rest, det, [
                "--secondary-restoration", "swiftvr-distill",
                "--swiftvr-distill-model", str(model),
                "--swiftvr-distill-view-window", "-1",
            ]))
        assert "--swiftvr-distill-view-window must be >= 0" in capsys.readouterr().err

    @pytest.mark.parametrize("value", ["-0.1", "2.5"])
    def test_swiftvr_distill_rejects_an_out_of_range_strength(self, tmp_path, capsys, value):
        inp, out, rest, det = _make_model_files(tmp_path)
        model = tmp_path / "distill.pt"
        model.touch()
        with pytest.raises(SystemExit):
            _run_main(_base_argv(inp, out, rest, det, [
                "--secondary-restoration", "swiftvr-distill",
                "--swiftvr-distill-model", str(model),
                "--swiftvr-distill-strength", value,
            ]))
        assert "--swiftvr-distill-strength must be in" in capsys.readouterr().err

    @pytest.mark.parametrize("value", ["-1", "9"])
    def test_swiftvr_distill_rejects_an_out_of_range_stabilize(self, tmp_path, capsys, value):
        inp, out, rest, det = _make_model_files(tmp_path)
        model = tmp_path / "distill.pt"
        model.touch()
        with pytest.raises(SystemExit):
            _run_main(_base_argv(inp, out, rest, det, [
                "--secondary-restoration", "swiftvr-distill",
                "--swiftvr-distill-model", str(model),
                "--swiftvr-distill-stabilize", value,
            ]))
        assert "--swiftvr-distill-stabilize must be in" in capsys.readouterr().err
