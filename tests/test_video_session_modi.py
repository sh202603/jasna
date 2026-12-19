# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi-only video session tests: the fork's settings reach the session config.

modi 独自。上流の tests/test_video_session.py には追記しない。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from jasna.gui.models import AppSettings
from jasna.gui.video_session import video_session_config


def _registry_patches():
    return (
        patch("jasna.engine_paths.model_weights_dir"),
        patch("jasna.mosaic.detection_registry.coerce_detection_model_name", side_effect=lambda name: name),
        patch("jasna.mosaic.detection_registry.require_detection_model_weights", return_value=Path("det.engine")),
    )


def test_video_session_config_forwards_the_rtx_extras_and_frame_generation() -> None:
    settings = replace(
        AppSettings(),
        rtx_strength=0.5,
        rtx_highbitrate=True,
        frame_generation="4x",
        frame_generation_backend="rife",
        frame_generation_rtx_mode="high",
        frame_generation_model_path="/w/rife.pth",
    )
    a, b, c = _registry_patches()
    with a, b, c, patch("jasna.engine_paths.default_restoration_model_path", return_value=Path("gen.pth")):
        config = video_session_config(settings, codec="hevc", encoder_vendor="nvidia", encoder_settings={})

    assert config.restoration_model_name == "basicvsrpp"
    assert (config.rtx_strength, config.rtx_highbitrate) == (0.5, True)
    assert config.frame_generation == "4x"
    assert config.frame_generation_backend == "rife"
    assert config.frame_generation_rtx_mode == "high"
    assert config.frame_generation_model_path == "/w/rife.pth"
