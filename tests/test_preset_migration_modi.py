# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi-only preset migrations (the old checkpoint stem, the old frame-gen keys, retired keys).

modi 独自。上流の tests/test_preset_migration.py には追記しない。
"""
from __future__ import annotations

import pytest

from jasna.gui.models import AppSettings, _migrate_preset_dict


@pytest.mark.parametrize(
    ("saved", "model"),
    [("", "basicvsrpp"), ("finetune_v2", "basicvsrpp"), ("ltx", "ltx"), ("basicvsrpp", "basicvsrpp")],
)
def test_modi_checkpoint_stem_in_restoration_model_becomes_basicvsrpp(saved, model) -> None:
    # Before v0.11, modi presets kept the player's checkpoint stem in "restoration_model".
    settings = AppSettings(**_migrate_preset_dict({"restoration_model": saved}))

    assert settings.restoration_model == model


def test_keys_of_retired_settings_are_dropped() -> None:
    # Presets saved by the v0.12.4-based modi carry settings that no longer exist.
    saved = {"fp8_recon": True, "video_backend": "torchcodec", "restoration_checkpoint": "finetune_v2", "rtx_strength": 0.5}

    settings = AppSettings(**_migrate_preset_dict(saved))

    assert settings.rtx_strength == 0.5


@pytest.mark.parametrize(
    ("old", "frame_generation", "backend", "mode", "path"),
    [
        ({"frame_gen": "Off", "frame_gen_backend": "RIFE", "frame_gen_rtx_mode": "High"}, "none", "rife", "high", ""),
        ({"frame_gen": "4x", "frame_gen_model_path": "/w/rife.pth"}, "4x", "rtx", "medium", "/w/rife.pth"),
        ({"frame_generation": "2x", "frame_gen": "4x"}, "2x", "rtx", "medium", ""),
    ],
)
def test_modi_frame_gen_keys_move_to_frame_generation(old, frame_generation, backend, mode, path) -> None:
    # Presets saved before the v0.12.2 base kept frame generation in modi's own keys.
    settings = AppSettings(**_migrate_preset_dict(old))

    assert settings.frame_generation == frame_generation
    assert settings.frame_generation_backend == backend
    assert settings.frame_generation_rtx_mode == mode
    assert settings.frame_generation_model_path == path
