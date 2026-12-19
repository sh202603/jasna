# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi-only RTX Super Res tests: ``--rtx-strength`` / ``--rtx-highbitrate``.

modi 独自。上流の tests/test_rtx_superres_restorer.py には追記しない。その偽 nvvfx は strength と
HIGHBITRATE_* を知らないので、ここでは自前の偽 ``VideoSuperRes`` を各テストの間だけ差し込む。
"""
from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch


class _Quality:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"
    HIGHBITRATE_LOW = "highbitrate_low"
    HIGHBITRATE_MEDIUM = "highbitrate_medium"
    HIGHBITRATE_HIGH = "highbitrate_high"
    HIGHBITRATE_ULTRA = "highbitrate_ultra"
    DENOISE_LOW = "denoise_low"
    DENOISE_MEDIUM = "denoise_medium"
    DENOISE_HIGH = "denoise_high"
    DENOISE_ULTRA = "denoise_ultra"
    DEBLUR_LOW = "deblur_low"
    DEBLUR_MEDIUM = "deblur_medium"
    DEBLUR_HIGH = "deblur_high"
    DEBLUR_ULTRA = "deblur_ultra"


class _MockVideoSuperRes:
    QualityLevel = _Quality

    def __init__(self, *, device, quality, strength=1.0):
        self.device_id = device
        self.quality = quality
        self.strength = strength
        self.output_width = 0
        self.output_height = 0

    def load(self):
        pass

    def run(self, frame, stream_ptr=None):
        result = MagicMock()
        result.image = torch.rand_like(frame)
        return result

    def close(self):
        pass


from jasna.restorer.rtx_superres_secondary_restorer import RtxSuperresSecondaryRestorer  # noqa: E402
from jasna.upscale.nvvfx_effects import upscale_level_name  # noqa: E402


@pytest.fixture(autouse=True)
def _modi_fake_nvvfx(monkeypatch):
    """The fake SDK of these tests, whatever nvvfx (real or upstream's fake) is installed."""
    module = ModuleType("nvvfx")
    module.VideoSuperRes = _MockVideoSuperRes
    monkeypatch.setitem(sys.modules, "nvvfx", module)


def _make_restorer(*, scale=4, quality="high", denoise="medium", deblur="none", **kwargs):
    with patch("torch.cuda.current_stream") as mock_stream:
        mock_stream.return_value.cuda_stream = 12345
        return RtxSuperresSecondaryRestorer(
            device=torch.device("cuda:0"), scale=scale, quality=quality, denoise=denoise, deblur=deblur, **kwargs,
        )


def _passes(restorer):
    """The loaded effects, in run order: upscale, then denoise, then deblur."""
    return restorer._chain._effects


class TestStrengthAndHighBitrate:
    def test_upscale_level_highbitrate_family(self):
        assert [upscale_level_name(q, highbitrate=True) for q in ("low", "medium", "high", "ultra")] == [
            "highbitrate_low", "highbitrate_medium", "highbitrate_high", "highbitrate_ultra",
        ]
        # The flag only switches the upscale family; off keeps the standard models.
        assert upscale_level_name("high", highbitrate=False) == "high"
        assert upscale_level_name("high") == "high"

    def test_defaults_do_not_pass_strength_to_sdk(self):
        # strength=1.0 is the SDK default and the keyword only exists from
        # nvidia-vfx 0.2.0.0 on, so the default config must not forward it.
        with patch.object(sys.modules["nvvfx"], "VideoSuperRes") as cls:
            cls.QualityLevel = _Quality
            _make_restorer()
            assert cls.call_count == 2  # upscale + denoise
            for call in cls.call_args_list:
                assert "strength" not in call.kwargs

    def test_strength_applies_to_every_pass(self):
        restorer = _make_restorer(denoise="medium", deblur="low", strength=0.4)
        assert restorer.strength == 0.4
        assert [effect.strength for effect in _passes(restorer)] == [0.4, 0.4, 0.4]

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_strength_out_of_range_rejected(self, bad):
        with pytest.raises(ValueError, match="strength"):
            _make_restorer(strength=bad)

    def test_highbitrate_switches_upscale_model_only(self):
        q = _Quality
        restorer = _make_restorer(quality="high", denoise="medium", deblur="low", highbitrate=True)
        assert restorer.highbitrate is True
        assert [effect.quality for effect in _passes(restorer)] == [q.HIGHBITRATE_HIGH, q.DENOISE_MEDIUM, q.DEBLUR_LOW]
