# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""modi-only update tests: a fork build never points to upstream's in-place update.

modi 独自。上流の tests/test_update_check.py / tests/test_updater.py には追記しない。
"""
import pytest

from jasna import cli_update, update_check, updater


def test_a_version_with_a_local_suffix_is_a_fork_build() -> None:
    assert update_check.is_fork_build("0.13.0+modi")
    assert not update_check.is_fork_build("0.13.0")


def test_a_fork_build_compares_its_release_part() -> None:
    assert update_check.is_newer("0.13.1", "0.13.0+modi")
    assert not update_check.is_newer("0.13.0", "0.13.0+modi")


def test_the_command_line_does_not_point_a_fork_build_to_update() -> None:
    settings = {"latest_release": "99.0.0"}

    assert cli_update.update_notice(settings, "0.13.0") is not None
    assert cli_update.update_notice(settings, "0.13.0+modi") is None


def test_update_refuses_on_a_fork_build(monkeypatch) -> None:
    monkeypatch.setattr(cli_update, "__version__", "0.13.0+modi")
    monkeypatch.setattr(cli_update, "is_frozen", lambda: True)

    with pytest.raises(SystemExit, match="fork build"):
        cli_update.run_update()


def test_upstreams_update_never_applies_to_a_fork_build() -> None:
    payload = {"platform": "windows-nvidia", "from": "0.13.0", "to": "0.13.1"}

    assert updater.update_applies(payload, "windows-nvidia", "0.13.1", "0.13.0")
    assert not updater.update_applies(payload, "windows-nvidia", "0.13.1", "0.13.0+modi")
