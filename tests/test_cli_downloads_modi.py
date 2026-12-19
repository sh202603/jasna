# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: the CLI's answer to an LTX model folder that still has Jasna 0.12's file names."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from jasna import cli_downloads, cli_modi
from jasna.ltx.model_files import bundle_names
from factories import session_config


def _config(tmp_path: Path, **overrides):
    return session_config(
        restoration_model_name="ltx", restoration_model_path=tmp_path, ltx_model="distilled2", **overrides
    )


@pytest.fixture
def folder_with_previous_names(monkeypatch):
    """A folder that is complete under the 0.12 names and lacks one file under the current names."""
    current_name = bundle_names("distilled2", fast=False)[0]

    def missing_downloads(directory, model, *, fast, previous=False, encoder="auto", decoder="auto"):
        return [] if previous else [SimpleNamespace(name=current_name)]

    monkeypatch.setattr("jasna.ltx.model_files.missing_downloads", missing_downloads)
    return current_name


def test_the_hint_names_the_renamed_file_and_both_ways_out(tmp_path, folder_with_previous_names) -> None:
    missing = [SimpleNamespace(name=folder_with_previous_names)]
    hint = cli_modi.ltx_previous_names_hint(_config(tmp_path), tmp_path, missing)
    assert folder_with_previous_names in hint
    assert "alpha1 to alpha2" in hint and "--restoration-model-name ltx-v1" in hint


def test_no_hint_when_the_previous_names_were_asked_for(tmp_path, folder_with_previous_names) -> None:
    missing = [SimpleNamespace(name=folder_with_previous_names)]
    config = replace(_config(tmp_path), ltx_previous_models=True)
    assert cli_modi.ltx_previous_names_hint(config, tmp_path, missing) is None


def test_no_hint_when_the_folder_is_incomplete_under_both_names(tmp_path) -> None:
    missing = [SimpleNamespace(name="x.safetensors")]
    assert cli_modi.ltx_previous_names_hint(_config(tmp_path), tmp_path, missing) is None


def test_the_cli_stops_with_the_hint_before_the_download_prompt(tmp_path, monkeypatch, folder_with_previous_names) -> None:
    def no_protection():
        raise AssertionError("the download prompt was reached")

    monkeypatch.setattr("jasna.license_api.require_protection", no_protection)
    with pytest.raises(SystemExit, match="--restoration-model-name ltx-v1"):
        cli_downloads.ensure_ltx_model(_config(tmp_path), None)
