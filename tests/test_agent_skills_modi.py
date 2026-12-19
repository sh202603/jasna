# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: the sample agent skills under scripts/agent_skills stay installable and in step."""
from pathlib import Path

import pytest

SKILLS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "agent_skills"
SKILLS = sorted(path.name for path in SKILLS_DIR.iterdir() if path.is_dir())


def test_the_skills_are_present():
    assert SKILLS == ["jasna-windows-build", "jasna-windows-build-ja"]


@pytest.mark.parametrize("name", SKILLS)
def test_the_frontmatter_names_the_folder(name):
    lines = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "---"
    frontmatter = lines[1 : lines.index("---", 1)]
    assert f"name: {name}" in frontmatter
    assert any(line.startswith("description: ") for line in frontmatter)


@pytest.mark.parametrize("name", SKILLS)
def test_every_script_the_skill_names_is_bundled(name):
    text = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    scripts = sorted(path.name for path in (SKILLS_DIR / name / "scripts").iterdir())
    assert scripts
    for script in scripts:
        assert script in text


def test_the_scripts_are_ascii_and_the_same_in_both_languages():
    """Windows PowerShell 5.1 reads a script without a BOM in the ANSI code page, so they stay ASCII."""
    english, japanese = (SKILLS_DIR / name / "scripts" for name in SKILLS)
    assert sorted(path.name for path in english.iterdir()) == sorted(path.name for path in japanese.iterdir())
    for script in english.iterdir():
        content = script.read_bytes()
        assert content.isascii(), script.name
        assert content == (japanese / script.name).read_bytes(), script.name
