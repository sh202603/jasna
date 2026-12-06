# Agent skills for the build guides (`+modi`)

Sample skills that let an AI coding agent run this fork's Windows build guide step by step. A
skill is a folder with a `SKILL.md` (instructions for the agent) and helper scripts. Nothing in
this repository loads them: copy the one you want to where your agent looks for skills.

| Folder | Language | Guide it runs |
|---|---|---|
| `jasna-windows-build/` | English | [docs/en/building_windows.md](../../docs/en/building_windows.md) |
| `jasna-windows-build-ja/` | Japanese | [docs/ja/building_windows.md](../../docs/ja/building_windows.md) |

Both do the same thing and carry the same scripts: set up, update, repair or verify a
from-source setup on Windows by running the guide's steps S1 to S8, each with its acceptance
check, and the guide's update section when an older setup exists. The skills hold no commands or
version pins of their own: the agent reads them from the guide, so the skills stay valid when the
guide changes its pins.

## Installing

With Claude Code, copy one folder (keep its name) into your skills folder:

```powershell
Copy-Item -Recurse scripts\agent_skills\jasna-windows-build "$env:USERPROFILE\.claude\skills\"
```

A copy under `<project>\.claude\skills\` instead makes the skill available in that project only.
Other agents can use a skill by being told to read its `SKILL.md` first.

Then ask for what you want, for example "set up Jasna on this PC" or "update my Jasna setup to
the new base".

## What the scripts do

- `scripts/preflight.ps1`: a read-only check of the guide's prerequisites (step S1). It also
  reports where this machine differs from the locations the guide's code blocks write literally.
- `scripts/build_vali.ps1`: a fallback for the VALI wheel build of Section 5.2, with the paths as
  parameters.

Verifying the finished setup is the job of [`scripts/check_setup.py`](../check_setup.py) (step S7
of the guide), not of the skills.

## Status

These skills match the guide of `0.13.0+modi`. The Japanese skill was run on Windows for a new
setup (2026-12-06, Windows 11, RTX 5080): `preflight.ps1` under Windows PowerShell 5.1 and
PowerShell 7, then S2 to S8 in a fresh workspace, with no block of the guide changed and no
disagreement between the skill and the guide. The update path ("updating from the previous
base") was run on another Windows machine the same day. Not run yet: the fallback
`build_vali.ps1` and the installs of S1. An agent that follows the
skills lists, in its final report, every place where a block of the guide failed or needed a
change.
