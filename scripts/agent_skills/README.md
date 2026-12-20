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
guide changes its pins. One part is written for the current base only: the notes on updating from
`0.13.1+modi` to `0.13.2+modi`, and from `0.13.0+modi` (what to ask first, what not to touch, what
is normal).

## Installing

With Claude Code, copy one folder (keep its name) into your skills folder:

```powershell
Copy-Item -Recurse scripts\agent_skills\jasna-windows-build "$env:USERPROFILE\.claude\skills\"
```

A copy under `<project>\.claude\skills\` instead makes the skill available in that project only.
Other agents can use a skill by being told to read its `SKILL.md` first.

Then ask for what you want, for example "set up Jasna on this PC" or "update my Jasna setup to
the new base".

## Updating an installed copy

An installed copy does not follow the repository. When the checkout moves to a new base (Section 9
of the guide), copy the folder again over the old one:

```powershell
Copy-Item -Recurse -Force scripts\agent_skills\jasna-windows-build "$env:USERPROFILE\.claude\skills\"
```

A copy installed another way (a project's `.claude\skills\`, or a packaged skill uploaded to an
agent) is replaced the same way. This matters for both updates the guide describes. The skills of
`0.13.1+modi` expect the code update to be a `git reset --hard`, while the update to `0.13.2+modi`
is a fast-forward `git pull`. The skills of `0.13.0+modi` run Section 5.4 of the guide (then the
mmengine patch) on every setup, and their `preflight.ps1` looks for GNU patch; the current base
has neither. An agent that still has an old copy does read the new guide, because the skill sends
it to the guide of the `modi` branch, so the code update itself (Section 9.1, or Section 9.6 from
`0.13.0+modi`) goes as written. After the code update, have the agent read
`scripts\agent_skills\<name>\SKILL.md` of the updated checkout and go on from that.

## What the scripts do

- `scripts/preflight.ps1`: a read-only check of the guide's prerequisites (step S1). It also
  reports where this machine differs from the locations the guide's code blocks write literally.
- `scripts/build_vali.ps1`: a fallback for the VALI wheel build of Section 5.2, with the paths as
  parameters.

Verifying the finished setup is the job of [`scripts/check_setup.py`](../check_setup.py) (step S7
of the guide), not of the skills.

## Status

These skills match the guide of `0.13.2+modi` (what changed from the previous one: the update from
`0.13.1+modi` is a fast-forward `git pull`, and the update from `0.13.0+modi` moved to Section 9.6
of the guide). The update of Section 9 of that guide was run on Windows without the skills
(2026-12-20, Windows 11, RTX 5060 Ti); the skills were not followed end to end, and `preflight.ps1`, of which
only the version in a comment changed, was not run again. For `0.13.1+modi` (where the mmengine
patch step and the GNU patch check of `preflight.ps1` went away, and the update section came to be
read for removed features and for changed commands) the skills were not followed end to end on
Windows either; the update of Section 9 of that guide was run by hand (2026-12-14, Windows 11,
RTX 5060 Ti), and `preflight.ps1` ran under Windows PowerShell 5.1 and PowerShell 7 with the same
output. The `0.13.0+modi` version of the Japanese skill was run on Windows for a new
setup (2026-12-06, Windows 11, RTX 5080): `preflight.ps1` under Windows PowerShell 5.1 and
PowerShell 7, then S2 to S8 in a fresh workspace, with no block of the guide changed and no
disagreement between the skill and the guide. The update path ("updating from the previous
base") was run on another Windows machine the same day. Not run yet: the fallback
`build_vali.ps1` and the installs of S1. An agent that follows the
skills lists, in its final report, every place where a block of the guide failed or needed a
change.
