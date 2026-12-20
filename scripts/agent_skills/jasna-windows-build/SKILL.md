---
name: jasna-windows-build
description: Set up, build, update, repair or verify the Jasna from-source environment on Windows (sh202603/jasna, modi branch) by running docs/en/building_windows.md step by step (S1 to S8) - prerequisites, the VALI fork wheel build, the uv install with the cu130 index, model weights, the setup checker scripts\check_setup.py and the smoke run - and its update section when an older setup exists. Use this whenever the user asks to build, install, set up, update or fix Jasna on Windows, mentions python_vali / VALI wheel build failures, an unresolvable `uv pip install -e .[dev,nvidia]`, check_setup.py, or asks whether an existing Jasna venv is still healthy after a base bump, even if they do not name the build guide.
---

# Jasna Windows build

Take a Windows machine from nothing (or from a broken or outdated setup) to a
Jasna checkout that runs from source, and prove it with the guide's checks.

## The guide is the source of truth

`docs/en/building_windows.md` in the jasna checkout is maintained at every
upstream base and is written to be executed: its Section 0 lists eight steps,
S1 to S8, each a pair of commands and an acceptance check, and every code
block runs on its own. This skill deliberately does not copy the guide's
commands or pins. Read the guide before doing anything (the header, Section 0,
the sections of the steps you will run, Troubleshooting) and take every
version, commit, flag and path from it.

- Checkout present and current: read `<jasna>/docs/en/building_windows.md`.
- Not cloned yet, or the checkout is from an older base: read
  `https://raw.githubusercontent.com/sh202603/jasna/modi/docs/en/building_windows.md`.
  An old checkout holds the old guide, and the update steps are only in the
  new one.

The header's "Verification" paragraph says whether the current base has been
run on Windows. If it says not yet, you are the first to run these blocks
there, and the author is relying on your run to verify them. Run each block as
written. When a block fails or needs an edit, do not quietly replace it with
commands of your own: make the smallest change that gets the step through and
record which block, the error it gave and what you changed under "Deviations"
in the final report.

What this skill adds is what the guide cannot know: how to run its blocks from
an agent shell, which steps to hand back to the user, which alarming log lines
are normal, and what to report. The two bundled scripts are a read-only
prerequisite check (`preflight.ps1`) and a fallback for the VALI build
(`build_vali.ps1`). Where a script default disagrees with the guide, the guide
wins: pass the guide's value as a parameter and tell the user the default is
stale.

## Scope

Default scope is S1 to S8 (Sections 1 to 7 of the guide): prerequisites,
clone, venv, the VALI wheel, the `[dev,nvidia]` install, weights, the
whole-setup check, the smoke run.

The optional features (the guide's Sections 6.1 to 6.5: RIFE, SwiftVR,
RelayVSR, kukkiri's LTX weights, prebuilding the native LTX block) and the
frozen build (Section 8, `frozen_build.md`) are done only when the user asks,
and only after S1 to S8 pass. Sections 6.1 to 6.4 and the frozen build each
have their own document linked from the guide; read it first. Section 6.5 is
complete in the guide. When the user sets up LTX (Section 6.4), offer Section
6.5 as well: without it LTX runs the slower torch.compile path.

An existing setup from the previous base is updated with the guide's update
section, not by starting over (see "Updating from the previous base").

## Running the guide's blocks as an agent

Each block sets `$Workspace` itself (from the environment variable `WORKSPACE`,
default `C:\jasna-dev`), changes directory itself and never relies on an
activated venv, so a fresh shell per call is fine. What still needs care:

- **Run a block as a file, with PowerShell 7.** Save the block unchanged to a
  `.ps1` file outside the repository (for example `<ws>\_steps\s3.ps1`) and
  run `pwsh -NoProfile -ExecutionPolicy Bypass -File <file>`. Claude Code on
  Windows often runs Git Bash, and pushing a multi-line block through
  `-Command` there mangles backticks, `$` and backslashes.
- **A workspace other than `C:\jasna-dev` has to be named every time.** A
  fresh shell forgets `$env:WORKSPACE`, and a block that does not see it
  silently works in `C:\jasna-dev`. Put `$env:WORKSPACE = '<ws>'` as the first
  line of every step file (this is not a deviation).
- **Only Windows PowerShell 5.1 available?** Ask the user to install
  PowerShell 7 first. If that is not possible, take the blocks from the
  English guide: 5.1 reads a UTF-8 file without a BOM in the ANSI code page,
  and a block with non-ASCII comments can break. Say so in the report.
- **Environment changes from installers reach only new processes.** After S1,
  `Path` and `CUDA_PATH` may be missing in your shell although they are set,
  because the agent's own process started earlier. Check with the S1
  acceptance block; if a tool is installed but not found, ask the user to
  restart the terminal or the agent, or set the variable at the top of the
  step file and note it.
- **Run the acceptance block after every step** and compare its output with
  the `# ->` comments. Do not start the next step until it matches. A failure
  goes to the guide's Troubleshooting section (items T1 to T16) before you
  try anything else.
- **Three steps are long and quiet**: S4 (the VALI build, minutes without
  output), S5 (a download of about 6 GB) and the first S8 (TensorRT engine
  compilation, 15 to 60 minutes). Run them in the background with the output
  redirected to a log (`*> <ws>\_steps\s4.log` in PowerShell, `> ... 2>&1`
  from Git Bash), poll the log, and give S8 a
  timeout of 90 minutes or more. Silence is not a hang.
- **One GPU step at a time** (parts of S7, and S8).
- On a console whose code page is not UTF-8 (cp932 on Japanese Windows) set
  `$env:PYTHONUTF8 = "1"` in the step file.

Sandboxed agents (Codex in particular) need network access (GitHub, Codeberg,
PyPI, download.pytorch.org, pypi.nvidia.com) and write access outside the
repository (the workspace folder, the venv). If the sandbox blocks either,
say so and ask for it to be widened rather than working around it.

## What belongs to the user

Stop and ask for these; do not attempt them silently. Batch the questions:
run preflight first, then present every missing item at once.

| Item | Why it is the user's |
|---|---|
| NVIDIA driver, CUDA Toolkit (S1) | GUI installers from NVIDIA, reboot possible |
| VS Build Tools, Git, uv, PowerShell 7 via winget (S1) | UAC elevation; multi-GB install. Offer the guide's winget lines and run them only after a yes |
| `C:\Program Files\ffmpeg8` junction (S1) | Needs an elevated shell. Give the user the guide's junction block to run as administrator |
| FFmpeg zip (S1) | Downloading the BtbN n8.1 shared build yourself is fine once the user agrees to the location |
| Workspace location | Must be short and ASCII-only (see S1 below). Propose `C:\jasna-dev` and confirm |
| Model weights (S6) | They come from an upstream release package the user has. Ask where the files are and copy them; do not search the web for weights |
| Whether the output video is restored correctly | The guide's checks end at frame counts and exit codes. Give the user the output path and leave the viewing to them |
| GUI check (`python -m jasna` with no arguments) | Needs eyes on a window |
| Anything destructive in an update | `git reset --hard`, deleting `.venv`, renaming model files (see "Updating from the previous base") |

## Workflow

Paths below: `<skill>` is this skill's folder, `<ws>` the workspace, `<jasna>`
the checkout (`<ws>\jasna`). When the skill is used straight from the
repository (`scripts\agent_skills\`), the repository root is `<jasna>` and its
parent is `<ws>`; the guide's blocks expect the checkout folder to be named
`jasna`.

### S1: prerequisites

```
powershell -NoProfile -ExecutionPolicy Bypass -File <skill>\scripts\preflight.ps1 -Workspace <ws>
```

It checks every Section 1 prerequisite without changing anything, prints
`[PASS]` / `[WARN]` / `[FAIL]` lines and then `VCVARS64=` and `CUDA_PATH=`.
Resolve every FAIL (with the user where the table above says
so), rerun until clean, then run the guide's own S1 acceptance block.

Read the WARN lines too. The guide's blocks write one location literally
(`vcvars64.bat` of the VS 2022 Build Tools in Section 5.2) and read the CUDA
Toolkit folder from `CUDA_PATH`. Where
preflight reports a different location, that one line of the block has to
change when you get there; list it under Deviations.

Two path rules cause failures that look unrelated, so settle them now: the
workspace path must be ASCII-only (Jasna refuses to start otherwise; a user
name with non-ASCII characters rules out anything under the profile), and
short (a deep path fails the VALI build with `error FTK1011`).

### S2, S3: clone and venv

Run the blocks; they skip what already exists. Do not delete an existing
`.venv` unless the user agrees: rebuilding costs a multi-GB download, and
most problems are repairable in place.

### S4: build packages, then the VALI wheel

Run the Section 5.1 block, then the Section 5.2 block with its output in a
log. The block clones the fork, checks out the pinned commit and builds only
when the wheel is not there yet.

Judge the build by the acceptance block (the wheel exists), not by the log.
The log's first part contains `Trying 'Ninja (...)' generator - failure`,
`error MSB8020` and `Configuring incomplete, errors occurred!`; that is
scikit-build probing generators and is expected.

Fallback, when `vcvars64.bat` is somewhere else or the block itself fails for
a reason that is not a missing prerequisite:

```
powershell -NoProfile -ExecutionPolicy Bypass -File <skill>\scripts\build_vali.ps1 -Workspace <ws> -Vcvars64 "<VCVARS64>" -CudaPath "<CUDA_PATH>" -Commit <commit from the guide>
```

It does the same build with the paths as parameters, keeps the full log in
`<ws>\_build_vali.log` and succeeds only if the wheel exists. Using it is a
deviation: report the error the guide's block gave.

### S5: install jasna

Run the Section 5.3 block as it is, with all of its flags. Expect a long
download. If resolution fails, the cause is a missing flag or a missing
wheel, and Troubleshooting maps each error text to its cause. Do not get the
install to pass by editing `pyproject.toml`, loosening a pin, installing
`python_vali` from PyPI or dropping the `nvidia` extra: each of those yields
an environment that installs and then fails at runtime.

Section 5.4 is optional since `0.13.1+modi`: it installs mmengine, which only
reading a BasicVSR++ checkpoint saved by the trainer needs. Skip it unless the
user asks for such a checkpoint, with one exception: when `check_setup.py`
(S7) reports `[FAIL] restoration model`, the default model file the user
placed is the 287 MB full file, which is such a checkpoint. Then run Section
5.4 and check again. Nothing is patched in the venv any more; if
the guide you are reading still applies a patch to mmengine there, it is the
guide of an older base, and the guide wins.

### S6: weights

Ask the user where the files are, copy them into `<jasna>\model_weights\`
and run the acceptance block. The guide's table marks which files are
required; the others only enable optional detection models.

### S7: check the whole setup

Run the Section 7.1 block (`scripts\check_setup.py`). Exit code 0 is the
acceptance. Every `[FAIL]` line names the guide section that fixes it: fix
exactly that, then run the checker again. `[WARN]` and `[INFO]` lines are for
the user (optional pieces that are absent, leftovers of an older base); pass
them on, and change something only if the user wants it. `--json` gives the
same results for parsing.

### S8: smoke run

Ask before the first run (15 to 60 minutes of engine compilation). Run the
Section 7.2 block in the background with a log, then the acceptance block
(the frame count). Look for `Using VALI NVDEC decoder` in the log: without
it, decoding fell back to PyAV and the VALI wheel deserves a second look.
Tell the user where the output file is.

Use `python -m jasna`, never the `jasna` console script (the guide explains
what the script skips).

## Updating from the previous base

When the machine already has a checkout and venv from an older base (the
version in `jasna\__init__.py` is older than the guide's), follow the guide's
update section (Section 9), read from the new guide. If the
guide at the raw URL still shows the version the machine already has, the new
base is not published yet: stop and say so. The section's order matters, and
several of its steps need the user's yes first:

- **Removed features come first.** Read the whole section before running
  anything. Where it lists features the new base no longer has (at
  `0.13.2+modi` that is Section 9.7, for a setup older than `0.13.0+modi`),
  show the user that list and ask whether they use any of it; if they do,
  stop: the guide tells them how to stay on the old tag.
- **Commands that now behave differently.** The section lists them (Section
  9.3 at `0.13.2+modi`). Pass the list on before the update, not after.
- **The guide's block decides how the code is updated.** When the block is a
  `git pull --ff-only` (from `0.13.1+modi` to `0.13.2+modi`), local work is
  not lost. When it is a `git reset --hard origin/modi` (an update across a
  base on which the history was rebuilt, as from `0.13.0+modi` or older), it
  discards local work. Before running that block, and before any `git fetch`,
  show the output of `git status --short` and
  `git log --oneline origin/modi..modi` and get a yes. (After a fetch the log
  would list the whole old history instead of the user's own commits. The
  block does not stop on its own when the status is not clean.)
- **The venv is updated in place** by rerunning the install block. The guide
  lists the cases that need a new venv; ask before deleting `.venv`.
- **Model files may need renaming.** Say which files the guide's block will
  rename before running it.
- **The user's own scripts may call removed options.** The guide links a
  table that maps old commands to new ones. Pass it on; do not edit the
  user's scripts unless asked.

Finish with S7 and S8. The checker also reports leftovers of the old base.

The body of the update section covers one starting base. Older starting
bases are in the parts at the end of the section (Sections 9.6 and 9.7 at
`0.13.2+modi`). If no part fits the setup, or the guide has no update section,
do not improvise an in-place upgrade: update the code the way the update section does, read the newest
entries of the guide's Appendix B for what changed, then (after a yes) create
a new venv and run S3 to S8. The model weights and the TensorRT engine caches
stay where they are.

### From `0.13.1+modi` to `0.13.2+modi`

This update is a light one: nothing is built again, and no feature or option
was removed. The code is updated with a fast-forward `git pull`. The steps and
commands are in Sections 9.1 to 9.5 of the guide; this part only lists what an
agent has to watch. The update section of `0.13.2+modi` was run on
Windows (2026-12-20), but not by following this skill.

**Ask these together before you start.**

- Is an LTX job interrupted? Progress saved by `0.13.1+modi` (the folder
  `.<output name>.jasna-resume` next to the output file) cannot be used after
  the update. The user decides whether to finish the job first or to drop it.
- Do they use LTX? If so, pass on the changes of Section 9.3, above all that
  the same command no longer gives the LTX output of the previous version.
- Was the native LTX block built in Section 6.5? (If nobody knows, the
  `ltx native block` line of `check_setup.py` tells after the update.)

**Do not:**

- use `git reset --hard`. `git pull --ff-only` stops when `modi` carries the
  user's own commits. Nothing has changed at that point: show the output and
  wait to be told how to bring the update in;
- create a new `.venv`, rebuild the VALI wheel, or delete the TensorRT
  engines in `model_weights\`;
- convert a converted kukkiri folder again, or update the RelayVSR and
  SwiftVR checkouts (this base does not need it);
- delete a `.jasna-resume` folder on your own;
- edit the user's scripts or presets.

**What is normal.**

- The install of Section 9.2 replaces jasna itself only, with no download. If
  torch or tensorrt start being replaced, suspect a missing flag or the wrong
  venv.
- After the update, the `jasna` line of `check_setup.py` shows `0.13.2+modi`.
  A setup that had the native block built prints `[WARN] ltx native block`.
  All that was added to the sources is the license notice, so the block keeps
  working. Running Section 6.5 again clears the warning; ask the user whether
  to do so.
- S8 should end within a minute without compiling engines (as seen on Linux;
  the engine names did not change). If a compilation starts, let it finish and
  put it in the report.
- `Saved progress no longer matches the input, settings or app version`
  appears when progress of `0.13.1+modi` is left. Tell the user and wait for
  their decision.

**The skill itself.** If the copy of this skill in the user's skills folder
differs from `scripts\agent_skills\` of the updated checkout (compare
`SKILL.md` and `scripts\`), ask whether to install it again. The skill of
`0.13.1+modi` is written on the assumption that the code update is always a
`git reset --hard`.

**Add to the report:** the commit before the update (note
`git rev-parse --short HEAD` before Section 9.1), the items of Section 9.3
you passed on, whether the native block was built again, and whether engines
were compiled.

### Updating from `0.13.0+modi`

Follow Section 9.6 of the guide. `modi` was rebuilt at `0.13.1+modi`, so the
code update is a `git reset --hard origin/modi`: get the yes described under
"The guide's block decides how the code is updated" above first. On top of
the part above, watch the following. The steps from `0.13.0+modi` were run by
hand on Windows (2026-12-14, as the update to `0.13.1+modi`), not through
this skill.

- If they use LTX, pass on the changes of Section 9.6 as well, above all that
  `--ltx-auto-split` is now on by default, which changes the result of a
  command that restored with LTX alone, and that `--ltx-previous-models` is
  gone.
- If they use RelayVSR, look at the commit of its checkout (Section 9.6 says
  from which commit on no update is needed). Update the RelayVSR checkout only
  after a yes.
- Do not remove mmengine. The guide shows how, but the user decides. If the
  default restoration model is the 287 MB full file, removing it stops every
  default run. The `[INFO] trainer checkpoints` line of `check_setup.py` only
  says whether mmengine is installed.
- Download (1.3 to 14.7 GB) and convert `kiyo-ltx-v1.2` only when asked.
- The install adds ruff besides replacing jasna itself.
- A setup that had the native block built has to run Section 6.5 again (the
  contents of the sources changed over this span).
- An LTX job that redraws its windows (`swiftvr-inline`, `swiftvr-distill`,
  `relayvsr`) prints one line that starts with
  `Note: --secondary-restoration ... redraws LTX windows`. It says that auto
  split was turned off for the job; it is not an error.
- "The commit before the update" in the report is what `modi-before-v0131`
  points to.

## Repairing an existing setup

Start with `scripts\check_setup.py` (S7), not with a reinstall. Fix only what
it reports as FAIL, in the section it names, and run it again. If the
checkout has no `check_setup.py`, it is from an older base: that is an
update, not a repair.

## Running the test suite

Only on request. On a machine whose console code page is not UTF-8 set
`PYTHONUTF8=1`, or tests that read subprocess output fail. A number of
failures are expected even on a correct setup; compare against the counts in
the guide's Appendix B instead of aiming for zero. If Appendix B has no
Windows counts for this base yet, report the counts together with the names
of the failing tests, so they can be compared with the Linux run.

## Final report

End with a short report the user can act on:

```
Result: READY | READY, clip run not done | BLOCKED at <step>
Workspace: <ws>    Jasna: <version>    Python: <x.y.z>
GPU / driver: <name> / <version>
VALI: fork commit <hash>, wheel <filename>
Steps: S1 <pass | skipped, already done | failed | not run> ... S8 <...>
check_setup.py: <n> failed, <n> warnings, <n> checks (quote every FAIL and WARN line)
Smoke run: <frames> frames, VALI decoder line <seen | not seen>, output <path> (viewing it is yours)
Waiting on you: <items the user still has to do, with the exact command or file>
Deviations from the guide: <none, or per block: what failed and what you changed>
```

List anything you did that the guide does not describe under Deviations, even
if it worked. The guide's author uses these reports to keep it accurate.
