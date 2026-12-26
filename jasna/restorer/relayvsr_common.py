# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: import-light helpers for RelayVSR (``--upscale relayvsr``, ``--secondary-restoration relayvsr``).

Path resolution and the checkpoint pairs. Free of torch, so the argument checks of
``jasna.cli_modi`` run before anything heavy is imported.

RelayVSR (streaming video super-resolution: sparse Wan keyframes and a small conditional
decoder) is not bundled: the user supplies a checkout of the fork ``sh202603/RelayVSR`` (branch
``windows-support``, which adds ``build_stream()`` and the 2x checkpoints), its ``uv sync`` venv
and the checkpoints, and points jasna at them with ``--relayvsr-repo``.
"""
from __future__ import annotations

import os
from pathlib import Path

RELAYVSR_FORK_URL = "https://github.com/sh202603/RelayVSR"

_SESSION_REL = Path("refvsr_inference") / "runtime" / "session.py"
_CLI_REL = Path("refvsr_inference") / "cli.py"

FAST_MODES = ("auto", "on", "off")
"""``--relayvsr-fast``: ``auto`` (the default) uses RelayVSR's ``--fast`` options where the
checkout has them."""

# The factor belongs to the checkpoints: each one has its own pair, and a mixed pair does not load.
_CHECKPOINTS = {
    4: ("wan.safetensors", "flash.safetensors", "kopper/RelayVSR"),
    2: ("wan_x2.safetensors", "flash_x2.safetensors", "lightx2v/RelayVSR_X2"),
}


def default_relayvsr_python(repo: Path) -> Path:
    """The interpreter ``uv sync`` creates inside the checkout."""
    if os.name == "nt":
        return Path(repo) / ".venv" / "Scripts" / "python.exe"
    return Path(repo) / ".venv" / "bin" / "python"


def default_relayvsr_weights_dir(repo: Path) -> Path:
    """Where the RelayVSR README's ``hf download --local-dir weights`` lands."""
    return Path(repo) / "weights"


def check_build_stream_api(repo: Path) -> None:
    """Fail fast if the checkout has no ``build_stream()``: the worker embeds RelayVSR through
    it, and upstream only has the command line."""
    session = Path(repo) / _SESSION_REL
    if not session.is_file() or "def build_stream" not in session.read_text(encoding="utf-8", errors="ignore"):
        raise RuntimeError(
            f"RelayVSR checkout at {repo} has no refvsr_inference.runtime.session.build_stream(). jasna "
            f"needs the fork {RELAYVSR_FORK_URL} (branch windows-support) at a revision that includes it."
        )


def supports_wan_offload(repo: Path) -> bool:
    """Whether ``build_stream()`` of the checkout takes ``wan_offload`` (weight streaming, in
    ``windows-support`` since ``d21ecae``)."""
    session = Path(repo) / _SESSION_REL
    return session.is_file() and "wan_offload" in session.read_text(encoding="utf-8", errors="ignore")


def require_wan_offload(repo: Path) -> None:
    """``--relayvsr-wan-offload on`` with a checkout from before the option."""
    if not supports_wan_offload(repo):
        raise RuntimeError(
            f"--relayvsr-wan-offload on needs a RelayVSR checkout with weight streaming, which {repo} "
            f"does not have. Update it to the current windows-support branch of {RELAYVSR_FORK_URL}."
        )


def supports_fast(repo: Path) -> bool:
    """Whether the checkout has the options of RelayVSR's ``--fast`` (INT8 inference, shared
    attention windows and history reuse, in ``windows-support`` since ``a2e5896``): the worker
    reads them from ``refvsr_inference.cli.FAST``."""
    cli = Path(repo) / _CLI_REL
    return cli.is_file() and "\nFAST = {" in cli.read_text(encoding="utf-8", errors="ignore")


def require_fast(repo: Path) -> None:
    """``--relayvsr-fast on`` with a checkout from before the options."""
    if not supports_fast(repo):
        raise RuntimeError(
            f"--relayvsr-fast on needs a RelayVSR checkout with the --fast options, which {repo} does "
            f"not have. Update it to the current windows-support branch of {RELAYVSR_FORK_URL}."
        )


def fast_in_use(mode: str, repo: str | Path) -> bool:
    """``--relayvsr-fast`` resolved against the checkout: whether the worker is asked for
    RelayVSR's ``--fast`` options. ``auto`` is off with a checkout from before them, ``on`` is
    an error there."""
    if mode == "off" or (mode == "auto" and not str(repo or "").strip()):
        return False  # no checkout is named in a job without RelayVSR
    path = Path(str(repo)).expanduser()
    if mode == "on":
        require_fast(path)
        return True
    return supports_fast(path)


def relayvsr_checkpoints(weights_dir: Path, scale: int) -> tuple[Path, Path]:
    """``(wan, flash)`` of the ``scale``x pair in ``weights_dir``."""
    wan_name, flash_name, source = _CHECKPOINTS[int(scale)]
    wan, flash = Path(weights_dir) / wan_name, Path(weights_dir) / flash_name
    missing = [path.name for path in (wan, flash) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"RelayVSR {scale}x checkpoint not found in {weights_dir}: {', '.join(missing)} (download the "
            f"pair with 'uvx hf download {source} {wan_name} {flash_name} --local-dir <dir>')"
        )
    return wan, flash


def resolve_relayvsr_paths(
    repo: str, python: str, weights_dir: str, *, option: str = "--upscale relayvsr"
) -> tuple[Path, Path, Path]:
    """Validate the ``--relayvsr-*`` inputs; return ``(repo, python, weights_dir)``. Which pair
    of checkpoints a video needs is only known from its size, so the pairs are checked per video."""
    if not str(repo or "").strip():
        raise ValueError(f"--relayvsr-repo is required for {option}")
    repo_path = Path(str(repo)).expanduser()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"--relayvsr-repo not found: {repo_path}")
    check_build_stream_api(repo_path)

    py_arg = str(python or "").strip()
    py = Path(py_arg).expanduser() if py_arg else default_relayvsr_python(repo_path)
    if not py.exists():
        raise FileNotFoundError(
            f"RelayVSR Python not found: {py}. Create the venv with 'uv sync --locked --extra cu128' in "
            "the checkout or pass --relayvsr-python."
        )

    weights_arg = str(weights_dir or "").strip()
    weights = Path(weights_arg).expanduser() if weights_arg else default_relayvsr_weights_dir(repo_path)
    if not weights.is_dir():
        raise FileNotFoundError(f"--relayvsr-weights-dir not found: {weights}")
    return repo_path, py, weights
