## WHY: CI kept failing after push on issues invisible in a dev venv (missing .[dev] deps, ffmpeg format drift)
## WHAT: Runs CI's exact checks locally (optionally in a fresh .[dev]-only venv) and installs a pre-push hook
## RAISES: exit code 1 when any check fails or hook installation fails
## CHANGE HERE: CI step commands (keep in sync with .github/workflows/ci.yml), hook path or pip options
"""Local pre-push checks matching .github/workflows/ci.yml.

    python tools/preflight.py                      # ruff + codemap + pytest in this interpreter
    python tools/preflight.py --clean-venv         # build temp venv with only .[dev], then check
    python tools/preflight.py --clean-venv --wheelhouse C:/wheels   # offline pip via wheel cache
    python tools/preflight.py --install-hooks      # git config core.hooksPath .githooks (per clone)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOKS_DIR = ".githooks"


def check_commands(python: str = sys.executable) -> list[list[str]]:
    """The exact CI check commands, in CI order."""
    return [
        [python, "-m", "ruff", "check", "."],
        [python, "tools/codemap.py", "--check"],
        [python, "-m", "pytest", "-q"],
    ]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["EDITOR_SKIP_DOTENV"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def run_step(cmd: list[str], *, cwd: Path = ROOT) -> int:
    shown = " ".join(cmd)
    print(f"\n=== {shown} ===", flush=True)
    done = subprocess.run(cmd, cwd=str(cwd), env=_env(), stdin=subprocess.DEVNULL, check=False)
    return done.returncode


def run_checks(python: str) -> int:
    for cmd in check_commands(python):
        rc = run_step(cmd)
        if rc != 0:
            print(f"\npreflight FAILED (exit {rc}): {cmd[1:]} — push blocked.", flush=True)
            return 1
    print("\npreflight PASSED: ruff, codemap and pytest all green.", flush=True)
    return 0


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run_clean_venv(wheelhouse: str | None = None, base_python: str = sys.executable) -> int:
    with tempfile.TemporaryDirectory(prefix="editor_preflight_venv_") as tmp:
        venv_dir = Path(tmp) / "venv"
        print(f"Creating clean .[dev]-only venv at {venv_dir}", flush=True)
        rc = run_step([base_python, "-m", "venv", str(venv_dir)])
        if rc != 0:
            return rc
        vpy = str(_venv_python(venv_dir))
        pip_cmd = [vpy, "-m", "pip", "install"]
        if wheelhouse:
            pip_cmd += ["--no-index", "--find-links", wheelhouse]
        pip_cmd += ["-e", ".[dev]"]
        rc = run_step(pip_cmd)
        if rc != 0:
            print("clean venv dependency install failed.", flush=True)
            return rc
        return run_checks(vpy)


def install_hooks() -> int:
    hook = ROOT / HOOKS_DIR / "pre-push"
    if not hook.is_file():
        print(f"error: missing hook file {hook}", file=sys.stderr)
        return 1
    if os.name != "nt":
        hook.chmod(0o755)
    rc = subprocess.run(
        ["git", "config", "core.hooksPath", HOOKS_DIR], cwd=str(ROOT), check=False
    ).returncode
    if rc != 0:
        return rc
    # Remember which interpreter has ruff/pytest installed (local .git/config only).
    rc = subprocess.run(
        ["git", "config", "hooks.preflightpython", str(Path(sys.executable).resolve())],
        cwd=str(ROOT),
        check=False,
    ).returncode
    if rc != 0:
        return rc
    print(
        f"Installed pre-push hook: core.hooksPath={HOOKS_DIR}, "
        f"hooks.preflightpython={Path(sys.executable).resolve()}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--clean-venv",
        action="store_true",
        help="also verify in a fresh temporary venv with only .[dev] installed (like CI)",
    )
    parser.add_argument(
        "--wheelhouse",
        help="local wheel directory for offline pip install with --clean-venv (--no-index)",
    )
    parser.add_argument(
        "--install-hooks",
        action="store_true",
        help="enable the tracked pre-push hook for this clone via git core.hooksPath",
    )
    parser.add_argument(
        "--python",
        dest="base_python",
        default=sys.executable,
        help="base Python executable for --clean-venv (default: current interpreter; "
        "pick one matching your wheelhouse/CI Python version for offline installs)",
    )
    args = parser.parse_args(argv)

    if args.install_hooks:
        rc = install_hooks()
        if rc != 0 or not args.clean_venv:
            return rc

    if args.clean_venv or args.wheelhouse:
        return run_clean_venv(args.wheelhouse, args.base_python)
    return run_checks(sys.executable)


if __name__ == "__main__":
    raise SystemExit(main())
