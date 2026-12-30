## WHY: Prevent repeat "green locally, red on GitHub CI" failures after push
## WHAT: Guards against non-JSON ffprobe output and keeps preflight, hook and CI workflow in sync
## RAISES: assertion failures when someone reintroduces fragile probes or breaks preflight
## CHANGE HERE: CI workflow file, preflight check commands or hook path
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from tools import preflight

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "tests", "tools", "evals", "space")


def test_no_csv_ffprobe_format_literals_in_repo():
    """ffprobe CSV output changed format in ffmpeg 8; only JSON is allowed."""
    offenders: list[str] = []
    for folder in SCAN_DIRS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            if path.resolve() == Path(__file__).resolve():
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not (isinstance(node, (ast.List, ast.Tuple))):
                    continue
                values = [
                    item.value for item in node.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                ]
                for i, value in enumerate(values):
                    if value.startswith(("csv=", "csv:")):
                        offenders.append(f"{path.relative_to(ROOT)}: {value!r}")
                    if value == "-of" and i + 1 < len(values) and values[i + 1] != "json":
                        offenders.append(f"{path.relative_to(ROOT)}: -of {values[i + 1]!r}")
    assert not offenders, (
        "ffprobe/ffmpeg commands must use `-of json` (not csv/compact text formats, "
        f"whose separators vary by ffmpeg version): {offenders}"
    )


def test_preflight_check_commands_match_ci_workflow():
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    cmds = preflight.check_commands("python")
    expected_snippets = (
        f"{cmds[0][2]} " + " ".join(cmds[0][3:]),
        " ".join(cmds[1][1:]),
        f"{cmds[2][2]} " + " ".join(cmds[2][3:]),
    )
    for snippet in expected_snippets:
        assert snippet in ci_text, f"CI workflow does not run preflight step {snippet!r}"


def test_ci_workflow_has_manual_dispatch_and_ffmpeg_matrix():
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in ci_text
    assert "ubuntu-24.04" in ci_text and "ubuntu-latest" in ci_text


def test_preflight_runs_all_checks_in_order(monkeypatch):
    calls = []
    monkeypatch.setattr(preflight, "run_step", lambda cmd: calls.append(cmd) or 0)
    assert preflight.main([]) == 0
    assert calls == preflight.check_commands(sys.executable)
    assert len(calls) == 3


def test_preflight_stops_on_first_failure(monkeypatch):
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        return 1 if len(calls) == 2 else 0

    monkeypatch.setattr(preflight, "run_step", fake_run)
    assert preflight.main([]) == 1
    assert len(calls) == 2  # third check never runs after codemap failure


def test_run_step_sets_offline_env_and_no_stdin(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    assert preflight.run_step(["python", "-c", "pass"]) == 0
    assert seen["env"]["EDITOR_SKIP_DOTENV"] == "1"
    assert seen["env"]["HF_HUB_OFFLINE"] == "1"
    assert seen["stdin"] == preflight.subprocess.DEVNULL


def test_install_hooks_sets_local_git_config(monkeypatch):
    git_calls = []

    def fake_git(cmd, **kwargs):
        git_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(preflight.subprocess, "run", fake_git)
    monkeypatch.setattr(
        preflight, "run_step", lambda cmd: (_ for _ in ()).throw(AssertionError("should not run checks"))
    )
    assert preflight.main(["--install-hooks"]) == 0
    assert ["git", "config", "core.hooksPath", ".githooks"] in git_calls
    assert any(call[:3] == ["git", "config", "hooks.preflightpython"] for call in git_calls)


def test_clean_venv_uses_selected_base_python(monkeypatch):
    calls = []
    monkeypatch.setattr(preflight, "run_step", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setattr(preflight, "run_checks", lambda python: 0)
    assert preflight.run_clean_venv(wheelhouse="/wheels", base_python="/py313/python") == 0
    assert calls[0][0] == "/py313/python"
    assert calls[1][:4] == [calls[1][0], "-m", "pip", "install"]
    assert "--no-index" in calls[1] and "/wheels" in calls[1]


def test_pre_push_hook_script_invokes_preflight():
    hook = ROOT / ".githooks" / "pre-push"
    assert hook.is_file()
    text = hook.read_text(encoding="utf-8")
    assert "tools/preflight.py" in text
    assert "hooks.preflightpython" in text
