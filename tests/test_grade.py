## WHY: Guard the colour-grade schema, filter strings, planner keywords and real renders
## WHAT: Offline tests over Output.grade, SetGrade, build_command, ffmpeg and RuleBasedPlanner
## RAISES: assertion failures identify a broken grade path
import shutil
import subprocess

import pytest

from editor.agent.planner import RuleBasedPlanner
from editor.edl import (
    Edl,
    Output,
    Patch,
    PatchError,
    SetGrade,
    SetOutput,
    apply_patch,
    validate_edl,
)
from editor.render import GRADES
from editor.render.ffmpeg import build_command
from editor.tools import ToolContext, run_tool

LOOKS = ("warm", "cool", "cinematic", "vintage", "bw", "vivid")


def test_six_grades_accepted_and_others_rejected(edl):
    assert set(GRADES) == set(LOOKS)
    for look in LOOKS:
        graded = apply_patch(edl, Patch(ops=[SetGrade(look=look)]))
        assert graded.output.grade == look
        assert validate_edl(graded) == []
    bad = edl.model_copy(update={"output": Output(grade="neon")})
    assert "unknown_grade" in {i.code for i in validate_edl(bad)}
    with pytest.raises(PatchError, match="unknown_grade"):
        apply_patch(edl, Patch(ops=[SetGrade(look="neon")]))


def test_set_grade_preserves_aspect(edl):
    aspect = apply_patch(edl, Patch(ops=[SetGrade(look="warm"), SetOutput(aspect="9:16")]))
    assert (aspect.output.aspect, aspect.output.grade) == ("9:16", "warm")
    again = apply_patch(aspect, Patch(ops=[SetOutput(aspect="1:1")]))
    assert (again.output.aspect, again.output.grade) == ("1:1", "warm")


def test_build_command_appends_grade_filter(edl, tmp_path):
    graded = apply_patch(edl, Patch(ops=[SetGrade(look="cinematic")]))
    cmd = build_command(graded, str(tmp_path / "out.mp4"))
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=1" in graph
    assert graph.endswith(f"[v]{GRADES['cinematic']}[vgraded]")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("look", LOOKS)
def test_real_ffmpeg_render_each_look(look, tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc=duration=1:size=160x90:rate=10", "-c:v", "libx264",
         "-preset", "ultrafast", str(src)],
        check=True, capture_output=True,
    )
    out = tmp_path / f"{look}.mp4"
    edl = Edl.model_validate({
        "sources": [{"id": "v1", "path": str(src), "duration_s": 1.0, "has_audio": False}],
        "clips": [{"id": "c1", "source_id": "v1", "start": 0.0, "end": 1.0}],
        "output": {"aspect": "16:9", "grade": look},
    })
    cmd = build_command(edl, str(out), preset="ultrafast", crf=28)
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert out.is_file() and out.stat().st_size > 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_grade_with_burned_captions_renders(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc=duration=1:size=160x90:rate=10", "-c:v", "libx264",
         "-preset", "ultrafast", str(src)],
        check=True, capture_output=True,
    )
    srt = tmp_path / "one.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,900\nhello\n", encoding="utf-8")
    out = tmp_path / "graded_captioned.mp4"
    edl = Edl.model_validate({
        "sources": [{"id": "v1", "path": str(src), "duration_s": 1.0, "has_audio": False}],
        "clips": [{"id": "c1", "source_id": "v1", "start": 0.0, "end": 1.0}],
        "output": {"aspect": "16:9", "grade": "cinematic"},
    })
    cmd = build_command(edl, str(out), srt_path=str(srt), preset="ultrafast", crf=28)
    assert "[vgraded]subtitles=" in cmd[cmd.index("-filter_complex") + 1]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-600:]
    assert out.is_file() and out.stat().st_size > 0


@pytest.mark.parametrize("intent,look", [
    ("make it cinematic", "cinematic"),
    ("warm tone please", "warm"),
    ("give it a cool look", "cool"),
    ("vintage style", "vintage"),
    ("black and white", "bw"),
    ("turn it b&w", "bw"),
    ("monochrome please", "bw"),
    ("make the colours vivid", "vivid"),
])
def test_rule_planner_grade_keywords(edl, intent, look):
    plan = RuleBasedPlanner().plan(intent, edl, {"v1": None})
    assert [c.params["look"] for c in plan.calls if c.name == "grade"] == [look]


def test_grade_tool_registers_and_emits_set_grade(edl):
    patch = run_tool("grade", {"look": "vintage"}, ToolContext(edl=edl, indexes={}))
    assert patch.ops == [SetGrade(look="vintage")]
