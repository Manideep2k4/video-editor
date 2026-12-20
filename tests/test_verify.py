## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Every verify rule and the repair/keep-first-result loop
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.agent import RuleBasedPlanner, run_agent
from editor.agent.planner import Plan, ToolCall
from editor.agent.verify import Finding, check_edit, feedback
from editor.edl import apply_patch
from editor.edl.patch import DeleteRange, SetClipCrops, SetOutput
from editor.edl.schema import Crop
from editor.index.schema import Face


def codes(findings, severity=None):
    return [f.code for f in findings if severity in (None, f.severity)]


class Scripted:
    """A planner that returns a different plan on each call, like an LLM that fixes itself."""

    name = "scripted"

    def __init__(self, *plans):
        self.plans, self.prompts = list(plans), []

    def plan(self, intent, edl, indexes):
        self.prompts.append(intent)
        return self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]


def test_clean_edit_has_no_findings(edl, index):
    assert check_edit("cut the silences", edl, edl, index and {"v1": index}) == []


def test_missing_captions_and_aspect_are_errors(edl, index):
    found = check_edit("make a reel with captions", edl, edl, {"v1": index})
    assert {"missing_captions", "missing_aspect"} <= set(codes(found, "error"))


def test_over_removal_only_when_not_asked(edl, index):
    gutted = apply_patch(edl, __import__("editor.edl", fromlist=["Patch"]).Patch(
        ops=[DeleteRange(source_id="v1", start=1.0, end=edl.duration_s - 0.5)]))
    assert "over_removal" in codes(check_edit("tidy it up", edl, gutted, {"v1": index}), "error")
    assert "over_removal" not in codes(check_edit("make a 5 second reel", edl, gutted, {"v1": index}))


def test_clipped_word_is_a_warning(edl, index):
    w = index.words[2]
    mid = (w.s + w.e) / 2
    from editor.edl import Patch

    cut = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=mid, end=mid + 1.0)]))
    found = check_edit("cut something", edl, cut, {"v1": index})
    assert "clipped_word" in codes(found, "warn")
    assert not codes(found, "error")


def test_face_out_of_frame_warns(edl, index):
    from editor.edl import Patch

    index.faces = [Face(t=0.5 * i, cx=0.9, cy=0.5, size=0.2) for i in range(6)]
    off = apply_patch(
        edl,
        Patch(ops=[SetOutput(aspect="9:16"), SetClipCrops(crops=[Crop(x=0.0, y=0.0, w=0.3, h=1.0)] + [None] * (len(edl.clips) - 1))]),
    )
    assert "face_out_of_frame" in codes(check_edit("make it vertical", edl, off, {"v1": index}), "warn")


def test_feedback_includes_errors_and_the_top_three_warnings():
    findings = [Finding(severity="error", code="e", message="no captions")]
    findings += [
        Finding(severity="warn", code=f"w{i}", message=f"warning {i}") for i in range(4)
    ]
    text = feedback(findings)
    assert "no captions" in text
    assert "warning 0" in text and "warning 2" in text
    assert "warning 3" not in text


def test_loop_repairs_a_plan_that_missed_a_part(edl, index):
    first = Plan(calls=[ToolCall(name="cut_silence")])
    second = Plan(calls=[ToolCall(name="cut_silence"), ToolCall(name="add_captions")])
    planner = Scripted(first, second)
    result = run_agent("cut dead air and add captions", edl, {"v1": index}, planner)
    assert result.repaired and result.edl.captions
    assert not codes(result.findings, "error")
    assert "missing_captions" in planner.prompts[1] or "captions were asked for" in planner.prompts[1]


def test_loop_keeps_first_result_when_retry_is_no_better(edl, index):
    bad = Plan(calls=[ToolCall(name="cut_silence")])
    planner = Scripted(bad, bad)
    result = run_agent("cut dead air and add captions", edl, {"v1": index}, planner)
    assert not result.repaired
    assert "missing_captions" in codes(result.findings, "error")


def test_rule_planner_cannot_loop_forever(edl, index):
    result = run_agent("add captions", edl, {"v1": index}, RuleBasedPlanner(), max_repairs=3)
    assert not result.findings or not result.repaired


def test_planner_crash_during_repair_keeps_first_result(edl, index):
    class Flaky(Scripted):
        def plan(self, intent, edl, indexes):
            if len(self.prompts) >= 1:
                raise RuntimeError("model down")
            return super().plan(intent, edl, indexes)

    planner = Flaky(Plan(calls=[ToolCall(name="cut_silence")]))
    result = run_agent("cut dead air and add captions", edl, {"v1": index}, planner)
    assert result.steps and not result.repaired