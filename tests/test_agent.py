## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Tool order, clarification, no-op steps and preview-driven repair
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.agent import RuleBasedPlanner, run_agent
from editor.agent.planner import Plan, ToolCall
from editor.agent.verify import Finding
from editor.preview import PreviewResult


def test_agent_applies_planned_tools_in_order(edl, index):
    result = run_agent(
        "cut the dead air, remove fillers, add captions and make it a reel",
        edl,
        {"v1": index},
        RuleBasedPlanner(),
    )
    assert [s.tool for s in result.steps] == [
        "cut_silence",
        "remove_fillers",
        "add_captions",
        "set_aspect",
    ]
    assert all(s.status == "applied" for s in result.steps)
    assert result.edl.output.aspect == "9:16"
    assert result.edl.captions
    assert result.edl.duration_s < edl.duration_s
    assert result.edl.version == edl.version + 4  # one version per applied patch


def test_agent_asks_when_it_cannot_map_the_intent(edl, index):
    result = run_agent("make it pop", edl, {"v1": index}, RuleBasedPlanner())
    assert result.steps == []
    assert result.clarification
    assert result.edl == edl


def test_tool_with_nothing_to_do_is_a_no_change_step(edl, index):
    index.silences = []
    result = run_agent("cut the silences", edl, {"v1": index}, RuleBasedPlanner())
    assert [s.status for s in result.steps] == ["no_change"]
    assert result.edl.version == edl.version


class Scripted:
    name = "scripted"

    def __init__(self, *plans):
        self.plans = list(plans)

    def plan(self, intent, edl, indexes):
        return self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]


def test_preview_finding_can_drive_a_repair(edl, index, monkeypatch):
    renders = []
    preview_findings = iter(
        [[Finding(severity="warn", code="frozen_preview", message="frozen")], []]
    )

    def fake_render(preview_edl, path, **kwargs):
        renders.append(path)
        return PreviewResult(
            path=str(path), duration_s=preview_edl.duration_s,
            width=180, height=102, has_audio=True,
        )

    monkeypatch.setattr("editor.agent.loop.render_preview", fake_render)
    monkeypatch.setattr(
        "editor.agent.loop.preview_findings",
        lambda *args, **kwargs: next(preview_findings),
    )
    first = Plan(calls=[ToolCall(name="cut_silence")])
    second = Plan(calls=[ToolCall(name="cut_silence"), ToolCall(name="add_captions")])
    result = run_agent(
        "cut dead air and add captions", edl, {"v1": index}, Scripted(first, second),
        verify_preview=True,
    )
    assert result.repaired
    assert len(renders) == 2
    assert result.preview is not None
    assert all(f.severity != "error" for f in result.findings)


def test_preview_failure_is_only_a_warning(edl, index, monkeypatch):
    index.silences = []

    def broken(*args, **kwargs):
        raise RuntimeError("ffmpeg missing")

    monkeypatch.setattr("editor.agent.loop.render_preview", broken)
    result = run_agent(
        "cut the silences", edl, {"v1": index}, RuleBasedPlanner(), verify_preview=True
    )
    assert result.edl == edl
    assert "preview_render_failed" in [f.code for f in result.findings]
    assert all(f.severity == "warn" for f in result.findings)
    assert result.preview is None
