## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: JSON extraction, retries, fallback and end-to-end LLM plan
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import json

import pytest

from editor.agent import (
    FallbackPlanner,
    LLMPlanner,
    PlannerError,
    RuleBasedPlanner,
    make_planner,
    run_agent,
)
from editor.llm import LLMError


class FakeChat:
    name = "fake/model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def chat(self, messages, *, json_mode=True):
        self.sent.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def calls(*names):
    return {"calls": [{"name": n, "params": {}} for n in names], "clarification": None}


def plan(chat, intent, edl, index, **kw):
    return LLMPlanner(chat, **kw).plan(intent, edl, {"v1": index})


def test_valid_reply_becomes_a_plan(edl, index):
    chat = FakeChat(
        {
            "calls": [
                {"name": "cut_silence", "params": {"min_gap_s": 1.0}},
                {"name": "set_aspect", "params": {"aspect": "9:16"}},
            ],
            "clarification": None,
        }
    )
    p = plan(chat, "tighten it and make a reel", edl, index)
    assert [c.name for c in p.calls] == ["cut_silence", "set_aspect"]
    assert p.calls[0].params == {"min_gap_s": 1.0}
    assert p.source == "llm:fake/model"


def test_prompt_contains_tools_and_video_facts(edl, index):
    chat = FakeChat(calls())
    plan(chat, "make it pop", edl, index)
    system, user = chat.sent[0][0]["content"], chat.sent[0][1]["content"]
    for tool in ("cut_silence", "remove_fillers", "add_captions", "set_aspect"):
        assert tool in system
    facts = json.loads(user)
    assert facts["request"] == "make it pop"
    assert facts["media"][0]["has_transcript"] is True
    assert facts["media"][0]["silences"] == 2
    assert facts["video"]["aspect"] == "16:9"


def test_missing_transcript_is_visible_to_the_model(edl, index):
    index.words = []
    chat = FakeChat(calls())
    plan(chat, "add captions", edl, index)
    assert json.loads(chat.sent[0][1]["content"])["media"][0]["has_transcript"] is False


def test_prompt_does_not_let_missing_highlights_cancel_the_other_tools(edl, index):
    index.highlights = []
    chat = FakeChat(
        {
            "calls": [
                {"name": "cut_silence", "params": {}},
                {"name": "add_captions", "params": {}},
                {"name": "set_aspect", "params": {"aspect": "9:16"}},
            ]
        }
    )
    plan(chat, "cut the dead air, add captions and make it a reel", edl, index)
    system = chat.sent[0][0]["content"]
    assert "skip suggest_reel and summarize, but still call every other tool" in system
    assert "does NOT need highlight data" in system
    assert "Never refuse the whole edit" in system


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"calls": [{"name": "cut_silence"}], "clarification": null}\n```',
        'Sure! Here is the plan: {"calls": [{"name": "cut_silence"}]} Hope that helps.',
    ],
)
def test_json_is_extracted_from_messy_replies(edl, index, reply):
    assert [c.name for c in plan(FakeChat(reply), "x", edl, index).calls] == ["cut_silence"]


def test_clarification_is_returned_without_calls(edl, index):
    chat = FakeChat({"calls": [], "clarification": "How long should the video be?"})
    p = plan(chat, "make it shorter", edl, index)
    assert p.calls == [] and p.clarification == "How long should the video be?"


def test_unknown_tool_gets_one_retry_with_the_error_fed_back(edl, index):
    chat = FakeChat(calls("make_it_pop"), calls("cut_silence"))
    p = plan(chat, "x", edl, index)
    assert [c.name for c in p.calls] == ["cut_silence"]
    assert len(chat.sent) == 2
    feedback = chat.sent[1][-1]["content"]
    assert "unknown tool 'make_it_pop'" in feedback
    assert chat.sent[1][-2]["role"] == "assistant"


def test_bad_params_are_caught_before_any_tool_runs(edl, index):
    bad = {"calls": [{"name": "set_aspect", "params": {"aspect": "4:3"}}]}
    chat = FakeChat(bad, calls("cut_silence"))
    plan(chat, "x", edl, index)
    assert "bad params" in chat.sent[1][-1]["content"]


def test_two_bad_replies_raise(edl, index):
    chat = FakeChat("not json at all", "still not json")
    with pytest.raises(PlannerError, match="no valid plan after 2 attempts"):
        plan(chat, "x", edl, index)


def test_retries_can_be_disabled(edl, index):
    chat = FakeChat("nope")
    with pytest.raises(PlannerError):
        plan(chat, "x", edl, index, max_retries=0)
    assert len(chat.sent) == 1


def test_call_limit(edl, index):
    chat = FakeChat(calls(*["cut_silence"] * 7), calls("cut_silence"))
    p = plan(chat, "x", edl, index, max_calls=6)
    assert len(p.calls) == 1
    assert "too many calls" in chat.sent[1][-1]["content"]


@pytest.mark.parametrize("reply", ["[]", '{"calls": "cut_silence"}', '{"calls": [{"params": {}}]}'])
def test_wrong_shapes_are_rejected(edl, index, reply):
    with pytest.raises(PlannerError):
        plan(FakeChat(reply), "x", edl, index, max_retries=0)


# ---- fallback --------------------------------------------------------------


def fallback(chat):
    return FallbackPlanner(LLMPlanner(chat), RuleBasedPlanner())


def test_llm_success_is_passed_through(edl, index):
    p = fallback(FakeChat(calls("cut_silence"))).plan("x", edl, {"v1": index})
    assert p.source == "llm:fake/model"


def test_rate_limit_falls_back_to_keyword_rules(edl, index):
    chat = FakeChat(LLMError("fake/model: rate limited after 3 attempts"))
    p = fallback(chat).plan("cut the silences", edl, {"v1": index})
    assert [c.name for c in p.calls] == ["cut_silence"]
    assert p.source.startswith("rules (fallback:") and "rate limited" in p.source


def test_unusable_llm_output_falls_back(edl, index):
    p = fallback(FakeChat("junk", "junk")).plan("add captions", edl, {"v1": index})
    assert [c.name for c in p.calls] == ["add_captions"]


def test_empty_llm_plan_without_a_question_falls_back(edl, index):
    p = fallback(FakeChat(calls())).plan("cut the silences", edl, {"v1": index})
    assert [c.name for c in p.calls] == ["cut_silence"]


def test_a_clarifying_question_is_not_overridden(edl, index):
    chat = FakeChat({"calls": [], "clarification": "Which part?"})
    p = fallback(chat).plan("cut the silences", edl, {"v1": index})
    assert p.clarification == "Which part?" and p.calls == []


# ---- through the agent loop ------------------------------------------------


def test_agent_runs_an_llm_plan_end_to_end(edl, index):
    chat = FakeChat(
        {
            "calls": [
                {"name": "cut_silence", "params": {}},
                {"name": "add_captions", "params": {"max_words": 4}},
                {"name": "set_aspect", "params": {"aspect": "9:16"}},
            ]
        }
    )
    result = run_agent("make a vertical video", edl, {"v1": index}, LLMPlanner(chat))
    assert [s.status for s in result.steps] == ["applied"] * 3
    assert result.edl.output.aspect == "9:16"
    assert result.planner == "llm:fake/model"


def test_agent_surfaces_the_llm_clarification(edl, index):
    chat = FakeChat({"calls": [], "clarification": "How long should it be?"})
    result = run_agent("shorter", edl, {"v1": index}, LLMPlanner(chat))
    assert result.clarification == "How long should it be?"
    assert result.edl == edl


# ---- factory ---------------------------------------------------------------


def test_factory_defaults_to_rules_and_builds_an_llm_planner_when_configured():
    assert make_planner({}).name == "rules"
    p = make_planner({"EDITOR_LLM_PROVIDER": "ollama"})
    assert p.name.startswith("llm:ollama/") and p.name.endswith("+rules")
