## WHY: Lock down multilingual filler kinds, levels and backward compatibility
## WHAT: Offline tests for fillers.py lists, Filler.kind, remove_fillers levels and planner rules
## RAISES: assertion failures identify a broken filler rule
## CHANGE HERE: Add cases next to the matching filler behaviour
import json

import pytest

from editor.agent.llm_planner import _context
from editor.agent.planner import RuleBasedPlanner
from editor.edl import DeleteRange, apply_patch
from editor.index import MediaIndex, detect_fillers
from editor.index.fillers import HESITATIONS, MARKERS
from editor.index.pipeline import detect_fillers as pipeline_detect_fillers
from editor.index.schema import Filler, Word
from editor.tools import ToolContext, ToolError, run_tool


def _words(tokens, start=0.0, step=0.5, dur=0.3):
    return [Word(w=t, s=start + i * step, e=start + i * step + dur) for i, t in enumerate(tokens)]


def _tool_ctx(edl, fillers):
    idx = MediaIndex(source_id=edl.sources[0].id, duration_s=20.0, fillers=fillers)
    return ToolContext(edl=edl, indexes={idx.source_id: idx})


@pytest.mark.parametrize("token", HESITATIONS["te"])
def test_telugu_hesitations_detected(token):
    found = detect_fillers(_words([token, f"{token}"]))
    assert found and all(f.kind == "hesitation" for f in found)


@pytest.mark.parametrize(
    "token,expected_base",
    [
        ("उम", "उम"), ("उम्म", "उम्म"), ("अम्म", "अम्म"), ("हम्म", "हम्म"), ("हम्", "हम्"),
        ("ఉమ్", "ఉమ్"), ("ఉమ్మ్", "ఉమ్మ్"), ("హమ్", "హమ్"), ("హ్మ్", "హ్మ్"),
        ("um", "um"), ("uh", "uh"), ("umm", "umm"), ("uhh", "uhh"), ("erm", "erm"),
        ("er", "er"), ("ah", "ah"), ("hmm", "hmm"), ("hm", "hm"), ("mm", "mm"), ("mmm", "mmm"),
    ],
)
def test_listed_hesitations_have_hesitation_kind(token, expected_base):
    found = detect_fillers(_words([token]))
    assert len(found) == 1 and found[0].kind == "hesitation"


@pytest.mark.parametrize(
    "token",
    [
        "uuumm", "uummm", "uuhh", "uuuh", "errrm", "eerm", "errrr", "aah", "ahhh", "hmmm", "hhmm",
        "उम्म्म", "उउम्म", "अम्म्म", "हम्म्म", "ఉమ్మ్మ్", "ఉఉమ్", "హ్మ్మ్", "హమ్మ్",
    ],
)
def test_elongated_hesitations_detected(token):
    found = detect_fillers(_words([token]))
    assert len(found) == 1 and found[0].kind == "hesitation"


@pytest.mark.parametrize(
    "token",
    ["आ", "तो", "हूं", "आ।", "तो,", "हूं!", "ఆ", "తో", "हम", "a", "i", "hello", "नमस्ते", "నమస్కారం"],
)
def test_real_common_words_never_flagged(token):
    assert detect_fillers(_words([token, token])) == []


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_markers_detected_as_marker_kind(lang):
    for marker in MARKERS[lang]:
        found = detect_fillers(_words([marker]))
        assert len(found) == 1, marker
        assert found[0].kind == "marker"


def test_two_word_marker_across_adjacent_words_and_in_one_token():
    across = detect_fillers(_words(["Well", "you", "know", "that"]))
    assert [(f.type, f.kind, f.s, f.e) for f in across] == [
        ("you know", "marker", pytest.approx(0.5), pytest.approx(1.3))
    ]
    single = detect_fillers(_words(["You know,", "okay"]))
    assert [(f.type, f.kind) for f in single] == [("you know", "marker")]


def test_english_type_and_punctuation_behaviour_preserved():
    words = [Word(w="Um,", s=0, e=0.2), Word(w="hello", s=0.3, e=0.6), Word(w="UH", s=0.7, e=0.9)]
    for fn in (detect_fillers, pipeline_detect_fillers):
        found = fn(words)
        assert [(f.type, f.s, f.kind) for f in found] == [
            ("um", 0, "hesitation"), ("uh", 0.7, "hesitation")
        ]


def test_old_index_json_without_kind_loads_and_defaults_to_hesitation():
    raw = json.dumps({
        "source_id": "old1",
        "duration_s": 10.0,
        "fillers": [{"s": 1.0, "e": 1.3, "type": "um"}],
    })
    idx = MediaIndex.model_validate_json(raw)
    assert idx.fillers[0].kind == "hesitation"
    assert Filler(s=2.0, e=2.2, type="uh").kind == "hesitation"


def test_remove_fillers_levels_and_counts(edl):
    fillers = [
        Filler(s=1.0, e=1.2, type="um", kind="hesitation"),
        Filler(s=2.0, e=2.2, type="basically", kind="marker"),
        Filler(s=3.0, e=3.2, type="ఉమ్", kind="hesitation"),
        Filler(s=4.0, e=4.2, type="matlab", kind="marker"),
    ]
    default_patch = run_tool("remove_fillers", {}, _tool_ctx(edl, fillers))
    assert [(o.start, o.end) for o in default_patch.ops] == [(1.0, 1.2), (3.0, 3.2)]
    assert "2 hesitations, 0 markers" in default_patch.note

    hes_patch = run_tool("remove_fillers", {"level": "hesitations"}, _tool_ctx(edl, fillers))
    assert len(hes_patch.ops) == 2

    all_patch = run_tool("remove_fillers", {"level": "all"}, _tool_ctx(edl, fillers))
    assert [(o.start, o.end) for o in all_patch.ops] == [
        (1.0, 1.2), (2.0, 2.2), (3.0, 3.2), (4.0, 4.2)
    ]
    assert "2 hesitations, 2 markers" in all_patch.note

    after_default = apply_patch(edl, default_patch)
    assert after_default.duration_s == pytest.approx(20.0 - 0.4)
    after_all = apply_patch(edl, all_patch)
    assert after_all.duration_s == pytest.approx(20.0 - 0.8)


def test_remove_fillers_old_index_entries_removed_by_default(edl):
    patch = run_tool("remove_fillers", {}, _tool_ctx(edl, [Filler(s=1.0, e=1.3, type="um")]))
    assert len(patch.ops) == 1 and isinstance(patch.ops[0], DeleteRange)


def test_remove_fillers_rejects_unknown_level(edl):
    with pytest.raises(ToolError):
        run_tool("remove_fillers", {"level": "everything"}, _tool_ctx(edl, []))


@pytest.mark.parametrize("intent,expected", [
    ("remove fillers", "hesitations"),
    ("please remove fillers and add captions", "hesitations"),
    ("remove all filler words", "all"),
    ("remove all fillers", "all"),
    ("remove matlab/basically", "all"),
    ("remove matlab and basically", "all"),
    ("remove basically", "all"),
])
def test_rule_planner_filler_levels(edl, intent, expected):
    plan = RuleBasedPlanner().plan(intent, edl, {})
    calls = [c for c in plan.calls if c.name == "remove_fillers"]
    assert len(calls) == 1 and calls[0].params["level"] == expected


def test_index_summary_reports_each_filler_kind(edl):
    idx = MediaIndex(
        source_id="v1",
        duration_s=20.0,
        fillers=[
            Filler(s=1.0, e=1.2, type="um"),
            Filler(s=2.0, e=2.2, type="basically", kind="marker"),
        ],
    )
    facts = json.loads(_context("remove fillers", edl, {"v1": idx}))
    assert facts["media"][0]["fillers_by_kind"] == {"hesitation": 1, "marker": 1}


def test_agent_cli_and_index_cli_report_kind_counts(capsys, tmp_path, monkeypatch):
    from editor.agent.__main__ import main as agent_main

    monkeypatch.delenv("EDITOR_LLM_PROVIDER", raising=False)
    idx = MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=[Word(w="um", s=1.0, e=1.2)],
        fillers=[Filler(s=1.0, e=1.2, type="um"), Filler(s=2.0, e=2.3, type="matlab", kind="marker")],
    )
    p = tmp_path / "idx.json"
    p.write_text(idx.model_dump_json(), encoding="utf-8")
    assert agent_main(["remove fillers", "--index", str(p)]) == 0
    out = capsys.readouterr().out
    assert "index fillers: 1 hesitations, 1 markers" in out
    assert "1 hesitations, 0 markers" in out  # step note from level=hesitations

    import editor.index.__main__ as index_cli

    monkeypatch.setattr(index_cli, "build_index", lambda *a, **kw: idx)
    out_json = tmp_path / "out.index.json"
    assert index_cli.main(["v.mp4", "-o", str(out_json), "--no-cache"]) == 0
    assert "fillers: 1 hesitations, 1 markers" in capsys.readouterr().err
