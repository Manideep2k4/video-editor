## WHY: Lock down break-point fixes round 2 (items 1-7)
## WHAT: Over-removal guard, zero-speech captions warning, visible-length Indic rules,
##       caption wrap limits, typed AsrError + friendly CLI mapping, PatchError and no-op versions
## RAISES: assertion failures identify broken contracts
## CHANGE HERE: Add cases next to the item they protect
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest
from pydantic import BaseModel, ValidationError

from editor.agent import RuleBasedPlanner, run_agent
from editor.agent.__main__ import main as agent_main
from editor.agent.loop import _execute
from editor.agent.plan_items import apply_selected, plan_items
from editor.agent.planner import Plan, ToolCall
from editor.cli_errors import friendly_error_message, one_line
from editor.edl import (
    AddCaptions,
    Caption,
    DeleteRange,
    Patch,
    PatchError,
    SetGrade,
    SetOutput,
    Source,
    apply_patch,
    new_edl,
)
from editor.errors import AsrError
from editor.index import MediaIndex, Word
from editor.index.__main__ import main as index_main
from editor.index.asr_groq import GroqTranscriber
from editor.index.asr_indic import IndicTranscriber
from editor.index.pipeline import clean_words
from editor.index.schema import Span
from editor.render import to_srt
from editor.text import visible_len
from editor.tools import ToolContext, run_tool
from editor.tools.registry import _REGISTRY, tool


class _Scripted:
    name = "scripted"

    def __init__(self, *plans: Plan):
        self.plans = list(plans)

    def plan(self, intent, edl, indexes):
        return self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]


def _one_line_exit2(capsys) -> str:
    out, err = capsys.readouterr()
    assert "Traceback" not in err and "Traceback" not in out
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, f"expected exactly one stderr line, got: {lines}"
    assert lines[0].startswith("error: "), lines[0]
    return lines[0]


# ---------------------------------------------------------------- item 1

@pytest.fixture
def overcut_index():
    return MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=[Word(w="hello", s=0.2, e=0.5)],
        silences=[Span(s=1.0, e=16.0)],
    )


def _cut_plan() -> Plan:
    return Plan(calls=[ToolCall(name="cut_silence", params={})], source="scripted")


def test_over_removal_guard_skips_cut_restores_timeline_and_warns(edl, overcut_index):
    planner = _Scripted(_cut_plan())
    res = run_agent("tidy it up", edl, {"v1": overcut_index}, planner)
    assert res.steps[0].status == "skipped"
    assert res.steps[0].patch is not None  # kept so user can opt in
    assert res.edl == edl
    assert res.edl.duration_s == pytest.approx(20.0)
    assert not [f for f in res.findings if f.code == "over_removal"]

    ratio = 1.0 - apply_patch(edl, res.steps[0].patch).duration_s / edl.duration_s
    assert ratio > 0.5
    expected = (
        f"skipped 'cut_silence': it would remove {ratio:.0%} of the video "
        "(mostly non-speech). Re-run with --allow-large-cut to apply."
    )
    assert res.warnings == [expected]


def test_over_removal_guard_cli_stderr_exact_and_flag(edl, overcut_index, tmp_path, capsys, monkeypatch):
    idx_path = tmp_path / "overcut.index.json"
    idx_path.write_text(overcut_index.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("editor.agent.__main__.make_planner", lambda: _Scripted(_cut_plan()))
    monkeypatch.delenv("EDITOR_LLM_PROVIDER", raising=False)

    assert agent_main(["tidy it up", "--index", str(idx_path)]) == 0
    captured = capsys.readouterr()
    # 14.7s removed of 20s = 0.735 -> formatted with :.0%
    cut_dur = apply_patch(edl, _execute(_cut_plan(), edl, {"v1": overcut_index})[1][0].patch).duration_s
    pct = 1.0 - cut_dur / edl.duration_s
    expected_line = (
        f"warning: skipped 'cut_silence': it would remove {pct:.0%} of the video "
        "(mostly non-speech). Re-run with --allow-large-cut to apply."
    )
    assert expected_line in captured.err.splitlines()
    assert "-> skipped" in captured.out

    # Opt-in flag applies the large cut and emits no skip warning.
    assert agent_main(["tidy it up", "--index", str(idx_path), "--allow-large-cut"]) == 0
    captured2 = capsys.readouterr()
    assert "warning:" not in captured2.err
    assert "-> applied" in captured2.out
    assert f"{cut_dur:.1f}s" in captured2.out


def test_over_removal_guard_exempts_trim_intent(edl, overcut_index):
    res = run_agent("trim the pauses", edl, {"v1": overcut_index}, _Scripted(_cut_plan()))
    assert res.steps[0].status == "applied"
    assert res.warnings == []
    assert res.edl.duration_s < 8.0


def test_plan_items_marks_guarded_step_flagged_and_unselected(edl, overcut_index):
    res = run_agent("tidy it up", edl, {"v1": overcut_index}, _Scripted(_cut_plan()))
    steps = list(res.steps) + [
        res.steps[0].model_copy(update={
            "tool": "grade", "status": "applied",
            "patch": Patch(ops=[SetGrade(look="warm")]),
        })
    ]
    items = plan_items(edl, steps)
    assert len(items) == 2
    assert items[0].flagged is True and items[0].selected is False
    assert items[1].flagged is False and items[1].selected is True

    # Not applied by default subset; explicit opt-in by id still works.
    assert apply_selected(edl, items, {items[1].id}).duration_s == pytest.approx(20.0)
    assert apply_selected(edl, items, {items[0].id}).duration_s < 8.0


def test_space_default_checkboxes_exclude_flagged_items(monkeypatch, tmp_path):
    import types

    from test_space_limits import _import_space_app

    app = _import_space_app(monkeypatch)
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(app, "validate_upload", lambda v, i, k: (str(video), i.strip(), k.strip(), 5.0))
    monkeypatch.setattr(app, "_probe_size", lambda p: (320, 180))
    monkeypatch.setattr(app, "_make_transcriber", lambda langs: object())
    monkeypatch.setattr(app, "_make_planner", lambda key: object())

    def fake_build_index(source_id, path, transcriber, use_vad=False, jobs=1):
        return MediaIndex(source_id=source_id, duration_s=10.0, words=[], silences=[], has_audio=True)

    monkeypatch.setattr(app, "build_index", fake_build_index)
    skipped_step = types.SimpleNamespace(
        tool="cut_silence", params={}, status="skipped", note="",
        patch=Patch(ops=[DeleteRange(source_id="v1", start=1.0, end=9.0)]), flagged=False,
    )
    ok_step = types.SimpleNamespace(
        tool="grade", params={"look": "warm"}, status="applied", note="grade: warm",
        patch=Patch(ops=[SetGrade(look="warm")]),
    )
    fake_res = types.SimpleNamespace(planner="fake", clarification=None, steps=[skipped_step, ok_step])
    monkeypatch.setattr(app, "run_agent", lambda *a, **k: fake_res)

    state, steps_update, _msg, _ = app.analyse(str(video), "tidy up", "gsk_test", ["en"], "balanced")
    flagged = [it for it in state["items"] if it["flagged"]]
    normal = [it for it in state["items"] if not it["flagged"]]
    assert len(flagged) == 1 and len(normal) == 1
    assert flagged[0]["selected"] is False
    assert steps_update["value"] == [normal[0]["id"]]


# ---------------------------------------------------------------- item 2

def test_zero_speech_caption_warning_library_and_cli(tmp_path, capsys):
    idx = MediaIndex(
        source_id="v1", duration_s=20.0, words=[],
        silences=[Span(s=3.0, e=4.0)],
    )
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=20.0)])
    res = run_agent("add captions", edl, {"v1": idx}, RuleBasedPlanner())
    assert res.warnings == ["no speech found; captions not added"]
    assert res.edl.captions == []

    # No caption request -> no caption warning.
    res2 = run_agent("make it warm", edl, {"v1": idx}, RuleBasedPlanner())
    assert res2.warnings == []

    idx_path = tmp_path / "empty_words.index.json"
    idx_path.write_text(idx.model_dump_json(), encoding="utf-8")
    assert agent_main(["add captions", "--index", str(idx_path)]) == 0
    err = capsys.readouterr().err
    warn_lines = [ln for ln in err.splitlines() if ln.startswith("warning:")]
    assert warn_lines == ["warning: no speech found; captions not added"]


# ---------------------------------------------------------------- item 3

def test_clean_words_keeps_25cp_hindi_and_36cp_telugu_by_visible_length():
    hindi_25 = "सूचनाप्रौद्योगिकीविशेषज्ञ"
    telugu_36 = "తెలుగుభాషాపదాలువాక్యంచాలాపొడవైనశబ్దం"
    assert len(hindi_25) == 25 and visible_len(hindi_25) < 25
    assert len(telugu_36) == 36 and visible_len(telugu_36) < 36

    ws = [
        Word(w=hindi_25, s=0.0, e=0.5, lang="hi"),
        Word(w=telugu_36, s=0.6, e=1.1, lang="te"),
        # Joiner-heavy word: ZWJ (U+200D) must not count toward visible length either.
        Word(w="क्\u200dष" * 12, s=1.2, e=1.7, lang="hi"),
    ]
    kept = [w.w for w in clean_words(ws)]
    assert kept[0] == hindi_25 and kept[1] == telugu_36
    assert visible_len(kept[2]) <= 40


def test_clean_words_drops_over_40_visible_or_repeated_char_glitch():
    over_40 = ("abcdefghij" * 5)[:41]  # 41 visible chars, no long char run
    glitch = "x" * 40  # 40 visible chars but a character-repeat glitch
    exactly_40 = ("abcdefghij" * 4)  # 40 visible chars, clean
    kept = clean_words([
        Word(w=over_40, s=0.0, e=0.5),
        Word(w=glitch, s=0.6, e=1.1),
        Word(w=exactly_40, s=1.2, e=1.7),
        Word(w="नमस्ते", s=1.8, e=2.2),
    ])
    assert [w.w for w in kept] == [exactly_40, "नमस्ते"]


# ---------------------------------------------------------------- item 4

def _words_of_vis(text_word: str, n: int, start: float = 0.2, step: float = 0.5) -> list[Word]:
    assert visible_len(text_word) == len(text_word)  # ASCII helper for budget arithmetic
    return [Word(w=text_word, s=start + i * step, e=start + i * step + 0.35) for i in range(n)]


@pytest.mark.parametrize("aspect,budget", [("16:9", 32), ("9:16", 24)])
def test_add_captions_respects_word_and_visible_char_budgets(aspect, budget):
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=30.0)])
    if aspect != "16:9":
        edl = edl.model_copy(update={"output": edl.output.model_copy(update={"aspect": aspect})})

    # 10-char words: 16:9 fits 3 (32 vis), 9:16 fits 2 (21 vis).
    words = _words_of_vis("abcdefghij", 10)
    idx = MediaIndex(source_id="v1", duration_s=30.0, words=words)
    caps = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx})).ops[0].captions
    assert caps
    assert all(visible_len(c.text) <= budget for c in caps)
    assert all(len(c.text.split()) <= 6 for c in caps)
    joined_tokens = [tok for c in caps for tok in c.text.split()]
    assert joined_tokens == ["abcdefghij"] * 10

    # Short words respect the max_words=6 ceiling.
    short_words = [Word(w="a", s=0.2 + i * 0.3, e=0.2 + i * 0.3 + 0.25) for i in range(14)]
    idx2 = MediaIndex(source_id="v1", duration_s=30.0, words=short_words)
    caps2 = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx2})).ops[0].captions
    assert all(len(c.text.split()) <= 6 and visible_len(c.text) <= budget for c in caps2)

    # Explicit max_chars override is honoured too.
    caps3 = run_tool("add_captions", {"max_chars": 11}, ToolContext(edl=edl, indexes={"v1": idx})).ops[0].captions
    assert all(visible_len(c.text) <= 11 for c in caps3)


def _srt_text_blocks(srt: str) -> list[list[str]]:
    blocks = []
    for raw_block in srt.strip().split("\n\n"):
        lines = [ln for ln in raw_block.splitlines() if ln.strip()]
        blocks.append(lines[2:])  # drop index and timestamp line
    return blocks


def test_to_srt_wraps_at_most_2_lines_and_allows_single_overlong_word():
    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=30.0)])
    long_word = "अत्यधिकलंबाअक्षरसमूहशब्दावलीपरीक्षणपदयुक्ति"  # single word > 32 visible chars?
    if visible_len(long_word) <= 32:
        long_word = long_word + long_word
    assert visible_len(long_word) > 32
    caps = [
        Caption(source_id="v1", start=0.5, end=2.0, text="alpha beta gamma delta epsilon zeta eta theta iota"),
        Caption(source_id="v1", start=2.5, end=4.0, text=f"{long_word}"),
        Caption(source_id="v1", start=4.5, end=6.0, text=f"{long_word} short tail words here"),
    ]
    edl.captions = caps
    blocks = _srt_text_blocks(to_srt(edl))
    assert len(blocks) == 3
    # Multi-word text fits 2 lines within 32 visible chars and never splits a word.
    assert 1 <= len(blocks[0]) <= 2
    assert all(visible_len(ln) <= 32 for ln in blocks[0])
    assert " ".join(blocks[0]).split() == caps[0].text.split()
    # Single over-long word stays intact on its own line.
    assert blocks[1] == [long_word]
    # Over-long word in a longer caption is never broken mid-word.
    flat = " ".join(blocks[2]).split()
    assert flat == caps[2].text.split()
    assert all(visible_len(ln) <= 32 or len(ln.split()) == 1 for ln in blocks[2])

    # 9:16 budget is 24 visible chars.
    edl_916 = edl.model_copy(update={
        "output": edl.output.model_copy(update={"aspect": "9:16"}),
        "captions": [Caption(source_id="v1", start=0.5, end=2.0, text="one two three four five six seven eight nine ten")],
    })
    b916 = _srt_text_blocks(to_srt(edl_916))
    assert all(visible_len(ln) <= 24 for ln in b916[0])


TE_LONG_TOKENS = [
    "తెలుగుభాషాపదాలు", "వాక్యనిర్మాణం", "చాలాపొడవుగలపదం",
    "సుదీర్ఘశబ్దకోశం", "భాషాశాస్త్రపరిశోధన", "సమాచారసాంకేతికత",
    "తెలుగుభాషాపదాలువాక్యంచాలాపొడవైనశబ్దం",
]
HI_LONG_TOKENS = [
    "अत्यधिकलंबाशब्दावली", "हिन्दीभाषावाक्यनिर्माण", "सूचनाप्रौद्योगिकीविशेषज्ञ",
    "पुस्तकालयप्रबंधनप्रणाली", "पर्यावरणसंरक्षणकार्यक्रम", "विद्यालयशिक्षाशिक्षक",
    "अत्यधिकलंबाअक्षरसमूहशब्दावलीपरीक्षण",
]

# Before round 2, clean_words dropped tokens with len(w.w) > 24 code points. The words
# that survived and were joined into one caption by old add_captions were:
#   Telugu: the first 6 tokens (36-cp token dropped) -> exactly 95 code points.
#   Hindi: tokens 0,1,3,4,5 (25-cp and 35-cp tokens dropped) -> exactly 112 code points.
TE_OLD_CAPTION_95 = " ".join(TE_LONG_TOKENS[:6])
HI_OLD_CAPTION_112 = " ".join(HI_LONG_TOKENS[i] for i in (0, 1, 3, 4, 5))


def test_to_srt_on_exact_95cp_telugu_and_112cp_hindi_strings():
    assert len(TE_OLD_CAPTION_95) == 95
    assert len(HI_OLD_CAPTION_112) == 112

    # Direct to_srt on the raw unchunked strings: at most 2 lines, word boundaries only.
    # The 95-cp Telugu string (58 visible chars) fits 2 lines inside the 32 budget.
    te_edl = new_edl([Source(id="v1", path="v.mp4", duration_s=8.0)])
    te_edl.captions = [Caption(source_id="v1", start=0.2, end=2.0, text=TE_OLD_CAPTION_95)]
    te_lines = _srt_text_blocks(to_srt(te_edl))[0]
    assert 1 <= len(te_lines) <= 2
    assert all(visible_len(ln) <= 32 for ln in te_lines)
    assert " ".join(te_lines).split() == TE_OLD_CAPTION_95.split()

    hi_edl = te_edl.model_copy(update={
        "captions": [Caption(source_id="v1", start=0.2, end=2.0, text=HI_OLD_CAPTION_112)]
    })
    hi_lines = _srt_text_blocks(to_srt(hi_edl))[0]
    assert 1 <= len(hi_lines) <= 2
    assert " ".join(hi_lines).split() == HI_OLD_CAPTION_112.split()

    # Through the real pipeline (add_captions chunking + to_srt wrapping), those exact
    # 95-char Telugu and 112-char Hindi word streams yield SRT lines within the limit.
    for aspect, limit in (("16:9", 32), ("9:16", 24)):
        for text in (TE_OLD_CAPTION_95, HI_OLD_CAPTION_112):
            toks = text.split()
            words = [
                Word(w=tok, s=0.15 + i * 0.3, e=0.15 + i * 0.3 + 0.25)
                for i, tok in enumerate(toks)
            ]
            edl = new_edl([Source(id="v1", path="v.mp4", duration_s=8.0)])
            if aspect != "16:9":
                edl = edl.model_copy(update={"output": edl.output.model_copy(update={"aspect": aspect})})
            idx = MediaIndex(source_id="v1", duration_s=8.0, words=words)
            patch = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx}))
            blocks = _srt_text_blocks(to_srt(apply_patch(edl, patch)))
            for block in blocks:
                assert 1 <= len(block) <= 2
                for ln in block:
                    assert visible_len(ln) <= limit, f"{aspect}: {ln!r} exceeds {limit}"


@pytest.mark.parametrize(
    "lang,tokens",
    [("te", TE_LONG_TOKENS), ("hi", HI_LONG_TOKENS)],
)
@pytest.mark.parametrize("aspect,limit", [("16:9", 32), ("9:16", 24)])
def test_95_and_112_char_indic_fake_cases_produce_srt_within_limit(lang, tokens, aspect, limit):
    raw_words = [
        Word(w=tok, s=0.15 + i * 0.24, e=0.15 + i * 0.24 + 0.22, lang=lang)
        for i, tok in enumerate(tokens)
    ]
    cleaned = clean_words(raw_words)
    assert len(cleaned) == len(tokens)  # no Indic words lost by code-point count

    edl = new_edl([Source(id="v1", path="v.mp4", duration_s=8.0)])
    if aspect != "16:9":
        edl = edl.model_copy(update={"output": edl.output.model_copy(update={"aspect": aspect})})
    idx = MediaIndex(source_id="v1", duration_s=8.0, words=cleaned)
    patch = run_tool("add_captions", {}, ToolContext(edl=edl, indexes={"v1": idx}))
    edl_c = apply_patch(edl, patch)
    srt = to_srt(edl_c)
    assert srt.strip()
    for block in _srt_text_blocks(srt):
        assert 1 <= len(block) <= 2
        for ln in block:
            assert visible_len(ln) <= limit, f"line exceeds {limit} visible chars: {ln!r} ({visible_len(ln)})"
    # Every original token survives intact (no mid-word splits, no dropped words).
    for tok in tokens:
        assert tok in srt


# ---------------------------------------------------------------- item 5

def test_groq_no_key_asrerror_exact_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    with pytest.raises(AsrError) as exc_info:
        GroqTranscriber(None).transcribe("v.mp4")
    assert str(exc_info.value) == "Groq transcription needs GROQ_API_KEY: put it in .env"
    assert friendly_error_message(exc_info.value) == "Groq transcription needs GROQ_API_KEY: put it in .env"


def test_groq_429_after_retries_asrerror_exact_message_and_cli_exit2(tmp_path, capsys, monkeypatch):
    calls = {"n": 0}

    def fake_429(url, headers, body, timeout):
        calls["n"] += 1
        return (429, {"retry-after": "0"}, '{"error": {"message": "rate limit exceeded"}}')

    monkeypatch.setattr(GroqTranscriber, "_extract_audio", lambda self, p, out, s, e: Path(out).write_bytes(b"fLaC"))
    t = GroqTranscriber(api_key="k", transport=fake_429, max_attempts=3, sleep=lambda s: None, chunk_s=None)
    with pytest.raises(AsrError) as exc_info:
        t.transcribe("v.mp4")
    expected = "Groq rate limited; wait a few minutes and rerun; finished stages are cached"
    assert str(exc_info.value) == expected
    assert calls["n"] == 3
    assert friendly_error_message(exc_info.value) == expected
    assert isinstance(exc_info.value, RuntimeError)  # backward-compatible base class

    # Full index CLI path through build_index's worker thread -> error: ... exit 2, 1 line.
    monkeypatch.setattr("editor.index.pipeline.probe_duration", lambda p: 5.0)
    monkeypatch.setattr("editor.index.pipeline.detect_silences", lambda *a, **k: [])
    t2 = GroqTranscriber(api_key="k", transport=fake_429, max_attempts=2, sleep=lambda s: None, chunk_s=None)
    monkeypatch.setattr("editor.index.__main__._build_groq_transcriber", lambda args: (t2, None))
    rc = index_main(["clip.mp4", "--asr", "--engine", "groq", "--no-cache"])
    assert rc == 2
    assert _one_line_exit2(capsys) == f"error: {expected}"


def test_groq_no_key_cli_exit2_one_line(capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    monkeypatch.setattr("editor.index.pipeline.probe_duration", lambda p: 5.0)
    monkeypatch.setattr("editor.index.pipeline.detect_silences", lambda *a, **k: [])
    t = GroqTranscriber(api_key=None, chunk_s=None)
    monkeypatch.setattr("editor.index.__main__._build_groq_transcriber", lambda args: (t, None))
    rc = index_main(["clip.mp4", "--asr", "--engine", "groq", "--no-cache"])
    assert rc == 2
    assert _one_line_exit2(capsys) == "error: Groq transcription needs GROQ_API_KEY: put it in .env"


def test_indic_missing_venv_and_worker_failure_asrerror_and_cli(tmp_path, capsys, monkeypatch):
    np = pytest.importorskip("numpy")

    from editor.index import vad

    missing = str(tmp_path / "nope" / "python.exe")
    with pytest.raises(AsrError) as ei:
        IndicTranscriber("te", python=missing)
    assert "see README ASR engines" in str(ei.value)
    assert "\n" not in str(ei.value)
    assert "python -m venv .venv-indic" in str(ei.value)

    rc = index_main([
        "anything.mp4", "--asr", "--engine", "indic", "--language", "te",
        "--indic-python", missing, "--no-cache",
    ])
    assert rc == 2
    line = _one_line_exit2(capsys)
    assert "see README ASR engines" in line and "python -m venv .venv-indic" in line

    # Worker non-zero exit: one-line AsrError ending with the README pointer.
    monkeypatch.setattr(vad, "_decode_audio", lambda path, ffmpeg="ffmpeg": np.zeros(32000, dtype=np.float32))
    monkeypatch.setattr(vad, "detect_speech_spans", lambda path, **kw: [Span(s=0.0, e=2.0)])
    worker_cmd = [
        sys.executable, "-c",
        "import sys; sys.stderr.write('first line\\nTraceback inner\\nfinal boom detail\\n'); sys.exit(3)",
    ]
    with pytest.raises(AsrError) as ei2:
        IndicTranscriber("te", worker_cmd=worker_cmd).transcribe("v.mp4")
    msg = str(ei2.value)
    assert "\n" not in msg and "final boom detail" in msg
    assert msg.endswith("; see README ASR engines")
    assert "first line" not in msg

    # Friendly mapping collapses any stray newlines and index CLI exits 2 with `error: ...`.
    assert friendly_error_message(AsrError("a\nb")) == "a b"
    assert friendly_error_message(RuntimeError("internal")) is None
    boom = ei2.value
    monkeypatch.setattr("editor.index.__main__.build_index", lambda *a, **k: (_ for _ in ()).throw(boom))
    rc2 = index_main([
        "anything.mp4", "--asr", "--engine", "indic", "--language", "te",
        "--indic-python", sys.executable, "--no-cache",
    ])
    assert rc2 == 2
    assert _one_line_exit2(capsys) == f"error: {one_line(boom, 500)}"


# ---------------------------------------------------------------- item 6

class _ZeroOpParams(BaseModel):
    pass


def test_delete_range_direct_model_validation_unchanged():
    with pytest.raises(ValidationError):
        DeleteRange(source_id="v1", start=5, end=5)


def test_zero_length_patch_op_becomes_patcherror_in_run_tool_and_loop(edl):
    tname = "_pytest_zero_len_cut"

    @tool(tname, "test-only zero-length cut", _ZeroOpParams)
    def _zero(ctx, p):
        return Patch(ops=[DeleteRange(source_id="v1", start=5.0, end=5.0)])

    try:
        with pytest.raises(PatchError):
            run_tool(tname, {}, ToolContext(edl=edl, indexes={}))

        out_edl, steps = _execute(Plan(calls=[ToolCall(name=tname, params={})]), edl, {})
        assert steps[0].status == "rejected"
        assert out_edl == edl and out_edl.version == edl.version

        res = run_agent(
            "tweak around 5s", edl, {}, _Scripted(Plan(calls=[ToolCall(name=tname, params={})])),
            max_repairs=0,
        )
        assert res.steps[0].status == "rejected" and res.edl == edl

        # Even if a raw ValidationError escapes a monkeypatched run_tool, _execute catches it.
        with mock.patch("editor.agent.loop.run_tool", side_effect=ValidationError.from_exception_data(
            "DeleteRange", [{"type": "value_error", "loc": ("end",), "input": 5, "ctx": {"error": ValueError("end must be greater than start")}}]
        )):
            out2, steps2 = _execute(Plan(calls=[ToolCall(name=tname, params={})]), edl, {})
        assert steps2[0].status == "rejected" and out2 == edl
    finally:
        _REGISTRY.pop(tname, None)


def test_cut_fully_outside_source_rejected_and_noop_keeps_version(edl):
    for start, end, sid in ((25.0, 35.0, "v1"), (20.0, 21.0, "v1"), (1.0, 3.0, "ghost")):
        before_dump = edl.model_dump()
        with pytest.raises(PatchError) as ei:
            apply_patch(edl, Patch(ops=[DeleteRange(source_id=sid, start=start, end=end)]))
        assert any(i.code == "range_outside_source" for i in ei.value.issues)
        assert edl.model_dump() == before_dump  # never mutated, version untouched

    # Partial overlap is still allowed and clamps cleanly.
    partial = apply_patch(edl, Patch(ops=[DeleteRange(source_id="v1", start=15.0, end=30.0)]))
    assert partial.duration_s == pytest.approx(15.0)
    assert partial.version == edl.version + 1

    # No-op patches keep version.
    assert apply_patch(edl, Patch(ops=[SetOutput(aspect="16:9")])).version == edl.version
    assert apply_patch(edl, Patch(ops=[AddCaptions(captions=[])])).version == edl.version
    changed = apply_patch(edl, Patch(ops=[SetOutput(aspect="9:16"), SetOutput(aspect="9:16")]))
    assert changed.version == edl.version + 1
    assert apply_patch(changed, Patch(ops=[SetOutput(aspect="9:16")])).version == changed.version
