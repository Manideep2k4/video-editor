## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Segmentation, scoring, windows and reel/summarize tools
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import itertools
import json

from editor.agent.planner import RuleBasedPlanner
from editor.edl import apply_patch, new_edl
from editor.index import MediaIndex
from editor.index.highlights import (
    best_windows,
    build_highlights,
    score_segments,
    split_segments,
)
from editor.index.schema import Segment, Word
from editor.llm import LLMError
from editor.tools import ToolContext, run_tool


def talk(n_sentences=12, sentence_s=5.0):
    words, t = [], 0.0
    for i in range(n_sentences):
        for k in range(5):
            w = f"w{i}_{k}" + ("." if k == 4 else "")
            words.append(Word(s=t, e=t + 0.9, w=w))
            t += 1.0
        t += 0.2
    return words


class Fake:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def chat(self, messages, json_mode=True):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(messages) if callable(self.reply) else self.reply


def test_split_at_sentence_ends():
    segs = split_segments(talk())
    assert len(segs) >= 5
    assert all(s.e - s.s <= 18.5 for s in segs)
    assert segs[0].text.endswith(".")


def test_split_long_run_without_punctuation():
    words = [Word(s=i * 0.5, e=i * 0.5 + 0.4, w="x") for i in range(120)]
    segs = split_segments(words)
    assert len(segs) >= 3 and all(s.e - s.s <= 18.5 for s in segs)


def seg(s, e, score):
    return Segment(s=s, e=e, text="t", score=score)


def test_best_window_respects_length_and_prefers_high_score():
    segs = [seg(i * 5, i * 5 + 5, 9 if 6 <= i < 10 else 2) for i in range(20)]
    w = best_windows(segs, min_s=20, max_s=25, top_n=1)[0]
    assert 20 <= w.e - w.s <= 25
    assert w.s >= 30 and w.e <= 50


def test_windows_do_not_overlap_and_short_video_kept():
    segs = [seg(i * 5, i * 5 + 5, 5) for i in range(20)]
    ws = best_windows(segs, min_s=20, max_s=30, top_n=3)
    assert len(ws) == 3
    ws.sort(key=lambda w: w.s)
    assert all(a.e <= b.s for a, b in itertools.pairwise(ws))
    short = best_windows([seg(0, 5, 5), seg(5, 10, 5)], min_s=20)
    assert (short[0].s, short[0].e) == (0, 10)
    assert best_windows([], min_s=20) == []


def test_score_with_llm():
    segs = split_segments(talk())
    reply = json.dumps(
        {
            "segments": [{"id": i, "score": 8, "reason": "good"} for i in range(1, len(segs) + 1)],
            "main_points": [{"id": 2, "point": "the key idea"}],
        }
    )
    scored, points, n = score_segments(segs, Fake(reply))
    assert n == len(segs) and scored[0].score == 8 and scored[0].reason == "good"
    assert points[0].point == "the key idea" and points[0].s == segs[1].s


def test_score_falls_back_on_bad_json_or_error():
    segs = split_segments(talk())
    for client in (Fake("not json"), Fake(LLMError("boom")), None):
        scored, points, n = score_segments(segs, client)
        assert n == 0 and len(scored) == len(segs) and points == []
        assert all(0 <= s.score <= 10 for s in scored)


def test_partial_reply_and_batching():
    segs = split_segments(talk())
    seen = []

    def reply(messages):
        payload = json.loads(messages[1]["content"])
        seen.append(len(payload["segments"]))
        return json.dumps({"segments": [{"id": 1, "score": 99, "reason": "x"}]})

    client = Fake(reply)
    scored, _, n = score_segments(segs, client, batch_chars=60)
    assert client.calls > 1 and sum(seen) == len(segs)
    assert n == client.calls and max(s.score for s in scored) == 10  # clamped


def make_index():
    words = talk()
    idx = MediaIndex(source_id="main", duration_s=words[-1].e + 1, words=words)
    reply = json.dumps(
        {"segments": [{"id": i, "score": 9 if 4 <= i <= 8 else 1, "reason": "r"} for i in range(1, 20)],
         "main_points": [{"id": 5, "point": "p"}]}
    )
    out, _, _ = build_highlights(idx, Fake(reply))
    return out


def edl_for(idx):
    from editor.edl.schema import Source

    return new_edl([Source(id="main", path="x.mp4", duration_s=idx.duration_s)])


def test_suggest_reel_keeps_only_the_window():
    idx = make_index()
    edl = edl_for(idx)
    patch = run_tool("suggest_reel", {"min_s": 20, "max_s": 30}, ToolContext(edl, {"main": idx}))
    out = apply_patch(edl, patch)
    total = sum(c.end - c.start for c in out.clips)
    assert 19 <= total <= 31 and "kept" in patch.note


def test_suggest_reel_without_data_and_summarize():
    idx = MediaIndex(source_id="main", duration_s=60, words=talk(3))
    edl = edl_for(idx)
    patch = run_tool("suggest_reel", {}, ToolContext(edl, {"main": idx}))
    assert patch.ops == [] and "highlights" in patch.note
    full = make_index()
    note = run_tool("summarize", {}, ToolContext(edl_for(full), {"main": full})).note
    assert "p" in note and ":" in note


def test_rule_planner_keywords():
    idx = make_index()
    plan = RuleBasedPlanner().plan("best part and summarize", edl_for(idx), {"main": idx})
    assert [c.name for c in plan.calls] == ["suggest_reel", "summarize"]
