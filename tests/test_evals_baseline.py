## WHY: Lock down intended caption splits and keep committed synthetic baseline green
## WHAT: Checks gaps caption boundaries/char budget and synthetic cases vs baseline.json
## RAISES: assertion failures identify caption or baseline regressions
## CHANGE HERE: Add cases next to the matching behaviour
from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest

from editor.agent.loop import run_agent
from editor.agent.planner import RuleBasedPlanner
from editor.edl import Source, new_edl
from editor.index import MediaIndex
from editor.text import visible_len
from evals import metrics
from evals.run import _compare

ROOT = Path(__file__).resolve().parents[1]


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _run_case_edl(case: dict):
    idx = MediaIndex(**_load_json(case["index"]))
    expected = _load_json(case["expected_file"])
    source = Source(
        id=idx.source_id,
        path=str(ROOT / case["video"]),
        duration_s=idx.duration_s,
        width=expected.get("width") or 640,
        height=expected.get("height") or 360,
        has_audio=True,
    )
    edl = new_edl([source])
    result = run_agent(case["intent"], edl, {idx.source_id: idx}, RuleBasedPlanner())
    return idx, expected, result.edl


def _gaps_case() -> dict:
    manifest = _load_json("evals/manifest.json")
    return next(c for c in manifest["cases"] if c["id"] == "gaps")


def _bins(spans, bin_s: float = metrics.BIN_S) -> set[int]:
    out: set[int] = set()
    for s, e in spans:
        out.update(range(round(s / bin_s), round(e / bin_s)))
    return out


def test_gaps_captions_split_at_clip_boundaries_and_char_budget():
    case = _gaps_case()
    _, _, edl = _run_case_edl(case)

    # 671dd2f: captions belong to one clip and are never stretched across a cut.
    # Each clip after a cut gets its own caption starting at its first word.
    for cap in edl.captions:
        assert any(
            cl.source_id == cap.source_id and cl.start <= cap.start and cap.end <= cl.end + 1e-6
            for cl in edl.clips
        ), f"caption {cap.text!r} spans a clip boundary"

    # 906d91a: visible-character budget applies at add_captions time (16:9 -> 32).
    for cap in edl.captions:
        assert visible_len(cap.text) <= 32

    by_text = {c.text: c for c in edl.captions}
    assert "Today we test um" in by_text and "edit pipeline" in by_text
    # "Finally we verify the rendered result" is 37 visible chars (> 32), so it
    # splits between "rendered" (end 11.4367) and "result" (start 11.4833).
    assert visible_len("Finally we verify the rendered result") == 37
    assert "Finally we verify the rendered" in by_text and "result" in by_text


def test_gaps_uncaptioned_bins_are_only_filler_tail_and_word_pauses():
    case = _gaps_case()
    idx, expected, edl = _run_case_edl(case)

    voiced_kept = _bins(expected["speech"]) & _bins([(c.start, c.end) for c in edl.clips])
    captioned = _bins([(c.start, c.end) for c in edl.captions])
    missing = sorted(voiced_kept - captioned)

    # Words overlapping a declared filler span (only "um") may be partially cut.
    non_filler_words = [
        w for w in idx.words if not any(w.s < f.e and w.e > f.s for f in idx.fillers)
    ]
    # Every kept non-filler word is fully covered start-to-finish by a caption.
    for w in non_filler_words:
        clip = next((cl for cl in edl.clips if cl.start <= w.s < cl.end), None)
        assert clip is not None, f"non-filler word {w.w!r} unexpectedly cut"
        assert any(
            c.source_id == clip.source_id and c.start <= w.s + 1e-6 and w.e <= c.end + 1e-6
            for c in edl.captions
        ), f"word {w.w!r} ({w.s}-{w.e}) is not fully captioned"

    # Every uncovered bin sits after the cut filler and before "edit" (1.75-1.9),
    # or in a pause between consecutive non-filler words (e.g. 11.44-11.48).
    for b in missing:
        s, e = b * metrics.BIN_S, (b + 1) * metrics.BIN_S
        in_cut_tail = 1.75 - 1e-6 <= s and e <= 1.9 + 1e-6
        in_pause = any(
            a.e - 1e-6 <= s and e <= b_word.s + 1e-6
            for a, b_word in pairwise(non_filler_words)
        )
        assert in_cut_tail or in_pause, f"uncaptioned speech at {s:.2f}-{e:.2f}s"


@pytest.mark.parametrize("case_id", ["gaps", "moving"])
def test_synthetic_cases_meet_thresholds_and_committed_baseline(case_id: str):
    manifest = _load_json("evals/manifest.json")
    case = next(c for c in manifest["cases"] if c["id"] == case_id)
    _, _, edl = _run_case_edl(case)
    render_info = {"duration_s": edl.duration_s, "frozen_spans": [], "black_spans": []}
    values = metrics.evaluate_case({**case, "expected": _load_json(case["expected_file"])}, edl, render_info)

    assert metrics.check_thresholds(values, case["thresholds"]) == []
    assert _compare(ROOT / "evals/baseline.json", [{"id": case_id, "metrics": values}]) == []
    if case_id == "gaps":
        assert values["word_error_rate"] == 0.0
