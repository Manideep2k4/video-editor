## WHY: Pure metrics keep pass/fail decisions testable and comparable
## WHAT: Computes speech, silence, caption, framing and WER values from loaded data
## RAISES: value/type errors on malformed inputs; no I/O or model calls
## CHANGE HERE: Metric formulas and threshold checks
"""Pure comparison functions used by the evaluation harness.

Every function takes already-loaded data and returns a number. Nothing here
runs ffmpeg, calls a model, reads a file or mutates an EDL, which keeps the
metrics easy to unit-test and safe to compare across runs.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Sequence

from editor.edl import Crop, Edl
from editor.edl.validator import validate_edl

BIN_S = 0.02
_WORD = re.compile(r"[^\w\s]+", re.UNICODE)

Span = Sequence[float]  # (start_s, end_s)
CaptionRef = Sequence[object]  # (start_s, end_s, text)
FacePos = Sequence[float]  # (t_s, cx, cy)


def _bin(t: float, bin_s: float) -> int:
    return int(round(t / bin_s))


def _span_bins(spans: Iterable[Span], bin_s: float = BIN_S) -> set[int]:
    out: set[int] = set()
    for span in spans:
        s, e = float(span[0]), float(span[1])
        if e <= s:
            continue
        out.update(range(_bin(s, bin_s), _bin(e, bin_s)))
    return out


def _kept_bins(edl: Edl, bin_s: float = BIN_S) -> set[int]:
    out: set[int] = set()
    for clip in edl.clips:
        out.update(_span_bins([(clip.start, clip.end)], bin_s))
    return out


def _removed_bins(edl: Edl, duration_s: float, bin_s: float = BIN_S) -> set[int]:
    all_bins = set(range(_bin(0.0, bin_s), _bin(duration_s, bin_s)))
    return all_bins - _kept_bins(edl, bin_s)


def _ratio(found: int, total: int) -> float:
    return round(found / total, 4) if total else 1.0


def speech_retention(edl: Edl, speech_spans: Iterable[Span], bin_s: float = BIN_S) -> float:
    """Fraction of voiced time bins still present in the edited timeline."""
    voiced = _span_bins(speech_spans, bin_s)
    return _ratio(len(voiced & _kept_bins(edl, bin_s)), len(voiced))


def silence_iou(
    edl: Edl, silence_spans: Iterable[Span], duration_s: float, bin_s: float = BIN_S
) -> float:
    """Frame-level IoU between expected silence and what the edit actually removed."""
    expected = _span_bins(silence_spans, bin_s)
    removed = _removed_bins(edl, duration_s, bin_s)
    union = expected | removed
    return _ratio(len(expected & removed), len(union))


def filler_recall(edl: Edl, fillers: Iterable[Span], duration_s: float, bin_s: float = BIN_S) -> float:
    """Fraction of expected filler bins removed from the timeline."""
    expected = _span_bins(fillers, bin_s)
    return _ratio(len(expected & _removed_bins(edl, duration_s, bin_s)), len(expected))


def caption_coverage(edl: Edl, speech_spans: Iterable[Span], bin_s: float = BIN_S) -> float:
    """Fraction of retained voiced bins covered by a source-time caption."""
    voiced = _span_bins(speech_spans, bin_s) & _kept_bins(edl, bin_s)
    captioned = _span_bins([(c.start, c.end) for c in edl.captions], bin_s)
    return _ratio(len(voiced & captioned), len(voiced))


def caption_edge_error_s(edl: Edl, references: Iterable[CaptionRef]) -> float:
    """Median absolute start/end error against hand-checked caption boundaries."""
    refs = [(float(r[0]), float(r[1])) for r in references]
    if not refs:
        return 0.0
    actual = [(c.start, c.end) for c in edl.captions]
    errors: list[float] = []
    for ref_s, ref_e in refs:
        if actual:
            s, e = min(actual, key=lambda a: abs(a[0] - ref_s) + abs(a[1] - ref_e))
        else:
            s, e = ref_s + 10.0, ref_e + 10.0
        errors.extend((abs(s - ref_s), abs(e - ref_e)))
    return round(statistics.median(errors), 4)


def aspect_correct(edl: Edl, expected: str) -> float:
    return 1.0 if edl.output.aspect == expected else 0.0


def validator_issues(edl: Edl) -> int:
    return len(validate_edl(edl))


def duration_error_s(edl_duration_s: float, rendered_duration_s: float) -> float:
    return round(abs(edl_duration_s - rendered_duration_s), 4)


def render_sanity(render_info: dict) -> float:
    """1.0 when no freeze or black span lasts 0.5 s or longer."""
    frozen = sum(float(e) - float(s) for s, e in render_info.get("frozen_spans", []))
    black = sum(float(e) - float(s) for s, e in render_info.get("black_spans", []))
    longest_frozen = max([float(e) - float(s) for s, e in render_info.get("frozen_spans", [])] or [0.0])
    longest_black = max([float(e) - float(s) for s, e in render_info.get("black_spans", [])] or [0.0])
    return 1.0 if longest_frozen < 0.5 and longest_black < 0.5 and frozen >= 0 and black >= 0 else 0.0


def framing_score(edl: Edl, positions: Iterable[FacePos]) -> float:
    """Fraction of sampled face positions that stay inside the clip's crop."""
    hits = 0
    seen = 0
    for item in positions:
        t, cx, cy = float(item[0]), float(item[1]), float(item[2])
        clip = next((c for c in edl.clips if c.start <= t < c.end), None)
        if clip is None:
            continue
        seen += 1
        crop = clip.crop or Crop(x=0.0, y=0.0, w=1.0, h=1.0)
        if crop.x <= cx <= crop.x + crop.w and crop.y <= cy <= crop.y + crop.h:
            hits += 1
    return _ratio(hits, seen)


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.sub(" ", text.lower()).split() if t]


def word_error_rate(reference: str | Sequence[str] | None, hypothesis: str | Sequence[str] | None) -> float | None:
    """Token-level Levenshtein WER. Returns None when no reference transcript exists."""
    if reference is None:
        return None
    ref = _tokens(reference) if isinstance(reference, str) else [str(t).lower() for t in reference]
    hyp = _tokens(hypothesis) if isinstance(hypothesis, str) else [str(t).lower() for t in (hypothesis or [])]
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return round(prev[-1] / len(ref), 4)


def evaluate_case(case: dict, edl: Edl, render_info: dict) -> dict:
    """Compute all metrics for one case. `expected` comes from manifest.json."""
    expected = case.get("expected", {})
    duration_s = float(expected.get("duration_s") or edl.duration_s)
    speech = expected.get("speech", [])
    silences = expected.get("silences", [])
    fillers = expected.get("fillers", [])
    captions = expected.get("captions", [])
    faces = expected.get("face_positions", [])
    hypothesis = " ".join(c.text for c in edl.captions)
    return {
        "speech_retention": speech_retention(edl, speech),
        "silence_iou": silence_iou(edl, silences, duration_s),
        "filler_recall": filler_recall(edl, fillers, duration_s),
        "caption_coverage": caption_coverage(edl, speech),
        "caption_edge_error_s": caption_edge_error_s(edl, captions),
        "aspect_correct": aspect_correct(edl, expected.get("aspect", edl.output.aspect)),
        "validator_issues": validator_issues(edl),
        "duration_error_s": duration_error_s(edl.duration_s, float(render_info["duration_s"])),
        "render_sanity": render_sanity(render_info),
        "framing_score": framing_score(edl, faces),
        "word_error_rate": word_error_rate(expected.get("reference_transcript"), hypothesis),
    }


def check_thresholds(metrics: dict, thresholds: dict) -> list[str]:
    """Return human-readable failures. Lower-is-better metrics use the 'max' form."""
    failures: list[str] = []
    for name, rule in thresholds.items():
        value = metrics.get(name)
        if value is None:
            continue
        if isinstance(rule, dict):
            op, target = next(iter(rule.items()))
        else:
            op, target = "min", rule
        if op == "min" and float(value) + 1e-9 < float(target):
            failures.append(f"{name}: {value} < {target}")
        elif op == "max" and float(value) - 1e-9 > float(target):
            failures.append(f"{name}: {value} > {target}")
    return failures
