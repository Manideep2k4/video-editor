## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Every pure metric and threshold rule
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest

from editor.edl import Caption, Clip, Crop, Edl, Source

from evals import metrics


def make_edl(spans, *, captions=(), crop=None):
    return Edl(
        sources=[Source(id="v1", path="v.mp4", duration_s=10.0, width=100, height=100)],
        clips=[
            Clip(id=f"c{i}", source_id="v1", start=s, end=e, crop=crop)
            for i, (s, e) in enumerate(spans, 1)
        ],
        captions=list(captions),
    )


def test_speech_retention_and_caption_coverage():
    edl = make_edl(
        [(0.0, 3.0), (5.0, 8.0)],
        captions=[Caption(source_id="v1", start=0.0, end=3.0, text="a b c")],
    )
    speech = [(0.0, 3.0), (5.0, 8.0)]
    assert metrics.speech_retention(edl, speech) == 1.0
    assert metrics.caption_coverage(edl, speech) == pytest.approx(0.5)


def test_silence_iou_and_filler_recall():
    edl = make_edl([(0.0, 3.0), (5.0, 10.0)])
    assert metrics.silence_iou(edl, [(3.0, 5.0)], 10.0) == 1.0
    assert metrics.filler_recall(edl, [(3.0, 5.0)], 10.0) == 1.0
    assert metrics.filler_recall(edl, [(1.0, 2.0)], 10.0) == 0.0


def test_caption_edge_error_uses_nearest_boundaries():
    edl = make_edl(
        [(0.0, 10.0)],
        captions=[Caption(source_id="v1", start=1.1, end=2.2, text="a")],
    )
    assert metrics.caption_edge_error_s(edl, [(1.0, 2.0)]) == pytest.approx(0.15)


def test_aspect_validator_and_duration_metrics():
    edl = make_edl([(0.0, 5.0)])
    edl.output.aspect = "9:16"
    assert metrics.aspect_correct(edl, "9:16") == 1.0
    assert metrics.aspect_correct(edl, "1:1") == 0.0
    assert metrics.validator_issues(edl) == 0
    assert metrics.duration_error_s(5.0, 5.2) == pytest.approx(0.2)


def test_render_sanity_rejects_long_freeze_or_black_span():
    assert metrics.render_sanity({"frozen_spans": [[1.0, 1.4]], "black_spans": []}) == 1.0
    assert metrics.render_sanity({"frozen_spans": [[1.0, 1.6]], "black_spans": []}) == 0.0
    assert metrics.render_sanity({"frozen_spans": [], "black_spans": [[2.0, 2.7]]}) == 0.0


def test_framing_score_counts_faces_inside_the_crop():
    crop = Crop(x=0.4, y=0.0, w=0.4, h=1.0)
    edl = make_edl([(0.0, 10.0)], crop=crop)
    positions = [(1.0, 0.5, 0.5), (2.0, 0.9, 0.5), (12.0, 0.5, 0.5)]
    assert metrics.framing_score(edl, positions) == pytest.approx(0.5)


def test_word_error_rate_is_token_level():
    assert metrics.word_error_rate("a b c", "a b c") == 0.0
    assert metrics.word_error_rate("a b c", "a x c") == pytest.approx(0.3333)
    assert metrics.word_error_rate(None, "a") is None


def test_thresholds_support_min_and_max_rules():
    ok = {"a": 0.95, "b": 0.1}
    assert metrics.check_thresholds(ok, {"a": {"min": 0.9}, "b": {"max": 0.2}}) == []
    failures = metrics.check_thresholds(ok, {"a": {"min": 0.99}, "b": {"max": 0.05}})
    assert len(failures) == 2
