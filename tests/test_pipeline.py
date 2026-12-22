## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Word timing cleanup: silence clamping, overlap trimming, build-only use
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from editor.index.pipeline import build_index, tidy_word_times
from editor.index.schema import MediaIndex, Span, Word


def test_tidy_word_times_clamps_a_word_at_a_silence_inside_it():
    words = [Word(w="a", s=1.0, e=2.0), Word(w="b", s=3.0, e=3.5)]
    out, clamped, trimmed = tidy_word_times(words, [Span(s=1.5, e=2.5)])
    assert [(w.w, w.s, w.e) for w in out] == [("a", 1.0, 1.5), ("b", 3.0, 3.5)]
    assert (clamped, trimmed) == (1, 0)


def test_tidy_word_times_keeps_a_word_if_under_0_1s_would_remain():
    words = [Word(w="a", s=1.45, e=1.55)]
    out, clamped, trimmed = tidy_word_times(words, [Span(s=1.5, e=2.5)])
    assert [(w.s, w.e) for w in out] == [(1.45, 1.55)]
    assert (clamped, trimmed) == (0, 0)


def test_tidy_word_times_trims_overlaps_and_drops_tiny_words():
    words = [
        Word(w="a", s=1.0, e=1.5),
        Word(w="b", s=1.4, e=1.8),
        Word(w="c", s=1.41, e=1.6),
        Word(w="d", s=2.0, e=2.3),
    ]
    out, clamped, trimmed = tidy_word_times(words, [])
    assert [(w.w, w.s, w.e) for w in out] == [
        ("a", 1.0, 1.4), ("c", 1.41, 1.6), ("d", 2.0, 2.3)
    ]
    assert (clamped, trimmed) == (0, 2)


def test_old_index_json_is_not_rewritten_on_load():
    data = (
        '{"source_id":"v1","duration_s":10.0,"words":['
        '{"w":"a","s":1.0,"e":2.0},{"w":"b","s":1.5,"e":2.5}],'
        '"silences":[{"s":1.6,"e":2.2}]}'
    )
    idx = MediaIndex.model_validate_json(data)
    assert [(w.s, w.e) for w in idx.words] == [(1.0, 2.0), (1.5, 2.5)]


def test_build_index_applies_timing_cleanup(capsys, monkeypatch):
    import editor.index.pipeline as pipeline

    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **kw: [Span(s=2.0, e=3.0)])

    class FakeTranscriber:
        def transcribe(self, path):
            return [Word(w="a", s=1.0, e=2.5), Word(w="b", s=1.8, e=2.8)]

    idx = build_index("v1", "v.mp4", FakeTranscriber())
    assert [(w.w, w.s, w.e) for w in idx.words] == [
        ("a", 1.0, 1.8), ("b", 1.8, 2.0)
    ]
    assert "clamped 2 at silences, trimmed 1 overlaps" in capsys.readouterr().err
