## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: VAD speech-to-silence conversion and the real bundled VAD
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import pytest

from editor.index import Span, detect_speech_spans, silences_from_speech

from conftest import needs_ffmpeg


def spans(pairs):
    return [Span(s=s, e=e) for s, e in pairs]


def pairs(items):
    return [(round(i.s, 3), round(i.e, 3)) for i in items]


def test_gaps_between_speech_become_silences():
    out = silences_from_speech(spans([(1, 3), (6, 8)]), duration_s=10)
    assert pairs(out) == [(0.0, 1.0), (3.0, 6.0), (8.0, 10.0)]


def test_short_gaps_are_ignored():
    out = silences_from_speech(spans([(0.0, 3.0), (3.2, 9.8)]), duration_s=10, min_s=0.4)
    assert out == []


def test_overlapping_and_unsorted_speech_spans():
    out = silences_from_speech(spans([(6, 8), (1, 4), (3, 5)]), duration_s=10)
    assert pairs(out) == [(0.0, 1.0), (5.0, 6.0), (8.0, 10.0)]


def test_no_speech_means_one_long_silence():
    assert pairs(silences_from_speech([], duration_s=5)) == [(0.0, 5.0)]


@needs_ffmpeg
def test_bundled_vad_runs_offline_and_returns_spans(gapped_video):
    pytest.importorskip("faster_whisper")
    result = detect_speech_spans(gapped_video)
    # A pure tone is not speech, so this only proves the API works end to end.
    assert isinstance(result, list)
    assert all(isinstance(s, Span) and s.e > s.s for s in result)
