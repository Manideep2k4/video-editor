## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Groq words, request shape, retries, chunking and key-safe errors
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import json

import pytest

from editor.index.asr_groq import GroqTranscriber, parse_words
from editor.llm import LLMError


def test_parse_words_handles_telugu_and_degenerate_timestamps():
    words = parse_words({"words": [
        {"word": " నమస్కారం", "start": 1.0, "end": 1.5},
        {"word": "hello", "start": 2.0, "end": 2.0},
        {"word": "  ", "start": 3.0, "end": 3.1},
    ]})
    assert [w.w for w in words] == ["నమస్కారం", "hello"]
    assert words[1].e > words[1].s


def _t(transport, **kw):
    t = GroqTranscriber("gsk_x", transport=transport, **kw)
    t._extract_audio = lambda path, out, start=None, end=None: open(out, "wb").write(b"FLAC")
    t._chunks = lambda path: [(None, None)]
    return t


def test_request_shape_and_response():
    seen = {}

    def transport(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body)
        return 200, json.dumps({"words": [{"word": "hi", "start": 0.1, "end": 0.4}]})

    out = _t(transport, language="te").transcribe("v.mp4")
    assert [w.w for w in out] == ["hi"]
    assert seen["headers"]["Authorization"] == "Bearer gsk_x"
    assert "Python-urllib" not in seen["headers"]["User-Agent"]
    body = seen["body"]
    for needle in (b"whisper-large-v3", b"verbose_json", b"timestamp_granularities[]", b"te", b"FLAC"):
        assert needle in body


@pytest.mark.parametrize("status,msg", [(429, "rate limited"), (401, "rejected"), (500, "failed")])
def test_errors_are_clear(status, msg):
    with pytest.raises(LLMError, match=msg):
        _t(lambda *a: (status, "nope")).transcribe("v.mp4")


def test_rate_limit_is_retried_with_retry_after():
    waits = []
    calls = iter([
        (429, {"Retry-After": "2"}, "slow down"),
        (200, {}, json.dumps({"words": [{"word": "ok", "start": 0.0, "end": 0.2}]})),
    ])

    def transport(url, headers, body, timeout):
        return next(calls)

    t = _t(transport, max_attempts=2, sleep=waits.append)
    assert [w.w for w in t.transcribe("v.mp4")] == ["ok"]
    assert waits == [2.0]


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDITOR_LLM_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqTranscriber(None).transcribe("v.mp4")


def test_plan_chunks_cuts_in_pauses_and_covers_everything():
    from editor.index.asr_groq import plan_chunks
    from editor.index.schema import Span

    pauses = [Span(s=24.0, e=25.0), Span(s=49.5, e=50.5)]
    spans = plan_chunks(70.0, pauses, 25.0)
    assert spans[0][0] == 0.0 and spans[-1][1] == 70.0
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert spans[0][1] == 24.5 and spans[1][1] == 50.0
    assert plan_chunks(20.0, [], 25.0) == [(0.0, 20.0)]


def test_chunk_offsets_are_added_to_word_times():
    calls = iter([
        json.dumps({"words": [{"word": "a", "start": 1.0, "end": 1.2}]}),
        json.dumps({"words": [{"word": "b", "start": 1.0, "end": 1.2}]}),
    ])
    t = GroqTranscriber("k", transport=lambda *a: (200, next(calls)))
    t._extract_audio = lambda path, out, start=None, end=None: open(out, "wb").write(b"F")
    t._chunks = lambda path: [(0.0, 25.0), (25.0, 50.0)]
    got = t.transcribe("v.mp4")
    assert [(w.w, w.s) for w in got] == [("a", 1.0), ("b", 26.0)]


def test_absurdly_long_words_are_clamped():
    from editor.index.asr_groq import MAX_WORD_S

    w = parse_words({"words": [{"word": "x", "start": 5.0, "end": 60.0}]})[0]
    assert w.e - w.s == MAX_WORD_S
