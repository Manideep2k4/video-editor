## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: Groq words, request shape, retries, chunking, languages and model agreement
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
import itertools
import json
from pathlib import Path

import pytest

from editor.errors import AsrError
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
    t._extract_audio = lambda path, out, start=None, end=None: Path(out).write_bytes(b"FLAC")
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


@pytest.mark.parametrize(
    "status,exc_type,msg",
    [(429, AsrError, "rate limited"), (401, LLMError, "rejected"), (500, LLMError, "failed")],
)
def test_errors_are_clear(status, exc_type, msg):
    with pytest.raises(exc_type, match=msg):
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
    with pytest.raises(AsrError, match="Groq transcription needs GROQ_API_KEY: put it in .env"):
        GroqTranscriber(None).transcribe("v.mp4")


def test_plan_chunks_cuts_in_pauses_and_covers_everything():
    from editor.index.asr_groq import plan_chunks
    from editor.index.schema import Span

    pauses = [Span(s=24.0, e=25.0), Span(s=49.5, e=50.5)]
    spans = plan_chunks(70.0, pauses, 25.0)
    assert spans[0][0] == 0.0 and spans[-1][1] == 70.0
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    assert spans[0][1] == 24.5 and spans[1][1] == 50.0
    assert plan_chunks(20.0, [], 25.0) == [(0.0, 20.0)]


def test_plan_chunks_merges_short_chunks_into_a_neighbour():
    from editor.index.asr_groq import plan_chunks
    from editor.index.schema import Span

    pauses = [Span(s=9.5, e=10.0), Span(s=11.5, e=12.0), Span(s=59.0, e=60.0)]
    spans = plan_chunks(60.0, pauses, 10.0)
    assert spans[0][0] == 0.0 and spans[-1][1] == 60.0
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    assert all(e - s >= 3.0 for s, e in spans)


def test_chunk_offsets_are_added_to_word_times():
    calls = iter([
        json.dumps({"words": [{"word": "a", "start": 1.0, "end": 1.2}]}),
        json.dumps({"words": [{"word": "b", "start": 1.0, "end": 1.2}]}),
    ])
    t = GroqTranscriber("k", transport=lambda *a: (200, next(calls)))
    t._extract_audio = lambda path, out, start=None, end=None: Path(out).write_bytes(b"F")
    t._chunks = lambda path: [(0.0, 25.0), (25.0, 50.0)]
    got = t.transcribe("v.mp4")
    assert [(w.w, w.s) for w in got] == [("a", 1.0), ("b", 26.0)]


def test_absurdly_long_words_are_clamped():
    from editor.index.asr_groq import MAX_WORD_S

    w = parse_words({"words": [{"word": "x", "start": 5.0, "end": 60.0}]})[0]
    assert w.e - w.s == MAX_WORD_S


def _reply(words, *, language=None, probs=None):
    payload = {
        "words": [
            {"word": w, "start": n * 0.5, "end": n * 0.5 + 0.3}
            for n, w in enumerate(words)
        ]
    }
    if language:
        payload["language"] = language
    if probs is not None:
        payload["segments"] = [{"avg_logprob": p} for p in probs]
    return 200, json.dumps(payload)


def _language_value(body):
    marker = b'name="language"\r\n\r\n'
    pos = body.find(marker)
    if pos < 0:
        return None
    pos += len(marker)
    return body[pos:body.find(b"\r\n", pos)].decode()


@pytest.mark.parametrize("detected", ["kannada", "kn"])
def test_kannada_chunk_is_retried_and_telugu_wins(detected, capsys):
    replies = iter([
        _reply(["kn"], language=detected, probs=[-1.5]),
        _reply(["te1", "te2"], language="telugu", probs=[-0.2, -0.2]),
        _reply(["hi"], language="hindi", probs=[-0.9]),
        _reply(["hi"], language="hindi", probs=[-0.9]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "hi"]).transcribe("v.mp4")
    assert [w.w for w in out] == ["te1", "te2"]
    assert seen == [None, "te", "hi", "hi"]
    assert "detected kannada, using telugu" in capsys.readouterr().err


def test_detected_language_in_list_makes_no_extra_request():
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return _reply(["ok"], language="Telugu")

    out = _t(transport, allowed_languages=["te", "hi"], compare_indic=False).transcribe("v.mp4")
    assert [w.w for w in out] == ["ok"]
    assert seen == [None]


def test_missing_avg_logprob_falls_back_to_word_count():
    replies = iter([
        _reply(["kn"], language="kannada"),
        _reply(["one"], language="telugu"),
        _reply(["a", "b", "c"], language="hindi"),
    ])
    out = _t(
        lambda *a: next(replies), allowed_languages=["te", "hi"], compare_indic=False
    ).transcribe("v.mp4")
    assert [w.w for w in out] == ["a", "b", "c"]


def test_default_no_allowed_list_makes_exactly_the_old_requests():
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(body)
        return 200, json.dumps({"words": [{"word": "hi", "start": 0, "end": 0.2}]})

    out = _t(transport).transcribe("v.mp4")
    assert [w.w for w in out] == ["hi"]
    assert len(seen) == 1
    assert b'name="language"' not in seen[0]
    assert b"verbose_json" in seen[0]


def test_single_language_ignores_allowed_list():
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return _reply(["ok"], language="telugu")

    out = _t(transport, language="te", allowed_languages=["hi"]).transcribe("v.mp4")
    assert [w.w for w in out] == ["ok"]
    assert seen == ["te"]


def test_old_word_json_without_agreement_still_loads():
    from editor.index.schema import Word

    word = Word.model_validate({"w": "a", "s": 0.0, "e": 0.2})
    assert word.agree is None
    assert word.lang is None


def test_words_carry_the_language_used_for_their_chunk():
    replies = iter([
        _reply(["kn"], language="kannada", probs=[-1.5]),
        _reply(["te1"], language="telugu", probs=[-0.3]),
        _reply(["hi1", "hi2"], language="hindi", probs=[-0.2, -0.2]),
        _reply(["te1"], language="telugu", probs=[-0.9]),
    ])
    out = _t(lambda *a: next(replies), allowed_languages=["te", "hi"]).transcribe("v.mp4")
    assert [w.lang for w in out] == ["hi", "hi"]


def _model_value(body):
    marker = b'name="model"\r\n\r\n'
    pos = body.find(marker)
    if pos < 0:
        return None
    pos += len(marker)
    return body[pos:body.find(b"\r\n", pos)].decode()


def test_verify_model_full_agreement(capsys):
    replies = iter([
        _reply(["one", "two"], language="telugu", probs=[-0.4, -0.4]),
        _reply(["one", "two"], language="telugu", probs=[-0.9, -0.9]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_model_value(body))
        return next(replies)

    out = _t(transport, verify_model="verify-m").transcribe("v.mp4")
    assert seen == ["whisper-large-v3", "verify-m"]
    assert [w.w for w in out] == ["one", "two"]
    assert [w.agree for w in out] == [True, True]
    assert "model agreement, not accuracy: 100% of words agree" in capsys.readouterr().err


def test_verify_model_partial_disagreement_keeps_higher_logprob_model(capsys):
    replies = iter([
        _reply(["one", "wrong", "three"], language="telugu", probs=[-0.8] * 3),
        _reply(["one", "right", "three"], language="telugu", probs=[-0.2] * 3),
    ])
    out = _t(lambda *a: next(replies), verify_model="verify-m").transcribe("v.mp4")
    assert [w.w for w in out] == ["one", "right", "three"]
    assert [w.agree for w in out] == [True, False, True]
    assert "67% of words agree" in capsys.readouterr().err


def test_verify_model_partial_disagreement_can_keep_first_model(capsys):
    replies = iter([
        _reply(["one", "right", "three"], language="telugu", probs=[-0.1] * 3),
        _reply(["one", "wrong", "three"], language="telugu", probs=[-0.9] * 3),
    ])
    out = _t(lambda *a: next(replies), verify_model="verify-m").transcribe("v.mp4")
    assert [w.w for w in out] == ["one", "right", "three"]
    assert [w.agree for w in out] == [True, False, True]


def test_verify_model_failure_keeps_first_result(capsys):
    seen = []

    def transport(url, headers, body, timeout):
        model = _model_value(body)
        seen.append(model)
        if model == "verify-m":
            return 500, "boom"
        return _reply(["one", "two"], probs=[-0.3, -0.3])

    out = _t(transport, verify_model="verify-m").transcribe("v.mp4")
    assert seen == ["whisper-large-v3", "verify-m"]
    assert [w.w for w in out] == ["one", "two"]
    assert all(w.agree is None for w in out)
    assert "model agreement skipped" in capsys.readouterr().err


def test_verify_model_repeated_429_skips_second_pass(capsys):
    waits = []

    def transport(url, headers, body, timeout):
        if _model_value(body) == "verify-m":
            return 429, {"Retry-After": "1"}, "slow down"
        return _reply(["a"], probs=[-0.2])

    out = _t(
        transport, verify_model="verify-m", max_attempts=2, sleep=waits.append
    ).transcribe("v.mp4")
    assert [w.w for w in out] == ["a"]
    assert waits == [1.0]
    assert "repeated 429" in capsys.readouterr().err


def test_kannada_chunk_never_requests_english():
    replies = iter([
        _reply(["kn"], language="kannada", probs=[-1.5]),
        _reply(["te1"], language="telugu", probs=[-0.3]),
        _reply(["hi1", "hi2"], language="hindi", probs=[-0.2, -0.2]),
        _reply(["te1"], language="telugu", probs=[-0.9]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None, "te", "hi", "te"]
    assert [w.w for w in out] == ["hi1", "hi2"]


def test_english_detected_is_untouched():
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return _reply(["hello"], language="english")

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None]
    assert [w.w for w in out] == ["hello"]


def test_latin_script_detected_still_allows_english(capsys):
    replies = iter([
        _reply(["kn"], language="latin"),
        _reply(["en1"], language="english", probs=[-0.1]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "en"]).transcribe("v.mp4")
    assert seen == [None, "en"]
    assert [w.w for w in out] == ["en1"]
    assert "detected latin, using english" in capsys.readouterr().err


def test_no_indic_allowed_keeps_original_with_warning(capsys):
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return _reply(["kn"], language="kannada")

    out = _t(transport, allowed_languages=["en"]).transcribe("v.mp4")
    assert seen == [None]
    assert [w.w for w in out] == ["kn"]
    assert "no allowed language of that script" in capsys.readouterr().err


def test_script_mismatch_reruns_chunk_with_the_matching_language(capsys):
    replies = iter([
        _reply(["నమస్కారం", "ను"], language="hindi", probs=[-0.1, -0.1]),
        _reply(["నమస్కారం", "ను"], language="telugu", probs=[-0.1, -0.1]),
        _reply(["హలో"], language="hindi", probs=[-0.9]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None, "te", "hi"]
    assert all(w.lang == "te" for w in out)
    err = capsys.readouterr().err
    assert "output script Telugu" in err
    assert "corrected" in err and "  *" in err


def test_indic_detection_is_not_overridden_by_english(capsys):
    replies = iter([
        _reply(["hello", "world"], language="kannada", probs=[-0.1, -0.1]),
        _reply(["నమస్కారం"], language="telugu", probs=[-0.1]),
        _reply(["హలో"], language="hindi", probs=[-0.9]),
        _reply(["हलो"], language="hindi", probs=[-0.9]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert "en" not in seen


def test_chunk_summary_table(capsys):
    replies = iter([
        _reply(["నమస్కారం"], language="telugu"),
        _reply(["hello"], language="english"),
    ])
    t = _t(lambda *a: next(replies), allowed_languages=["te", "en"])
    t._chunks = lambda path: [(0.0, 10.0), (10.0, 20.0)]
    t.transcribe("v.mp4")
    err = capsys.readouterr().err
    assert "detected" in err and "script" in err and "corrected" in err
    assert "0.0-10.0s" in err and "10.0-20.0s" in err


def test_agreement_excludes_chunks_with_different_detected_languages(capsys):
    replies = iter([
        _reply(["a", "b"], language="telugu", probs=[-0.2, -0.2]),
        _reply(["a", "X"], language="telugu", probs=[-0.9, -0.9]),
        _reply(["kn"], language="kannada", probs=[-0.1]),
        _reply(["en"], language="english", probs=[-0.9]),
    ])
    t = _t(lambda *a: next(replies), verify_model="verify-m")
    t._chunks = lambda path: [(0.0, 25.0), (25.0, 50.0)]
    out = t.transcribe("v.mp4")
    assert [w.w for w in out] == ["a", "b", "kn"]
    assert [w.agree for w in out] == [True, False, None]
    err = capsys.readouterr().err
    assert "50% of words agree over 1 same-language chunks" in err
    assert "excluded 1 chunks" in err


def test_compare_indic_picks_hindi_when_it_scores_higher(capsys):
    replies = iter([
        _reply(["నమస్కారం"], language="telugu", probs=[-0.8]),
        _reply(["नमस्कार"], language="hindi", probs=[-0.2]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None, "hi"]
    assert [w.w for w in out] == ["नमस्कार"]
    assert all(w.lang == "hi" for w in out)
    err = capsys.readouterr().err
    assert "-0.80/-0.20" in err
    assert "  *" in err


def test_compare_indic_keeps_telugu_when_it_scores_higher(capsys):
    replies = iter([
        _reply(["నమస్కారం"], language="telugu", probs=[-0.1]),
        _reply(["नमस्कार"], language="hindi", probs=[-0.7]),
    ])
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return next(replies)

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None, "hi"]
    assert [w.w for w in out] == ["నమస్కారం"]
    assert all(w.lang == "te" for w in out)
    err = capsys.readouterr().err
    assert "-0.10/-0.70" in err
    assert "  *" not in err


def test_compare_indic_skips_english_chunks():
    seen = []

    def transport(url, headers, body, timeout):
        seen.append(_language_value(body))
        return _reply(["hello"], language="english", probs=[-0.2])

    out = _t(transport, allowed_languages=["te", "hi", "en"]).transcribe("v.mp4")
    assert seen == [None]
    assert [w.w for w in out] == ["hello"]


def test_no_compare_indic_keeps_the_old_behaviour(capsys):
    def transport(url, headers, body, timeout):
        assert _language_value(body) is None
        return _reply(["నమస్కారం"], language="telugu", probs=[-0.8])

    out = _t(
        transport, allowed_languages=["te", "hi", "en"], compare_indic=False
    ).transcribe("v.mp4")
    assert [w.w for w in out] == ["నమస్కారం"]
    assert "indic logprobs" not in capsys.readouterr().err


def test_compare_indic_needs_avg_logprob_to_switch(capsys):
    replies = iter([
        _reply(["నమస్కారం"], language="telugu"),
        _reply(["नमस्कार", "दोस्त"], language="hindi"),
    ])

    out = _t(lambda *a: next(replies), allowed_languages=["te", "hi"]).transcribe("v.mp4")
    assert [w.w for w in out] == ["నమస్కారం"]
    err = capsys.readouterr().err
    assert "n/a/n/a" in err
    assert "  *" not in err


def test_compare_indic_skips_on_repeated_429(capsys):
    waits = []
    def transport(url, headers, body, timeout):
        if _language_value(body) == "hi":
            return 429, {"Retry-After": "1"}, "slow down"
        return _reply(["నమస్కారం"], language="telugu", probs=[-0.8])

    out = _t(
        transport, allowed_languages=["te", "hi"], max_attempts=2, sleep=waits.append
    ).transcribe("v.mp4")
    assert [w.w for w in out] == ["నమస్కారం"]
    assert waits == [1.0]
    err = capsys.readouterr().err
    assert "compare-indic skipped for hindi" in err and "repeated 429" in err
