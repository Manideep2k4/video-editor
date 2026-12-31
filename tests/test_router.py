## WHY: Lock down per-segment language routing without models, GPU or network
## WHAT: Tests label smoothing, LID restriction, router routing/merge/offsets/errors and CLI/cache/schema
## RAISES: assertion failures identify broken routing or cache-key behaviour
## CHANGE HERE: Add cases next to matching router/LID/CLI behaviour
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from editor.errors import AsrError
from editor.index import cache as cache_mod
from editor.index import vad
from editor.index.asr_router import ROUTER_MAX_PIECE_S, RouterTranscriber
from editor.index.lang_id import WhisperLangId, smooth_labels
from editor.index.schema import LangSpan, MediaIndex, Span, Word

FAKE_WORKER = r'''
import argparse
import json
import sys
import wave
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True)
ap.add_argument("--decoder", default="ctc")
ap.add_argument("--manifest", required=True)
args = ap.parse_args()
wavs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
durs = []
for w in wavs:
    with wave.open(w, "rb") as wf:
        durs.append(wf.getnframes() / float(wf.getframerate()))
here = Path(__file__).resolve().parent
cfg = json.loads((here / "canned.json").read_text(encoding="utf-8")) if (here / "canned.json").is_file() else {}
with (here / "calls.jsonl").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"lang": args.lang, "decoder": args.decoder, "wavs": wavs, "durations": durs}, ensure_ascii=False) + "\n")
texts = cfg.get("texts", {})
default = cfg.get("default_text", args.lang)
results = [{"wav": w, "text": texts.get(Path(w).stem, texts.get(str(i), default))} for i, w in enumerate(wavs)]
print(json.dumps({"results": results}, ensure_ascii=False))
'''


class FakeLid:
    def __init__(self, labels):
        self.labels = list(labels)
        self.calls = []

    def identify(self, audio, allowed):
        self.calls.append({"n": int(np.asarray(audio).shape[0]), "allowed": tuple(allowed)})
        if not self.labels:
            return allowed[0], 0.0
        return self.labels.pop(0)


class FakeEnglish:
    def __init__(self, text="hello world"):
        self.text = text
        self.calls = []

    def transcribe(self, path):
        self.calls.append(path)
        with __import__("wave").open(path, "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
        parts = [p for p in self.text.split() if p]
        if not parts:
            return []
        step = dur / len(parts)
        return [Word(w=p, s=i * step, e=min(dur, (i + 1) * step), lang="en") for i, p in enumerate(parts)]


@pytest.fixture
def fake_router_env(tmp_path, monkeypatch):
    script = tmp_path / "fake_indic_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")

    def mock_audio(duration_s: float, spans):
        audio = np.zeros(round(duration_s * vad.SAMPLE_RATE), dtype=np.float32)
        monkeypatch.setattr(vad, "_decode_audio", lambda path, ffmpeg="ffmpeg": audio)
        monkeypatch.setattr(vad, "detect_speech_spans", lambda path, **kw: [Span(s=s, e=e) for s, e in spans])

    def set_cfg(**kw):
        (tmp_path / "canned.json").write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")

    def calls():
        p = tmp_path / "calls.jsonl"
        if not p.is_file():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]

    return SimpleNamespace(worker_cmd=[sys.executable, str(script)], mock_audio=mock_audio, set_cfg=set_cfg, calls=calls, tmp=tmp_path)


def test_smooth_labels_keeps_confident_and_resolves_low_conf():
    labels = [("te", 0.9), ("hi", 0.2), ("te", 0.8), ("en", 0.1), ("te", 0.1), ("te", 0.7)]
    # hi low-conf between te and te -> te; en low-conf then te low-conf before confident te -> previous resolved te
    assert smooth_labels(labels, min_conf=0.6, default="te") == ["te", "te", "te", "te", "te", "te"]


def test_smooth_labels_start_all_low_and_mixed():
    assert smooth_labels([("en", 0.1), ("hi", 0.9)], min_conf=0.6, default="te") == ["hi", "hi"]
    assert smooth_labels([("en", 0.1), ("hi", 0.2)], min_conf=0.6, default="te") == ["te", "te"]
    mixed = [("te", 0.9), ("en", 0.2), ("hi", 0.8), ("te", 0.1), ("en", 0.9)]
    # en low between te/hi -> previous resolved te; te low between hi/en -> previous resolved hi
    assert smooth_labels(mixed, min_conf=0.6, default="te") == ["te", "te", "hi", "hi", "en"]


def test_whisper_lang_id_restricts_and_renormalises():
    class FakeModel:
        def detect_language(self, audio=None, **kw):
            # te, hi, en present; also other language
            return ("fr", 0.5, [("fr", 0.5), ("en", 0.3), ("te", 0.15), ("hi", 0.05)])

    lid = WhisperLangId(model_obj=FakeModel())
    audio = np.zeros(16000, dtype=np.float32)
    lang, conf = lid.identify(audio, ["te", "hi", "en"])
    assert lang == "en"
    assert conf == pytest.approx(0.3 / (0.3 + 0.15 + 0.05))


def test_whisper_lang_id_short_audio_returns_default():
    called = {"n": 0}

    class FakeModel:
        def detect_language(self, audio=None, **kw):
            called["n"] += 1
            return ("en", 1.0, [("en", 1.0)])

    lid = WhisperLangId(model_obj=FakeModel())
    lang, conf = lid.identify(np.zeros(100, dtype=np.float32), ["te", "en"])
    assert (lang, conf) == ("te", 0.0)
    assert called["n"] == 0


def test_router_transcriber_routes_offsets_merges_and_cleans_temp(fake_router_env):
    # Three speech pieces: te, en, te. max piece 8s so 4s pieces stay intact.
    fake_router_env.mock_audio(20.0, [(0.0, 4.0), (5.0, 9.0), (10.0, 14.0)])
    fake_router_env.set_cfg(default_text="namaste")
    lid = FakeLid([("te", 0.99), ("en", 0.98), ("te", 0.97)])
    english = FakeEnglish("hello world")
    t = RouterTranscriber(
        languages=["te", "hi", "en"],
        lid=lid,
        worker_cmd=fake_router_env.worker_cmd,
        english=english,
    )
    words = t.transcribe("dummy.mp4")

    assert [w.lang for w in words] == ["te", "en", "en", "te"]
    assert words[0].w == "namaste"
    assert words[0].s == pytest.approx(0.0)
    assert 5.0 <= words[1].s < words[1].e <= 9.0  # en offset applied
    assert words[1].w == "hello"
    assert words[3].s >= 10.0
    # indic called once for te group with two windows (grouped by language, order preserved by merge)
    calls = fake_router_env.calls()
    assert len(calls) == 1
    assert calls[0]["lang"] == "te"
    assert len(calls[0]["wavs"]) == 2
    assert english.calls and len(english.calls) == 1
    # temp dir cleaned
    assert not any(Path(p).exists() for p in calls[0]["wavs"])
    assert not Path(calls[0]["wavs"][0]).parent.exists()
    assert t.last_lang_segments == [
        LangSpan(s=0.0, e=4.0, lang="te", conf=0.99, engine="indic-ctc"),
        LangSpan(s=5.0, e=9.0, lang="en", conf=0.98, engine="whisper"),
        LangSpan(s=10.0, e=14.0, lang="te", conf=0.97, engine="indic-ctc"),
    ]


def test_router_merges_adjacent_same_label_segments(fake_router_env):
    fake_router_env.mock_audio(20.0, [(0.0, 4.0), (4.2, 8.0)])
    fake_router_env.set_cfg(default_text="ok")
    lid = FakeLid([("te", 0.95), ("te", 0.7)])
    t = RouterTranscriber(["te", "en"], lid=lid, worker_cmd=fake_router_env.worker_cmd, english=FakeEnglish())
    t.transcribe("dummy.mp4")
    assert len(t.last_lang_segments) == 1
    seg = t.last_lang_segments[0]
    assert seg.lang == "te" and seg.s == pytest.approx(0.0) and seg.e == pytest.approx(8.0)


def test_router_rejects_bad_languages_and_missing_indic_python(monkeypatch, tmp_path):
    with pytest.raises(AsrError, match="at least 2"):
        RouterTranscriber(["te"], lid=FakeLid([]), worker_cmd=[sys.executable, "fake.py"], english=FakeEnglish())
    with pytest.raises(AsrError, match="not supported"):
        RouterTranscriber(["te", "xx"], lid=FakeLid([]), worker_cmd=[sys.executable, "fake.py"], english=FakeEnglish())
    with pytest.raises(ValueError, match="decoder"):
        RouterTranscriber(
            ["te", "en"], decoder="bogus", lid=FakeLid([]),
            worker_cmd=[sys.executable, "fake.py"], english=FakeEnglish(),
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EDITOR_INDIC_PYTHON", raising=False)
    with pytest.raises(AsrError, match="venv-indic"):
        RouterTranscriber(["te", "en"], lid=FakeLid([]), english=FakeEnglish())


def test_router_lid_exception_is_asrerror(fake_router_env):
    fake_router_env.mock_audio(10.0, [(0.0, 2.0)])

    class BoomLid:
        def identify(self, audio, allowed):
            raise RuntimeError("boom")

    t = RouterTranscriber(["te", "en"], lid=BoomLid(), worker_cmd=fake_router_env.worker_cmd, english=FakeEnglish())
    with pytest.raises(AsrError, match="language ID failed"):
        t.transcribe("dummy.mp4")


def test_router_splits_long_piece_windows(fake_router_env, monkeypatch):
    # 20s span should become <= 8s routing pieces.
    fake_router_env.mock_audio(30.0, [(0.0, 20.0)])
    fake_router_env.set_cfg(default_text="word")
    seen = {}

    class Lid:
        def identify(self, audio, allowed):
            seen.setdefault("n", 0)
            seen["n"] += 1
            return ("te", 0.99)

    t = RouterTranscriber(["te", "en"], lid=Lid(), worker_cmd=fake_router_env.worker_cmd, english=FakeEnglish())
    t.transcribe("dummy.mp4")
    assert seen["n"] >= 3
    # Each routed piece should be <= ROUTER_MAX_PIECE_S
    for call in fake_router_env.calls():
        assert all(d <= ROUTER_MAX_PIECE_S + 1e-3 for d in call["durations"])


def test_cli_router_validation_cache_and_lang_segments(monkeypatch, tmp_path, capsys):
    import editor.index.__main__ as cli
    from editor.index import pipeline

    # validation uses the real RouterTranscriber (it validates languages before loading models)
    rc = cli.main(["v.mp4", "--asr", "--engine", "router", "--languages", "te", "-o", str(tmp_path / "x.json")])
    assert rc == 2
    err = capsys.readouterr().err.lower()
    assert "router asr error" in err and "at least 2" in err

    seen = []
    built = []

    class FakeRouter:
        def __init__(self, **kw):
            built.append(kw)
            self.last_lang_segments = [LangSpan(s=0.0, e=1.0, lang="te", conf=0.9, engine="indic-ctc")]

        def transcribe(self, path):
            return [Word(w="hi", s=0.0, e=0.5, lang="te")]

    def fake_build(*args, **kwargs):
        seen.append(kwargs["cache_params"])
        idx = MediaIndex(source_id="v1", duration_s=1.0)
        return idx

    monkeypatch.setattr(cli, "RouterTranscriber", FakeRouter)
    monkeypatch.setattr(cli, "build_index", fake_build)
    monkeypatch.setattr(pipeline, "transcript_gap", lambda _: None)

    out = tmp_path / "ok.json"
    assert cli.main([
        "v.mp4", "--asr", "--engine", "router", "--languages", "te,en",
        "--decoder", "rnnt", "--lid-model", "tiny", "--lid-min-conf", "0.7",
        "--indic-python", sys.executable, "-o", str(out),
    ]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["lang_segments"][0]["lang"] == "te"
    assert payload["lang_segments"][0]["engine"] == "indic-ctc"

    # cache key includes router params (order of languages is normalized by CLI)
    base = seen[-1]["asr"]
    key_a = cache_mod.make_key(media_hash="same", stage="asr", params=base)
    changed = dict(base)
    changed["lid_model"] = "small"
    key_b = cache_mod.make_key(media_hash="same", stage="asr", params=changed)
    changed2 = dict(base)
    changed2["languages"] = ["en", "hi", "te"]
    key_c = cache_mod.make_key(media_hash="same", stage="asr", params=changed2)
    changed3 = dict(base)
    changed3["lid_min_conf"] = 0.5
    key_d = cache_mod.make_key(media_hash="same", stage="asr", params=changed3)
    changed4 = dict(base)
    changed4["english_model"] = "medium"
    key_e = cache_mod.make_key(media_hash="same", stage="asr", params=changed4)
    assert len({key_a, key_b, key_c, key_d, key_e}) == 5
    assert built[0]["english_model"] == base["english_model"]
    assert built[0]["min_conf"] == 0.7
    assert built[0]["lid_model"] == "tiny"


def test_old_index_json_without_lang_segments_loads():
    payload = {
        "source_id": "old1",
        "duration_s": 12.0,
        "words": [{"s": 0.0, "e": 0.5, "w": "hello", "lang": "en"}],
        "silences": [],
    }
    idx = MediaIndex.model_validate(payload)
    assert idx.lang_segments == []
    assert idx.words[0].lang == "en"
