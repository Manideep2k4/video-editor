## WHY: Lock down stage-cache behavior so indexing speedups stay safe
## WHAT: cache key stability, hit/miss/corrupt, concurrent==sequential, checksum skip
import json

from editor.index import cache
from editor.index import audio_head


def test_cache_key_stable_and_sensitive(tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"fake-video")
    h = cache.file_sha256(f)
    k1 = cache.make_key(media_hash=h, stage="asr", params={"model": "small", "lang": None}, version="v1")
    k2 = cache.make_key(media_hash=h, stage="asr", params={"lang": None, "model": "small"}, version="v1")
    k3 = cache.make_key(media_hash=h, stage="asr", params={"model": "small", "lang": "en"}, version="v1")
    k4 = cache.make_key(media_hash=h, stage="silences", params={"model": "small"}, version="v1")
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4


def test_cache_hit_miss_and_corrupt(tmp_path):
    root = tmp_path / "cache"
    key = cache.make_key(media_hash="abc", stage="s", params={"x": 1})
    assert cache.get(root, key) is None
    cache.put(root, key, {"words": [1, 2]})
    assert cache.get(root, key) == {"words": [1, 2]}
    # corrupt
    p = cache._entry_path(root, key)
    p.write_text("{not json", encoding="utf-8")
    assert cache.get(root, key) is None
    # mismatched key
    p.write_text(json.dumps({"key": "other", "value": 1}), encoding="utf-8")
    assert cache.get(root, key) is None


def test_concurrent_build_index_equals_sequential(monkeypatch):
    from editor.index import pipeline
    from editor.index.schema import Span, Word

    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, duration, noise_db=-35.0, min_s=0.4: [Span(s=2.0, e=3.0)])

    class FakeTranscriber:
        name = "fake"
        def transcribe(self, path):
            return [Word(w="hello", s=0.0, e=1.0)]

    def fake_classifier(path):
        return [{"start": 0.0, "end": 1.0, "label": "speech", "conf": 0.9}]

    seq = pipeline.build_index("v1", "fake.mp4", FakeTranscriber(), use_vad=False, audio_classifier=fake_classifier, jobs=1)
    par = pipeline.build_index("v1", "fake.mp4", FakeTranscriber(), use_vad=False, audio_classifier=fake_classifier, jobs=2)
    assert seq.model_dump() == par.model_dump()


def test_audio_head_checksum_mismatch_warns_and_skips(tmp_path, capsys, monkeypatch):
    # create fake head and wrong checksum
    head = tmp_path / "head.joblib"
    head.write_bytes(b"not-a-real-joblib")
    (tmp_path / "head.joblib.sha256").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")

    # stub deps so classify_audio reaches checksum check
    import sys, types
    for name in ("joblib", "numpy", "sklearn", "torch", "transformers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    # make joblib.load exist but checksum should fail before load is meaningful
    real_load = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not load"))
    sys.modules["joblib"].load = real_load

    from editor.index import audio_classes
    out = audio_classes.classify_audio("fake.mp4", head_path=str(head))
    assert out == []
    err = capsys.readouterr().err
    assert "checksum" in err.lower() or "skipped" in err.lower()
