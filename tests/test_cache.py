## WHY: Lock down stage-cache behavior so indexing speedups stay safe
## WHAT: cache key stability, hit/miss/corrupt, concurrent==sequential, checksum skip, atomic put
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from editor.index import cache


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
    import sys
    import types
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


def test_cache_put_atomic_concurrent_same_key_and_failed_replace_cleanup(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    key = cache.make_key(media_hash="m", stage="asr", params={"v": 1})
    values = [{"writer": n, "pad": f"w{n}-" * 2000} for n in range(64)]
    payloads = list(values) * 4

    tmp_names = []
    lock = threading.Lock()
    orig_mkstemp = cache.tempfile.mkstemp

    def recording_mkstemp(*a, **kw):
        fd, name = orig_mkstemp(*a, **kw)
        with lock:
            tmp_names.append(name)
        return fd, name

    monkeypatch.setattr(cache.tempfile, "mkstemp", recording_mkstemp)
    read_errors = []
    expected = cache._entry_path(root, key)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(cache.put, root, key, v) for v in payloads]

        def reader():
            for _ in range(50):
                got_now = cache.get(root, key)
                if got_now is not None and got_now not in values:
                    read_errors.append(got_now)

        r = ex.submit(reader)
        written = [f.result() for f in futures]
        r.result()

    assert read_errors == []
    # Every unique temp file was per-writer, in the same directory, and cleaned up.
    assert len(tmp_names) == len(payloads) == len(set(tmp_names))
    assert all(Path(n).parent == expected.parent for n in tmp_names)
    assert all(p in (None, expected) for p in written)
    assert sum(p is not None for p in written) > len(payloads) // 2
    got = cache.get(root, key)
    assert got in values  # intact JSON from exactly one writer, never a torn mix
    assert list(root.rglob("*.tmp")) == []

    # Failed atomic replace returns None and cleans up its unique temp file.
    def broken_replace(src, dst):
        raise OSError("simulated file lock")

    monkeypatch.setattr(cache.os, "replace", broken_replace)
    assert cache.put(root, key, {"writer": "fail"}) is None
    assert cache.get(root, key) == got  # previous entry untouched
    assert list(root.rglob("*.tmp")) == []


def test_audio_classes_cache_key_includes_head_file_sha256(tmp_path, monkeypatch):
    from editor.index import pipeline

    root = tmp_path / "cache_root"
    monkeypatch.setenv("EDITOR_CACHE_DIR", str(root))
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake video bytes")
    head = tmp_path / "head.joblib"
    head.write_bytes(b"head weights v1")

    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [])
    calls = []

    def classifier(path):
        calls.append(path)
        return [{"start": 0.0, "end": 1.0, "label": "speech", "conf": 0.9}]

    classifier.head_path = str(head)
    cp = {"audio_classes": {"enabled": True, "head_path": str(head)}}

    def run():
        return pipeline.build_index(
            "v1", str(video), None, audio_classifier=classifier,
            cache=cache, cache_params=cp, jobs=3,
        )

    run()
    run()  # same head bytes + same head path -> cache hit
    assert len(calls) == 1

    head.write_bytes(b"head weights v2 - different bytes")  # same path, new sha256
    run()
    assert len(calls) == 2  # cache missed because head_sha256 is part of the key


def test_build_index_hashes_video_once_on_main_thread_before_workers(tmp_path, monkeypatch):
    from editor.index import pipeline
    from editor.index.schema import Word

    video = tmp_path / "v.mp4"
    video.write_bytes(b"abc")
    monkeypatch.setenv("EDITOR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 10.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [])

    real_sha = cache.file_sha256
    sha_calls = []

    def counting_sha(path, **kw):
        sha_calls.append((str(path), threading.current_thread()))
        return real_sha(path, **kw)

    monkeypatch.setattr(cache, "file_sha256", counting_sha)

    class FakeTranscriber:
        def transcribe(self, path):
            return [Word(w="hi", s=0.0, e=0.5)]

    def classifier(path):
        return []

    pipeline.build_index(
        "v1", str(video), FakeTranscriber(), audio_classifier=classifier,
        cache=cache, jobs=4,
    )
    video_hashes = [t for p, t in sha_calls if Path(p) == video]
    assert len(video_hashes) == 1
    assert video_hashes[0] is threading.main_thread()


def test_cli_cache_params_carry_default_head_path():
    import argparse
    from types import SimpleNamespace

    from editor.index.__main__ import _build_cache_params
    from editor.index.audio_head import default_head_path

    args = argparse.Namespace(audio_classes="", device="cpu", asr=False)
    params = _build_cache_params(args, None, SimpleNamespace(head_path=""), None)
    assert params["audio_classes"]["head_path"] == str(default_head_path())
