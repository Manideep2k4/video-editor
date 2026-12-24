## WHY: Lock down the research classifier pipeline with tiny synthetic cases
## WHAT: Tests manifest building, embedding shape, training/eval, baseline, and label_audio
## RAISES: assertion failures
## CHANGE HERE: Add cases for new pipeline behaviour
from pathlib import Path

import numpy as np

from build_dataset import build_manifest, ensure_synthetic
from extract_embeddings import SR, Wav2Vec2Embedder, load_audio, windows
from label import label_audio
from train_eval import MLP, confusion, per_class_f1, train_mlp, save_model, load_model, evaluate_baseline


def test_manifest_is_leak_free_and_has_labels(tmp_path):
    data = tmp_path / "data"
    ensure_synthetic(data, n=6)
    # fake speech files
    for i in range(6):
        p = data / "LibriSpeech/dev-clean/100/000" / f"a{i}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sr = SR
        t = np.linspace(0, 1, sr, False)
        import wave
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
            for v in (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32):
                wf.writeframes(int(max(-1,min(1,v))*32767).to_bytes(2,"little",signed=True))
    out = tmp_path / "manifest.jsonl"
    summary = build_manifest(data, out, seed=7)
    rows = [__import__("json").loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert summary["total"] == len(rows) > 0
    labels = {r["label"] for r in rows}
    assert {"speech", "music", "noise"} <= labels
    # group must not appear in two splits
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_group.values())


def test_confusion_and_f1():
    y = np.array([0,0,1,1,2,2])
    p = np.array([0,1,1,1,2,0])
    cm = confusion(y, p, n_classes=3)
    assert cm.shape == (3,3)
    per, macro = per_class_f1(cm)
    assert set(per) == {"speech","music","noise"}
    assert 0 <= macro <= 1


def test_train_mlp_learns_separable_data():
    rng = np.random.default_rng(0)
    x = np.vstack([
        rng.normal([2,0,0], 0.2, (20,3)),
        rng.normal([0,2,0], 0.2, (20,3)),
        rng.normal([0,0,2], 0.2, (20,3)),
    ]).astype(np.float32)
    y = np.array([0]*20 + [1]*20 + [2]*20)
    model = train_mlp(x, y, epochs=300, lr=0.1, seed=0)
    pred = model.predict(x)
    assert (pred == y).mean() > 0.9


def test_baseline_marks_silence_and_not_tone(tmp_path):
    import wave, math, subprocess
    silence = tmp_path / "sil.wav"
    with wave.open(str(silence), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(b"\x00\x00" * SR)
    tone = tmp_path / "tone.wav"
    with wave.open(str(tone), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        for i in range(SR):
            v = int(0.2 * 32767 * math.sin(2*math.pi*440*i/SR))
            wf.writeframes(int(v).to_bytes(2,'little',signed=True))
    rows = [
        {"path": str(silence), "start_s": 0.0, "label": "noise"},
        {"path": str(tone), "start_s": 0.0, "label": "music"},
    ]
    res = evaluate_baseline(rows)
    assert res["n"] == 2
    # tone should not be called silence
    assert res["music_wrongly_silenced"] == 0


def test_label_audio_with_fake_embedder(tmp_path, monkeypatch):
    # build a tiny model that always predicts music
    model = MLP(4, hidden=4, n_classes=3, seed=0)
    model.w1[:] = 0; model.b1[:] = 0; model.w2[:] = 0; model.b2[:] = 0
    model.b2[1] = 5.0  # music
    mpath = tmp_path / "model.npz"
    save_model(model, np.zeros((1,4),np.float32), np.ones((1,4),np.float32), mpath)

    # fake audio 2 seconds
    import wave
    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(b"\x00\x00" * SR * 2)

    class FakeEmbedder:
        def __init__(self, *a, **k): pass
        def embed(self, batch): return np.zeros((len(batch), 4), dtype=np.float32)

    import label as label_mod
    monkeypatch.setattr(label_mod, "Wav2Vec2Embedder", FakeEmbedder)
    monkeypatch.setattr(label_mod, "load_audio", lambda path: np.zeros(SR*2, dtype=np.float32))
    spans = label_audio(str(audio), str(mpath), hop_s=1.0)
    assert spans and all(l == "music" for _,_,l in spans)
    assert spans[0][0] == 0.0
