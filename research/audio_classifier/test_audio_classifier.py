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


def test_audioset_label_mapping_and_scores():
    from zero_shot_audioset import class_scores, group_indices, map_audioset_label
    assert map_audioset_label("Singing") == "music"
    assert map_audioset_label("Music") == "music"
    assert map_audioset_label("Acoustic guitar") == "music"
    assert map_audioset_label("Male speech, man speaking") == "speech"
    assert map_audioset_label("Speech synthesizer") == "speech"
    assert map_audioset_label("White noise") == "noise"
    id2label = {0: "Music", 1: "Singing", 2: "Male speech", 3: "White noise"}
    groups = group_indices(id2label)
    assert groups == {"speech": [2], "music": [0, 1], "noise": [3]}
    logits = np.array([[5.0, 4.0, -5.0, -5.0], [-5.0, -5.0, 5.0, -5.0]], dtype=np.float32)
    scores = class_scores(logits, groups)
    assert scores.shape == (2, 3)
    assert scores.argmax(axis=1).tolist() == [1, 0]  # music, speech


def test_zero_shot_label_audio_with_fake_model(tmp_path, monkeypatch):
    import wave
    import zero_shot_audioset as zs
    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(b"\x00\x00" * SR * 3)

    class FakeModel:
        def __init__(self, *a, **k): pass
        def predict(self, chunks):
            return ["music"] * len(chunks), np.zeros((len(chunks), 3), np.float32)

    monkeypatch.setattr(zs, "AudioSetZeroShot", FakeModel)
    spans = zs.label_audio(str(audio), hop_s=1.5)
    assert spans and all(lab == "music" for _, _, lab in spans)
    assert spans[0][0] == 0.0
    assert spans[-1][1] <= 3.0 + 1e-6


def test_parse_label_file_aliases_and_comments(tmp_path):
    from eval_clips import parse_label_file
    clips = tmp_path / "clips"
    clips.mkdir()
    lf = tmp_path / "labels.csv"
    lf.write_text("# comment\n\nclip.wav,0,3,singing\nclip.wav,3,6,speech\n", encoding="utf-8")
    out = parse_label_file(lf, clips)
    key = str((clips / "clip.wav").resolve())
    assert [r["label"] for r in out[key]] == ["music", "speech"]


def test_eval_clips_deleted_music_and_f1(tmp_path):
    import math, wave
    import eval_clips as ec
    clips = tmp_path / "clips"
    clips.mkdir()
    audio = clips / "clip.wav"
    # 0-3 quiet music (-60 dB), 3-6 loud speech-like tone, 6-9 silence
    with wave.open(str(audio), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        for i in range(SR * 9):
            t = i / SR
            amp = 0.001 if t < 3 else (0.2 if t < 6 else 0.0)
            v = int(amp * 32767 * math.sin(2 * math.pi * 440 * t))
            wf.writeframes(v.to_bytes(2, "little", signed=True))
    lf = tmp_path / "labels.csv"
    lf.write_text("clip.wav,0,3,music\nclip.wav,3,6,speech\nclip.wav,6,9,noise\n", encoding="utf-8")
    content = lambda p, d: [(0.0, 3.0, "music"), (3.0, 6.0, "speech"), (6.0, 9.0, "noise")]
    res = ec.evaluate(clips, lf, out_dir=tmp_path / "out",
                      methods={"silence_rule": ec.silence_rule_spans, "content": content},
                      win_s=3.0)
    assert res["errors"] == []
    # baseline energy rule deletes the quiet music; content method keeps it
    assert res["per_file"]["clip.wav"]["music_total_s"] == 3.0
    assert res["per_file"]["clip.wav"]["deleted_music_s"]["silence_rule"] > 2.5
    assert res["per_file"]["clip.wav"]["deleted_music_s"]["content"] == 0.0
    assert res["methods"]["content"]["macro_f1"] == 1.0
    assert (tmp_path / "out" / "eval_clips.json").exists()
    assert (tmp_path / "out" / "eval_clips.md").exists()


def test_make_test_clips_fake_sources(tmp_path):
    import wave
    import make_test_clips as mtc
    from eval_clips import parse_label_file

    def write_tone(p, freq, dur=1.0):
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
            for i in range(int(dur * SR)):
                v = int(0.15 * 32767 * __import__("math").sin(2 * 3.14159 * freq * i / SR))
                wf.writeframes(v.to_bytes(2, "little", signed=True))

    speech = tmp_path / "data/LibriSpeech/dev-clean/1/1"
    music = tmp_path / "music"
    out = tmp_path / "my_clips"
    for i in range(3):
        write_tone(speech / f"s{i}.wav", 180 + 40 * i)
        write_tone(music / f"m{i}.wav", 330 + 50 * i)
    summary = mtc.build_clips(
        speech_root=tmp_path / "data/LibriSpeech/dev-clean", music_dir=music, out_dir=out,
        seed=0, n=2, min_dur_s=4.0, max_dur_s=6.0, seg_min_s=1.0, seg_max_s=2.0,
        gap_min_s=0.1, gap_max_s=0.2,
    )
    assert summary["clips"] == 2
    mp4s = sorted(out.glob("*.mp4"))
    assert len(mp4s) == 2
    truth = parse_label_file(out / "labels.csv", out)
    assert len(truth) == 2
    for rows in truth.values():
        assert rows == sorted(rows, key=lambda r: r["s"])
        assert {r["label"] for r in rows} <= {"speech", "music", "noise", "silence"}
        assert rows[0]["s"] == 0.0
    meta = __import__("json").loads((out / "meta.json").read_text(encoding="utf-8"))
    assert all("speech_with_music" in seg for segs in meta["segments"].values() for seg in segs)


def test_trained_head_load_and_merge(monkeypatch):
    import sys, types
    import head as head_mod

    class FakeScaler:
        def transform(self, x): return x

    class FakeMLP:
        def predict_proba(self, x): return np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1]], np.float32)

    fake_joblib = types.ModuleType("joblib")
    fake_joblib.load = lambda p: (FakeScaler(), FakeMLP(), ["speech", "music", "noise"])
    monkeypatch.setitem(sys.modules, "joblib", fake_joblib)

    class FakeEmbedder:
        def __init__(self, *a, **k): pass
        def embed(self, chunks): return np.zeros((len(chunks), 768), np.float32)

    h = head_mod.TrainedHead("fake.joblib", embedder=FakeEmbedder())
    labs, conf = h.predict([np.zeros(100, np.float32), np.zeros(100, np.float32)])
    assert labs == ["music", "music"]
    assert conf.shape == (2,)

    class FixedHead:
        def predict(self, chunks):
            return ["music"] * len(chunks), np.full(len(chunks), 0.75, np.float32)

    monkeypatch.setattr(head_mod, "load_audio", lambda path: np.zeros(SR * 6, np.float32))
    spans = head_mod.label_audio("a.wav", hop_s=3.0, head=FixedHead())
    assert spans == [(0.0, 6.0, "music", 0.75)]
