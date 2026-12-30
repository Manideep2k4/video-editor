## WHY: Train/evaluate a tiny head on frozen audio embeddings for speech/music/noise
## WHAT: Loads cached .npy embeddings, trains a small MLP, reports F1/confusion and baseline
## RAISES: FileNotFoundError when features missing; ValueError on bad data
## CHANGE HERE: Model head, training hyperparams, baseline rule, report format
"""Train a small classifier on cached embeddings and evaluate it.

Baseline: ffmpeg silencedetect energy rule mapped to keep/cut; music cut by baseline
is counted as a false cut. This shows why the content classifier is needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LABELS = ["speech", "music", "noise"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load_split(features_root: Path, split: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    xs, ys, meta = [], [], []
    for label in LABELS:
        d = features_root / split / label
        if not d.exists():
            continue
        for p in sorted(d.glob("*.npy")):
            xs.append(np.load(p).astype(np.float32))
            ys.append(L2I[label])
            mpath = p.with_suffix(".json")
            meta.append(json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"path": str(p), "label": label})
    if not xs:
        return np.zeros((0, 1), np.float32), np.zeros((0,), np.int64), []
    return np.stack(xs), np.array(ys, dtype=np.int64), meta


def standardize(train_x: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu = train_x.mean(axis=0, keepdims=True)
    sd = train_x.std(axis=0, keepdims=True) + 1e-6
    return (x - mu) / sd


class MLP:
    def __init__(self, in_dim: int, hidden: int = 128, n_classes: int = 3, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.1, (in_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros((hidden,), np.float32)
        self.w2 = rng.normal(0, 0.1, (hidden, n_classes)).astype(np.float32)
        self.b2 = np.zeros((n_classes,), np.float32)

    def forward(self, x):
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0)
        logits = h @ self.w2 + self.b2
        return logits, h, z1

    def predict(self, x):
        logits, _, _ = self.forward(x)
        return logits.argmax(axis=1)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_mlp(x, y, *, epochs=200, lr=0.05, seed=7, l2=1e-3):
    rng = np.random.default_rng(seed)
    model = MLP(x.shape[1], seed=seed)
    n = len(x)
    # class weights
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float32)
    weights = n / (len(LABELS) * np.maximum(counts, 1))
    for ep in range(epochs):
        idx = rng.permutation(n)
        xb, yb = x[idx], y[idx]
        logits, h, z1 = model.forward(xb)
        probs = softmax(logits)
        # cross entropy grad
        grad = probs
        grad[np.arange(n), yb] -= 1
        grad /= n
        # weight by class
        w = weights[yb][:, None]
        grad *= w
        gw2 = h.T @ grad + l2 * model.w2
        gb2 = grad.sum(axis=0)
        dh = grad @ model.w2.T
        dz1 = dh * (z1 > 0)
        gw1 = xb.T @ dz1 + l2 * model.w1
        gb1 = dz1.sum(axis=0)
        model.w2 -= lr * gw2.astype(np.float32)
        model.b2 -= lr * gb2.astype(np.float32)
        model.w1 -= lr * gw1.astype(np.float32)
        model.b1 -= lr * gb1.astype(np.float32)
    return model


def confusion(y_true, y_pred, n_classes=None):
    n_classes = len(LABELS) if n_classes is None else n_classes
    m = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def per_class_f1(cm: np.ndarray):
    out = {}
    for i, label in enumerate(LABELS):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[label] = {"precision": prec, "recall": rec, "f1": f1, "support": int(cm[i, :].sum())}
    macro = sum(v["f1"] for v in out.values()) / len(out)
    return out, macro


def baseline_silence_label(path: str, start_s: float = 0.0, win_s: float = 3.0, noise_db: float = -35.0) -> str:
    """Return 'silence' if ffmpeg silencedetect marks the whole window as silence, else 'non_silence'."""
    import subprocess
    cmd = [
        "ffmpeg", "-v", "info", "-ss", str(start_s), "-t", str(win_s), "-i", path,
        "-af", f"silencedetect=noise={noise_db}dB:d=0.3", "-f", "null", "-"
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    err = proc.stderr
    # parse simple: if a silence_start exists and covers most of window, call silence
    import re
    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*(-?\d+(?:\.\d+)?)", err)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*(-?\d+(?:\.\d+)?)", err)]
    # compute silence duration
    dur = 0.0
    for s, e in zip(starts, ends):
        dur += max(0.0, e - max(0.0, s))
    # if started but not ended, assume to window end
    if len(starts) > len(ends):
        dur += max(0.0, win_s - max(0.0, starts[-1]))
    return "silence" if dur >= win_s * 0.7 else "non_silence"


def evaluate_baseline(meta: list[dict], *, win_s: float = 3.0, noise_db: float = -35.0) -> dict:
    rows = []
    for m in meta:
        path = m.get("path")
        start = float(m.get("start_s", 0.0))
        if not path or not Path(path).exists():
            continue
        pred = baseline_silence_label(path, start_s=start, win_s=win_s, noise_db=noise_db)
        rows.append({"true": m.get("label"), "pred": pred})
    # baseline can only say silence/non-silence; it never detects "music" as keepable.
    # harmful case: music labelled as silence (would be cut).
    total_music = sum(1 for r in rows if r["true"] == "music")
    music_cut = sum(1 for r in rows if r["true"] == "music" and r["pred"] == "silence")
    total_speech = sum(1 for r in rows if r["true"] == "speech")
    speech_cut = sum(1 for r in rows if r["true"] == "speech" and r["pred"] == "silence")
    total_noise = sum(1 for r in rows if r["true"] == "noise")
    noise_cut = sum(1 for r in rows if r["true"] == "noise" and r["pred"] == "silence")
    return {
        "n": len(rows),
        "music_total": total_music,
        "music_wrongly_silenced": music_cut,
        "music_wrongly_silenced_rate": (music_cut / total_music) if total_music else None,
        "speech_total": total_speech,
        "speech_wrongly_silenced": speech_cut,
        "noise_total": total_noise,
        "noise_marked_silence": noise_cut,
        "note": "silencedetect is energy-only; it cannot distinguish music from silence.",
    }


def save_model(model: MLP, mu: np.ndarray, sd: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w1=model.w1, b1=model.b1, w2=model.w2, b2=model.b2, mu=mu, sd=sd, labels=np.array(LABELS))


def load_model(path: Path) -> tuple[MLP, np.ndarray, np.ndarray, list[str]]:
    d = np.load(path, allow_pickle=False)
    model = MLP(d["w1"].shape[0], d["w1"].shape[1], d["w2"].shape[1])
    model.w1, model.b1, model.w2, model.b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    labels = [str(x) for x in d["labels"]]
    return model, d["mu"], d["sd"], labels


def run(features_root: Path, out_dir: Path, *, seed: int = 7, epochs: int = 200, noise_db: float = -35.0) -> dict:
    xtr, ytr, _ = load_split(features_root, "train")
    xde, yde, mde = load_split(features_root, "dev")
    xte, yte, mte = load_split(features_root, "test")
    if len(xtr) == 0:
        raise FileNotFoundError(f"no training features under {features_root}")

    mu = xtr.mean(axis=0, keepdims=True)
    sd = xtr.std(axis=0, keepdims=True) + 1e-6
    xtrn = (xtr - mu) / sd
    xden = ((xde - mu) / sd) if len(xde) else xde
    xten = ((xte - mu) / sd) if len(xte) else xte

    model = train_mlp(xtrn, ytr, epochs=epochs, seed=seed)
    save_model(model, mu, sd, out_dir / "model.npz")

    def eval_split(x, y):
        if len(x) == 0:
            return {"n": 0, "per_class": {}, "macro_f1": None, "confusion_matrix": []}
        pred = model.predict(x)
        cm = confusion(y, pred)
        per, macro = per_class_f1(cm)
        return {"n": len(x), "per_class": per, "macro_f1": macro,
                "confusion_matrix": cm.tolist(), "labels": LABELS}

    dev = eval_split(xden, yde)
    test = eval_split(xten, yte)
    baseline = evaluate_baseline(mte or mde, noise_db=noise_db)

    result = {
        "seed": seed, "epochs": epochs, "features_root": str(features_root),
        "train_n": len(xtr), "dev": dev, "test": test,
        "baseline_silencedetect": baseline,
        "notes": [
            "Classifier trained on frozen wav2vec2-base mean-pooled embeddings + small MLP.",
            "Baseline is ffmpeg silencedetect energy rule; it cannot label music as non-silence.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_results_md(result, out_dir / "results.md")
    return result


def write_results_md(result: dict, path: Path) -> None:
    lines = ["# Audio classifier results", "", "## Setup", ""]
    lines += [f"- seed: {result['seed']}", f"- epochs: {result['epochs']}", f"- train_n: {result['train_n']}", ""]
    lines += ["## Per-class F1 (test split)", "", "| class | precision | recall | f1 | support |", "|---|---:|---:|---:|---:|"]
    test = result["test"]
    for label in LABELS:
        row = test.get("per_class", {}).get(label)
        if row:
            lines.append(f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['support']} |")
    lines.append(f"| macro |  |  | {test.get('macro_f1', 0):.3f} | {test.get('n',0)} |")
    lines += ["", "## Confusion matrix (test, rows=true cols=pred)", "", "```", str(test.get("confusion_matrix")), "```", ""]
    b = result["baseline_silencedetect"]
    lines += ["## Baseline (ffmpeg silencedetect)", "", f"- n: {b.get('n')}", f"- music wrongly silenced: {b.get('music_wrongly_silenced')}/{b.get('music_total')} ({b.get('music_wrongly_silenced_rate')})", f"- speech wrongly silenced: {b.get('speech_wrongly_silenced')}/{b.get('speech_total')}", f"- noise marked silence: {b.get('noise_marked_silence')}/{b.get('noise_total')}", f"- note: {b.get('note')}", ""]
    lines += ["## Honest limitations", "",
              "1. Smoke run uses LibriSpeech dev-clean speech + synthetic music/noise (MUSAN ignored/unavailable here), so real-world music/singing/generalization is unproven.",
              "2. Baseline is evaluated on windowed clips with a simple silence-duration rule, not full `cut_silence` timeline behavior; AMI/own-clip manual checks still needed.",
              "3. Encoder is frozen wav2vec2-base (speech-oriented); music/noise embeddings may be suboptimal vs an AudioSet-trained encoder (YAMNet/PANNs/AST) and needs a proper dataset for confidence.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="research/audio_classifier/features")
    ap.add_argument("--out", default="research/audio_classifier/runs/baseline")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--noise-db", type=float, default=-35.0)
    args = ap.parse_args(argv)
    res = run(Path(args.features), Path(args.out), seed=args.seed, epochs=args.epochs, noise_db=args.noise_db)
    print(json.dumps({"train_n": res["train_n"], "test_macro_f1": res["test"].get("macro_f1"), "baseline": res["baseline_silencedetect"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
