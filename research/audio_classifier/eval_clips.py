## WHY: Compare the current silence rule against the two classifiers on my own clips
## WHAT: Reads a hand-written label file, evaluates per-class F1 and deleted music/singing seconds
## RAISES: FileNotFoundError/ValueError on missing clips or malformed labels
## CHANGE HERE: Label aliases, window size, baseline ffmpeg args, report format
"""Evaluate silence rule / zero-shot AudioSet / trained head on a folder of clips.

Label file: one line per interval, `file,start,end,label` (CSV, no header required).
`file` is relative to --clips-dir (or just the filename); `label` is
`speech`, `music` (or `singing`), or `noise`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from extract_embeddings import SR, load_audio
from train_eval import LABELS, confusion, per_class_f1

MUSIC_ALIASES = {"music", "singing", "song"}
ALIASES = {"speech": "speech", "talk": "speech", "music": "music",
           "singing": "music", "song": "music", "noise": "noise", "silence": "noise"}


def parse_label_file(path: Path, clips_dir: Path) -> dict[str, list[dict]]:
    """Parse `file,start,end,label` CSV into {file_key: [{s,e,label}]}."""
    out: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for lineno, row in enumerate(csv.reader(f), 1):
            if not row or not any(c.strip() for c in row) or row[0].lstrip().startswith("#"):
                continue
            if len(row) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 columns, got {len(row)}")
            name, s, e, lab = [c.strip() for c in row]
            if lab.lower() not in ALIASES:
                raise ValueError(f"{path}:{lineno}: unknown label {lab!r}")
            p = Path(name)
            key = str((p if p.is_absolute() else clips_dir / p).resolve())
            out.setdefault(key, []).append(
                {"s": float(s), "e": float(e), "label": ALIASES[lab.lower()]}
            )
    return out


def silence_rule_spans(path: str, duration_s: float, *, noise_db: float = -35.0,
                       min_s: float = 0.4) -> list[tuple[float, float, str]]:
    """Current ffmpeg silencedetect rule, inverted into 3-class spans.

    Silence -> 'noise' (would be deleted), non-silence -> 'speech'
    (the rule cannot recognise music, so music is never predicted as music).
    """
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn",
           "-af", f"silencedetect=noise={noise_db}dB:d={min_s}", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"silencedetect failed: {proc.stderr[-400:]}")
    import re
    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*(-?\d+(?:\.\d+)?)", proc.stderr)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*(-?\d+(?:\.\d+)?)", proc.stderr)]
    sil: list[tuple[float, float]] = []
    open_s: float | None = None
    # Pair events in order of appearance.
    events = sorted([("s", v) for v in starts] + [("e", v) for v in ends], key=lambda x: x[1])
    for kind, v in events:
        if kind == "s" and open_s is None:
            open_s = max(0.0, v)
        elif kind == "e" and open_s is not None:
            e = min(duration_s, v)
            if e > open_s:
                sil.append((open_s, e))
            open_s = None
    if open_s is not None and duration_s > open_s:
        sil.append((open_s, duration_s))
    spans: list[tuple[float, float, str]] = []
    cur = 0.0
    for s, e in sil:
        if s > cur:
            spans.append((cur, s, "speech"))
        spans.append((s, e, "noise"))
        cur = e
    if cur < duration_s:
        spans.append((cur, duration_s, "speech"))
    return spans


def label_at(spans: list[tuple[float, float, str]], s: float, e: float) -> str | None:
    """Label for a query interval: the span with the largest time overlap."""
    best, best_ov = None, 0.0
    for a, b, lab in spans:
        ov = max(0.0, min(b, e) - max(a, s))
        if ov > best_ov:
            best, best_ov = lab, ov
    return best


def truth_at(rows: list[dict], s: float, e: float) -> str | None:
    return label_at([(r["s"], r["e"], r["label"]) for r in rows], s, e)


def deleted_music_s(truth: list[dict], spans: list[tuple[float, float, str]]) -> tuple[float, float]:
    """Return (total_music_s, music_seconds_labelled_noise_would_be_deleted)."""
    total = 0.0
    deleted = 0.0
    for r in truth:
        if r["label"] != "music":
            continue
        dur = max(0.0, r["e"] - r["s"])
        total += dur
        for a, b, lab in spans:
            if lab == "noise":
                deleted += max(0.0, min(b, r["e"]) - max(a, r["s"]))
    return total, min(total, deleted)


def f1_report(y_true: list[int], y_pred: list[int]) -> dict:
    if not y_true:
        return {"n": 0, "per_class": {}, "macro_f1": None, "confusion_matrix": []}
    cm = confusion(np.array(y_true), np.array(y_pred), n_classes=len(LABELS))
    per, macro = per_class_f1(cm)
    return {"n": len(y_true), "per_class": per, "macro_f1": macro,
            "confusion_matrix": cm.tolist(), "labels": LABELS}


def evaluate(clips_dir: Path, label_file: Path, *, out_dir: Path,
             methods: dict[str, callable] | None = None, win_s: float = 3.0,
             noise_db: float = -35.0, min_s: float = 0.4) -> dict:
    """Run all methods on clips in the label file; write results.json + results.md."""
    truth = parse_label_file(label_file, clips_dir)
    if methods is None:
        from head import DEFAULT_HEAD
        from head import label_audio as head_label
        from zero_shot_audioset import DEFAULT_MODEL
        from zero_shot_audioset import label_audio as zs_label

        methods = {
            "silence_rule": lambda p, d: silence_rule_spans(p, d, noise_db=noise_db, min_s=min_s),
            "zero_shot_audioset": lambda p, d: zs_label(p, DEFAULT_MODEL, hop_s=win_s),
            "trained_head": lambda p, d: head_label(p, DEFAULT_HEAD, hop_s=win_s),
        }
    y_true: dict[str, list[int]] = {m: [] for m in methods}
    y_pred: dict[str, list[int]] = {m: [] for m in methods}
    window_errors: dict[str, list[dict]] = {m: [] for m in methods}
    elapsed: dict[str, float] = {m: 0.0 for m in methods}
    per_file: dict[str, dict] = {}
    errors: list[str] = []
    total_audio_s = 0.0

    for key, rows in sorted(truth.items()):
        if not Path(key).exists():
            errors.append(f"missing clip: {key}")
            continue
        arr = load_audio(key)
        dur = len(arr) / SR
        total_audio_s += dur
        preds = {}
        for name, fn in methods.items():
            t0 = time.perf_counter()
            try:
                preds[name] = fn(key, dur)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} failed on {Path(key).name}: {exc}")
                preds[name] = []
            elapsed[name] += time.perf_counter() - t0
        info = {"music_total_s": 0.0, "deleted_music_s": {}}
        for name, spans in preds.items():
            total_m, deleted_m = deleted_music_s(rows, spans)
            info["music_total_s"] = total_m
            info["deleted_music_s"][name] = round(deleted_m, 3)
        per_file[Path(key).name] = info

        for s in np.arange(0.0, dur, win_s):
            e = min(dur, s + win_s)
            gt = truth_at(rows, float(s), float(e))
            if gt is None:
                continue
            yi = LABELS.index(gt)
            for name, spans in preds.items():
                pred = label_at(spans, float(s), float(e))
                if pred is None:
                    continue
                y_true[name].append(yi)
                y_pred[name].append(LABELS.index(pred))
                if pred != gt:
                    window_errors[name].append({
                        "file": Path(key).name, "start": round(float(s), 3),
                        "end": round(float(e), 3), "true": gt, "pred": pred,
                    })

    timing = {m: {"total_s": round(elapsed[m], 2),
                  "sec_per_audio_min": round(elapsed[m] / (total_audio_s / 60.0), 2)
                  if total_audio_s else None} for m in methods}
    result = {
        "clips_dir": str(clips_dir), "label_file": str(label_file),
        "win_s": win_s, "noise_db": noise_db, "min_s": min_s,
        "methods": {m: f1_report(y_true[m], y_pred[m]) for m in methods},
        "timing": timing, "window_errors": window_errors,
        "per_file": per_file, "errors": errors,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_clips.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(result, out_dir / "eval_clips.md")
    return result


def write_report(res: dict, path: Path) -> None:
    names = list(res["methods"])
    lines = ["# Clip evaluation", "", "## Per-class F1 (3 s windows)", ""]
    for name, rep in res["methods"].items():
        lines.append(f"### {name} (n={rep['n']}, macro F1={rep['macro_f1']})")
        lines.append("")
        lines.append("| class | precision | recall | f1 | support |")
        lines.append("|---|---:|---:|---:|---:|")
        for lab in LABELS:
            r = rep.get("per_class", {}).get(lab)
            if r:
                lines.append(f"| {lab} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
        lines.append(f"| confusion | {rep.get('confusion_matrix')} | | | |")
        lines.append("")
    lines += ["## Music/singing deleted by each method (seconds)", "",
              "| file | music_total_s | " + " | ".join(names) + " |",
              "|---|---:|" + "|".join(["---:"] * len(names)) + "|"]
    totals = {m: 0.0 for m in names}
    total_m = 0.0
    for fname, info in sorted(res["per_file"].items()):
        total_m += info["music_total_s"]
        vals = []
        for m in names:
            v = info["deleted_music_s"].get(m, 0.0)
            totals[m] += v
            vals.append(f"{v:.3f}")
        lines.append(f"| {fname} | {info['music_total_s']:.3f} | " + " | ".join(vals) + " |")
    lines.append(f"| **TOTAL** | {total_m:.3f} | " + " | ".join(f"{totals[m]:.3f}" for m in names) + " |")
    lines.append("")
    if res["errors"]:
        lines += ["## Errors", ""] + [f"- {e}" for e in res["errors"]] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--labels", required=True, help="CSV: file,start,end,label")
    ap.add_argument("--out", default="research/audio_classifier/runs/clips_eval")
    ap.add_argument("--head-model", default=None, help="path to trained head.joblib")
    ap.add_argument("--zeroshot-model", default=None)
    ap.add_argument("--small", action="store_true", help="use smaller AudioSet AST checkpoint")
    ap.add_argument("--encoder", default=None, help="AST embedding encoder for head")
    ap.add_argument("--device", default="cpu", help="torch device for AST / head encoder")
    ap.add_argument("--win-s", type=float, default=3.0)
    ap.add_argument("--noise-db", type=float, default=-35.0)
    ap.add_argument("--min-s", type=float, default=0.4)
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--skip-head", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)

    import head as head_mod
    from zero_shot_audioset import DEFAULT_MODEL, SMALL_MODEL, AudioSetZeroShot
    from zero_shot_audioset import label_audio as zs_label

    methods: dict[str, callable] = {
        "silence_rule": lambda p, d: silence_rule_spans(p, d, noise_db=args.noise_db, min_s=args.min_s),
    }
    if not args.skip_zeroshot:
        zm = SMALL_MODEL if args.small else (args.zeroshot_model or DEFAULT_MODEL)
        zs = AudioSetZeroShot(zm, device=args.device)
        methods["zero_shot_audioset"] = lambda p, d: zs_label(
            p, zm, device=args.device, hop_s=args.win_s, embedder=zs
        )
    if not args.skip_head:
        hm = args.head_model or str(head_mod.DEFAULT_HEAD)
        enc = args.encoder or head_mod.DEFAULT_ENCODER
        hmodel = head_mod.TrainedHead(hm, encoder_model=enc, device=args.device)
        methods["trained_head"] = lambda p, d: [
            (s, e, lab) for s, e, lab, _ in head_mod.label_audio(
                p, hm, hop_s=args.win_s, device=args.device, encoder_model=enc, head=hmodel
            )
        ]
    res = evaluate(Path(args.clips_dir), Path(args.labels), out_dir=out_dir, methods=methods,
                   win_s=args.win_s, noise_db=args.noise_db, min_s=args.min_s)
    print(json.dumps({m: {"macro_f1": r["macro_f1"], "n": r["n"]} for m, r in res["methods"].items()}, indent=2))
    print("report:", out_dir / "eval_clips.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
