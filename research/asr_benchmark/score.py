## WHY: Turn cached Groq transcripts into comparable accuracy numbers
## WHAT: Normalises text, computes WER/CER and language-ID accuracy, writes markdown + JSON
## RAISES: SystemExit if no reference or run data is present
## CHANGE HERE: Normalisation, metrics and table layout
"""Score research/asr_benchmark/data/runs.jsonl against references.jsonl.

    python research/asr_benchmark/score.py
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parent
MODELS = ("whisper-large-v3", "whisper-large-v3-turbo")
CONDITIONS = ("auto", "allowlist", "forced")
LANGS = ("te", "hi", "en")


def normalise(text: str) -> str:
    """NFC, lowercase, strip punctuation/symbols; keep letters, marks and digits."""
    text = unicodedata.normalize("NFC", text or "").lower()
    keep = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch.isspace():
            keep.append(ch)
        # combining marks (Mc/Mn) stay attached to their letter
        elif cat in ("Mn", "Mc", "Me"):
            keep.append(ch)
        else:
            keep.append(" ")  # punctuation splits words instead of fusing them
    out = "".join(keep)
    return " ".join(out.split())


def _wer_cer(refs: list[str], hyps: list[str]) -> tuple[float | None, float | None]:
    if not refs:
        return None, None
    return jiwer.wer(refs, hyps) * 100.0, jiwer.cer(refs, hyps) * 100.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args(argv)

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = {r["id"]: r for r in (json.loads(l) for l in (data / "references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    runs = [json.loads(l) for l in (data / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (data / "runs.jsonl").is_file() else []
    if not refs:
        print("no references to score; run fetch_fleurs.py first", file=sys.stderr)
        return 1
    if not runs:
        print("warning: no runs.jsonl yet; emitting empty cells", file=sys.stderr)

    # cells[model][condition][lang] = list of (ref_norm, hyp_norm, detected, used)
    cells: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in runs:
        ref = refs.get(r["id"])
        if ref is None:
            continue
        cells[r["model"]][r["condition"]][r["lang"]].append((
            normalise(ref["transcription"]),
            normalise(r.get("text", "")),
            r.get("detected_language"),
            r.get("used_language"),
        ))

    table = []
    summary = {"cells": {}, "language_id": {}, "confusion": {}}
    for model in MODELS:
        for condition in CONDITIONS:
            for lang in LANGS:
                rows = cells[model][condition].get(lang, [])
                wer, cer = _wer_cer([x[0] for x in rows], [x[1] for x in rows])
                key = f"{model}|{condition}|{lang}"
                entry = {"n": len(rows), "wer": wer, "cer": cer}
                summary["cells"][key] = entry
                table.append({
                    "model": model, "condition": condition, "lang": lang,
                    "n": len(rows), "wer": wer, "cer": cer,
                })
            all_rows = [x for lang in LANGS for x in cells[model][condition].get(lang, [])]
            wer, cer = _wer_cer([x[0] for x in all_rows], [x[1] for x in all_rows])
            summary["cells"][f"{model}|{condition}|ALL"] = {"n": len(all_rows), "wer": wer, "cer": cer}
            table.append({
                "model": model, "condition": condition, "lang": "ALL",
                "n": len(all_rows), "wer": wer, "cer": cer,
            })

    # Language-ID accuracy for auto (detected) and allowlist (used)
    confusion: dict = defaultdict(Counter)
    for condition in ("auto", "allowlist"):
        correct = total = 0
        for model in MODELS:
            for lang in LANGS:
                for _ref, _hyp, detected, used in cells[model][condition].get(lang, []):
                    pred = detected if condition == "auto" else used
                    pred = pred or "unknown"
                    correct += int(pred == lang)
                    total += 1
                    if pred != lang:
                        confusion[condition][f"{lang}->{pred}"] += 1
        summary["language_id"][condition] = {
            "accuracy": (100.0 * correct / total) if total else None,
            "correct": correct, "total": total,
        }
    summary["confusion"] = {k: dict(v) for k, v in confusion.items()}

    lines = [
        "# FLEURS ASR accuracy (Groq Whisper)",
        "",
        "| Model | Condition | Language | n | WER % | CER % |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in table:
        wer = f"{row['wer']:.2f}" if row["wer"] is not None else "-"
        cer = f"{row['cer']:.2f}" if row["cer"] is not None else "-"
        lines.append(f"| {row['model']} | {row['condition']} | {row['lang']} | {row['n']} | {wer} | {cer} |")
    lines += ["", "## Language-ID accuracy", ""]
    for cond, d in summary["language_id"].items():
        acc = f"{d['accuracy']:.2f}%" if d["accuracy"] is not None else "-"
        lines.append(f"- {cond}: {acc} ({d['correct']}/{d['total']})")
    lines += ["", "## Misdetection confusion (true -> predicted)", ""]
    for cond, c in summary["confusion"].items():
        lines.append(f"- {cond}: " + (", ".join(f"{k}: {v}" for k, v in sorted(c.items())) or "none"))
    lines.append("")

    (out / "table.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
