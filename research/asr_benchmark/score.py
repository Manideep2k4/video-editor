## WHY: Turn cached Groq transcripts into comparable accuracy numbers
## WHAT: Normalises text, computes WER/CER, LID accuracy and a paired-table over complete clips
## RAISES: SystemExit if no reference data is present
## CHANGE HERE: Normalisation, reference field, paired-cell criteria and table layout
"""Score research/asr_benchmark/data/runs.jsonl against references.jsonl.

    python research/asr_benchmark/score.py --reference raw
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
PAIRED_MODEL = "whisper-large-v3"
PAIRED_CONDITIONS = CONDITIONS
REFERENCE_FIELDS = {"raw": "raw_transcription", "normalised": "transcription"}


def normalise(text: str) -> str:
    """NFC, lowercase, strip punctuation/symbols; keep letters, marks and digits."""
    text = unicodedata.normalize("NFC", text or "").lower()
    keep = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch.isspace():
            keep.append(ch)
        elif cat in ("Mn", "Mc", "Me"):
            keep.append(ch)
        else:
            keep.append(" ")  # punctuation splits words instead of fusing them
    return " ".join("".join(keep).split())


def _wer_cer(refs: list[str], hyps: list[str]) -> tuple[float | None, float | None]:
    if not refs:
        return None, None
    return jiwer.wer(refs, hyps) * 100.0, jiwer.cer(refs, hyps) * 100.0


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument(
        "--reference", choices=list(REFERENCE_FIELDS), default="raw",
        help="FLEURS reference field (default: raw, matching Whisper's raw output before normalisation)",
    )
    args = ap.parse_args(argv)

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_field = REFERENCE_FIELDS[args.reference]
    raw_refs = [json.loads(l) for l in (data / "references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # FLEURS numeric `id` repeats across te_in / hi_in / en_us (and occasionally
    # within one config for the same wav), so dedupe by wav and key by (lang, id).
    by_wav: dict[str, dict] = {}
    for r in raw_refs:
        by_wav[r.get("wav", f"{r.get('lang')}|{r.get('id')}")] = r
    all_refs = list(by_wav.values())
    refs_by_lang: dict[str, dict[str, dict]] = {
        lang: {str(r["id"]): r for r in all_refs if r.get("lang") == lang} for lang in LANGS
    }
    raw_runs = [json.loads(l) for l in (data / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (data / "runs.jsonl").is_file() else []
    if not all_refs:
        print("no references to score; run fetch_fleurs.py first", file=sys.stderr)
        return 1
    if not raw_runs:
        print("warning: no runs.jsonl yet; emitting empty cells", file=sys.stderr)

    # One run per (lang, id, model, condition); last row wins if ever appended twice.
    runs_by_key: dict[tuple, dict] = {}
    for r in raw_runs:
        runs_by_key[(r.get("lang"), str(r.get("id")), r.get("model"), r.get("condition"))] = r

    # cells[model][condition][lang] = list of (ref_norm, hyp_norm, detected, used)
    cells: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_clip: dict = defaultdict(dict)  # (lang, id) -> {(model, condition): (lang, row)}
    for r in runs_by_key.values():
        lang = r.get("lang")
        ref = refs_by_lang.get(lang, {}).get(str(r["id"]))
        if ref is None:
            continue
        row = (
            normalise(ref.get(ref_field, "")),
            normalise(r.get("text", "")),
            r.get("detected_language"),
            r.get("used_language"),
        )
        cells[r["model"]][r["condition"]][lang].append(row)
        by_clip[(lang, str(r["id"]))][(r["model"], r["condition"])] = (lang, row)

    # Paired set: clips with every large-v3 condition done.
    complete = {
        cid: langs_conds for cid, langs_conds in by_clip.items()
        if all((PAIRED_MODEL, c) in langs_conds for c in PAIRED_CONDITIONS)
    }
    complete_counts = Counter(langs_conds[(PAIRED_MODEL, "auto")][0] for langs_conds in complete.values())

    paired = []
    for lang in LANGS:
        for condition in PAIRED_CONDITIONS:
            rows = [
                langs_conds[(PAIRED_MODEL, condition)][1]
                for langs_conds in complete.values()
                if langs_conds[(PAIRED_MODEL, "auto")][0] == lang
            ]
            wer, cer = _wer_cer([x[0] for x in rows], [x[1] for x in rows])
            lid = None if condition == "forced" or not rows else 100.0 * sum(
                1 for x in rows
                if (x[2] if condition == "auto" else x[3]) == lang
            ) / len(rows)
            paired.append({
                "model": PAIRED_MODEL, "condition": condition, "lang": lang,
                "n": len(rows), "wer": wer, "cer": cer, "lid_accuracy": lid,
            })

    all_table = []
    summary: dict = {"reference": args.reference, "reference_field": ref_field, "cells": {}, "paired": paired, "complete_clips": dict(complete_counts), "language_id": {}, "confusion": {}}
    for model in MODELS:
        for condition in CONDITIONS:
            for lang in LANGS:
                rows = cells[model][condition].get(lang, [])
                wer, cer = _wer_cer([x[0] for x in rows], [x[1] for x in rows])
                summary["cells"][f"{model}|{condition}|{lang}"] = {"n": len(rows), "wer": wer, "cer": cer}
                all_table.append({"model": model, "condition": condition, "lang": lang, "n": len(rows), "wer": wer, "cer": cer})
            all_rows = [x for lang in LANGS for x in cells[model][condition].get(lang, [])]
            wer, cer = _wer_cer([x[0] for x in all_rows], [x[1] for x in all_rows])
            summary["cells"][f"{model}|{condition}|ALL"] = {"n": len(all_rows), "wer": wer, "cer": cer}
            all_table.append({"model": model, "condition": condition, "lang": "ALL", "n": len(all_rows), "wer": wer, "cer": cer})

    # Language-ID accuracy for auto (detected) and allowlist (used) over all runs.
    confusion: dict = defaultdict(Counter)
    for condition in ("auto", "allowlist"):
        correct = total = 0
        for model in MODELS:
            for lang in LANGS:
                for _ref, _hyp, detected, used in cells[model][condition].get(lang, []):
                    pred = (detected if condition == "auto" else used) or "unknown"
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
        f"# FLEURS ASR accuracy (Groq Whisper) - reference={args.reference} ({ref_field})",
        "",
        "## Paired table (complete clips with all large-v3 conditions)",
        "",
        f"Complete clips per language: " + ", ".join(f"{lang}: {complete_counts.get(lang, 0)}" for lang in LANGS)
        + f" (total {len(complete)})",
        "",
        "| Language | Condition | n | WER % | CER % | LID accuracy % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in paired:
        lines.append(
            f"| {row['lang']} | {row['condition']} | {row['n']} | "
            f"{_fmt(row['wer'])} | {_fmt(row['cer'])} | {_fmt(row['lid_accuracy'])} |"
        )
    lines += [
        "",
        "## All collected cells",
        "",
        "| Model | Condition | Language | n | WER % | CER % |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in all_table:
        lines.append(
            f"| {row['model']} | {row['condition']} | {row['lang']} | {row['n']} | "
            f"{_fmt(row['wer'])} | {_fmt(row['cer'])} |"
        )
    lines += ["", "## Language-ID accuracy (all collected cells)", ""]
    for cond, d in summary["language_id"].items():
        lines.append(f"- {cond}: {_fmt(d['accuracy'])}% ({d['correct']}/{d['total']})")
    lines += ["", "## Misdetection confusion (true -> predicted)", ""]
    for cond, c in summary["confusion"].items():
        lines.append(f"- {cond}: " + (", ".join(f"{k}: {v}" for k, v in sorted(c.items())) or "none"))
    lines.append("")

    (out / "table.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "table.json").write_text(json.dumps({"paired": paired, "all": all_table}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
