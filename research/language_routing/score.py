## WHY: Score router language assignment and per-language WER on mixed clips
## WHAT: Compares Word.lang and lang_segments against manifest reference segments (stdlib only)
## RAISES: SystemExit(1) when manifest or router_runs.jsonl is missing
## CHANGE HERE: Matching tolerance or metrics reported
"""Score router output against known segment languages from build_mixed.py.

    python research/language_routing/score.py

Language-ID accuracy here is time-weighted inside reference speech segments:
the share of reference segment duration covered by `lang_segments` of the true
language, plus dominant-span language accuracy. Per-language WER/CER compares
reference text to words assigned to that reference segment (by midpoint overlap
and Word.lang == reference language), using standard edit-distance WER/CER.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def normalise(text: str) -> str:
    """NFC, lowercase, strip punctuation/symbols; keep letters, marks and digits."""
    text = unicodedata.normalize("NFC", text or "").lower()
    keep = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch.isspace() or cat in ("Mn", "Mc", "Me"):
            keep.append(ch)
        else:
            keep.append(" ")
    return " ".join("".join(keep).split())


def _levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _wer_cer(refs: list[str], hyps: list[str]) -> tuple[float | None, float | None]:
    if not refs:
        return None, None
    ref_tokens = [normalise(r).split() for r in refs]
    hyp_tokens = [normalise(h).split() for h in hyps]
    words = sum(len(r) for r in ref_tokens)
    chars = sum(len(normalise(r).replace(" ", "")) for r in refs)
    word_errs = sum(_levenshtein(r, h) for r, h in zip(ref_tokens, hyp_tokens))
    char_errs = sum(
        _levenshtein(list(normalise(r).replace(" ", "")), list(normalise(h).replace(" ", "")))
        for r, h in zip(refs, hyps)
    )
    wer = 100.0 * word_errs / words if words else None
    cer = 100.0 * char_errs / chars if chars else None
    return wer, cer


def _overlap_s(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def score_runs(manifest: list[dict], runs: list[dict]) -> dict:
    manifest_by_id = {c["clip_id"]: c for c in manifest}
    runs_by_id = {r["clip_id"]: r for r in runs}
    lids: dict[str, list[float]] = defaultdict(list)
    seg_lang: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    refs_w: dict[str, list[str]] = defaultdict(list)
    hyps_w: dict[str, list[str]] = defaultdict(list)

    for cid, run in runs_by_id.items():
        clip = manifest_by_id.get(cid)
        if clip is None:
            continue
        spans = run.get("lang_segments", [])
        words = run.get("words", [])
        for seg in clip["segments"]:
            lang = seg["lang"]
            dur = max(1e-6, float(seg["e"]) - float(seg["s"]))
            cov = sum(
                _overlap_s(float(sp["s"]), float(sp["e"]), float(seg["s"]), float(seg["e"]))
                for sp in spans
                if sp.get("lang") == lang
            )
            lids[lang].append(min(1.0, cov / dur))
            best = max(
                (
                    (overlap, str(sp.get("lang")), str(sp.get("engine")))
                    for sp in spans
                    if (overlap := _overlap_s(float(sp["s"]), float(sp["e"]), float(seg["s"]), float(seg["e"]))) > 0
                ),
                default=(0.0, "none", "none"),
            )
            seg_lang[lang].append((lang, best[1], best[2]))

            seg_words = [
                str(w["w"]) for w in words
                if float(seg["s"]) - 0.15 <= (float(w["s"]) + float(w["e"])) / 2.0 <= float(seg["e"]) + 0.15
                and str(w.get("lang")) == lang
            ]
            refs_w[lang].append(seg["text"])
            hyps_w[lang].append(" ".join(seg_words))

    out_langs: dict[str, dict] = {}
    for lang in ("te", "hi", "en"):
        segs = seg_lang.get(lang, [])
        wer, cer = _wer_cer(refs_w[lang], hyps_w[lang])
        out_langs[lang] = {
            "segments": len(segs),
            "lang_coverage_mean": round(100.0 * sum(lids[lang]) / len(lids[lang]), 2) if lids[lang] else None,
            "dominant_span_lang_accuracy": round(
                100.0 * sum(1 for true, pred, _ in segs if true == pred) / len(segs), 2
            ) if segs else None,
            "wer": round(wer, 2) if wer is not None else None,
            "cer": round(cer, 2) if cer is not None else None,
        }
    return {
        "clips": len(runs_by_id),
        "by_lang": out_langs,
        "confusion": {
            true_lang: {
                f"{true_lang}->{pred}": sum(
                    1 for t, p, _ in segs if t == true_lang and p == pred
                )
                for pred in ("te", "hi", "en", "none")
                if any(t == true_lang and p == pred for t, p, _ in segs)
            }
            for true_lang, segs in seg_lang.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args(argv)

    data_dir = Path(args.data)
    manifest_path = data_dir / "manifest.json"
    runs_path = data_dir / "router_runs.jsonl"
    if not manifest_path.is_file() or not runs_path.is_file():
        print("missing manifest.json or router_runs.jsonl; run build_mixed.py and run_router.py first")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = score_runs(manifest, runs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "router_scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Language router evaluation",
        "",
        f"Clips scored: {summary['clips']}",
        "",
        "| Lang | Segments | Mean time-in-true-lang (%) | Dominant span language accuracy (%) | WER (%) | CER (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lang, row in summary["by_lang"].items():
        lines.append(
            f"| {lang} | {row['segments']} | {_fmt(row['lang_coverage_mean'])} | "
            f"{_fmt(row['dominant_span_lang_accuracy'])} | {_fmt(row['wer'])} | {_fmt(row['cer'])} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "router_scores.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
