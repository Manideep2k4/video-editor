## WHY: Score IndicConformer (ctc/rnnt) paired with Whisper large-v3 forced on identical clip ids
## WHAT: Reuses score.py normalisation/jiwer scoring and prints WER/CER/sec-per-audio-minute tables
## RAISES: SystemExit(1) if references.jsonl is missing
## CHANGE HERE: Paired id intersection, model/decoder row set and example count
"""Paired FLEURS scoring of IndicConformer vs Whisper large-v3 (forced).

    python research/asr_benchmark/score_indic.py --reference raw
    python research/asr_benchmark/score_indic.py --reference normalised

Runs in the main venv (needs only `jiwer`, no torch/onnxruntime).
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score import REFERENCE_FIELDS, _wer_cer, normalise

INDIC_MODEL = "indic-conformer-600m"
WHISPER_MODEL = "whisper-large-v3"
WHISPER_CONDITION = "forced"
DECODERS = ("ctc", "rnnt")
LANGS = ("te", "hi")


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _audio_s(row: dict | None, ref: dict) -> float:
    if row and row.get("audio_s"):
        return float(row["audio_s"])
    with wave.open(ref["wav"]) as w:
        return w.getnframes() / float(w.getframerate())


def _cell_stats(ids: list[str], refs: dict, hyps_by_id: dict, ref_field: str, elapsed_by_id: dict | None) -> dict:
    used_ids = [cid for cid in ids if cid in hyps_by_id and cid in refs]
    ref_texts = [normalise(refs[cid].get(ref_field, "")) for cid in used_ids]
    hyp_texts = [normalise(hyps_by_id[cid]) for cid in used_ids]
    wer, cer = _wer_cer(ref_texts, hyp_texts)
    sec_per_min = None
    if elapsed_by_id:
        total_elapsed = sum(float(elapsed_by_id[cid][0]) for cid in used_ids)
        total_audio = sum(float(elapsed_by_id[cid][1]) for cid in used_ids)
        if total_audio > 0:
            sec_per_min = total_elapsed / total_audio * 60.0
    return {
        "n": len(used_ids),
        "wer": wer,
        "cer": cer,
        "sec_per_audio_min": sec_per_min,
        "ids": used_ids,
    }


def compute_results(data: Path, reference: str = "raw", examples: int = 3) -> dict:
    ref_field = REFERENCE_FIELDS[reference]
    # FLEURS `id` repeats across languages (and a few times within a language for
    # the same wav file), so dedupe by wav and scope every lookup by `lang`.
    by_wav: dict[str, dict] = {}
    for r in load_jsonl(data / "references.jsonl"):
        by_wav[r.get("wav", f"{r.get('lang')}|{r.get('id')}")] = r
    all_refs = list(by_wav.values())
    if not all_refs:
        raise SystemExit("no references found in references.jsonl; run fetch_fleurs.py first")

    refs_by_lang: dict[str, dict[str, dict]] = {
        lang: {str(r["id"]): r for r in all_refs if r.get("lang") == lang} for lang in LANGS
    }
    runs = load_jsonl(data / "runs.jsonl")
    indic_runs = load_jsonl(data / "indic_runs.jsonl")

    whisper_by_lang_id: dict[str, dict[str, dict]] = {lang: {} for lang in LANGS}
    for r in runs:
        lang = r.get("lang")
        if r.get("model") == WHISPER_MODEL and r.get("condition") == WHISPER_CONDITION and lang in whisper_by_lang_id:
            cid = str(r["id"])
            if cid in refs_by_lang[lang]:
                whisper_by_lang_id[lang][cid] = r

    indic_by_lang_dec: dict[str, dict[str, dict[str, dict]]] = {
        lang: {dec: {} for dec in DECODERS} for lang in LANGS
    }
    for r in indic_runs:
        lang, dec = r.get("lang"), r.get("decoder")
        if lang in indic_by_lang_dec and dec in indic_by_lang_dec[lang]:
            cid = str(r.get("id"))
            if cid in refs_by_lang[lang]:
                indic_by_lang_dec[lang][dec][cid] = r

    paired_rows: list[dict] = []
    all_indic_rows: list[dict] = []
    paired_ids_by_lang: dict[str, list[str]] = {}
    whisper_only_ids_by_lang: dict[str, list[str]] = {}

    for lang in LANGS:
        refs = refs_by_lang[lang]
        w_lang = whisper_by_lang_id[lang]
        i_lang = indic_by_lang_dec[lang]
        w_lang_ids = sorted(w_lang.keys())
        whisper_only_ids_by_lang[lang] = w_lang_ids
        # Common clip set across Whisper forced and all available Indic decoders.
        indic_decs_present = [dec for dec in DECODERS if i_lang[dec]]
        if indic_decs_present:
            common_ids = [
                cid for cid in w_lang_ids
                if all(cid in i_lang[dec] for dec in indic_decs_present)
            ]
        else:
            common_ids = w_lang_ids
        paired_ids_by_lang[lang] = common_ids

        # Whisper large-v3 forced on those exact ids (runs.jsonl has no timing -> None).
        w_stats = _cell_stats(
            common_ids, refs,
            {cid: w_lang[cid]["text"] for cid in common_ids},
            ref_field, None,
        )
        paired_rows.append({
            "model": f"{WHISPER_MODEL} ({WHISPER_CONDITION})",
            "decoder": "-",
            "language": lang,
            **w_stats,
        })

        for dec in DECODERS:
            hyps = {cid: i_lang[dec][cid].get("text", "") for cid in common_ids if cid in i_lang[dec]}
            timing = {
                cid: (
                    i_lang[dec][cid].get("elapsed_s", 0.0),
                    _audio_s(i_lang[dec][cid], refs[cid]),
                )
                for cid in hyps
            }
            st = _cell_stats(common_ids, refs, hyps, ref_field, timing)
            paired_rows.append({
                "model": INDIC_MODEL,
                "decoder": dec,
                "language": lang,
                **st,
            })

            # Supplementary: all transcribed clips for this language (not paired).
            all_ids = sorted(i_lang[dec].keys())
            all_hyps = {cid: i_lang[dec][cid].get("text", "") for cid in all_ids}
            all_timing = {
                cid: (
                    i_lang[dec][cid].get("elapsed_s", 0.0),
                    _audio_s(i_lang[dec][cid], refs[cid]),
                )
                for cid in all_ids
            }
            all_st = _cell_stats(all_ids, refs, all_hyps, ref_field, all_timing)
            all_indic_rows.append({"model": INDIC_MODEL, "decoder": dec, "language": lang, **all_st})

    example_blocks = []
    for lang in LANGS:
        refs = refs_by_lang[lang]
        w_lang = whisper_by_lang_id[lang]
        i_lang = indic_by_lang_dec[lang]
        ex = []
        for cid in paired_ids_by_lang[lang][:examples]:
            item = {"id": cid, "lang": lang, "reference": refs[cid].get(ref_field, "")}
            item[f"{WHISPER_MODEL} ({WHISPER_CONDITION})"] = w_lang.get(cid, {}).get("text")
            for dec in DECODERS:
                item[f"{INDIC_MODEL} ({dec})"] = i_lang[dec].get(cid, {}).get("text")
            ex.append(item)
        example_blocks.append({"language": lang, "examples": ex})

    return {
        "reference": reference,
        "reference_field": ref_field,
        "paired_ids_by_lang": paired_ids_by_lang,
        "whisper_forced_ids_by_lang": whisper_only_ids_by_lang,
        "paired_rows": paired_rows,
        "all_indic_rows": all_indic_rows,
        "examples": example_blocks,
    }


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def _table_lines(rows: list[dict]) -> list[str]:
    lines = [
        "| model | decoder | language | n | WER | CER | sec per audio minute |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['decoder']} | {r['language']} | {r['n']} | "
            f"{_fmt(r['wer'])} | {_fmt(r['cer'])} | {_fmt(r['sec_per_audio_min'])} |"
        )
    return lines


def render_markdown(res: dict) -> str:
    lines = [
        f"# IndicConformer vs Whisper large-v3 - paired FLEURS (reference={res['reference']}, field=`{res['reference_field']}`)",
        "",
        "WER and CER are corpus-level percentages (`jiwer`, same `normalise` as `score.py` applied to both sides).",
        "Paired on identical clip ids (Whisper large-v3 `forced` clip ids that also have the Indic decoders done).",
        "`sec per audio minute` = sum(inference seconds) / sum(audio seconds) * 60; `-` where timing was not recorded (`runs.jsonl`).",
        "",
        "## Paired table (same clip ids per language)",
        "",
        *_table_lines(res["paired_rows"]),
        "",
        "Paired clip counts (Whisper `forced` available vs paired): "
        + ", ".join(
            f"{lang}: {len(res['paired_ids_by_lang'][lang])} / {len(res['whisper_forced_ids_by_lang'][lang])}"
            for lang in LANGS
        ),
        "",
        "## Supplementary IndicConformer results on all transcribed clips per language (unpaired)",
        "",
        *_table_lines(res["all_indic_rows"]),
        "",
        f"## Examples per language (verbatim text; reference field `{res['reference_field']}`)",
        "",
    ]
    for block in res["examples"]:
        lang = block["language"]
        lines.append(f"### {lang}")
        lines.append("")
        for i, item in enumerate(block["examples"], 1):
            lines.append(f"{i}. Clip `{item['id']}`")
            lines.append(f"   - Reference: {item['reference']}")
            for key in (f"{WHISPER_MODEL} ({WHISPER_CONDITION})", f"{INDIC_MODEL} (ctc)", f"{INDIC_MODEL} (rnnt)"):
                val = item.get(key)
                if val is not None:
                    lines.append(f"   - {key}: {val}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--reference", choices=list(REFERENCE_FIELDS), default="raw")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    data = Path(args.data)
    if not (data / "references.jsonl").is_file():
        print(f"missing {data / 'references.jsonl'}; run fetch_fleurs.py first", file=sys.stderr)
        return 1
    res = compute_results(data, reference=args.reference, examples=args.examples)
    md = render_markdown(res)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"indic_{args.reference}.md").write_text(md + "\n", encoding="utf-8")
    (out / f"indic_{args.reference}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
