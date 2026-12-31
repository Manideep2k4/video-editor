## WHY: Run the per-segment language router on mixed-language clips
## WHAT: Runs RouterTranscriber (te/hi -> .venv-indic IndicConformer, en -> local faster-whisper)
## RAISES: SystemExit(1) if manifest is missing; non-zero on fatal model/venv errors
## CHANGE HERE: Model names, device selection or output layout
"""Run `RouterTranscriber` on mixed clips from build_mixed.py.

    python research/language_routing/run_router.py --limit 6

Uses cached local models when possible (`HF_HUB_OFFLINE=1` recommended once cached).
Writes/resumes `research/language_routing/data/router_runs.jsonl` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(str(json.loads(line)["clip_id"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--lid-model", default="small")
    ap.add_argument("--en-model", default="small")
    ap.add_argument("--languages", default="te,hi,en")
    args = ap.parse_args(argv)

    data_dir = Path(args.data)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"missing {manifest_path}; run build_mixed.py first")
        return 1
    clips = json.loads(manifest_path.read_text(encoding="utf-8"))

    from editor.index.asr import FasterWhisperTranscriber
    from editor.index.asr_router import RouterTranscriber
    from editor.index.lang_id import WhisperLangId

    run_path = data_dir / "router_runs.jsonl"
    done = load_done(run_path)
    pending = [c for c in clips if c["clip_id"] not in done]
    if args.limit is not None and args.limit >= 0:
        pending = pending[: args.limit]
    print(f"router eval: {len(pending)} clips to run ({len(done)} already cached)", file=sys.stderr)
    if not pending:
        return 0

    lid = WhisperLangId(model=args.lid_model)
    english = FasterWhisperTranscriber(model_size=args.en_model, language="en")
    router = RouterTranscriber(
        languages=tuple(x.strip() for x in args.languages.split(",") if x.strip()),
        lid=lid,
        english=english,
        lid_model=args.lid_model,
    )

    with run_path.open("a", encoding="utf-8") as fh:
        for clip in pending:
            t0 = time.monotonic()
            words = router.transcribe(clip["wav"])
            elapsed = time.monotonic() - t0
            rec = {
                "clip_id": clip["clip_id"],
                "pattern": clip["pattern"],
                "elapsed_s": round(elapsed, 3),
                "words": [
                    {"w": w.w, "s": round(w.s, 4), "e": round(w.e, 4), "lang": w.lang}
                    for w in words
                ],
                "lang_segments": [
                    s.model_dump() for s in (router.last_lang_segments or [])
                ],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{clip['clip_id']}: {len(words)} words, {len(rec['lang_segments'])} lang spans, {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
