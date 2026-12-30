## WHY: Measure Groq Whisper accuracy under auto, allowlist and forced-language conditions
## WHAT: Transcribe FLEURS wavs with two models, cache every HTTP response, resume from JSONL
## RAISES: exits cleanly with a message when rate limits end the run or no key is set
## CHANGE HERE: Conditions, retry/backoff policy and cache layout
"""Transcribe the FLEURS set with Groq under three language conditions.

    python research/asr_benchmark/run_groq.py

Needs GROQ_API_KEY (or EDITOR_LLM_API_KEY) in the environment. Never reads .env directly
(load_dotenv() runs only inside main's API-key lookup, never on module import).

Resume/dedupe keys are (lang, id, model, condition) and references are deduplicated
by wav path, because FLEURS numeric ids repeat across te_in / hi_in / en_us.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODELS = ("whisper-large-v3", "whisper-large-v3-turbo")
CONDITIONS = ("auto", "allowlist", "forced")
ALLOWED = ["te", "hi", "en"]

# Resume/dedupe key: (lang, id, model, condition). Bare numeric FLEURS `id` repeats
# across te_in / hi_in / en_us, so `lang` is part of identity.
CellKey = tuple[str, str, str, str]


def _ensure_src_on_path() -> None:
    src = str(ROOT.parent.parent / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


_ensure_src_on_path()
# Importing the loader function does not read .env; load_dotenv() is only called in
# _api_key(). Kept as a module attribute so tests can monkeypatch run_groq.load_dotenv.
from editor.llm.dotenv import load_dotenv


def _import_groq_module():
    """Import editor's Groq helper lazily.

    Kept out of module import time so unit tests / key-migration helpers can import
    run_groq without importing editor or triggering any dotenv/.env loading.
    """
    _ensure_src_on_path()
    from editor.index import asr_groq as ag

    return ag


def cell_key(lang: str, cid: object, model: str, condition: str) -> CellKey:
    return (str(lang), str(cid), model, condition)


def dedupe_refs_by_wav(refs: list[dict]) -> list[dict]:
    """One reference per wav path (last row wins, matching the last write to that wav)."""
    by_wav: dict[str, dict] = {}
    for r in refs:
        by_wav[r["wav"]] = r
    return list(by_wav.values())


def load_done_keys(out_path: Path) -> set[CellKey]:
    """Build resume keys from existing runs.jsonl, migrating to (lang, id, model, condition).

    Cached rows already store both `id` and `lang` from the same `ref` that supplied
    `ref["wav"]`, so their transcripts belong to those (lang, id) audio clips. Only
    the key derivation changes; runs.jsonl rows stay valid without re-transcription.
    """
    done: set[CellKey] = set()
    if not out_path.is_file():
        return done
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a torn final line from an interrupted run
        if rec.get("lang") is None or "id" not in rec:
            continue
        done.add(cell_key(rec["lang"], rec["id"], rec["model"], rec["condition"]))
    return done


def _key_str(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class CachedTransport:
    """Caches every successful HTTP response; backs off on 429 with Retry-After."""

    def __init__(self, cache_dir: Path, max_429: int = 6, sleep=time.sleep):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_429 = max_429
        self.sleep = sleep
        self.rate_limited = False

    def __call__(self, url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, dict, str]:
        digest = _key_str(url, body.decode("utf-8", "replace"))
        path = self.cache_dir / f"{digest}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            return cached["status"], cached.get("headers", {}), cached["text"]
        for attempt in range(self.max_429 + 1):
            status, resp_headers, text = _import_groq_module()._post(url, headers, body, timeout)
            if status == 429:
                try:
                    wait = float({k.lower(): v for k, v in resp_headers.items()}["retry-after"])
                except (KeyError, ValueError):
                    wait = 2.0 ** attempt
                wait = min(max(wait, 2.0), 30.0)
                print(f"429 rate limited (attempt {attempt + 1}/{self.max_429 + 1}); sleeping {wait:.1f}s", file=sys.stderr)
                self.sleep(wait)
                continue
            if status == 200:
                path.write_text(
                    json.dumps({"status": status, "headers": resp_headers, "text": text}, ensure_ascii=False),
                    encoding="utf-8",
                )
            return status, resp_headers, text
        self.rate_limited = True
        return 429, {}, "rate limited"


def _flac_bytes(wav: str) -> bytes:
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "chunk.flac"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", wav,
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", str(out)],
            check=True,
        )
        return out.read_bytes()


def _transcribe(transport: CachedTransport, data: bytes, model: str, condition: str, lang: str):
    """Return (text, detected_language, used_language). Reuses editor's Groq path."""
    ag = _import_groq_module()
    tr = ag.GroqTranscriber(
        api_key="unused-in-transport",  # transport injects the real Authorization header
        model=model,
        language=lang if condition == "forced" else None,
        allowed_languages=ALLOWED if condition == "allowlist" else None,
        compare_indic=False,
        max_attempts=1,
        transport=transport,
    )
    if condition in ("auto", "forced"):
        payload, words = tr._request_payload(data)
        detected = ag._detected_language(payload)
        used = lang if condition == "forced" else detected
        text = payload.get("text") or " ".join(w.w for w in words)
        return str(text), detected, used
    # allowlist: exact script-family/retry logic from `python -m editor.index --engine groq`
    payload, words, used, detected, _corrected, _probs = tr._transcribe_chunk(data, 1, 0.0, 0.0)
    text = payload.get("text") or " ".join(w.w for w in words)
    return str(text), detected, used


def _api_key() -> str:
    load_dotenv()  # same loader the editor CLI uses; never read .env directly
    return (os.environ.get("GROQ_API_KEY") or os.environ.get("EDITOR_LLM_API_KEY") or "").strip()


def _csv_list(values: list[str] | None) -> list[str] | None:
    """Accept comma lists (--models a,b) or space lists (--models a b); None = all."""
    if not values:
        return None
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            item = part.strip()
            if item and item not in out:
                out.append(item)
    return out or None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--models", nargs="+", default=None,
                    help="comma list of models (default: all models)")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="comma list of conditions auto,allowlist,forced (default: all)")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="comma list of languages, e.g. te,hi (default: all)")
    ap.add_argument("--max-429", type=int, default=6)
    ap.add_argument("--pause", type=float, default=0.2, help="short pause between requests")
    ap.add_argument("--seed", type=int, default=0, help="fixed shuffle seed for balanced clip order")
    args = ap.parse_args(argv)

    models = _csv_list(args.models) or list(MODELS)
    conditions = _csv_list(args.conditions) or list(CONDITIONS)
    langs = _csv_list(args.langs)
    bad_models = [m for m in models if m not in MODELS]
    bad_conds = [c for c in conditions if c not in CONDITIONS]
    if bad_models:
        ap.error(f"unknown --models value(s) {bad_models}; choose from {list(MODELS)}")
    if bad_conds:
        ap.error(f"unknown --conditions value(s) {bad_conds}; choose from {list(CONDITIONS)}")

    data = Path(args.data)
    refs_path = data / "references.jsonl"
    if not refs_path.is_file():
        print(f"missing {refs_path}; run fetch_fleurs.py first", file=sys.stderr)
        return 1
    key = _api_key()
    if not key:
        print("GROQ_API_KEY (or EDITOR_LLM_API_KEY) is not set in the environment; not running Groq.", file=sys.stderr)
        return 2
    raw_refs = [json.loads(line) for line in refs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    refs = dedupe_refs_by_wav(raw_refs)
    if langs is not None:
        refs = [r for r in refs if r.get("lang") in langs]
    out_path = data / "runs.jsonl"
    done = load_done_keys(out_path)

    # build transport with real key injected without logging it
    base = CachedTransport(data / "cache", max_429=args.max_429)

    def auth_transport(url: str, headers: dict, body: bytes, timeout: float):
        headers = dict(headers)
        headers["Authorization"] = f"Bearer {key}"
        return base(url, headers, body, timeout)

    pause = max(0.0, args.pause)
    finished = 0
    stopped = False
    ordered = list(refs)
    random.Random(args.seed).shuffle(ordered)  # balanced te/hi/en at any stopping point
    with out_path.open("a", encoding="utf-8") as f:
        for n, ref in enumerate(ordered, 1):
            for model in models:
                for condition in conditions:
                    cell = cell_key(ref["lang"], ref["id"], model, condition)
                    if cell in done:
                        continue
                    if base.rate_limited:
                        stopped = True
                        break
                    data_bytes = _flac_bytes(ref["wav"])
                    try:
                        text, detected, used = _transcribe(
                            auth_transport, data_bytes, model, condition, ref["lang"]
                        )
                    except Exception as exc:  # noqa: BLE001
                        msg = str(exc).replace(key, "[redacted]")
                        print(f"failed {cell}: {msg[:200]}", file=sys.stderr)
                        if "429" in msg or "rate limited" in msg.lower():
                            stopped = True
                            break
                        continue
                    if base.rate_limited:
                        stopped = True
                        break
                    rec = {
                        "id": ref["id"], "lang": ref["lang"], "model": model,
                        "condition": condition, "text": text,
                        "detected_language": detected, "used_language": used,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done.add(cell)
                    finished += 1
                    if pause:
                        time.sleep(pause + random.uniform(0, pause * 0.5))
                if stopped:
                    break
            if stopped:
                break
            if n % 10 == 0 or n == len(ordered):
                print(f"clip {n}/{len(ordered)}: {ref['lang']} {ref['id']} (new cells: {finished})", file=sys.stderr)
    if stopped:
        print("Stopped cleanly due to Groq rate limits; rerun the same command to resume from runs.jsonl.", file=sys.stderr)
    print(f"finished {finished} new transcriptions (total cached cells: {len(done)})")
    return 0 if not stopped else 3


if __name__ == "__main__":
    raise SystemExit(main())
