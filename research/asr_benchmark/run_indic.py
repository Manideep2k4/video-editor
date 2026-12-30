## WHY: Benchmark AI4Bharat IndicConformer (ctc/rnnt) against Groq Whisper on FLEURS te/hi
## WHAT: Transcribes every te_in/hi_in clip in both decoders with GPU->CPU fallback and JSONL resume
## RAISES: exits cleanly (code 4) with a message if the gated HF model download is refused
## CHANGE HERE: Model id, decoder list, cache filename and device selection policy
"""Transcribe FLEURS te_in / hi_in clips with ai4bharat/indic-conformer-600m-multilingual.

    .venv-indic/Scripts/python.exe research/asr_benchmark/run_indic.py --device auto

Loads the model with AutoModel.from_pretrained(..., trust_remote_code=True) as on
the model card. Never reads .env or prints tokens; HF auth uses the cached
`huggingface-cli` login automatically. Results append to data/indic_runs.jsonl
(git-ignored) and resume from it on re-run.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_REPO = "ai4bharat/indic-conformer-600m-multilingual"
MODEL_NAME = "indic-conformer-600m"
DECODERS = ("ctc", "rnnt")
LANGS = ("te", "hi")
TARGET_SR = 16000

# Keep cookies alive: garbage-collecting an add_dll_directory cookie removes the
# directory from Windows' DLL search path.
_DLL_COOKIES: list = []


def _register_cuda_dlls() -> None:
    """Make cuDNN/cuBLAS/cudart DLLs findable by onnxruntime-gpu before session creation.

    Windows torch wheels bundle them in torch/lib; Linux wheels put them in nvidia/*/bin.
    """
    import torch

    candidates = [Path(torch.__file__).resolve().parent / "lib"]
    for base in {Path(p) for p in (sys.path if sys.path else [])}:
        nvidia_dir = base / "nvidia"
        if nvidia_dir.is_dir():
            candidates.extend(p / "bin" for p in sorted(nvidia_dir.iterdir()))
    for bin_dir in candidates:
        if bin_dir.is_dir():
            _DLL_COOKIES.append(os.add_dll_directory(str(bin_dir)))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _sync_cuda(enabled: bool) -> None:
    if enabled:
        import torch

        torch.cuda.synchronize()


def _wav_duration_s(path: str) -> float:
    with wave.open(path) as w:
        return w.getnframes() / float(w.getframerate())


def _load_audio(path: str):
    """Model-card preprocessing: torchaudio.load -> mono -> resample to 16 kHz."""
    import torch
    import torchaudio

    wav, sr = torchaudio.load(path)
    wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != TARGET_SR:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)(wav)
    return wav


def _patch_config_from_repo(model) -> None:
    """Apply the repo's config.json values onto model.config.

    model_onnx.py overrides from_pretrained() and builds a fresh IndicASRConfig
    (whose default SOS is 5632, whereas the repo config.json sets SOS=256), so we
    restore the published config.json values explicitly.
    """
    cfg_path = Path(model.config.ts_folder) / "config.json"
    repo_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("SOS", "BLANK_ID", "RNNT_MAX_SYMBOLS", "PRED_RNN_LAYERS", "PRED_RNN_HIDDEN_DIM"):
        if key in repo_cfg:
            setattr(model.config, key, repo_cfg[key])


def _prune_unused_heads(model, languages: list[str]) -> None:
    """Free joint_post_net_* sessions for languages we never decode."""
    keep = {f"joint_post_net_{lang}" for lang in languages}
    for key in list(model.models.keys()):
        if key.startswith("joint_post_net_") and key not in keep:
            del model.models[key]
    gc.collect()


def _build_model(repo_id: str, use_cuda: bool):
    import torch
    from transformers import AutoModel

    orig_is_available = torch.cuda.is_available
    if not use_cuda:
        # model_onnx.py checks torch.cuda.is_available() in __init__ to choose
        # torch.device('cpu') and providers=['CPUExecutionProvider'].
        torch.cuda.is_available = lambda: False  # type: ignore[method-assign]
    try:
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
    finally:
        torch.cuda.is_available = orig_is_available  # type: ignore[method-assign]
    _patch_config_from_repo(model)
    _prune_unused_heads(model, list(LANGS))
    return model


def _load_done(cache_path: Path) -> set[tuple[str, str, str, str]]:
    """Cached (id, lang, model, decoder) keys.

    FLEURS numeric `id` values repeat across te_in and hi_in (e.g. id 1978 exists
    in both), so resume keys must include `lang`, never bare `id` alone.
    """
    done: set[tuple[str, str, str, str]] = set()
    if not cache_path.is_file():
        return done
    raw = cache_path.read_text(encoding="utf-8")
    valid_lines: list[str] = []
    dirty = not raw.endswith("\n")
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            dirty = True
            continue  # drop a torn line from an interrupted run
        valid_lines.append(line)
        if "id" in rec and "lang" in rec and "decoder" in rec:
            done.add((str(rec["id"]), rec["lang"], rec.get("model", MODEL_NAME), rec["decoder"]))
    if dirty:
        cache_path.write_text("".join(l + "\n" for l in valid_lines), encoding="utf-8")
    return done


def _whisper_forced_keys(data: Path) -> set[tuple[str, str]]:
    runs_path = data / "runs.jsonl"
    keys: set[tuple[str, str]] = set()
    if runs_path.is_file():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model") == "whisper-large-v3" and rec.get("condition") == "forced" and rec.get("lang") in LANGS:
                keys.add((str(rec["id"]), rec["lang"]))
    return keys


def _is_auth_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in text for tok in ("gatedrepoerror", "401", "403", "cannot access gated repo", "repositorynotfounderror", "unauthorized"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--cache", default=None, help="JSONL cache path (default: <data>/indic_runs.jsonl)")
    ap.add_argument("--model", default=MODEL_REPO)
    ap.add_argument("--decoders", nargs="+", default=list(DECODERS), choices=list(DECODERS))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="cap number of pending clips processed this run")
    args = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    data = Path(args.data)
    refs_path = data / "references.jsonl"
    if not refs_path.is_file():
        print(f"missing {refs_path}; run fetch_fleurs.py first", file=sys.stderr)
        return 1
    cache_path = Path(args.cache) if args.cache else data / "indic_runs.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    raw_refs = [json.loads(l) for l in refs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # references.jsonl has 150 rows but a few duplicate (config, id, wav) rows;
    # dedupe by wav (last row wins, matching the last write to that wav file).
    by_wav: dict[str, dict] = {}
    for r in raw_refs:
        if r.get("lang") in LANGS and r.get("config") in ("te_in", "hi_in", None):
            by_wav[r["wav"]] = r
    refs = list(by_wav.values())

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch  # imported after CUDA_VISIBLE_DEVICES is set

    use_cuda = args.device != "cpu" and bool(torch.cuda.is_available())
    if use_cuda:
        _register_cuda_dlls()

    done = _load_done(cache_path)
    forced_keys = _whisper_forced_keys(data)
    # Transcribe every unique te/hi wav; put Whisper-forced-paired clips first so
    # a partial run still yields complete paired cells.
    pending_refs = [
        r for r in refs
        if any((str(r["id"]), r["lang"], MODEL_NAME, dec) not in done for dec in args.decoders)
    ]
    pending_refs.sort(key=lambda r: (0 if (str(r["id"]), r["lang"]) in forced_keys else 1, r["lang"], str(r["id"])))
    if args.limit is not None:
        pending_refs = pending_refs[: max(0, args.limit)]

    total_cells = sum(
        1 for r in pending_refs for dec in args.decoders if (str(r["id"]), r["lang"], MODEL_NAME, dec) not in done
    )
    print(
        f"IndicConformer run: {len(refs)} te/hi clips, {total_cells} pending cells, "
        f"requested device={args.device} (initial use_cuda={use_cuda}), cache={cache_path}",
        file=sys.stderr,
    )

    if not pending_refs:
        print("All requested IndicConformer cells already cached.", file=sys.stderr)
        return 0

    first_wav = _load_audio(pending_refs[0]["wav"])

    def load_and_warm(use_cuda_flag: bool):
        m = _build_model(args.model, use_cuda_flag)
        enc_providers = m.models["encoder"].get_providers()
        print(f"Loaded model; encoder ORT providers: {enc_providers}; torch device: {m.d}", file=sys.stderr)
        if use_cuda_flag and "CUDAExecutionProvider" not in enc_providers:
            raise RuntimeError(f"CUDAExecutionProvider not active (got {enc_providers})")
        # Warmup (untimed) also validates both decoding paths before timing.
        for dec in args.decoders:
            _sync_cuda(use_cuda_flag)
            out = m(first_wav, pending_refs[0]["lang"], dec)
            _sync_cuda(use_cuda_flag)
            if not isinstance(out, str):
                raise TypeError(f"unexpected model output type for {dec}: {type(out).__name__}")
        return m

    model = None
    try:
        model = load_and_warm(use_cuda)
    except Exception as exc:  # noqa: BLE001
        if _is_auth_error(exc):
            print(
                f"Model download/access refused for {args.model}: {type(exc).__name__}: {str(exc)[:300]}\n"
                f"Accept the model terms on Hugging Face and log in with `huggingface-cli login`, then re-run.",
                file=sys.stderr,
            )
            return 4
        if not use_cuda:
            print(f"Model load/warmup failed on CPU: {type(exc).__name__}: {str(exc)[:400]}", file=sys.stderr)
            return 1
        print(
            f"GPU init/warmup failed ({type(exc).__name__}: {str(exc)[:300]}); falling back to CPU.",
            file=sys.stderr,
        )
        del model
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001, S110
            pass
        use_cuda = False
        try:
            model = load_and_warm(False)
        except Exception as cpu_exc:  # noqa: BLE001
            if _is_auth_error(cpu_exc):
                print(
                    f"Model download/access refused for {args.model}: {type(cpu_exc).__name__}",
                    file=sys.stderr,
                )
                return 4
            print(f"CPU fallback load/warmup also failed: {type(cpu_exc).__name__}: {str(cpu_exc)[:400]}", file=sys.stderr)
            return 1

    vocab_lens = {lg: len(model.vocab.get(lg, [])) for lg in LANGS}
    print(
        f"Inference device: {'cuda' if use_cuda else 'cpu'}; SOS={model.config.SOS} BLANK_ID={model.config.BLANK_ID} "
        f"vocab lens={vocab_lens}",
        file=sys.stderr,
    )

    finished = 0
    audio_cache: dict[str, tuple[object, float]] = {}
    with cache_path.open("a", encoding="utf-8") as f:
        for ref in pending_refs:
            cid = str(ref["id"])
            lang = ref["lang"]
            wav_key = ref["wav"]
            need = [dec for dec in args.decoders if (cid, lang, MODEL_NAME, dec) not in done]
            if not need:
                continue
            if wav_key not in audio_cache:
                wav_tensor = first_wav if wav_key == pending_refs[0]["wav"] else _load_audio(ref["wav"])
                audio_s = float(wav_tensor.shape[-1]) / float(TARGET_SR)
                if audio_s <= 0:
                    audio_s = _wav_duration_s(ref["wav"])
                audio_cache[wav_key] = (wav_tensor, audio_s)
            wav_tensor, audio_s = audio_cache[wav_key]

            for dec in need:
                _sync_cuda(use_cuda)
                t0 = time.perf_counter()
                text = model(wav_tensor, lang, dec)
                _sync_cuda(use_cuda)
                elapsed_s = time.perf_counter() - t0
                rec = {
                    "id": cid,
                    "lang": lang,
                    "config": ref.get("config"),
                    "model": MODEL_NAME,
                    "model_repo": args.model,
                    "decoder": dec,
                    "text": text,
                    "elapsed_s": round(elapsed_s, 6),
                    "audio_s": round(audio_s, 6),
                    "device": "cuda" if use_cuda else "cpu",
                    "ort_providers": model.models["encoder"].get_providers(),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done.add((cid, lang, MODEL_NAME, dec))
                finished += 1
            print(
                f"clip {ref['id']} ({lang}) done [{', '.join(need)}] "
                f"audio={audio_s:.2f}s device={'cuda' if use_cuda else 'cpu'} (new rows: {finished})",
                file=sys.stderr,
            )

    print(f"finished {finished} new IndicConformer rows (total unique cached rows: {len(done)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
