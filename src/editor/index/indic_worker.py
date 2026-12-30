## WHY: Run IndicConformer in .venv-indic without editor/torch clashes in the main venv
## WHAT: Standalone CLI transcribing a manifest of wavs to one JSON object on stdout
## RAISES: exits non-zero with a one-line stderr message on failure (never prints tokens)
## CHANGE HERE: Model repo id, loader fixes, manifest format or JSON output fields
"""Standalone IndicConformer worker — runs inside .venv-indic, never imports editor.

    .venv-indic/Scripts/python.exe src/editor/index/indic_worker.py \
        --lang te --decoder ctc --manifest '["piece0.wav", "piece1.wav"]'

--manifest accepts either a JSON list of wav path strings or a path to a JSON file
containing that list. Dependencies: stdlib + torch/onnxruntime/transformers (audio
is read with stdlib `wave`; non-16-bit-PCM wavs fall back to soundfile if installed).

Loader fixes mirror research/asr_benchmark/run_indic.py:
- restore SOS / BLANK_ID etc. from the repo's config.json (model_onnx.py overrides
  from_pretrained and builds a fresh config with SOS=5632 instead of 256);
- prune unused joint_post_net_* heads (only the one requested language is needed);
- register torch/nvidia CUDA DLL directories on Windows before onnxruntime session
  creation, and fall back from CUDA to CPU if GPU init/warmup fails.

Never reads .env and never prints tokens. HF authentication, if needed for the gated
model, uses the ambient/cached huggingface login automatically.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import time
import wave
from pathlib import Path

MODEL_REPO = "ai4bharat/indic-conformer-600m-multilingual"
SUPPORTED_LANGS = ("te", "hi")
DECODERS = ("ctc", "rnnt")
TARGET_SR = 16_000

# Keep cookies alive: garbage-collecting an add_dll_directory cookie removes the
# directory from Windows' DLL search path.
_DLL_COOKIES: list = []


def _one_line(text: object, limit: int = 300) -> str:
    return " ".join(str(text).split())[:limit]


def _register_cuda_dlls() -> None:
    """Make cuDNN/cuBLAS/cudart DLLs findable by onnxruntime-gpu before session creation."""
    import torch

    candidates = [Path(torch.__file__).resolve().parent / "lib"]
    for base in {Path(p) for p in sys.path if p}:
        nvidia_dir = base / "nvidia"
        if nvidia_dir.is_dir():
            candidates.extend(p / "bin" for p in sorted(nvidia_dir.iterdir()))
    for bin_dir in candidates:
        if bin_dir.is_dir():
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                _DLL_COOKIES.append(os.add_dll_directory(str(bin_dir)))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _patch_config_from_repo(model) -> None:
    """Apply config.json SOS / BLANK_ID values onto model.config (see run_indic.py)."""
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


def _build_model(repo_id: str, use_cuda: bool, lang: str):
    import torch
    from transformers import AutoModel

    orig_is_available = torch.cuda.is_available
    if not use_cuda:
        # model_onnx.py checks torch.cuda.is_available() in __init__ to choose CPU.
        torch.cuda.is_available = lambda: False  # type: ignore[method-assign]
    try:
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
    finally:
        torch.cuda.is_available = orig_is_available  # type: ignore[method-assign]
    _patch_config_from_repo(model)
    _prune_unused_heads(model, [lang])
    return model


def _load_wav(path: str):
    """Load a wav file as a [1, T] float32 torch tensor at 16 kHz (mono)."""
    import torch
    import torch.nn.functional as F

    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"unreadable wav {path}: {exc}") from exc

    if width == 2:
        wav = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.float32) / 32768.0
    elif width == 4:
        wav = torch.frombuffer(bytearray(raw), dtype=torch.int32).to(torch.float32) / 2147483648.0
    else:
        import numpy as np
        import soundfile as sf  # fallback for 8-bit / float wavs (available in .venv-indic)

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        arr = data.mean(axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        channels = 1
    if channels > 1:
        wav = wav.view(-1, channels).mean(dim=1)
    if sr != TARGET_SR and wav.numel() > 0:
        new_len = max(1, round(wav.numel() * TARGET_SR / sr))
        wav = F.interpolate(
            wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
        ).view(-1)
    return wav.view(1, -1).contiguous()


def _read_manifest(spec: str) -> list[str]:
    s = spec.strip()
    raw = s if s.startswith("[") else Path(spec).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("--manifest must be a JSON list of wav path strings (or a file path to one)")
    return list(data)


def _sync_cuda(enabled: bool) -> None:
    if enabled:
        import torch

        torch.cuda.synchronize()


def _run(args: argparse.Namespace) -> dict:
    t0 = time.perf_counter()
    if args.lang not in SUPPORTED_LANGS:
        raise ValueError(f"language {args.lang!r} is not supported (expected te or hi)")
    wavs = _read_manifest(args.manifest)
    if not wavs:
        return {"results": [], "device": "cpu", "elapsed_s": round(time.perf_counter() - t0, 4)}

    import torch

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    use_cuda = bool(torch.cuda.is_available())
    if use_cuda:
        _register_cuda_dlls()

    # Keep stdout clean for the single JSON object: route library prints to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        warm_wav = _load_wav(wavs[0])

        def load_and_warm(gpu: bool):
            m = _build_model(MODEL_REPO, gpu, args.lang)
            if gpu:
                providers = m.models["encoder"].get_providers()
                if "CUDAExecutionProvider" not in providers:
                    raise RuntimeError(f"CUDAExecutionProvider not active (got {providers})")
            _sync_cuda(gpu)
            out = m(warm_wav, args.lang, args.decoder)
            _sync_cuda(gpu)
            if not isinstance(out, str):
                raise TypeError(f"unexpected model output type: {type(out).__name__}")
            return m

        model = None
        if use_cuda:
            try:
                model = load_and_warm(True)
            except Exception:  # noqa: BLE001
                model = None
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001, S110
                    pass
                use_cuda = False
        if model is None:
            use_cuda = False
            model = load_and_warm(False)

        results = []
        for w in wavs:
            wav = warm_wav if w == wavs[0] else _load_wav(w)
            _sync_cuda(use_cuda)
            text = model(wav, args.lang, args.decoder)
            _sync_cuda(use_cuda)
            results.append({"wav": w, "text": str(text or "").strip()})

    return {
        "results": results,
        "device": "cuda" if use_cuda else "cpu",
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IndicConformer standalone worker (one language per call).")
    ap.add_argument("--lang", required=True, help="language code: te or hi")
    ap.add_argument("--decoder", default="ctc", choices=list(DECODERS))
    ap.add_argument("--manifest", required=True,
                    help="JSON list of wav paths, or path to a JSON file containing that list")
    args = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    try:
        payload = _run(args)
    # one-line failure contract; never leak tracebacks or tokens
    except Exception as exc:  # noqa: BLE001
        print(f"indic_worker failed: {_one_line(f'{type(exc).__name__}: {exc}')}", file=sys.stderr)
        return 1

    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
