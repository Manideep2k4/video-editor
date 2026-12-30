## WHY: Opt-in visual importance scores from CLIP clip embeddings
## WHAT: Samples one mid-clip frame per 2 s, embeds with CLIP ViT-B/32, saves <video>.clip.npz
## RAISES: nothing for missing deps/model — prints one warning and skips
## CHANGE HERE: Clip length, frame size, model name, smoothing window
"""Opt-in CLIP visual scoring for QVHighlights-style 2 s clips.

Frames are sampled at 1 per 2 s (mid-clip, 224x224 center crop) and embedded with
`openai/clip-vit-base-patch32` (T x 512, fp16) into a sidecar next to the video.
Embeddings are never written into the MediaIndex JSON. Both deps and model weights
are loaded lazily; if either is unavailable, one warning is printed and we skip.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # optional dependency
    np = None  # type: ignore[assignment]

MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_S = 2.0
FRAME_SIZE = 224
SMOOTH_K = 3
_GENERIC_QUERY = "the most interesting moment"
_warned = False
_model_cache: dict = {}


def _warn(msg: str) -> None:
    global _warned
    if not _warned:
        print(f"warning: visual importance skipped ({msg})", file=sys.stderr)
        _warned = True


def sidecar_path(video: str | Path) -> Path:
    p = Path(video)
    return p.with_name(p.stem + ".clip.npz")


def smooth_scores(scores: np.ndarray, k: int = SMOOTH_K) -> np.ndarray:
    """Centered moving average with edge padding; same length as `scores`."""
    s = np.asarray(scores, dtype=np.float32)
    if k <= 1 or len(s) == 0:
        return s
    pad = k // 2
    return np.convolve(np.pad(s, (pad, pad), mode="edge"), np.ones(k, np.float32) / k, mode="valid")


def sample_clip_frames(
    video: str | Path, *, clip_s: float = CLIP_S, size: int = FRAME_SIZE
) -> np.ndarray | None:
    """One RGB frame per `clip_s` at mid-clip, center-cropped to `size` x `size`."""
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{clip_s / 2:g}", "-i", str(video),
        "-vf", f"fps={1 / clip_s:g},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        _warn(f"frame sampling failed: {exc}")
        return None
    frame_bytes = size * size * 3
    n = len(proc.stdout) // frame_bytes
    if not n:
        _warn("no frames sampled")
        return None
    return np.frombuffer(proc.stdout[:n * frame_bytes], dtype=np.uint8).reshape(n, size, size, 3)


def _resolve_device(device: str = "auto"):
    try:
        import torch
    except ImportError:
        return "cpu", False
    if device == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = device == "cuda" and torch.cuda.is_available()
    return ("cuda" if use_cuda else "cpu"), use_cuda


def load_clip_model(device: str = "auto"):
    """Lazy CLIP model + processor; returns None and warns once if unavailable."""
    key = ("clip", device)
    if key in _model_cache:
        return _model_cache[key]
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        _warn(f"missing dependency: {exc}")
        return None
    try:
        dev_name, use_cuda = _resolve_device(device)
        dev = torch.device(dev_name)
        try:
            model = CLIPModel.from_pretrained(MODEL_NAME, use_safetensors=True).to(dev).eval()
        except Exception:  # noqa: BLE001
            model = CLIPModel.from_pretrained(MODEL_NAME).to(dev).eval()
        if use_cuda:
            model = model.half()
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001
        _warn(f"CLIP model unavailable ({exc})")
        return None
    out = {"model": model, "processor": processor, "torch": torch, "device": dev, "fp16": use_cuda}
    _model_cache[key] = out
    return out


def embed_frames(frames: np.ndarray, device: str = "auto", batch_size: int = 16) -> np.ndarray | None:
    """Return L2-normalized fp16 [T, 512] CLIP image embeddings."""
    loaded = load_clip_model(device)
    if loaded is None:
        return None
    torch, model, proc, dev = loaded["torch"], loaded["model"], loaded["processor"], loaded["device"]
    use_cuda = bool(loaded.get("fp16"))
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            batch = proc(images=list(frames[i : i + batch_size]), return_tensors="pt", padding=True)
            inputs = {k: v.to(dev) for k, v in batch.items()}
            if use_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    feats = model.get_image_features(**inputs)
            else:
                feats = model.get_image_features(**inputs)
            feats = getattr(feats, "pooler_output", feats)  # transformers >=5 returns a BaseModelOutput
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            if hasattr(feats, "detach"):
                feats = feats.detach()
            out.append(feats.cpu().numpy().astype(np.float16))
    return np.concatenate(out, axis=0)


def embed_video_to_sidecar(
    video: str | Path, *, device: str = "auto", clip_s: float = CLIP_S, cache=None, cache_params: dict | None = None,
    media_hash: str | None = None,
) -> Path | None:
    """Extract CLIP clip embeddings and save <video>.clip.npz; None when skipped."""
    params = {"v": 1, "clip_s": clip_s, "model": MODEL_NAME, "size": FRAME_SIZE, "device": device, **(cache_params or {})}
    out = sidecar_path(video)
    h: str | None = None
    if cache is not None:
        try:
            h = media_hash or cache.file_sha256(video)
            key = cache.make_key(media_hash=h, stage="clip_sidecar", params=params)
            hit = cache.get(cache.cache_root(), key)
            if hit and out.exists():
                return out
        except Exception:  # noqa: BLE001, S110
            pass
    if load_clip_model(device) is None:
        return None
    frames = sample_clip_frames(video, clip_s=clip_s)
    if frames is None:
        return None
    emb = embed_frames(frames, device=device)
    if emb is None:
        return None
    np.savez(out, features=emb)
    if cache is not None and h is not None:
        try:
            key = cache.make_key(media_hash=h, stage="clip_sidecar", params=params)
            cache.put(cache.cache_root(), key, {"sidecar": str(out), "t": len(emb)})
        except Exception:  # noqa: BLE001, S110
            pass
    return out


def load_sidecar(video_or_sidecar: str | Path) -> np.ndarray | None:
    """Load [T, 512] embeddings from a sidecar, or None if absent/unreadable."""
    if np is None:
        return None
    p = Path(video_or_sidecar)
    path = p if p.suffix == ".npz" else sidecar_path(p)
    try:
        with np.load(path, allow_pickle=False) as z:
            return np.asarray(z["features"], dtype=np.float32)
    except (OSError, ValueError, KeyError):
        return None


def score_query(embeddings: np.ndarray, query: str, *, device: str = "auto", k: int = SMOOTH_K) -> np.ndarray | None:
    """Cosine(query, clip embeddings) smoothed over k clips; None if CLIP unavailable."""
    loaded = load_clip_model(device)
    if loaded is None:
        return None
    torch, model, proc, dev = loaded["torch"], loaded["model"], loaded["processor"], loaded["device"]
    try:
        batch = proc(text=[query[:200]], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            q = model.get_text_features(**{key: v.to(dev) for key, v in batch.items()})
    except Exception as exc:  # noqa: BLE001
        _warn(f"text encoding failed: {exc}")
        return None
    q = getattr(q, "pooler_output", q)  # transformers >=5 returns a BaseModelOutput
    if hasattr(q, "detach"):
        q = q.detach()
    q = q.cpu().numpy().astype(np.float32)
    q /= np.linalg.norm(q) + 1e-8
    v = np.asarray(embeddings, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    return smooth_scores(v @ q[0], k=k)


def avg_ranks(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> list[float]:
    """Average per-item ranks (1 = best); returns scores in (0, 1], higher is better."""
    x, y = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    n = len(x)
    if n == 0 or len(y) != n:
        return [0.0] * n

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(-values, kind="stable")
        out = np.empty(n, dtype=np.float32)
        out[order] = np.arange(1, n + 1, dtype=np.float32)
        return out

    return (1.0 - 0.5 * (ranks(x) + ranks(y) - 2) / max(n - 1, 1)).tolist()


def fuse_highlights(segments, clip_scores: np.ndarray, clip_s: float = CLIP_S):
    """Return copies of `segments` with scores fused by average per-segment rank."""
    if not segments or len(clip_scores) == 0:
        return segments
    visual = []
    for seg in segments:
        i = min(max(int(seg.s / clip_s), 0), len(clip_scores) - 1)
        j = min(max(int(np.ceil(seg.e / clip_s)), i + 1), len(clip_scores))
        visual.append(float(np.mean(clip_scores[i:j])))
    existing = [seg.score for seg in segments]
    fused = avg_ranks(existing, visual)
    return [seg.model_copy(update={"score": round(10.0 * r, 3)}) for seg, r in zip(segments, fused)]
