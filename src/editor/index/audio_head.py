## WHY: Load the trained audio-class head from src (no research sys.path hacks)
## WHAT: AST embedder + sklearn head loader with sha256 verification
## RAISES: never for missing deps/head/checksum - callers warn and skip
## CHANGE HERE: default model path/env, checksum file name, encoder default
"""Trained speech/music/noise head used by opt-in audio classification.

The head file (`head.joblib`) is a (StandardScaler, MLPClassifier, classes) tuple
trained on MIT AST hidden-state mean embeddings. A sibling JSON file
(`head.joblib.sha256`) may contain `{"sha256": "...", "file": "head.joblib"}`; when
present the digest is verified before loading.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

DEFAULT_ENCODER = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16_000
WIN_S = 3.0


def default_head_path() -> Path:
    env = os.environ.get("EDITOR_AUDIO_HEAD")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "research" / "audio_classifier" / "models" / "head.joblib"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_head_checksum(head_path: Path) -> tuple[bool, str]:
    """Return (ok, message). Missing checksum file is accepted (backward compat)."""
    meta_path = head_path.with_suffix(head_path.suffix + ".sha256")
    if not meta_path.is_file():
        return True, "no checksum file"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = str(meta.get("sha256") or "").strip().lower()
    except Exception as exc:  # noqa: BLE001
        return False, f"checksum file unreadable: {exc}"
    if not expected:
        return False, "checksum file missing sha256"
    actual = _sha256(head_path)
    if actual != expected:
        return False, f"sha256 mismatch (expected {expected[:12]}..., got {actual[:12]}...)"
    return True, "ok"


def load_audio(path: str, sr: int = SR):
    import numpy as np

    try:
        import librosa

        y, _ = librosa.load(path, sr=sr, mono=True)
        return y.astype(np.float32)
    except Exception:  # noqa: BLE001, S110
        pass
    import subprocess

    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def windows(arr, sr: int = SR, win_s: float = WIN_S, hop_s: float = WIN_S):
    n = int(win_s * sr)
    hop = max(1, int(hop_s * sr))
    for start in range(0, max(1, len(arr) - n + 1), hop):
        chunk = arr[start : start + n]
        if len(chunk) < n:
            import numpy as np

            chunk = np.pad(chunk, (0, n - len(chunk)))
        yield start / sr, chunk


class ASTEmbedder:
    """Frozen AST encoder producing 768-d token-mean hidden states."""

    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str = "cpu"):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.fe = ASTFeatureExtractor.from_pretrained(model_name)
        try:
            self.model = ASTForAudioClassification.from_pretrained(
                model_name, output_hidden_states=True, use_safetensors=True
            ).to(self.device)
        except Exception:  # noqa: BLE001
            self.model = ASTForAudioClassification.from_pretrained(
                model_name, output_hidden_states=True
            ).to(self.device)
        if self.dtype == torch.float16:
            self.model = self.model.half()
        self.model.eval()

    def embed(self, chunks: list) -> np.ndarray:
        import numpy as np

        inputs = self.fe([c.tolist() for c in chunks], sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            if self.device.startswith("cuda"):
                with self.torch.autocast(device_type="cuda", dtype=self.torch.float16):
                    out = self.model(**inputs, output_hidden_states=True)
            else:
                out = self.model(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        return hidden.mean(dim=1).detach().float().cpu().numpy().astype(np.float32)


class TrainedHead:
    def __init__(self, head_path: str | Path, *, encoder_model: str = DEFAULT_ENCODER, device: str = "cpu", embedder: ASTEmbedder | None = None):
        import joblib

        ok, msg = verify_head_checksum(Path(head_path))
        if not ok:
            raise ValueError(f"audio head checksum failed: {msg}")
        self.scaler, self.mlp, classes = joblib.load(head_path)
        self.classes = [str(c) for c in classes]
        self.embedder = embedder or ASTEmbedder(encoder_model, device=device)

    def predict(self, chunks: list) -> tuple[list[str], np.ndarray]:
        import numpy as np

        x = self.scaler.transform(self.embedder.embed(chunks))
        probs = self.mlp.predict_proba(x)
        best = probs.argmax(axis=1)
        return [self.classes[int(i)] for i in best], probs.max(axis=1).astype(np.float32)


def label_audio(path: str, head_path: str | Path, *, hop_s: float = WIN_S, win_s: float = WIN_S, device: str = "cpu", encoder_model: str = DEFAULT_ENCODER, batch_size: int = 4, head: TrainedHead | None = None) -> list[tuple[float, float, str, float]]:
    model = head or TrainedHead(head_path, encoder_model=encoder_model, device=device)
    arr = load_audio(path)
    dur = len(arr) / SR
    chunk_list = list(windows(arr, sr=SR, win_s=win_s, hop_s=hop_s))
    raw: list[tuple[float, float, str, float]] = []
    for i in range(0, len(chunk_list), batch_size):
        batch = chunk_list[i : i + batch_size]
        preds, confs = model.predict([c for _, c in batch])
        for (start_s, _), lab, conf in zip(batch, preds, confs):
            end = min(dur, start_s + win_s)
            raw.append((float(start_s), float(end), lab, float(conf)))
    merged: list[tuple[float, float, str, float]] = []
    for s, e, lab, conf in raw:
        if merged and merged[-1][2] == lab and abs(merged[-1][1] - s) < 1e-3:
            a, _, _, c = merged[-1]
            merged[-1] = (a, e, lab, (c + conf) / 2.0)
        else:
            merged.append((s, e, lab, conf))
    return merged
