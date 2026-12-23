## WHY: Quick confidence that the research data/feature pipeline works on this machine
## WHAT: Builds a tiny manifest and extracts a handful of embeddings
## RAISES: SystemExit on failure
## CHANGE HERE: Smoke size/model
"""CPU smoke test: manifest + 20 files max + embedding extraction."""
from __future__ import annotations

import json
from pathlib import Path

from build_dataset import build_manifest
from extract_embeddings import run


def main() -> int:
    root = Path("research/audio_classifier")
    data = root / "data"
    manifest = data / "manifest_smoke.jsonl"
    summary = build_manifest(data, manifest, seed=7, max_per_label=10)
    print("manifest:", json.dumps(summary))
    res = run(manifest, root / "features_smoke", model_name="facebook/wav2vec2-base", device="cpu",
              limit=20, force=True, max_windows_per_file=1)
    print("extract:", json.dumps(res))
    assert res["done"] > 0
    # confirm files exist
    feats = list((root / "features_smoke").rglob("*.npy"))
    print("feature_files:", len(feats))
    assert feats
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
