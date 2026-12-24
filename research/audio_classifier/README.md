# Audio classifier (research)

## Goal
Label each ~1 second of audio as `speech`, `music`, or `noise` so silence cutting never removes music/singing. This is research-only (`research/audio_classifier/`, not `src/` yet). No existing library code is changed by this track.

## Baseline (current behaviour)
- `src/editor/index/silence.py`: `detect_silences()` runs ffmpeg `silencedetect` (`noise_db`, default `-35 dB`, `min_s`, default `0.4 s`) and parses `silence_start/end` into spans. Pure energy/level rule.
- `src/editor/index/pipeline.py`: when `use_vad=True`, silence = `intersect_spans(detect_silences_vad(...), detect_silences(..., noise_db=-30.0))` (no speech AND low energy). When `use_vad=False`, ffmpeg silencedetect only.
- Limitation: energy/VAD silence is not "non-speech content to keep" — singing/music/ambient beds can be low-speech or low-energy and get cut. The classifier adds a content label so `music` spans are never deleted.

## Datasets (do not download until confirmed)
Place all data under `research/audio_classifier/data/` (gitignored).

| Dataset | Use | Official source | Licence (verify before use) | Approx. download size | Needed folders/files |
|---|---|---|---|---|---|
| MUSAN | music + noise (and speech examples) | OpenSLR SLR17: https://www.openslr.org/17/ (file `musan.tar.gz`) | CC BY 4.0 (confirm on SLR17 page) | ~11 GB compressed | `data/musan/{music,noise,speech}/**/*.wav` |
| LibriSpeech | clean speech | OpenSLR SLR12: https://www.openslr.org/12/ (`train-clean-100.tar.gz`, `dev-clean.tar.gz`) | CC BY 4.0 (confirm on SLR12 page) | ~6.3 GB (train-clean-100) + ~337 MB (dev-clean) | `data/LibriSpeech/train-clean-100/**/*.flac`, `data/LibriSpeech/dev-clean/**/*.flac` |

AMI is dropped from this plan. MUSAN is **not** downloaded locally (too large / slow here); download it on Colab or Kaggle instead (below).

Notes: confirm licences/terms on the official pages before downloading. Do not redistribute datasets. Keep raw audio out of git.

## Mixed training set (how it will be built)
- Window: 3.0 s mono 16 kHz clips (resample on read).
- Labels/sources: `speech` = LibriSpeech (+ MUSAN speech optionally); `music` = MUSAN music; `noise` = MUSAN noise.
- Mixing: for speech examples, mix speech with a random noise or music background at random SNR in [0, 20] dB (50% clean speech, 50% mixed) so the model sees realistic overlap. Music/noise examples kept as-is; optionally mix music+noise at random SNR for robustness.
- Split by source file/recording (never by window) to avoid leakage: train/dev/test file lists fixed by seed.
- Manifest written as JSONL (path, label, start_s, duration_s, snr_db, seed). No audio copied.

## Model
- Frozen pretrained audio encoder from Hugging Face (default candidate: `laion/clap-htsat-unfused` or `MIT/ast-finetuned-audioset-10-10-0.4593` / PANNs-style; final choice confirmed after a small local smoke test for Windows/CPU viability). YAMNet/PANNs/wav2vec2 are acceptable alternatives; prefer a model with an AudioSet-like embedding.
- Small trainable head: linear/MLP (`embedding_dim -> 128 -> 3`) with softmax, class-weighted cross-entropy.
- Cache embeddings to disk (`features/`, gitignored) so training/eval runs without the encoder after extraction. CPU-safe; GPU optional (Kaggle/Colab free).

## Evaluation
- Frame/second-level F1 per class (speech/music/noise) + macro F1.
- Confusion matrix (counts and normalized).
- Report on held-out files (file-level split) AND on my own clips (manual spot-check list; reported separately).
- Baseline comparison: current silence rule (`silence.py`/pipeline logic) mapped to {silence, non-silence} vs content labels — measure music removed by baseline vs kept by classifier.
- Metrics saved as JSON; `results.md` table with 3 honest limitations.

## Compute / reproducibility
- Runs on CPU (embedding extraction batched, resumable) or free Kaggle/Colab GPU.
- Seeded (numpy/torch/random), deterministic file splits, resumable extraction/training checkpoints (gitignored).
- No network in unit tests; tiny synthetic audio fixtures generated in tests.

## Steps
1. README + plan + gitignore (this). **Stop for data confirmation.**
2. Dataset builder + embedding extraction script, resumable, CPU smoke test on 20 files.
3. Training + evaluation script, seeded, per-class F1/confusion/baseline comparison, JSON + `results.md` (3 honest limitations). Unit tests with tiny synthetic audio.
4. `label_audio(path) -> list[(start,end,label)]`, optional index field `audio_classes` (default empty, old indexes load), `--audio-classes MODEL_PATH` on `python -m editor.index`; `cut_silence` never deletes spans labelled music when `audio_classes` exist. Fake-classifier tests. Keep `pytest -q` and evals green. **Done**: `src/editor/index/audio_classes.py`, `schema.AudioClass`, `pipeline.build_index(audio_classifier=...)`, `cut_silence` music guard; `--audio-classes ast` (MIT AST) / `ast-small` / trained head `.npz` / HF AST id. Music spans are also subtracted from `silences` at build time.

## Zero-shot AudioSet labelling (no training data needed)
`zero_shot_audioset.py` loads `MIT/ast-finetuned-audioset-10-10-0.4593` (86M params, ~346 MB safetensors; auto-falls back on low memory to `bookbot/distil-ast-audioset`, 44M, ~176 MB, or `--small`), maps AudioSet's 527 labels to `speech` / `music` (incl. `Singing`) / `noise` (sigmoid top-3 mean per group), and labels 3 s windows as `[(start, end, label)]` (same format as `label.py`).
- `python research/audio_classifier/zero_shot_audioset.py path/to/clip.mp4 --small` (or `--model <hf-id> --device cuda`).

## Evaluation on my own clips
`eval_clips.py` compares (a) the current silence rule (`silencedetect=noise=-35dB:d=0.4`), (b) zero-shot AudioSet, (c) the trained MLP head. Provide a folder of clips plus a CSV with lines `file,start,end,label` (`label` = `speech`/`music`/`singing`/`noise`); see `test_audio_classifier.py` for format.
- `python research/audio_classifier/eval_clips.py --clips-dir <folder> --labels <file.csv> --head-model <model.npz>`
- Writes `eval_clips.json` and `eval_clips.md`: per-class F1/macro F1/confusion per method, plus per-file seconds of music/singing each method would delete (labelled `noise`, or silence for baseline), timing per audio minute, and `window_errors` (per-window mistakes, e.g. for worst-window analysis).
- `--device cuda` runs AST/head encoder on GPU when available; default `cpu`. `--skip-zeroshot` / `--skip-head` skip methods.

## Seeded synthetic test clips
`make_test_clips.py` builds 8 black-video mp4 clips (45-60 s each, `--seed 0`) from LibriSpeech dev-clean speech, `music/*.mp3|wav|flac`, and generated pink/white noise: 5-15 s segments with short `silence` gaps, 25% of speech segments with music mixed 5-15 dB underneath (still labelled `speech`), and 2 clips with a no-gap speech→music transition. Singing is labelled `music`. Writes `my_clips/labels.csv` (`file,start,end,label`, compatible with `eval_clips.py`; `silence` maps to `noise`) and `my_clips/meta.json` (segment metadata, gitignored).
- `python research/audio_classifier/make_test_clips.py --seed 0`
- `python research/audio_classifier/eval_clips.py --clips-dir research/audio_classifier/my_clips --labels research/audio_classifier/my_clips/labels.csv --head-model research/audio_classifier/runs/smoke/model.npz --out research/audio_classifier/runs/clips_eval`

## MUSAN + GPU training on Colab / Kaggle (do not download MUSAN locally)
Run these cells in order (Colab: Runtime → Change runtime type → T4 GPU; Kaggle: New Notebook → Accelerator → GPU T4). Check free disk first: MUSAN ~11 GB + LibriSpeech ~6.6 GB + checkpoints; Kaggle's default working disk is limited, so delete tarballs after extraction.

1. Get the scripts and dependencies:
```bash
!git clone https://github.com/Manideep2k4/video-editor.git
%cd video-editor
!pip -q install -U torch transformers numpy
!ffmpeg -version | head -n 1   # if missing: !apt-get -qq install ffmpeg
```
(On Kaggle, use `!` in code cells and omit `%cd`; `cd` via Python `os.chdir` or run commands with `workdir` pointing to the cloned repo.)

2. Download MUSAN there and extract (official SLR17 file; ~11 GB):
```bash
!mkdir -p research/audio_classifier/data
!curl -L -o research/audio_classifier/data/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
!tar -xzf research/audio_classifier/data/musan.tar.gz -C research/audio_classifier/data
!rm research/audio_classifier/data/musan.tar.gz
```
Expect `research/audio_classifier/data/musan/{music,noise,speech}/**/*.wav`.

3. Download LibriSpeech speech there (SLR12):
```bash
!curl -L -o research/audio_classifier/data/train-clean-100.tar.gz https://www.openslr.org/resources/12/train-clean-100.tar.gz
!curl -L -o research/audio_classifier/data/dev-clean.tar.gz https://www.openslr.org/resources/12/dev-clean.tar.gz
!tar -xzf research/audio_classifier/data/train-clean-100.tar.gz -C research/audio_classifier/data
!tar -xzf research/audio_classifier/data/dev-clean.tar.gz -C research/audio_classifier/data
!rm research/audio_classifier/data/train-clean-100.tar.gz research/audio_classifier/data/dev-clean.tar.gz
```
Expect `research/audio_classifier/data/LibriSpeech/{train-clean-100,dev-clean}/**/*.flac`.

4. Build manifest, extract embeddings on GPU (resumable), train/eval:
```bash
!python research/audio_classifier/build_dataset.py --data-root research/audio_classifier/data --out research/audio_classifier/data/manifest.jsonl
!python research/audio_classifier/extract_embeddings.py --manifest research/audio_classifier/data/manifest.jsonl --out-dir research/audio_classifier/features --device cuda --max-windows-per-file 3
!python research/audio_classifier/train_eval.py --features research/audio_classifier/features --out research/audio_classifier/runs/musan --seed 7 --epochs 300
```

5. Save `results.json` (and optionally `results.md` / `model.npz`) back:
- Colab:
```python
from google.colab import files
files.download('research/audio_classifier/runs/musan/results.json')
files.download('research/audio_classifier/runs/musan/results.md')
files.download('research/audio_classifier/runs/musan/model.npz')
```
- Kaggle: copy to `/kaggle/working/` (`!cp research/audio_classifier/runs/musan/results.json /kaggle/working/results.json`), then use the right-hand **Output → Download** (or **Save Version**). Never commit `results.json`, features, or checkpoints.
