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
| AMI Meeting Corpus | real meeting speech / noise realism (held-out eval) | https://groups.inf.ed.ac.uk/ami/download/ (use official `amicorpus` download scripts; select Headset mix / `Mix-Headset` wavs only) | CC BY 4.0 (confirm on AMI page) | full corpus is very large (~100+ GB); **download only a small subset** (e.g. 10-20 meetings, Headset-mix wavs) ≈ 1-3 GB depending on selection | `data/ami/<meeting_id>/audio/<meeting_id>.Mix-Headset.wav` (or the exact path produced by the official script) |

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
4. `label_audio(path) -> list[(start,end,label)]`, optional index field `audio_classes` (default empty, old indexes load), `--audio-classes MODEL_PATH` on `python -m editor.index`; `cut_silence` never deletes spans labelled music when `audio_classes` exist. Fake-classifier tests. Keep `pytest -q` and evals green.
