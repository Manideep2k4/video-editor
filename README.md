# editor

Describe an edit; the agent produces a validated JSON timeline (EDL); ffmpeg renders it once. The model chooses typed tools and never writes commands.

## Quick start

```bash
pip install -e ".[dev,asr,vision]"          # ffmpeg must be on PATH
cp .env.example .env                        # optional; .env is git-ignored
python -m editor.index clip.mp4 --source-id main --asr --engine groq --vad --faces -o clip.index.json
python -m editor.agent "cut the dead air, add captions and make it a reel" \
  --index clip.index.json --video clip.mp4 --render reel.mp4
```

`.env` is optional; without it the free offline keyword planner is used:

```
EDITOR_LLM_PROVIDER=groq
GROQ_API_KEY=...
EDITOR_LLM_MODEL=openai/gpt-oss-120b
```

Output is `reel.mp4` plus `reel.srt`. Add `--no-burn-captions` for the `.srt` only, `--no-verify-preview` to skip the cheap proxy check, or `--clean-captions` for opt-in spelling cleanup (not for measuring accuracy). Audio-only input is rejected with a clear message.

On an edit that did not ask for a much shorter result, a cut removing over half the video is skipped with a warning unless you pass `--allow-large-cut`. If a caption request finds no speech, the agent warns (`no speech found; captions not added`) and still exits 0. Captions are grouped to at most 6 words and 32 visible characters (24 for 9:16) and wrapped to at most 2 SRT lines.

Captions end at clip boundaries, so a cut never repeats the same cue text on both sides. Silence cuts shrink around transcript words instead of cutting through speech. Groq ASR accepts `--languages te,hi,en` (a detected Indic language retries only in Indic) and `--verify-model whisper-large-v3-turbo`; agreement is scored only on chunks where both models returned the same language and is not an accuracy measure. `--transcript FILE` supplies the correct words when ASR gets them wrong.

## ASR engines

- `local` (`--asr`, default): faster-whisper on this machine (`--model`, `--language`).
- `groq` (`--asr --engine groq`): hosted Whisper on Groq (needs `GROQ_API_KEY` or `EDITOR_LLM_API_KEY`).
- `indic` (`--asr --engine indic`): local AI4Bharat IndicConformer (`ai4bharat/indic-conformer-600m-multilingual`), which beat Whisper on Telugu and Hindi in our FLEURS benchmark. It runs in a **separate `.venv-indic`** via a small subprocess worker so its torch/onnxruntime stack never mixes with the main venv. Needs `ffmpeg` on PATH and Silero VAD (`pip install -e ".[asr]"`) in the main venv.

Create `.venv-indic` (Python 3.10; `.venv*/` is already in `.gitignore` — **never commit `.venv-indic`**). Exact pins from the benchmark setup:

```bash
python -m venv .venv-indic   # use Python 3.10 (3.10.7 in the benchmark setup)
# CUDA 12.1 GPU build (Windows/Linux); CPU-only machines: torch==2.5.1 torchaudio==2.5.1 from PyPI and onnxruntime==1.20.0
.venv-indic/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121 torchaudio==2.5.1+cu121
.venv-indic/Scripts/python -m pip install transformers==4.46.3 onnxruntime-gpu==1.20.0 numpy==1.26.4 soundfile==0.14.0 onnx==1.20.1 huggingface-hub==0.26.5
# Linux path to python: .venv-indic/bin/python
```

The model repo is gated on Hugging Face: accept its terms once and run `huggingface-cli login` (cached HF login is used automatically; tokens are never read from `.env` by the worker). Model weights are downloaded to the normal HF cache on first use. If CUDA onnxruntime init fails, the worker falls back to CPU.

Run it (run from the repo root so `./.venv-indic` is found, or set `EDITOR_INDIC_PYTHON` / pass `--indic-python`):

```bash
python -m editor.index talk.mp4 --source-id talk --asr --engine indic --language te --decoder ctc -o talk.index.json
# --decoder rnnt selects the RNN-T head (default: ctc)
# --indic-python .venv-indic/Scripts/python.exe  (or env EDITOR_INDIC_PYTHON)
```

Limits (stage A): **Telugu (`te`) and Hindi (`hi`) only** — other languages fail with "not benchmarked"; **one language per file** (`--language` is required and fixed for the whole file; no per-chunk language switching); **approximate word timings** (IndicConformer emits segment text, so VAD speech spans — merged across gaps < 0.3 s and split into equal pieces ≤ 20 s — have their words timed proportionally to normalised token length with a 0.02 s floor; supply `--transcript FILE` to align exact words onto these timings). Cache keys include `engine`, `decoder` and `language`.

## Audio guard (`--audio-classes`, opt-in)

Install `pip install -e ".[dev,audio]"` and place the trained head at `research/audio_classifier/models/head.joblib` (git-ignored), then run `python -m editor.index clip.mp4 --audio-classes ...`. It classifies 3 s windows (1.5 s hop) into `speech` / `music` / `noise` using MIT AST embeddings + the trained head, writes merged `audio_classes` segments `{start, end, label, conf}` to the index, and makes `cut_silence` skip any silence range overlapping a `music` segment (any confidence). Without the flag, indexing and `cut_silence` are unchanged; missing dependencies or head file print one warning and skip.

Measured on the 135 seeded 3 s test windows (`research/audio_classifier/eval_clips.py`):

| method | speech F1 | music F1 | noise F1 | macro F1 | music deleted s |
|---|---|---|---|---|---|
| silence_rule | 0.526 | 0.000 | 0.000 | 0.175 | 0.003 |
| zero_shot_audioset | 0.957 | 0.960 | 0.949 | 0.955 | 5.063 |
| trained_head (chosen) | 0.979 | 0.990 | 0.959 | 0.976 | 0.134 |

The trained head beats zero-shot by 0.021 macro F1 (≥ 0.01 rule) and cuts 38× less music. See [research/audio_classifier/README.md](research/audio_classifier/README.md).

## Visual importance (`--visual-importance`, opt-in)

`python -m editor.index talk.mp4 --asr --visual-importance` samples one mid-clip frame per 2 s (224x224 center crop) and embeds it with CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) into a sidecar `<video>.clip.npz` (`features` float16 `[T,512]`, `clip_s`, `model`). Embeddings are never written into the index JSON.

`suggest_reel` loads the sidecar when present and fuses highlight scores with a query-conditioned CLIP cosine score by per-segment rank average (falls back to a generic "interesting moment" query). If `transformers`/`torch`/model weights are unavailable, indexing prints one warning and skips; `suggest_reel` behaves exactly as before when no sidecar exists. No new default dependency; use the existing ML env (torch/transformers) and `pip install -e ".[dev]"` for the rest.

**QVHighlights test confirmation** (CLIP cosine, official `standalone_eval`, no tuning; `research/highlight_model/confirm_test.py`): k=1 (no smoothing) mAP 36.68 / Hit@1 61.28; k=3 smoothing mAP 39.42 / Hit@1 65.56. (Val reference: k=1 37.01/63.03, k=3 39.90/67.03; see `research/highlight_model/README.md`.) Limits: validated on QVHighlights vlogs/news-style clips with 2 s clip granularity; not validated on talking-head/podcast reels, and frame sampling here is one mid-clip ffmpeg frame (not the dataset's precomputed 0.5 fps feature stream).

## Fillers (`remove_fillers`, `level`)

`index/fillers.py` holds per-language starter lists (`# starter list, needs native review`) for English (`en`), Hindi (`hi`), Telugu (`te`) and romanized Hindi/Telugu forms. Every `Filler` in the index gets a `kind` (`"hesitation"` by default, so old index JSON still loads):

- **`hesitation`** (removed by default): `um, uh, umm, uhh, erm, er, ah, hmm, hm, mm, mmm` plus repeated-letter elongations (`uuumm`, `aah`, `hmmm`), Hindi `उम, उम्म, अम्म, हम्म, हम्` (and elongations like `उम्म्म`), Telugu `ఉమ్, ఉమ్మ్, హమ్, హ్మ్` (and `ఉమ్మ్మ్`, `ఉఉమ్`). Matching normalises case/NFC/punctuation via `align_text.normalise_token`. Real common words (`आ`, `तो`, `हूं`) are never flagged.
- **`marker`** (opt-in): `basically, actually, "you know"` (matched across two adjacent words too), Hindi `मतलब, matlab, यानी, बेसिकली, एक्चुअली`, Telugu `అంటే, ante`.

`remove_fillers` takes `level: "hesitations" | "all"` (default `"hesitations"` removes only `kind="hesitation"`; `"all"` also removes `kind="marker"`). Keyword planner: `"remove fillers"` → `hesitations`; `"remove all filler words"` / `"remove matlab/basically"` → `all`. The index CLI (stderr summary line) and agent CLI report hesitation and marker counts separately, as does `remove_fillers`'s patch note.

Limits: Telugu/Hindi filler detection only works when ASR actually writes the filler into the transcript with word timings. faster-whisper (`keep_fillers=True` prompt) and verbatim transcripts (`--transcript FILE`) help; **IndicConformer often omits or normalises fillers**, and its word timings are approximate (VAD-span interpolation), so filler cuts on Indic-engine indexes can be imprecise. The lists are a starter set and need native review.

## Noise reduction (`denoise`, render-time only)

`Output.denoise` (`"off"` default, also `"light"`, `"medium"`, `"strong"`) is applied **only at render time** on the final concatenated audio before AAC encode (source-time index/silence/filler detection and proxy analysis of raw files are unchanged). `SetDenoise` patch op and the `"denoise"` tool (`level: "light" | "medium" | "strong" | "off"`, default `"medium"`) set it; old EDL JSON without `denoise` loads as `"off"`. Keyword planner: `"denoise"`, `"remove noise"`, `"clean audio"`, `"reduce background noise"` → `medium`; adding `"strong"`/`"heavy"` → `strong`.

Audio chain (keeps the native sample rate and channel layout; output stays AAC):

| level | ffmpeg chain (after concat, before AAC) |
|---|---|
| `light` | `highpass=f=80,afftdn=nr=8:nf=-30` |
| `medium` | `highpass=f=80,afftdn=nr=14:nf=-28` |
| `strong` | `highpass=f=80,afftdn=nr=22:nf=-25` |

Limits: denoise is **render-time only** (it does not change ASR, silence detection or filler detection). **`strong` can make speech sound watery / metallic** (FFT denoiser musical noise and consonant smearing); prefer `light`/`medium` for voice. `highpass=f=80` also trims low bass/rumble below 80 Hz.

Measured on a **synthetic** lavfi signal only (440 Hz sine gated on for 2 s / off for 2 s plus continuous `anoisesrc` pink noise at 48 kHz; RMS via `astats` over interior windows `[2.3–3.9, 6.3–7.9, 10.3–11.9, 14.3–15.9]` s for silent gaps and `[0.3–1.9, 4.3–5.9, 8.3–9.9, 12.3–13.9]` s for tone segments, filter chain applied before AAC):

| level | gap noise-floor RMS (amp) | gap noise-floor RMS (dBFS) | noise-floor reduction vs off | tone-segment RMS (dBFS) | tone-segment RMS change |
|---|---|---|---|---|---|
| `off` (baseline) | 0.010782 | -39.35 | 0.00 dB | -33.01 | 0.00 dB |
| `light` | 0.003554 | -48.99 | 9.64 dB | -34.15 | -1.14 dB |
| `medium` | 0.001835 | -54.73 | 15.38 dB | -34.36 | -1.35 dB |
| `strong` | 0.000697 | -63.13 | 23.78 dB | -34.65 | -1.64 dB |

These numbers are on gated sine + pink noise only; they are **not** a claim of real-speech denoising quality or speech intelligibility.

## Checks

```bash
python -m pytest -q
python -m evals.run --synthetic --compare evals/baseline.json
```

Evals are offline: generated ffmpeg fixtures, no network, no paid API, no VLM.

## Docs

- [CODEMAP.md](docs/CODEMAP.md) — every file and the import graph.
- [ADDING_THINGS.md](docs/ADDING_THINGS.md) — recipes for new tools, index fields, detectors, providers, checks and evals.
- [DEBUGGING.md](docs/DEBUGGING.md) — symptoms and fixes for common failures.
- [ARCHITECTURE.md](docs/ARCHITECTURE.md), [LLM_PLANNER.md](docs/LLM_PLANNER.md), [DEPENDENCY_LICENSES.md](docs/DEPENDENCY_LICENSES.md).

## Limits

Free/local providers only. Haar is the default face detector; MediaPipe needs a local `.tflite` and no runtime download. Crops use a median tracked position per clip, not a moving path. The API store is in memory; there is no database, UI or job queue yet.

Indexing caches stage outputs under `.cache/editor/` (git-ignored), keyed by file hash + stage params/model; use `--no-cache` to bypass. `--jobs N` (default 2) runs independent stages concurrently. Audio-class and CLIP stages use CUDA fp16 when available; faster-whisper falls back to CPU int8 when CUDA libs are missing (prints one warning). Optional extra `pip install -e ".[gpu]"` installs `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` for CTranslate2 CUDA.

Times are seconds in source time; ranges are half-open `[start, end)`.
