# Installation and configuration reference

Detailed setup and flag reference for [README.md](../README.md). Run commands from the repository root with your project virtual environment activated unless a block says otherwise.

Every command below was checked against `--help` or run locally offline (`EDITOR_SKIP_DOTENV=1`, `.env` loading disabled, and external sockets blocked in child processes). Commands that call a hosted API or use the separate Indic venv are labelled `(needs a Groq key)` or `(needs the .venv-indic setup)` and were not run end-to-end offline.

## Prerequisites and extras

- **Python `>=3.10`** (`pyproject.toml` `requires-python`). The `.venv-indic` benchmark stack used Python 3.10.7. CI runs on Python 3.12; a fresh `.[dev]` venv was also tested here on Python 3.13.
- **ffmpeg and `ffprobe` on `PATH`**. Check with `ffmpeg -version` and `ffprobe -version`. H.264 output uses `libx264`; burned captions use the ffmpeg subtitle/ASS filter (`libass` in a full build). Audio-only input is rejected with a clear error message.
- `pip install -e ".[dev]"` needs PyPI access unless wheels are already cached or in a local folder. To install strictly offline from a pre-built wheel folder:
  `pip install --no-index --find-links /path/to/wheelhouse -e ".[dev]"`
  After installation, loudness-silence indexing, the keyword planner and ffmpeg rendering run without network.

Extras from `pyproject.toml` (combine extras inside one bracket pair, e.g. `.[dev,asr,vision]`):

| Extra | Installs (summary) | Needed for |
| --- | --- | --- |
| `dev` | `pytest`, `httpx`, `ruff`, `numpy` | Tests, lint, codemap check, and tests that import numpy |
| `asr` | `faster-whisper` | `--asr` (`--engine local`), `--vad` (Silero VAD bundled with faster-whisper), and Silero VAD for `--engine indic` in the main venv |
| `vision` | `opencv-python-headless>=4.8,<5` | `--faces` with the default offline Haar cascade (`<5` pin: OpenCV 5 dropped the Haar detector) |
| `face-mediapipe` | `mediapipe` | `--face-detector mediapipe`; also needs a local `.tflite` file via `--face-model` (no runtime download) |
| `audio` | `torch`, `transformers`, `scikit-learn`, `joblib`, `numpy` | `--audio-classes` and `--visual-importance` (plus a trained head or CLIP weights — see below) |
| `gpu` | CUDA 12 cuBLAS/cuDNN runtime wheels (non-macOS) | Optional CUDA libraries for CTranslate2 (`faster-whisper`) on Windows/Linux; `pyproject.toml` notes: install in a venv that already has torch CUDA, harmless if unused |

The Gradio app in `space/` is not a `pyproject.toml` extra. For a local run install `pip install "gradio>=4.44.0"` alongside `-e ".[dev]"` (`space/requirements.txt` lists `gradio>=4.44.0` and pins `editor` from git for hosted Space builds; locally the editable install is used).

## Keys, `.env` and planner configuration

`.env` is listed in `.gitignore`. Create it from the template (skip if you already have a `.env` so you do not overwrite keys):

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

Put keys in `.env` (or export them in your shell) and never commit them. Do not put real keys in `.env.example`. `.env` is loaded automatically by the agent factory and Groq index builder unless `EDITOR_SKIP_DOTENV=1` is set in the environment (used for all offline verification runs).

- **Groq ASR key**: `GROQ_API_KEY`, checked first, then `EDITOR_LLM_API_KEY` (`src/editor/index/asr_groq.py`).
- **LLM planner selection** (`src/editor/agent/factory.py`, presets in `src/editor/llm/providers.py`):
  - `EDITOR_LLM_PROVIDER` unset/empty → `RuleBasedPlanner` (`rules`), free and offline.
  - `EDITOR_LLM_PROVIDER` set → `LLMPlanner` wrapped in `FallbackPlanner` with `RuleBasedPlanner` as fallback, so rate limits or planner errors fall back to keyword rules. `groq` is a built-in preset. Note key precedence differs from ASR: `client_from_env` checks `EDITOR_LLM_API_KEY` **first**, then the preset's `GROQ_API_KEY`.
  - If `EDITOR_LLM_PROVIDER` is set without a key (or with an unknown provider name), `client_from_env` raises `ConfigError` at startup. `EDITOR_LLM_MODEL` overrides the preset model; `EDITOR_LLM_BASE_URL` overrides the endpoint URL.
  - `.env.example` and `src/editor/llm/providers.py` list all preset names. One hosted preset accepts only model IDs ending in `:free`; the local `ollama` preset needs no API key. See [LLM_PLANNER.md](LLM_PLANNER.md) for provider-specific notes (that page names providers not repeated here).

A minimal Groq planner `.env`:

```dotenv
EDITOR_LLM_PROVIDER=groq
GROQ_API_KEY=
# EDITOR_LLM_MODEL=
# EDITOR_LLM_BASE_URL=
```

## IndicConformer setup

`--engine indic` runs local AI4Bharat IndicConformer (`ai4bharat/indic-conformer-600m-multilingual`) in a **separate Python 3.10 `.venv-indic`** via a subprocess worker (`src/editor/index/indic_worker.py`) so its torch/onnxruntime stack never mixes with the main venv. `.venv*/` is in `.gitignore` — never commit `.venv-indic`.

Create `.venv-indic` with Python 3.10 (3.10.7 in the benchmark setup). Exact package pins are carried over from the prior README's benchmark setup (installing them downloads from PyPI / the PyTorch wheel index, so network is needed; these install commands were not re-run here). Pick the CUDA 12.1 GPU build on a CUDA machine, or the CPU-only alternative noted below each block:

Windows PowerShell (GPU build):
```powershell
py -3.10 -m venv .venv-indic
.\.venv-indic\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121 torchaudio==2.5.1+cu121
.\.venv-indic\Scripts\python.exe -m pip install transformers==4.46.3 onnxruntime-gpu==1.20.0 numpy==1.26.4 soundfile==0.14.0 onnx==1.20.1 huggingface-hub==0.26.5
```
(If `py -3.10` is not installed, use `python -m venv .venv-indic` with a Python 3.10 interpreter on `PATH`. For CPU-only Windows, install `torch==2.5.1 torchaudio==2.5.1` from default PyPI and `onnxruntime==1.20.0` instead of the cu121 wheels and `onnxruntime-gpu`.)

Linux / macOS bash (GPU build on Linux; macOS CPU-only):
```bash
python3.10 -m venv .venv-indic   # or: python3 -m venv .venv-indic with Python 3.10
.venv-indic/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121 torchaudio==2.5.1+cu121
.venv-indic/bin/python -m pip install transformers==4.46.3 onnxruntime-gpu==1.20.0 numpy==1.26.4 soundfile==0.14.0 onnx==1.20.1 huggingface-hub==0.26.5
```
For CPU-only Linux/macOS (and all macOS machines), install `torch==2.5.1 torchaudio==2.5.1` from default PyPI and `onnxruntime==1.20.0` instead of the cu121 wheels and `onnxruntime-gpu`.

Model access and caching:

- The model repo is gated on Hugging Face: accept its terms on the model page once and run `huggingface-cli login` (installed with `huggingface-hub` in `.venv-indic`). The worker uses the cached HF login; tokens are never read from `.env` by the worker.
- Model weights download to the normal Hugging Face cache on **first use** (network needed once). If CUDA onnxruntime initialisation fails, the worker falls back to CPU.
- The main venv also needs `pip install -e ".[asr]"` so Silero VAD (`faster-whisper`) is available for segment speech spans, and `ffmpeg` on `PATH`.

How the main venv finds `.venv-indic` (`_resolve_python` in `src/editor/index/asr_indic.py`, in order): `--indic-python PATH`, then env `EDITOR_INDIC_PYTHON`, then `.venv-indic/Scripts/python.exe` relative to the current directory, then `.venv-indic/bin/python` relative to the current directory. Run from the repo root (where `.venv-indic/` lives) or pass an explicit path on other working directories; a nonexistent explicit path raises `AsrError` (`Indic ASR python not found: ...`).

Verified command form (labelled because it needs the separate venv and model weights):

```bash
python -m editor.index talk.mp4 --source-id talk --asr --engine indic --language te --decoder ctc -o talk.index.json
# ^ (needs the .venv-indic setup). Add --asr (without --asr the index is built with no ASR even if --engine indic is set).
# --decoder ctc is default; --decoder rnnt selects the RNN-T head.
# On Linux/macOS run from the repo root (./.venv-indic/bin/python is auto-detected) or pass --indic-python /path/to/.venv-indic/bin/python
```

Offline checks done here: `--help`, `--language fr` rejected with exit 2 (`--engine indic requires --language te or --language hi (one language per file; got 'fr')`), and a nonexistent `--indic-python` path exits cleanly with a friendly error. Full Indic inference was not re-run in this offline check. Cache keys include `engine`, `decoder` and `language`.

## Index CLI reference (`python -m editor.index`)

`python -m editor.index VIDEO [flags]`. With `-o`/`--out FILE` it writes the JSON file and prints `saved FILE: ...` to stderr; without `-o` it prints the JSON document to stdout and the `N words, M silences, ...` summary to stderr (both verified).

| Flag | Default | What it does and requirements |
| --- | --- | --- |
| `--source-id` | `v1` | Source identifier stored in `MediaIndex` and matched by `Source`/`DeleteRange` in the EDL |
| `-o` / `--out` | stdout | Output JSON path (convention `clip.index.json`; `*.index.json` is git-ignored) |
| `--jobs` | `2` | Max concurrent independent index stages (`1` = sequential) |
| `--no-cache` | off | Ignore and do not write the on-disk stage cache in `.cache/editor/` (keyed by file hash + stage params/model; git-ignored) |
| `--asr` | off | Enable transcription (default engine `local`). Without `--asr` the index has 0 words and filler detection has no transcript words. With `--asr --engine local` and no `[asr]` extra, it raises `RuntimeError: faster-whisper is not installed: pip install -e ".[asr]"` (surfaces as a worker traceback, non-zero exit — verified); install `[asr]` first |
| `--engine {local,groq,indic}` | `local` | `local` = faster-whisper in this venv; `groq` = hosted Groq Whisper; `indic` = IndicConformer subprocess |
| `--model` | `large-v3-turbo` | Passed to `local` faster-whisper only. The `groq` CLI path always constructs `GroqTranscriber` with its own default `whisper-large-v3` and does not forward `--model` |
| `--device` | `auto` | `auto` uses CUDA if `torch.cuda.is_available()` else `cpu` (plain `cpu` if torch is not installed). faster-whisper falls back to CPU int8 with one warning if CUDA libraries are missing |
| `--language` | auto (engine-dependent) | Fixed language code. **Required** and fixed per file for `indic` (`te` or `hi` only); for `groq` forces one language and disables `--languages` |
| `--languages` | none | `groq` only: comma-separated allowed ISO codes such as `te,hi,en` for per-chunk detection. Chunk length defaults to 10 s with ≥2 languages, else 25 s (`--chunk-s` overrides; `0` = one request). A detected Indic language retries only among allowed Indic languages |
| `--chunk-s` | auto (10 or 25) | `groq` chunk length in seconds (`0` = one request) |
| `--verify-model` | none | `groq` only: second model (for example `whisper-large-v3-turbo`) for word-agreement scoring. Agreement is computed only on chunks where both models returned the same language and is **not** an accuracy measure. Ignored with a stderr note when `--engine local` |
| `--compare-indic` / `--no-compare-indic` | auto | `groq` only: compare allowed Indic languages by mean `avg_logprob` (default on when ≥2 Indic languages are allowed) |
| `--transcript FILE` | none | UTF-8 `.txt` or `.srt` with the correct words; ASR supplies timings (`--asr` expected). Warns (`WARNING: transcript may not match the audio`) when words do not match ASR output |
| `--vad` | off | Silences = intersection of Silero VAD non-speech spans (`min_s=0.4`) and loudness silences at `-30 dB` (default loudness mode uses `-35 dB`, `d=0.4`). Needs the `asr` extra; the Silero ONNX model ships inside `faster-whisper` (ran offline here, exit 0) |
| `--faces` | off | Face tracks for face-aware crops. Default detector `haar` (offline OpenCV cascade bundled in `opencv-python-headless<5`, needs `[vision]`; ran offline here, exit 0) |
| `--face-detector` | `haar` | `haar` or `mediapipe` (`mediapipe` needs `[face-mediapipe]` and `--face-model`) |
| `--face-model` | none | Path to a local `blaze_face_short_range.tflite` (no downloads) |
| `--face-confidence` | `0.5` | Minimum MediaPipe detection confidence |
| `--face-fps` | `2.0` | Face samples per second |
| `--face-gap-s` | `1.25` | Join face samples into one track across gaps up to this many seconds |
| `--audio-classes [HEAD_PATH]` | off | Opt-in speech/music/noise labels on 3 s windows (1.5 s hop) from AST embeddings + a trained sklearn head. Default head path: `research/audio_classifier/models/head.joblib` (override with positional `HEAD_PATH` or `EDITOR_AUDIO_HEAD`); sibling `.sha256` digest checked when present. Needs `[audio]` and a head file (`research/audio_classifier/models/` is git-ignored, so train/place it first — see `research/audio_classifier/README.md`). Writes merged `audio_classes` segments; `cut_silence` never cuts ranges overlapping `music` at any confidence. Missing deps/head → one warning and skip (exit 0) |
| `--visual-importance` | off | Embeds one mid-clip frame per 2 s (224×224 center crop) with CLIP ViT-B/32 into `<stem>.clip.npz` (`Path(video).stem + ".clip.npz"`, e.g. `talk.mp4` → `talk.clip.npz`; help text writes `<video>.clip.npz`) next to the source video (`features` float16 `[T,512]`, `clip_s`, `model`); embeddings are never written to the index JSON. Needs `torch`, `transformers` and cached/downloaded CLIP weights; `suggest_reel` fuses the sidecar cosine scores with segment scores by per-segment rank average (generic fallback query when no query is given). Missing deps/weights → one warning and skip (exit 0) |
| `--highlights` | off | Scores transcript segments for best reel moments and main points. Help states: needs `--asr` and an LLM key — `(needs a Groq key)` |

Environment note measured here: in this machine's main venv, installed `huggingface-hub==2.8.0` conflicts with the installed `transformers` requirement (`huggingface-hub>=1.5.0,<2.0`). Both `--audio-classes` and `--visual-importance` were run offline here and exited 0 via their documented guard path: `warning: audio classification skipped (...)` and `warning: visual importance skipped (...)`, writing an index with 0 audio classes and no `.npz` sidecar. Installing a compatible `huggingface-hub<2` alongside `[audio]` resolves that version mismatch (not done here to keep environments unchanged).

Example hosted-ASR index command (from the earlier README flow, flags verified):

```bash
python -m editor.index clip.mp4 --source-id main --asr --engine groq --languages te,hi,en --vad --faces -o clip.index.json
# (needs a Groq key), plus [asr] for --vad and [vision] for --faces. Verified offline for --help and the missing-key error path (exit 2: error: Groq transcription needs GROQ_API_KEY: put it in .env).
```

## Agent CLI flags

`python -m editor.agent INTENT [flags]`. Planner is chosen from environment/`.env` as described above (`rules` when no provider is set).

| Flag | Default | Behaviour |
| --- | --- | --- |
| `intent` (positional) | required | Plain-language instruction, e.g. `"cut the pauses and make it 9:16"` |
| `--index` | built-in demo | Path to `index.json`. Default is a built-in 20 s demo index (7 words, 1 hesitation) for trying the CLI — always pass `--index` for a real video so timings match |
| `--video` | none | Source video path. Required with `--render` (otherwise exit 2: `error: --render needs --video <the source file>`) |
| `--render` | none (dry plan) | Render the final EDL to this `.mp4` path with one ffmpeg command. Without `--render` the agent plans/applies/verifies and prints steps without encoding a final video |
| `--quality` | `balanced` | `fast` (CRF 23, veryfast), `balanced` (CRF 20, medium), `high` (CRF 18, medium); preview proxies stay fast/low |
| `--no-burn-captions` | off (burns in) | Do not burn captions into the picture. A sidecar `.srt` is written only when the EDL has captions (`captions: wrote <path>.srt`) |
| `--caption-font` | `Nirmala UI` on Windows | Font family for burned captions (also `EDITOR_CAPTION_FONT` env). Must cover your script: `Nirmala UI` covers Telugu and Devanagari on Windows; on Linux/macOS pass a font with Telugu/Devanagari glyphs (the Space installs `fonts-noto-core`) |
| `--no-verify-preview` | off (check runs) | Skip the cheap proxy-render check. When `--render` is set, `editor.agent` runs `verify.check_edit` plus a proxy render check for freezes/black frames and can run one repair pass; a broken preview never replaces a good first result (`src/editor/agent/loop.py`) |
| `--clean-captions` | off | Proofread caption spelling with the configured LLM (spelling only, may be wrong, not for measuring accuracy). With no LLM configured it prints `captions: cleanup skipped (no LLM configured: ...)` and continues |
| `--allow-large-cut` | off | Allow cuts removing more than half the video when the intent is not a trim/shorter request (otherwise skipped with a warning) |
| `--verbose` | off | Log raw model replies |

Caption layout and guard details: cues are grouped to at most 6 words and 32 visible characters (24 for 9:16) and wrapped to at most 2 SRT lines. If a caption request finds no speech words in the index, `add_captions` warns `no speech found; captions not added` and the agent still renders (with 0 captions and no `.srt`) and exits 0. Captions end at clip boundaries so a cut never repeats the same cue text on both sides. Silence cuts keep `keep_s=0.15` s padding on each side (`min_gap_s=0.6` s default) and shrink around transcript words instead of cutting through speech. Audio-only input is rejected with a clear error message. Aspect values are `16:9`, `9:16` and `1:1`; crops never upscale beyond source height (1280×720 cropped to 9:16 renders as 404×718). The renderer supports six colour looks (`warm`, `cool`, `cinematic`, `vintage`, `bw`, `vivid` via `grade` `look`) and render-time denoise (`Output.denoise` `off` default; `denoise` tool default `medium`), applied only at final render on concatenated audio before AAC (keeps native sample rate/channels):

| level | ffmpeg chain (after concat, before AAC) |
|---|---|
| `light` | `highpass=f=80,afftdn=nr=8:nf=-30` |
| `medium` | `highpass=f=80,afftdn=nr=14:nf=-28` |
| `strong` | `highpass=f=80,afftdn=nr=22:nf=-25` |

Keyword planner (`RuleBasedPlanner`, `src/editor/agent/planner.py`) exact rules (case-insensitive substrings unless noted):

| Intent contains | Tool call |
| --- | --- |
| `best part`, `best moment`, `highlight` | `suggest_reel` (uses index highlight data; errors clearly if none) |
| `summar`, `main point`, `key point` | `summarize` |
| `silence`, `dead air`, `pause`, `tighten` | `cut_silence` |
| `all filler`, or `filler words` with `all`, or `remove` plus `matlab`/`basically`/`मतलब`/`అంటే` | `remove_fillers {"level": "all"}` (also removes `marker` kind) |
| `filler` or word `um`/`uh` (regex `\b(um+|uh+)\b`) | `remove_fillers {"level": "hesitations"}` (default kind only) |
| `caption`, `subtitle` | `add_captions` |
| `reel`, `vertical`, `9:16`, `shorts` | `set_aspect {"aspect": "9:16"}` |
| `square`, `1:1` (and not the above) | `set_aspect {"aspect": "1:1"}` |
| `denoise`, `de-noise`, `remove noise`, `clean audio`, `clean the audio`, `clean up audio`, `reduce background noise`, `reduce noise`, `noise reduction`, or `background noise` with `remove`/`reduce`/`clean` | `denoise {"level": "medium"}` (`strong`/`heavy` → `"strong"`) |
| `cinematic`, `warm`, `cool`, `vintage`, `black and white`/`b&w`/`monochrome`, `vivid` (first match only) | `grade {"look": ...}` |

Fillers are defined in `src/editor/index/fillers.py` (`# starter list, needs native review` for English, Hindi, Telugu and romanized Hindi/Telugu). Every `Filler` has `kind` (`hesitation` default so older index JSON loads): `hesitation` covers `um`, `uh`, `erm`, etc. and Hindi/Telugu hesitation forms with elongations (real words like `आ`, `तो`, `हूं` are not flagged); `marker` covers `basically`, `actually`, `you know` (two-word match too), `मतलब`/`matlab`, `అంటే`/`ante`, etc. Matching normalises case/NFC/punctuation.

## Gradio app and HTTP API

**Gradio app (`space/`)** — verified offline by running `python space/app.py` from the repository root: it served HTTP 200 on `http://127.0.0.1:7860/` (Gradio default port `7860`) and was then stopped:

```bash
python space/app.py
# Open http://127.0.0.1:7860. Upload/transcribe/plan (needs a Groq key) entered in the UI.
```

- Needs `pip install "gradio>=4.44.0"` and `ffmpeg` on `PATH`.
- Transcription uses Groq Whisper (`allowed_languages` default `te`, `hi`, `en`, tickable in the UI); planning uses the Groq LLM planner with `RuleBasedPlanner` fallback (`space/app.py`, `space/README.md`) — **(needs a Groq key)**. Index is built with `use_vad=False` and without audio-class/visual-importance stages.
- Your Groq key is used only for that request's transcription + planning, set in the process environment only inside a lock for the duration of the request and removed in `finally`; it is never stored, logged or written to disk (`space/README.md`, `space/app.py`).
- Approval checklist: each planned step is a tick-box labelled `label (-X.X s)` from `seconds_saved` when positive, marked `(flagged: would cut too much)` when flagged, and the status line reads `Planned N step(s). Estimated time saved: X.X s. Untick any step you don't want.` Only selected steps are rendered.
- Downloadable outputs: rendered video, captions `.srt`, and plan JSON.
- Limits (`space/limits.py`): max upload **40 MB**, max duration **60 seconds**, extensions `.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`, `.avi`, queue concurrency 1 (one render at a time). Keys and upload errors are redacted in user-facing messages (`friendly_error` replaces the key string).

**HTTP API (`src/editor/api/main.py`)** — verified by running `python -m uvicorn editor.api.main:app` and receiving HTTP 200 on `/docs` (default host `127.0.0.1`, default port `8000` per `uvicorn --help`):

```bash
python -m uvicorn editor.api.main:app
# Interactive docs at http://127.0.0.1:8000/docs
```

Provides health, `POST /projects` (pass index JSONs in `indexes`), EDL chat and undo routes. The store is **in memory** (prototype only: no database, persistent job queue or auth). `EDITOR_SKIP_DOTENV=1` prevents loading `.env` for offline smoke checks.

## Before pushing (avoid CI-only failures)

CI (`.github/workflows/ci.yml`) runs on Python 3.12 with only `.[dev]` installed and `apt` ffmpeg, in parallel on `ubuntu-latest` (ffmpeg 8.x) and `ubuntu-24.04` (ffmpeg 6.1) so version-specific output changes are caught on every push and pull request. `workflow_dispatch` is enabled too, so you can re-run CI from the GitHub Actions tab without pushing an empty commit.

To catch failures **before** they reach GitHub:

- `python tools/preflight.py` — runs CI's exact three checks (`ruff check .`, `python tools/codemap.py --check`, `pytest -q`) with `EDITOR_SKIP_DOTENV=1` and offline HF env vars; exits 1 on the first failing step.
- `python tools/preflight.py --clean-venv` — builds a temporary venv with only `.[dev]` installed (`pip install -e ".[dev]"`, add `--wheelhouse <dir>` for offline `--no-index` installs and `--python <exe>` to pick a base Python matching that wheel cache) and runs all three checks there. Use this to catch tests that only pass locally because of undeclared extras (`numpy`, `faster_whisper`, etc.).
- `python tools/preflight.py --install-hooks` — one-time setup per clone: sets `core.hooksPath=.githooks` and records your interpreter in local git config `hooks.preflightpython`. After this, `.githooks/pre-push` runs `tools/preflight.py` automatically on every `git push` and blocks pushes when CI checks fail (skip branch deletions; emergency bypass only via `git push --no-verify`).
- `tests/test_preflight.py` locks in that preflight matches CI's commands, that the hook is wired up, and that no Python file in `src/`, `tests/`, `tools/`, `evals/` or `space/` uses non-JSON `ffprobe` output (`csv=p=0` etc., which changed format in ffmpeg 8).

## Extra offline checks

All three run without network or API keys once `ffmpeg` is on `PATH`:

- `python -m evals.run --synthetic` — builds synthetic ffmpeg fixtures (`evals/fixtures/`), renders cases `gaps` and `moving`, prints metric table and `PASS`, writes `evals/report.json` (git-ignored). Verified here: exit 0, both cases `PASS`.
- `python -m evals.run --synthetic --compare evals/baseline.json` — same plus numeric comparison against `evals/baseline.json` (`-` means better, tolerance `0.02`); exits 1 on case failures or regressions. Verified behaviour on this checkout: exits **0** (`no regressions`, both cases `PASS`). The committed `gaps.caption_coverage` baseline is `0.9774` (intentional clip-boundary and visible-char-budget caption splits leave only filler-tail/pause slivers uncovered; rationale in [evals/README.md](../evals/README.md#why-gapscaption_coverage-baseline-is-09774-not-10)).
- `python tools/break_test.py` — break-point harness generating synthetic ffmpeg fixtures (`testsrc`/`testsrc2`, `sine`/`anullsrc`), running both CLIs as subprocesses with a 120 s timeout plus injected-ASR/transport fakes and EDL edge cases, writing `results/break_report.md` (git-ignored). Flags `--out PATH` and `--keep` verified via `--help`; docstring states it never downloads anything, never reads `.env` and never opens network sockets. The earlier audit run on this branch left a local, git-ignored `results/break_report.md` (not committed, so absent on a fresh clone) reporting 93 rows: `OK` 58, `FRIENDLY_ERROR` 35, and 0 `TRACEBACK`/`HANG`/`SILENT_BAD_OUTPUT`.
