# editor

Describe a video edit in plain language; an agent plans typed tool calls into a validated JSON timeline (EDL) that ffmpeg renders once.

research prototype, runs locally

## Demo

<!-- demo link: add after the static Space is live -->

- `site/` holds the **static showcase page** (`site/index.html`, configured as a static Space with `sdk: static` in its README). A hosted link will be added above once it is live.
- `space/` holds the interactive **Gradio app** (approval checklist, uploads, rendering). Run it locally with `python space/app.py` (needs `pip install "gradio>=4.44.0"`) and open `http://127.0.0.1:7860` — transcribing and planning in the UI `(needs a Groq key)`. Setup, limits and local verification are in [docs/INSTALL.md](docs/INSTALL.md#gradio-app-and-http-api).

## What it does

- **Plain-language instruction edit**: type an instruction such as `"cut the pauses, remove fillers and make it 9:16"`; an LLM planner (when configured) or the built-in offline keyword planner turns it into tool calls you can inspect, and you can render or just print the plan.
- **Approval checklist with seconds saved per step**: the Gradio app lists each planned step as a tick-box with estimated seconds saved (for example `label (-2.5 s)`), flags steps that would cut too much (`flagged: would cut too much`), shows total estimated seconds saved, and renders only the steps you leave ticked.
- **Pause + filler removal**: cuts silent gaps (ffmpeg loudness detection by default, optional Silero VAD intersection with `--vad`), keeps `0.15 s` padding around cuts and shrinks cuts around transcript words. Filler removal handles `hesitation` words by default (`level: "all"` also removes discourse `marker` words like `basically`) and covers **Telugu, Hindi and English** starter lists (plus romanized Hindi/Telugu), with ASR options for `en`/`hi`/`te` and Telugu/Hindi-specific IndicConformer support.
- **Word-timed captions**: uses ASR word timings (or aligns exact words from `--transcript FILE`), groups cues to ≤6 words and ≤32 visible characters (24 for `9:16`) wrapped to ≤2 SRT lines ending at clip boundaries, and writes them next to the output as `.srt` plus burned-in subtitles by default (`--no-burn-captions` for `.srt` only).
- **9:16 face-aware reframe**: `set_aspect` supports `16:9`, `9:16` and `1:1`, positioning the crop around the tracked speaker face (offline OpenCV Haar cascade by default, optional MediaPipe with a local `.tflite` file) and falling back to a centered crop when no face is found; crops never upscale.
- **Colour grades + denoise**: six named looks (`warm`, `cool`, `cinematic`, `vintage`, `bw`, `vivid`) and optional render-time FFT denoise (`off` by default in the EDL; tool default `medium`, levels `light`/`medium`/`strong` with an 80 Hz highpass), applied once at final render.

## How it works

```mermaid
flowchart LR
  subgraph P1["Phase 1 - build media index"]
    direction TB
    V["video file"] --> PR["probe (ffprobe / ffmpeg)"]
    V --> SL["silences (loudness / Silero VAD)"]
    V --> ASR["ASR engines: local faster-whisper / Groq Whisper / IndicConformer"]
    ASR --> FL["fillers (per-language starter lists)"]
    V --> FA["faces (Haar / MediaPipe, optional)"]
    V --> AC["audio classes: speech / music / noise (optional)"]
    V --> HL["highlights (transcript / CLIP scores, optional)"]
    PR --> IDX["index.json (MediaIndex)"]
    SL --> IDX
    ASR --> IDX
    FL --> IDX
    FA --> IDX
    AC --> IDX
    HL --> IDX
  end
  subgraph P2["Phase 2 - plan, edit, verify, render"]
    direction TB
    IN["plain-language instruction"] --> PL["planner (LLM or keyword rules)"]
    IDX --> PL
    PL --> TL["typed tools (Pydantic schemas)"]
    TL --> PT["validated patches (apply_patch)"]
    PT --> EDL["EDL timeline JSON"]
    EDL --> VR["verify + at most one repair (checks + proxy preview)"]
    VR --> REN["single ffmpeg -filter_complex render"]
    REN --> OUT["reel.mp4 (+ reel.srt when captions exist)"]
  end
```

Five design principles:

1. **EDL is the single source of truth**: `index.json` describes the source media and `Edl` JSON describes the edit; `set_output`, `delete_range`, `add_captions`, `set_clip_crops`, `set_grade` and `set_denoise` patch ops express changes to that EDL.
2. **The LLM only plans**: the model chooses tool names and arguments; it never edits the EDL JSON directly, never touches video files, and never writes shell or ffmpeg commands.
3. **Typed, validated tools**: each tool has a Pydantic parameter model and returns a `Patch`; `apply_patch` applies it to a copy of the EDL and runs the EDL validator (unknown grades, bad ranges, invalid durations, etc. are rejected or skipped with notes, not silently applied).
4. **Non-destructive until one render**: source media and `index.json` are never modified; intermediate stages produce EDL patches and small proxy previews, and only the final step encodes the chosen output in one `ffmpeg -filter_complex` command.
5. **Guards against silent damage**: an over-removal guard skips cuts removing >50% of a non-trim request unless `--allow-large-cut` is passed; `cut_silence` avoids cutting through words and never cuts ranges labelled `music` when `--audio-classes` is on; verification checks the result (and an optional proxy render for freezes/black frames) with at most one repair pass that never overwrites a good first result with a broken one.

## Quick start

Prerequisites: **Python 3.10+** (`requires-python = ">=3.10"`) and **ffmpeg + `ffprobe` on `PATH`** (`ffmpeg -version` / `ffprobe -version`). Clone this repo and run all commands below from the repo root.

Create and activate a virtual environment, then install `.[dev]`:

Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`pip install` downloads packages unless you have a local wheel cache (offline wheel-folder install and extras such as `[asr]` and `[vision]` are in [docs/INSTALL.md](docs/INSTALL.md#prerequisites-and-extras)). Once installed, the smoke test below runs **offline with no API key, no ASR and no model download** (tested on synthetic ffmpeg input):

1. Generate a 10 s 1280×720 test clip with a quiet gap between 2 s and 4 s:

```bash
ffmpeg -y -v error -f lavfi -i testsrc2=size=1280x720:rate=25:duration=10 -f lavfi -i "sine=frequency=440:duration=10,volume=0:enable='between(t,2,4)'" -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac -t 10 demo.mp4
```

2. Index it (loudness-based silence detection; writes `demo.index.json`):

```bash
python -m editor.index demo.mp4 --source-id v1 -o demo.index.json
```

Expected stderr (verified verbatim): `saved demo.index.json: 0 words, 1 silences, 0 audio classes, fillers: 0 hesitations, 0 markers`

3. Edit and render with the offline keyword planner (no `.env` needed; `.env` is optional and git-ignored):

```bash
python -m editor.agent "cut the pauses and make it 9:16" --index demo.index.json --video demo.mp4 --render reel.mp4 --quality fast
```

Expected stdout (verified verbatim; preview checks also run):

```text
planner:       rules
step:          cut_silence {} -> applied (cut 1 silent gaps of 0.6s or more)
step:          set_aspect {"aspect": "9:16"} -> applied (output set to 9:16 (no face data, centered crop))
index fillers: 0 hesitations, 0 markers
timeline:      10.0s -> 8.3s, 2 clips, 0 captions, aspect 9:16
rendering...
rendered:      reel.mp4
```

Expected outputs from this exact run (checked with `ffprobe`): `demo.index.json` (10.0 s source index, silence `[2.02, 4.02]` s) and `reel.mp4` (`h264`, **404×718** — 9:16 crop of 720p without upscaling, **8.333 s** duration). No `.srt` is produced here because 0 captions were added; when an edit has captions, `<name>.srt` is written alongside `<name>.mp4` (and with `--no-burn-captions` you get the `.srt` without burning into the picture).

On your own talking-head clip with local speech transcription (`--help` verified; also run offline here on synthetic video with an already-cached `small` model plus `--vad` and `--faces`, exit 0): run `pip install -e ".[asr,vision]"` first (without `[asr]`, `--asr` fails with `faster-whisper is not installed`), and note **the first run downloads model weights** unless already cached — `(needs the [asr] extra; first run downloads model weights)`:

```bash
python -m editor.index clip.mp4 --source-id main --asr --model small --language en --vad --faces -o clip.index.json
python -m editor.agent "cut the dead air, remove fillers, add captions and make it a reel" --index clip.index.json --video clip.mp4 --render reel.mp4
```

## ASR engines

All engines plug into Phase 1 and write words (and fillers derived from them) into `index.json`. Use `--transcript FILE` (UTF-8 `.txt` or `.srt`) to align known-correct words onto ASR timings when recognition is wrong.

| Engine (`--engine`) | Languages | Setup and cost | Command to run | When to use |
| --- | --- | --- | --- | --- |
| `local` (default `--asr`) — faster-whisper | Multilingual (`--language en` etc.; `--model` default `large-v3-turbo`) | Local machine (`pip install -e ".[asr]"`), free; weights download on first run and are cached. CPU int8 fallback if CUDA libs are missing | `python -m editor.index clip.mp4 --asr --model small --language en -o clip.index.json` — `(needs the [asr] extra; first run downloads model weights)` | Offline/private transcription once weights are cached, English or general multilingual ASR, keeping `um`/`uh` via faster-whisper's filler-preserving prompt |
| `groq` (`--asr --engine groq`) — Groq Whisper | `whisper-large-v3` on Groq (`--language` forced, or `--languages te,hi,en` per-chunk allowlist) | Hosted API, needs `GROQ_API_KEY` (or `EDITOR_LLM_API_KEY`) in `.env`. No local model download | `python -m editor.index clip.mp4 --asr --engine groq --languages te,hi,en -o clip.index.json` — `(needs a Groq key)` | Fast setup without local model weights, short clips that mix allowed languages in chunks, and the Gradio Space |
| `indic` (`--asr --engine indic`) — IndicConformer (`ai4bharat/indic-conformer-600m-multilingual`) | **Telugu (`te`) and Hindi (`hi`) only**; one fixed `--language` per file | Local separate Python 3.10 `.venv-indic` ([setup in docs/INSTALL.md](docs/INSTALL.md#indicconformer-setup)), gated HF model (accept terms + `huggingface-cli login` once, weights cached on first use), plus `[asr]` in main venv for Silero VAD | `python -m editor.index talk.mp4 --asr --engine indic --language te --decoder ctc -o talk.index.json` — `(needs the .venv-indic setup)` | Best measured Telugu/Hindi WER in our FLEURS comparison (below) when you can run a separate Python 3.10 env and do not need per-word timing precision or punctuation |
| `router` (`--asr --engine router`) — local LID + IndicConformer (`te`/`hi`) + faster-whisper (`en`) | Mixed **`te`/`hi`/`en` only** (pass `--languages te,hi,en`; at least 2). Other languages not supported/benchmarked | Local only: `[asr]` in main venv for VAD + faster-whisper (LID and English words) and `.venv-indic` for Telugu/Hindi words. No hosted API key | `python -m editor.index mix.mp4 --asr --engine router --languages te,hi,en --vad -o mix.index.json` — `(needs the [asr] extra and .venv-indic setup; first run downloads model weights)` | One file that mixes Telugu/Hindi/English speech; routes each VAD piece by local language ID instead of forcing one language for the whole file |

Router limitations (measured/design): routes **per VAD speech piece** (pieces are split to short windows, max ~8 s) so very fast code-switching inside one short piece can be misrouted; language ID is restricted to the `--languages` allowlist and low-confidence labels are smoothed to neighbours/default (not a guarantee of correctness); only `te`/`hi`/`en` are supported and only `te`/`hi` go to IndicConformer (`en` uses local faster-whisper). It writes `lang_segments` into the index (each span has `lang`, `conf`, `engine`) and sets `Word.lang` per word. Offline validation of bad args is verified (exit 2, one-line `router ASR error`); full mixed-language model inference was not run in this environment (see report).

Verification notes for this table: `--help` was verified for all engines. `local` was run offline end-to-end using an already-cached `small` model (`HF_HUB_OFFLINE=1`, external sockets blocked, exit 0); default `large-v3-turbo` weights were not downloaded. `groq` was run offline only up to its missing-key guard (exit 2, `error: Groq transcription needs GROQ_API_KEY: put it in .env`), so live hosted transcription is unverified here `(needs a Groq key)`. `indic` was verified for `--help`, language validation (`--language fr` → exit 2) and missing-interpreter errors; full Indic inference is `(needs the .venv-indic setup)`. `router` bad-config cases (`--languages te`, `--languages te,xx`) were verified offline to exit 2 with one-line friendly errors, and local LID (`small` int8 CPU, offline) was smoke-tested on 3 pure FLEURS clips; full mixed-language router inference was not run here (IndicConformer ONNX session loading exceeded this machine's free RAM/VRAM; see report).

`.env` and keys: copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` in bash — skip if `.env` already exists) and set `GROQ_API_KEY` there or in your shell environment. **`.env` is git-ignored — never commit `.env` or keys**, and never put real keys in `.env.example`. Set `EDITOR_SKIP_DOTENV=1` to ignore `.env` (used for every offline check here).

LLM planner vs keyword planner: with no `EDITOR_LLM_PROVIDER` set, `python -m editor.agent` uses the free offline `rules` keyword planner (keyword rules listed in [docs/INSTALL.md](docs/INSTALL.md#agent-cli-flags)). Setting `EDITOR_LLM_PROVIDER=groq` with `GROQ_API_KEY` (or `EDITOR_LLM_API_KEY`) in `.env` enables `LLMPlanner` for the Groq preset with `RuleBasedPlanner` fallback — `(needs a Groq key)` (live LLM planning not run offline). `EDITOR_LLM_MODEL` and `EDITOR_LLM_BASE_URL` override model/endpoint; other presets and provider details are in `.env.example`, `src/editor/llm/providers.py` and [docs/LLM_PLANNER.md](docs/LLM_PLANNER.md) (those files name additional providers).

## Measured results

Each figure below is taken from repository files/results as noted, with its measurement caveat:

- **Audio–music guard** ([research/audio_classifier/](research/audio_classifier/)): on 135 seeded 3 s test windows, the trained AST+sklearn head scored macro F1 **0.976** (music F1 0.990) and deleted **0.134 s** of music vs zero-shot AudioSet macro F1 **0.955** (music F1 0.960) and **5.063 s** music deleted (+0.021 macro F1, ~38× less music deleted than zero-shot). *Caveat:* measured by `research/audio_classifier/eval_clips.py` on 8 synthetic 320×240 black-video clips mixing 5–15 s LibriSpeech speech, local music files, noise and short silence gaps (`silence` folded into `noise`), not field recordings; a loudness `silence_rule` deleted only 0.003 s music because it cuts silence rather than music (macro F1 0.175, speech F1 0.526). Needs `[audio]` and an uncommitted `head.joblib` (`--audio-classes` warns and skips without it).
- **Smoothed CLIP highlight scorer** ([research/highlight_model/](research/highlight_model/)): on QVHighlights test with the official `standalone_eval` (no test tuning), k=3 temporal smoothing gave mAP **39.42** / Hit@1 **65.56** vs k=1 (no smoothing) mAP **36.68** / Hit@1 **61.28** (val: k=1 37.01/63.03, k=3 39.90/67.03). *Caveat:* QVHighlights is vlogs/news-style video at 2 s clip granularity; this pipeline samples one mid-clip ffmpeg frame per 2 s (224×224 center crop) instead of the dataset's precomputed 0.5 fps features, and it has **not** been validated on talking-head or podcast reels.
- **ASR comparison — Telugu and Hindi on FLEURS** ([research/asr_benchmark/](research/asr_benchmark/)): **note `research/asr_benchmark/README.md` has no Results section committed** (its `results/` folder is git-ignored), so these paired numbers come from the local results file `research/asr_benchmark/results/indic_raw.md` on disk (identical clip IDs, raw FLEURS reference `raw_transcription`, IndicConformer vs Groq `whisper-large-v3` forced language): Telugu (`te`, n=49) WER **24.16%** (CTC) / **24.04%** (RNNT) vs **71.66%** (CER 7.80% / 7.86% vs 34.60%); Hindi (`hi`, n=47) WER **12.20%** (CTC) / **11.69%** (RNNT) vs **27.75%** (CER 4.23% / 4.41% vs 10.04%). *Caveat:* read-speech benchmark only; these tables are local uncommitted files (not reproducible from a fresh clone without re-running the benchmark); Whisper speed was not recorded (`-` in `sec per audio minute`, so only Indic speed — 1.07/3.21 s per audio minute for te CTC/RNNT — is timed there).
- **Denoise measurement** (filter chains in [src/editor/render/ffmpeg.py](src/editor/render/ffmpeg.py), render tests in [tests/test_denoise.py](tests/test_denoise.py); there is no separate `research/` folder for denoise — the measurement is the synthetic lavfi benchmark recorded in this repo's README): on a 48 kHz synthetic signal (440 Hz sine gated 2 s on / 2 s off plus continuous pink noise, filter applied before AAC), silent-gap noise floor fell from **-39.35 dBFS** (`off`) to **-48.99** (`light`, **9.64 dB** reduction), **-54.73** (`medium`, **15.38 dB**) and **-63.13 dBFS** (`strong`, **23.78 dB**), while tone-segment RMS moved only -1.14 / -1.35 / -1.64 dB (`-33.01` → `-34.15` / `-34.36` / `-34.65` dBFS). *Caveat:* gated sine + pink noise only — **not** a measurement of real-speech quality or intelligibility; `strong` can sound watery/metallic and `highpass=f=80` removes rumble/bass below 80 Hz.

## Limits and known issues

- **Read-speech and synthetic benchmarks**: ASR numbers above are FLEURS read speech, audio-guard numbers are from synthetic speech/music/noise mixes on black video, and denoise numbers are from sine + pink noise. None of them is a field-recording quality guarantee.
- **IndicConformer output has no punctuation restoration**: segment text comes back from the model without punctuation added, and it **often omits or normalises fillers** — so Telugu/Hindi filler detection (and `remove_fillers` cuts) only works well when ASR actually writes the filler with usable timings.
- **Approximate word timing for the Indic engine**: IndicConformer emits segment text, so VAD speech spans (merged across gaps <0.3 s, split into equal pieces ≤20 s) have words timed proportionally to normalised token length with a 0.02 s floor — not measured word timestamps. Pass `--transcript FILE` to align exact words. Filler cuts on Indic indexes can therefore be imprecise.
- **One language per file for Indic**: `--engine indic` requires `--language te` or `--language hi` and fails other languages with `"not benchmarked"` (exit 2); there is no per-chunk language switching in the Indic engine. (`groq` supports `--languages` chunk detection; local faster-whisper takes a fixed `--language` or auto-detects.)
- **Low-resolution sources give low-resolution reels**: crops are computed from source dimensions and never upscaled — 1280×720 cropped to 9:16 outputs 404×718, not 1080×1920. Crops use the **median tracked face position per clip**, not a moving camera path, and default to a centered crop when no face is detected. Haar is the offline default; MediaPipe needs a local `.tflite` file.
- **Filler lists are starter lists**: `src/editor/index/fillers.py` entries are marked `# starter list, needs native review` (English, Hindi, Telugu, romanized forms). They will miss slang/regional fillers and can still over- or under-trigger without native review. `--clean-captions` LLM proofreading is off by default and may introduce spelling changes.
- **QVHighlights is non-commercial research data**: highlight-scorer evaluation and experiments on QVHighlights are for non-commercial research only; respect that restriction before reusing models or weights trained/tuned on it.
- **Optional stages and environment gotchas**: `--audio-classes` needs a git-ignored `head.joblib` you must train or supply (`[audio]` extra); `--visual-importance` needs `torch`/`transformers` and CLIP weights (`.npz` sidecars are git-ignored). If deps, head files or weights are missing — or, as observed in this checkout's main venv, `huggingface-hub==2.8.0` conflicts with `transformers` wanting `<2.0` — both stages print one warning and skip (exit 0) rather than failing the index. `--audio-classes` and `--visual-importance` also only affect edits when their data is present (`suggest_reel` uses index highlights and the `.npz` sidecar when available). The HTTP API store is in memory (no database or job queue).

## Project layout and tests

Short map of the repository (see [CODEMAP.md](CODEMAP.md), generated and checked by `tools/codemap.py`, for every source file and the import graph — `docs/CODEMAP.md` is a separate Phase 0 baseline map):

```text
src/editor/     package: index/ (Phase 1), agent/ (Phase 2, verify), tools/, edl/, render/, llm/, preview/, api/ (FastAPI)
space/          Gradio app (app.py, limits.py) and Space README
site/           Static showcase page (index.html)
research/       Offline benchmark/experiment code (3 folders below); data/models/results never committed
tests/          Pytest suite (offline unit + real ffmpeg render tests)
evals/          Synthetic eval runner (evals/run.py), manifest and baseline.json
tools/          codemap.py (CODEMAP.md generator/checker), break_test.py (offline break harness), preflight.py (pre-push CI checks)
docs/           INSTALL.md (setup/flags), architecture, planner, debugging, adding-things and licence docs
```

Root config files: `pyproject.toml` (package metadata, extras, pytest/ruff config), `.env.example`, `.github/workflows/ci.yml` (CI runs on Python 3.12 with `.[dev]` on `ubuntu-latest` and `ubuntu-24.04` to test two different `apt` ffmpeg versions; can also be re-run manually via GitHub's `workflow_dispatch` button).

Run tests and checks in your dev venv (same commands as CI — `.[dev]` needs no ASR/torch/vision extras):

```bash
ruff check .
python tools/codemap.py --check
pytest -q
```

Before pushing, run `python tools/preflight.py` (runs those exact three CI steps with `.env` loading and Hugging Face network disabled). Once per clone, enable the tracked pre-push hook with `python tools/preflight.py --install-hooks`: every `git push` then runs `tools/preflight.py` automatically and blocks the push if CI would fail. Use `python tools/preflight.py --clean-venv` to also verify inside a fresh temporary `.[dev]`-only venv (catches missing-dependency bugs hidden by extra packages in your dev venv). `tests/test_preflight.py` also forbids non-JSON `ffprobe` output formats anywhere in the codebase so ffmpeg version differences cannot break probing again.

Fresh-venv CI-style check from a clean environment (outside your normal venv, or in a fresh `.venv-ci/` — `.venv-ci/` is git-ignored):

Windows PowerShell:
```powershell
python -m venv .venv-ci
.\.venv-ci\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check .
python tools/codemap.py --check
pytest -q
```

Linux / macOS use the same commands after `source .venv-ci/bin/activate` instead of `Activate.ps1` (`python3 -m venv .venv-ci` to create).

Measured here on this branch (`EDITOR_SKIP_DOTENV=1`, `HF_HUB_OFFLINE=1`, external sockets/DNS blocked via `sitecustomize` while loopback `127.0.0.1` was allowed for local HTTP tests, pip `--no-index` from a local wheel cache):
- Main project venv (Python 3.10.7, extra packages installed): **492 passed** (`python -m pytest -q -rs -p no:cacheprovider`), `ruff check .` and `python tools/codemap.py --check` both pass (also via `python tools/preflight.py`).
- Brand-new Python 3.13 venv outside the repo with only `pip install -e ".[dev]"` (created and checked by `python tools/preflight.py --clean-venv --python <python3.13> --wheelhouse <local cache>` with `--no-index`, zero network, sockets blocked): **490 passed, 2 skipped** (`pytest -q`; the 2 skips are `tests/test_cli_friendly_errors.py` and `tests/test_vad.py` because `faster_whisper` from `[asr]` is not installed), and `ruff check .` and `python tools/codemap.py --check` pass.

Other offline checks (`--help` verified; full notes in [docs/INSTALL.md](docs/INSTALL.md#extra-offline-checks)):
- `python -m evals.run --synthetic` — verified exit 0, both `gaps` and `moving` synthetic cases print `PASS`; writes git-ignored `evals/report.json`. Adding `--compare evals/baseline.json` also **exits 0** (`no regressions`): the `gaps.caption_coverage` baseline is `0.9774` (intentional clip-boundary and character-budget caption splits leave only a post-cut filler tail and short word pauses uncovered while all non-filler words stay captioned — explained in [evals/README.md](evals/README.md#why-gapscaption_coverage-baseline-is-09774-not-10)).
- `python tools/break_test.py` — synthetic-only CLI/library break-point harness writing git-ignored `results/break_report.md` (no network, never reads `.env`).

## Research folders

`research/` contains three offline experiment/benchmark folders (33 tracked files total — scripts and READMEs only, verified via `git ls-files research`):

- `research/asr_benchmark/` — FLEURS Telugu/Hindi/English benchmark scripts for Groq Whisper (`auto`/`allowlist`/`forced` conditions) and IndicConformer CTC/RNNT scoring. Its `.gitignore` excludes `data/` and `results/`.
- `research/audio_classifier/` — speech/music/noise data prep, AST embedding extraction, head training and evaluation (`eval_clips.py`, `make_test_clips.py`, `train_eval.py`). Its `.gitignore` excludes `data/`, `features/`, `models/`, `checkpoints/`, `runs/` and audio/video files.
- `research/highlight_model/` — CLIP highlight scoring and temporal-smoothing experiments on QVHighlights (including `confirm_test.py` official test evaluation and negative results in its README). Its `.gitignore` excludes `data/`, `features/` and `*.tar.gz`.

**Datasets, model weights, trained checkpoints and benchmark results are never committed.** Root `.gitignore` also ignores `.env`, `.venv*/`, `.cache/`, `*.mp4`, `*.wav`, `*.npz`, `*.index.json`, `*.srt` and `/results/` so local media, caches, sidecars and keys stay out of git.

## Licences and data

- **Code licence**: this repository has **no `LICENSE` file yet** (`no licence file yet` — only dependency notes in [docs/DEPENDENCY_LICENSES.md](docs/DEPENDENCY_LICENSES.md)). No licence is granted by default copyright until a licence file is added; ask the maintainer before redistributing or building commercial products on this code. A licence file is intentionally not invented here.
- **Third-party datasets and models** (check the official dataset/model pages for current terms before downloading, using or redistributing):
  - **FLEURS** (`te_in`, `hi_in`, `en_us` test splits used by the ASR benchmark): **CC-BY** (Creative Commons Attribution).
  - **IndicConformer** (`ai4bharat/indic-conformer-600m-multilingual`): **MIT** licence for the model repo; access on Hugging Face is **gated** (accept terms + log in; weights themselves are downloaded to your HF cache, never committed here).
  - **QVHighlights**: **non-commercial** research data only — do not use models/data trained or evaluated on it for commercial purposes.
  - **faster-whisper / Whisper weights**: `docs/DEPENDENCY_LICENSES.md` lists faster-whisper as MIT but marks its status **`verify`** (confirm the package and the model weights' terms on their upstream pages).
  - **ffmpeg / libx264**: `docs/DEPENDENCY_LICENSES.md` notes ffmpeg is "LGPL or GPL, with **libx264 making it GPL**" (status **`verify`**). The ffmpeg build used for verification here reports `--enable-gpl` and `--enable-libx264` in `ffmpeg -version` — check your own `ffmpeg -version` build flags before distributing binaries or hosted services.
  - **Other audited dependencies**: OpenCV (Apache-2.0) and MediaPipe / BlazeFace `.tflite` (Apache-2.0) are marked `seen` in `docs/DEPENDENCY_LICENSES.md`; core packages (`pydantic`, `FastAPI`, `uvicorn`) are listed there as `not yet checked` — read the table before shipping. Research scripts also discuss datasets such as MUSAN/LibriSpeech listed as CC BY 4.0 (`confirm` on SLR pages) — never commit or redistribute raw datasets.

## Roadmap

Item 1 (language router, stage B) is implemented locally with the limitations below; items 2–5 are **planned, not built** and none of them exists in the current code:

1. **Language router** *(implemented, stage B — local/offline)* — per-VAD-piece local LID routes mixed `te`/`hi`/`en` (`--engine router --languages te,hi,en`): `te`/`hi` → IndicConformer (`.venv-indic`), `en` → local faster-whisper. Limitations: `te`/`hi`/`en` only, per-piece routing (max ~8 s windows), LID allowlist + confidence smoothing heuristic; see ASR engines.
2. **Animated captions** *(planned, not built)* — word-level highlight/pop-in caption styling and motion; today captions are static timed SRT cues (burned in or sidecar).
3. **Punch-in** *(planned, not built)* — automatic zoom/punch-in moments on emphasis or chosen beats; today crops are static per clip.
4. **MCP server** *(planned, not built)* — expose the typed tool registry over the Model Context Protocol so external MCP clients can plan and apply edits; today callers use Python imports, the two CLIs, the FastAPI HTTP routes or the Gradio UI.
5. **Hosted demo** *(planned, not built)* — a public live URL behind the placeholder comment at the top of this README (plus hosted Gradio Space wiring); today `site/` and `space/` run locally.
