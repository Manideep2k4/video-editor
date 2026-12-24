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

Captions end at clip boundaries, so a cut never repeats the same cue text on both sides. Silence cuts shrink around transcript words instead of cutting through speech. Groq ASR accepts `--languages te,hi,en` (a detected Indic language retries only in Indic) and `--verify-model whisper-large-v3-turbo`; agreement is scored only on chunks where both models returned the same language and is not an accuracy measure. `--transcript FILE` supplies the correct words when ASR gets them wrong.

## Audio guard (`--audio-classes`, opt-in)

Install `pip install -e ".[dev,audio]"` and place the trained head at `research/audio_classifier/models/head.joblib` (git-ignored), then run `python -m editor.index clip.mp4 --audio-classes ...`. It classifies 3 s windows (1.5 s hop) into `speech` / `music` / `noise` using MIT AST embeddings + the trained head, writes merged `audio_classes` segments `{start, end, label, conf}` to the index, and makes `cut_silence` skip any silence range overlapping a `music` segment (any confidence). Without the flag, indexing and `cut_silence` are unchanged; missing dependencies or head file print one warning and skip.

Measured on the 135 seeded 3 s test windows (`research/audio_classifier/eval_clips.py`):

| method | speech F1 | music F1 | noise F1 | macro F1 | music deleted s |
|---|---|---|---|---|---|
| silence_rule | 0.526 | 0.000 | 0.000 | 0.175 | 0.003 |
| zero_shot_audioset | 0.957 | 0.960 | 0.949 | 0.955 | 5.063 |
| trained_head (chosen) | 0.979 | 0.990 | 0.959 | 0.976 | 0.134 |

The trained head beats zero-shot by 0.021 macro F1 (≥ 0.01 rule) and cuts 38× less music. See [research/audio_classifier/README.md](research/audio_classifier/README.md).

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

Times are seconds in source time; ranges are half-open `[start, end)`.
