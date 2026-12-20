# editor

An agentic video editor. You describe the edit, an agent plans it, and the result is a validated, versioned timeline (EDL) that renders with ffmpeg.

**The edit is a JSON timeline, not a video file.** The agent never touches video: it reads a text index of the footage, calls typed tools, and each tool returns a patch. Rendering is the last step.

## What works today (160 tests)

- **Index:** transcript (Groq hosted Whisper, free tier, handles Telugu + English; or local faster-whisper), silences (no speech *and* low energy), speaker face positions and subject tracks
- **Planner:** free-tier LLMs (Groq, Gemini, OpenRouter `:free`, Ollama) with a keyword fallback
- **Tools:** `cut_silence`, `remove_fillers`, `add_captions`, `suggest_reel`, `set_aspect` (face-aware 9:16 / 1:1 / 16:9)
- **Render:** one ffmpeg command, burned-in captions (Telugu-capable font), never upscales past the source, safe when a source has no audio
- **Safety:** every patch is validated before it is saved; warns if an edit removes over half the video
- **Faces:** free offline Haar detector by default; optional MediaPipe (`pip install -e ".[face-mediapipe]"`) with a local `.tflite` file, no runtime downloads; detections are grouped into tracks
- **Evals:** offline ffmpeg fixtures + quality metrics (`python -m evals.run --synthetic`), including framing score
- **Preview:** cheap 2 fps proxy render checked for freezes, black frames, missing audio and caption range before the final render; one repair attempt on problems

## Try it

```bash
pip install -e ".[dev,asr,vision]"          # needs ffmpeg on PATH
cp .env.example .env                        # add your free key; .env is git-ignored
```

`.env`:
```
EDITOR_LLM_PROVIDER=groq
GROQ_API_KEY=...
EDITOR_LLM_MODEL=openai/gpt-oss-120b
```

```bash
python -m editor.index clip.mp4 --source-id main --asr --engine groq --vad --faces -o clip.index.json
# optional: --face-detector mediapipe --face-model blaze_face_short_range.tflite
python -m editor.agent "cut the dead air, add captions and make it a reel" \
  --index clip.index.json --video clip.mp4 --render reel.mp4
```

Output: `reel.mp4` plus `reel.srt`. With `--render`, a low-resolution proxy is checked first; use `--no-verify-preview` to skip that step. Add `--no-burn-captions` for the `.srt` only. The video must have a picture (audio-only files are rejected with a clear message).

## Known limits

- Haar is front-facing only; MediaPipe short-range also prefers front-facing close faces. The crop uses the median tracked position per clip and does not move within a clip yet
- MediaPipe Tasks needs a local `blaze_face_short_range.tflite`; the editor never downloads a model at runtime
- `remove_fillers` only knows English "um/uh"; Whisper also tends to drop fillers
- Groq free tier: about 25 MB of audio per upload and rate limits
- Preview checks are ffmpeg signal checks, not image understanding; static slideshows correctly warn about frozen frames
- Clip ids are renumbered after each edit; in-memory API store; no shot detection, UI, database or job queue yet

## Next

Moving crop paths that follow a track within a clip, then an optional upload UI.

## Layout

```
src/editor/  edl/ index/ tools/ agent/ llm/ render/ preview/ api/ worker/
evals/       offline fixtures, metrics, baseline and reports
docs/        ARCHITECTURE.md, LLM_PLANNER.md, DEPENDENCY_LICENSES.md
tests/       pytest suite
```

Times are seconds in source time, ranges are half-open `[start, end)`.