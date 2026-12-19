# editor

An agentic video editor. You describe the edit, an agent plans it, and the result is a validated, versioned timeline (EDL) that renders with ffmpeg.

**The edit is a JSON timeline, not a video file.** The agent never touches video: it reads a text index of the footage, calls typed tools, and each tool returns a patch. Rendering is the last step.

## What works today (119 tests)

- **Index:** transcript (Groq hosted Whisper, free tier, handles Telugu + English; or local faster-whisper), silences (no speech *and* low energy), speaker face positions
- **Planner:** free-tier LLMs (Groq, Gemini, OpenRouter `:free`, Ollama) with a keyword fallback
- **Tools:** `cut_silence`, `remove_fillers`, `add_captions`, `set_aspect` (face-aware 9:16 / 1:1 / 16:9)
- **Render:** one ffmpeg command, burned-in captions (Telugu-capable font), never upscales past the source, safe when a source has no audio
- **Safety:** every patch is validated before it is saved; warns if an edit removes over half the video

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
python -m editor.agent "cut the dead air, add captions and make it a reel" \
  --index clip.index.json --video clip.mp4 --render reel.mp4
```

Output: `reel.mp4` plus `reel.srt`. Add `--no-burn-captions` for the `.srt` only. The video must have a picture (audio-only files are rejected with a clear message).

## Known limits

- Face detection is front-facing only (OpenCV); the crop uses the median face position per clip and does not track motion within a clip
- `remove_fillers` only knows English "um/uh"; Whisper also tends to drop fillers
- Groq free tier: about 25 MB of audio per upload and rate limits
- Clip ids are renumbered after each edit; in-memory API store; no shot detection, UI, database or job queue yet

## Next

One-page upload UI, stable clip ids, smoother face tracking, evals on a labelled clip set.

## Layout

```
src/editor/  edl/ index/ tools/ agent/ llm/ render/ api/ worker/
docs/        ARCHITECTURE.md, LLM_PLANNER.md, DEPENDENCY_LICENSES.md
tests/       pytest suite
```

Times are seconds in source time, ranges are half-open `[start, end)`.