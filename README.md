# editor

An agentic video editor: you describe the edit, an agent plans it, and the result is a validated, versioned edit decision list (EDL) that renders with ffmpeg.

The core idea is that **the edit is a JSON timeline, not a video file.** The agent never touches video. It reads a text index of the footage, calls typed tools, and each tool returns a patch to the EDL. Rendering is a separate, last step.

## Status

Early scaffold. What works today, with tests:

- EDL schema, validator and patch engine (`src/editor/edl`)
- Media index schema and ffmpeg silence detection (`src/editor/index`)
- Tools: `cut_silence`, `remove_fillers`, `add_captions`, `set_aspect` (`src/editor/tools`)
- Speech-to-text with faster-whisper, VAD silences, and an index CLI (`src/editor/index`)
- LLM planner on free-tier or local models (Gemini, Groq, OpenRouter `:free`, Ollama) with a keyword fallback; see `docs/LLM_PLANNER.md`
- Agent loop with validation (`src/editor/agent`)
- EDL to ffmpeg command, plus SRT captions mapped through the cuts (`src/editor/render`)
- HTTP API with undo (`src/editor/api`)

What does not exist yet: shot detection, subject tracking, the VLM verify step, a database, the job queue wiring, the frontend. Real Whisper and live LLM calls have not been run from the build environment; see the notes in `docs/LLM_PLANNER.md`. See `docs/ARCHITECTURE.md`.

Build the index and try the planner on your machine:

```bash
pip install -e ".[dev,asr]"
python -m editor.index talk.mp4 --asr -o talk.index.json     # real transcript, silences, fillers
export EDITOR_LLM_PROVIDER=groq GROQ_API_KEY=...             # or gemini, openrouter, ollama
python -m editor.agent "cut the dead air and add captions" --index talk.index.json --verbose
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q          # needs ffmpeg on PATH for the real-render test; it skips otherwise
uvicorn editor.api.main:app --reload
```

Try the API (the index is passed in by hand until the ASR step exists):

```bash
curl -s localhost:8000/projects -H 'content-type: application/json' -d '{
  "sources": [{"id": "v1", "path": "/data/talk.mp4", "duration_s": 60}],
  "indexes": [{"source_id": "v1", "duration_s": 60,
               "silences": [{"s": 10, "e": 14}]}]
}'

curl -s localhost:8000/projects/<project_id>/chat \
  -H 'content-type: application/json' -d '{"intent": "cut the dead air and make it a reel"}'
```

## How a request flows

1. The browser sends an intent ("cut the dead air, add captions, make it vertical").
2. The planner turns it into tool calls.
3. Each tool reads the media index and returns a `Patch`.
4. `apply_patch` applies it to a copy of the EDL and validates the result. Invalid patches are rejected, never saved.
5. Every accepted patch is a new EDL version, so undo is free.
6. A render worker turns the final EDL into one ffmpeg command.

## Layout

```
src/editor/
  edl/       schema, validator, patches (the source of truth)
  index/     media index schema, silence detection, index builder
  tools/     tool registry and built-in tools (return patches only)
  agent/     planner interface, keyword planner, agent loop
  render/    EDL to ffmpeg command, SRT captions
  api/       FastAPI app (in-memory store for now)
  worker/    Celery task stubs (not wired up)
docs/        architecture and dependency license notes
tests/       pytest suite
```

## Conventions

- All times are seconds in source time, ranges are half-open `[start, end)`.
- Captions are anchored to source time, so cuts never desync them.
- Tools are deterministic and never run ffmpeg. Only the render step produces video.
- Record the license of every new dependency in `docs/DEPENDENCY_LICENSES.md` before building on it.

## License

None chosen yet. Add one before sharing the repo or taking contributions.
