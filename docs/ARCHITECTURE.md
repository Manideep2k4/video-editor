# Architecture

## Principle

The edit is a structured timeline (the EDL), not a video file. The agent reads a text index of the footage and edits the timeline through typed tools. Rendering happens once, from the final EDL.

This gives us undo and diffs for free, lets us validate every change before a user sees it, and keeps the model's job small: choose tools and parameters, never write ffmpeg commands.

## Layers

| Layer | Responsibility | Status |
| --- | --- | --- |
| Browser | Upload, chat, timeline preview on low-res proxies | not started |
| API (FastAPI) | Auth, projects, EDL versions, job enqueueing | in-memory prototype |
| Job queue | Redis + Celery now, Temporal later; retries, progress events | stubs only |
| Index worker (GPU) | ASR, shots, speakers, tracking, lazy VLM captions, embeddings | silence detection only |
| Agent worker | Planner LLM, typed tools, patch validation, VLM verify | LLM planner (free tiers) with keyword fallback, tools, loop; no VLM verify yet |
| Render worker | ffmpeg for cuts and crops, Remotion for animated captions | ffmpeg command builder |
| Stores | Postgres + pgvector (projects, EDL versions, index, embeddings), object storage (originals, proxies, renders) | not started |

## The EDL

- Sources: files with an id, path, duration and fps.
- Clips: ranges of a source, played back to back, with optional speed and a normalized crop.
- Captions: text anchored to source time.
- Output: aspect ratio.

Patch ops today: `delete_range`, `add_captions`, `set_output`. A patch is applied to a copy, validated, and either becomes the next version or is rejected with a list of issues.

Validator checks: duplicate ids, unknown sources, bad or out-of-range times, clips under one frame, speed outside 0.5-2.0 (the range ffmpeg's `atempo` accepts in a single filter), empty timeline.

## The media index

Built once per upload and read by tools. Per source: words with timestamps, silences, fillers, shots, optional speakers and tracks. Captions of shots are filled lazily, only when a tool needs them, because captioning every shot up front is the main cost driver.

## Agent loop

```
intent -> planner -> [tool calls] -> patch -> validate -> new EDL version
                                         \-> rejected (error recorded)
```

Built: an LLM planner behind the `Planner` interface (`docs/LLM_PLANNER.md`), with output validated against the tool registry, one retry on invalid replies, and a keyword fallback.

Planned, not built: feed rejected-patch errors back to the planner for one retry; render a preview and have a VLM check it against the intent; ask one clarifying question when the intent is ambiguous; trace every run (prompt, calls, patches, latency, cost).

## Decisions to revisit

- Clip ids are renumbered after every patch. Stable ids will be needed once comments or per-clip edits exist.
- Rendering assumes every source has an audio stream.
- The `set_aspect` tool uses a centered crop. Subject-tracked reframing needs a crop path per clip.
- The in-memory project store loses everything on restart; replace it with Postgres before any demo.

## Build order

1. ASR with word timestamps and forced alignment, so `remove_fillers` and `add_captions` work on real footage.
2. Eval set and metrics for cut precision/recall, caption timing and patch validity.
3. LLM planner with structured outputs behind the existing `Planner` interface.
4. Subject tracking and 9:16 reframe.
5. Minimal timeline UI with before/after preview.
6. Importance scoring for "make it 30 seconds" style intents.
