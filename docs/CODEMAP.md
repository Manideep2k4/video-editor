# Code map

Map of the repository as of the Phase 0 baseline. One line per file. To regenerate the import facts: no command needed; this was read from the AST of every `.py` file under `src/`, `evals/` and `tests/`.

## `src/editor/` — application code

| File | Purpose |
|---|---|
| `__init__.py` | Package marker for the editor core; exports nothing. |
| `agent/__init__.py` | Exports the planner, LLM planner, agent loop and verify helpers. |
| `agent/__main__.py` | CLI for `python -m editor.agent`: intent/index/video/render flags, optional caption cleanup, steps and findings. |
| `agent/caption_cleanup.py` | Opt-in batched caption spelling proofreading with line-count and word-count validation. |
| `agent/factory.py` | Picks the planner from `.env`; builds LLM planner or offline keyword planner. |
| `agent/llm_planner.py` | Asks a chat model for tool calls, extracts JSON, retries and falls back to rules. |
| `agent/loop.py` | Plan → run tools → apply patches → verify → one optional repair; holds `AgentResult`/`Step`. |
| `agent/planner.py` | `Planner` interface, `Plan`/`ToolCall` types and the keyword planner. |
| `agent/verify.py` | Pure checks for missing edits, clipped words, face framing and preview findings. |
| `api/__init__.py` | Empty marker for the HTTP API package. |
| `api/main.py` | FastAPI in-memory project/chat API wrapping the agent. |
| `edl/__init__.py` | Exports the EDL model, patch operations and validator. |
| `edl/patch.py` | `Patch` operations and `apply_patch`; the only way an edit changes the EDL. |
| `edl/schema.py` | EDL data model (`Source`, `Clip`, `Caption`, `Output`) and timing constants. |
| `edl/validator.py` | Hard checks an EDL must pass before it is saved or rendered. |
| `index/__init__.py` | Exports `MediaIndex`, its fields and ASR/VAD/silence helpers. |
| `index/__main__.py` | CLI for `python -m editor.index`: ASR, optional supplied transcript, VAD, faces, highlights and second-model agreement. |
| `index/align_text.py` | Pure NFC/punctuation-insensitive word alignment (difflib) onto ASR timings; `.txt`/`.srt` parsing. |
| `index/asr.py` | Local faster-whisper word-level transcriber (optional extra). |
| `index/asr_groq.py` | Groq free-tier hosted Whisper: chunking, script check, retries, script-aware languages, Indic logprob comparison, same-language model agreement, per-word language, timestamp repair. |
| `index/face_detect/__init__.py` | Exports detector contract, detectors, frame reader and tracker. |
| `index/face_detect/base.py` | `VideoFrame`, `Detection` and the `FaceDetector` protocol. |
| `index/face_detect/detectors.py` | Haar default detector and optional MediaPipe Tasks/legacy detectors. |
| `index/face_detect/frames.py` | Samples RGB frames from a video with ffmpeg, without temp files. |
| `index/face_detect/tracking.py` | Groups nearby detections into `FaceTrack`s with nearest-neighbour matching. |
| `index/faces.py` | `analyze_faces` (samples, detects, tracks) and old `detect_faces` wrapper. |
| `index/highlights.py` | Splits the transcript, LLM-scores segments, picks a reel window; also a CLI. |
| `index/pipeline.py` | `build_index`: probe, optional ASR, silences, word timing cleanup, fillers, transcript gap. |
| `index/schema.py` | `MediaIndex` JSON shape: words (optional `agree`, `lang`), silences, fillers, shots, faces, tracks, highlights. |
| `index/silence.py` | Parses ffmpeg `silencedetect` output into `Span`s. |
| `index/vad.py` | Silero VAD speech spans → silence spans. |
| `llm/__init__.py` | Exports chat client, errors and provider/env config. |
| `llm/client.py` | Stdlib OpenAI-compatible chat client with retry, backoff and key redaction. |
| `llm/dotenv.py` | Tiny `.env` loader; file values win over stale shell variables. |
| `llm/jsonutil.py` | Shared JSON-object extraction for model replies (planner and highlights). |
| `llm/providers.py` | Free/local provider presets and `client_from_env`. |
| `preview/__init__.py` | Exports proxy render and inspection helpers. |
| `preview/inspect.py` | ffprobe/ffmpeg signal checks with clip-aware duration and freeze thresholds → findings. |
| `preview/render.py` | Renders a low-resolution, 2 fps proxy of an EDL. |
| `preview/schema.py` | `PreviewResult` data returned by a proxy render. |
| `render/__init__.py` | Exports `build_command`, `program_cues`, `to_srt`. |
| `render/captions.py` | Maps source-time captions onto the edited timeline, without repeating a caption across cuts, and writes SRT. |
| `render/ffmpeg.py` | Turns an EDL into a single ffmpeg command. |
| `tools/__init__.py` | Imports `builtin` to register tools; exports the registry API. |
| `tools/builtin.py` | Built-in tools: word-safe silence cuts, remove fillers, clip/language-boundary and anti-flash captions, aspect, reel, summarize. |
| `tools/registry.py` | Tool registry, typed params, `run_tool` and `tool_schemas`. |
| `worker/__init__.py` | Empty marker for the stub worker package. |
| `worker/tasks.py` | Celery task stubs; not wired to the API and not tested (ask before removing). |

## `evals/`, `tests/` and repository files

| File | Purpose |
|---|---|
| `evals/__init__.py` | Harness package marker; documents "no network, no VLM" rule. |
| `evals/make_fixtures.py` | Generates deterministic ffmpeg fixtures and reference JSON. |
| `evals/metrics.py` | Pure metric functions (speech, silence, captions, framing, WER). |
| `evals/run.py` | CLI `python -m evals.run`: runs cases, checks thresholds, compares baselines. |
| `evals/manifest.json` | Case definitions and pass thresholds. |
| `evals/baseline.json` | Stored baseline numbers for `--compare`. |
| `evals/fixtures/*.index.json` | Hand-checked MediaIndex inputs for synthetic fixtures. |
| `evals/fixtures/*.reference.json` | Expected values for the synthetic fixtures. |
| `tests/conftest.py` | Shared `edl`/`index` fixtures; blocks reading a real `.env` in tests. |
| `tests/test_agent.py` | Tool order, clarification, no-op steps and preview-driven repair. |
| `tests/test_agent_cli.py` | Agent CLI output and `.env` parsing. |
| `tests/test_api.py` | In-memory API chat/undo and 404 handling. |
| `tests/test_align_text.py` | Transcript parsing, NFC alignment, interpolation, low-match warning and CLI flag. |
| `tests/test_asr.py` | Local transcriber, index build and index CLI. |
| `tests/test_asr_groq.py` | Groq words, request shape, retries, chunking, script-aware and Indic comparison languages, model agreement and key-safe errors. |
| `tests/test_caption_cleanup.py` | Fake-client caption cleanup: good reply, rejected replies and client errors. |
| `tests/test_captions_gap.py` | Caption length, transcript gap and Whisper loop cleanup. |
| `tests/test_edl.py` | New EDL and validator rules. |
| `tests/test_evals_metrics.py` | Unit tests for every pure metric and threshold rule. |
| `tests/test_face_detect.py` | Tracking, fake detector, old-index fallback and MediaPipe parsing. |
| `tests/test_highlights.py` | Segmentation, scoring, windows and reel/summarize tools. |
| `tests/test_index.py` | Silence parsing, filler detection, Groq CLI chunk defaults. |
| `tests/test_pipeline.py` | Word timing cleanup: silence clamping, overlap trimming, build-only use. |
| `tests/test_llm_client.py` | Request shape, retries, redaction, errors and provider config. |
| `tests/test_llm_http.py` | Real HTTP round trip against a local throwaway provider. |
| `tests/test_llm_planner.py` | JSON extraction, retries, fallback and end-to-end LLM plan. |
| `tests/test_patch.py` | Patch application, boundaries, immutability and caption checks. |
| `tests/test_preview.py` | Proxy settings, signal parsing, findings and real frozen clip. |
| `tests/test_reframe.py` | Face-aware crop, median fallback and output sizing. |
| `tests/test_render.py` | ffmpeg command, SRT mapping and a real short render. |
| `tests/test_tools.py` | One example test per built-in tool plus tool schemas. |
| `tests/test_vad.py` | VAD speech-to-silence conversion and real bundled VAD. |
| `tests/test_verify.py` | Every verify rule and the repair/keep-first-result loop. |
| `pyproject.toml` | Package metadata, dependencies and optional extras. |
| `README.md` | Short user-facing start guide. |
| `docs/ARCHITECTURE.md` | Design notes and roadmap. |
| `docs/DEPENDENCY_LICENSES.md` | License notes for optional models and libraries. |
| `docs/LLM_PLANNER.md` | Planner setup and `.env` variable names. |
| `docs/ADDING_THINGS.md` | Recipes for tools, index fields, detectors, providers, verify checks and evals. |
| `docs/DEBUGGING.md` | Symptoms and fixes for common provider, detector, caption and encoding failures. |
| `docs/CODEMAP.md` | This file. |
| `.env.example` | Template for environment variables; real `.env` is gitignored. |
| `.gitignore` | Ignores `.env`, media and generated reports. |
| `.github/workflows/ci.yml` | CI workflow for tests. |
| `Dockerfile` | Container image for the API (stub infra; ask before removing). |
| `docker-compose.yml` | API/worker services (stub infra; ask before removing). |
| `andol.index.json`, `clip.index.json`, `main.index.json`, `talk.index.json` | Committed sample `MediaIndex` JSONs used for demos/tests. |
| `reel.srt` | Committed sample captions output. |
| `.venv-ci/` | Checked-in virtualenv snapshot (third-party code, not application code; leave alone). |

Every `.py` file in `src/`, `evals/` and `tests/` starts with a four-line `## WHY` / `## WHAT` / `## RAISES` / `## CHANGE HERE` header. `## WHAT` on an `__init__.py` lists its exported names.

Rendered videos, generated `.srt` files outside `reel.srt` and `evals/report.json` are gitignored and intentionally absent from this map.

## Dependency diagram (text)

Arrows mean "imports". Package-level view from the AST scan:

```
tests ──────► editor.agent, editor.api, editor.edl, editor.index,
              editor.llm, editor.preview, editor.render, editor.tools, evals
evals ──────► editor.agent, editor.edl, editor.index, editor.render
editor.api ─► editor.agent, editor.edl, editor.index
editor.agent ► editor.edl, editor.index, editor.llm,
              editor.preview, editor.render, editor.tools
editor.preview ► editor.edl, editor.render
editor.tools ► editor.edl, editor.index
editor.render ► editor.edl
editor.index ► editor.llm
editor.worker ► editor.index          (stub only)
```

Important chains:

```
python -m editor.agent
  __main__ → factory → llm_planner → tools.registry → tools.builtin → index.highlights
           → loop → verify → preview.render → render.ffmpeg
           → edl.patch → edl.validator

python -m editor.index
  __main__ → pipeline → schema / silence / vad
           → asr_groq | faces → face_detect.detectors
           → highlights → llm.client / llm.jsonutil / llm.dotenv

python -m evals.run
  run → make_fixtures → agent.loop / agent.planner → render → metrics
```

`llm` is a leaf service package (no editor imports inside it except `providers → client`). `edl` is the lowest layer: it imports only itself.

## Import flags

- **Circular imports: none.** A module-level DFS over all internal imports found no cycles.
- **Upward imports: none.** In particular `editor.index` does **not** import `editor.agent`, `editor.tools`, `editor.api`, `editor.preview` or `editor.render`.
- Couplings worth knowing (not upward, but easy to break by accident):
  - `tools.builtin → index.highlights` for `best_windows`; `suggest_reel` would need a pure helper if index is ever split out.
  - `preview → render` reuses `build_command` and `program_cues`; changing render kwargs affects the proxy.
  - `agent → preview → render` is the only path from planning to ffmpeg; verify stays pure by accepting `PreviewResult` data.
  - `worker → index` is the only edge from the untested stub package.
  - `api → agent` is one-way; the agent never imports the API.

Baseline used to create this map: `pytest -q` → 163 passed, 1 warning; `python -m evals.run --synthetic --compare evals/baseline.json` → both cases PASS, no regressions. Current check → 229 passed, 1 warning; evals still PASS with no regressions.
