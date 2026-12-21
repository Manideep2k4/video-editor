# Adding things

Small, behaviour-preserving changes. Every Python file starts with a four-line `## WHY` / `## WHAT` / `## RAISES` / `## CHANGE HERE` header; keep it truthful. The import graph is in [CODEMAP.md](CODEMAP.md).

## A new tool

1. Add a Pydantic params model and a `@tool(name, description, Params)` function in `src/editor/tools/builtin.py`. The function takes `(ctx: ToolContext, p: Params)` and returns a `Patch` made from `editor.edl` ops.
2. Keep it deterministic: read `ctx.edl` / `ctx.indexes`, never run ffmpeg or call a model. Use `ToolError` for missing required index data.
3. No registry edit is needed: `tool_schemas()` feeds the prompt automatically.
4. If the offline keyword planner should recognise the request, add a keyword branch in `src/editor/agent/planner.py`.
5. Add a case to `tests/test_tools.py` and verify the patch is accepted by `validate_edl`.

## A new index field

1. Add the field to `MediaIndex` or its submodels in `src/editor/index/schema.py`. Give it a default so old `*.index.json` files still load.
2. Populate it in the producer: `src/editor/index/pipeline.py` for top-level data, `index/faces.py` or `index/highlights.py` for their sections.
3. Export the type from `src/editor/index/__init__.py` only if callers need it.
4. Add a fixture/test in `tests/test_index.py` or the matching test module. Do not rewrite committed old index JSON unless the field is optional.

## A new face detector

Implement the `FaceDetector` interface in `src/editor/index/face_detect/base.py`: a `name` and `detect(frames) -> Iterable[Detection]` with normalized positions. Then:

1. Add the class to `index/face_detect/detectors.py`.
2. Add a branch to `build_detector()` and export the name from `index/face_detect/__init__.py`.
3. Keep downloads out of runtime: require a local model path, as MediaPipe does.
4. Test with a fake detector in `tests/test_face_detect.py`; the tracker and crop code should not need changes.

## A new LLM provider

1. Add a `Preset` to `PRESETS` in `src/editor/llm/providers.py` (`base_url`, `key_env`, `default_model`, `needs_key`, optional `free_only_suffix`).
2. Add the key variable to `.env.example` and the provider row to `docs/LLM_PLANNER.md`. Keep `EDITOR_LLM_PROVIDER`, `EDITOR_LLM_MODEL` and `EDITOR_LLM_BASE_URL` names fixed.
3. Never hardcode a key or a free-tier limit; OpenRouter models must end in `:free`.
4. Add a config case to `tests/test_llm_client.py`. Keep real HTTP tests local (`tests/test_llm_http.py`).

## Caption cleanup

`--clean-captions` is off by default and lives in `src/editor/agent/caption_cleanup.py`; it sends small batches through the configured chat client and only replaces a line when the reply keeps the same line count and a word count within +/-20%. To change the rules, edit that module and add a fake-client case to `tests/test_caption_cleanup.py`; timings and caption counts must stay untouched.

## A new verify check

1. For an EDL/index rule, add a `Finding` to `check_edit()` in `src/editor/agent/verify.py`. `error` triggers one repair attempt; `warn` is reported only.
2. For a proxy-render signal, extend `src/editor/preview/inspect.py` and `PreviewResult`, then add the code to `PREVIEW_FINDING_CODES` / `preview_findings()`.
3. Add tests to `tests/test_verify.py` and/or `tests/test_preview.py`. A broken preview must never lose the first good result.

## A new eval metric

1. Add a pure function to `evals/metrics.py`: loaded data in, one number out; no files, ffmpeg or models.
2. Call it from `evaluate_case()`, then add its column to `_print_table()` in `evals/run.py` and a threshold in `evals/manifest.json` where it matters.
3. Add a unit test in `tests/test_evals_metrics.py`. Do not silently rewrite `evals/baseline.json`; `--compare` should show the change.

## A new eval case

1. For a synthetic case, generate the clip in `evals/make_fixtures.py` and add `*.index.json` plus `*.reference.json` under `evals/fixtures/`.
2. Add the case to `evals/manifest.json`: id, paths, intent, thresholds and `requires_media`.
3. Run `python -m evals.run --synthetic --compare evals/baseline.json`. Refresh the baseline only when the new numbers are intended.
4. Keep it offline: no network, no paid API, no VLM.

## After any change

```bash
python -m pytest -q
python -m evals.run --synthetic --compare evals/baseline.json
ruff check src evals tests --select F401,F841,ERA001,TID251
```
