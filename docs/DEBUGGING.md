# Debugging

Start with the planner field in the CLI/API output: `rules` means the offline keyword planner, `llm:<provider>/<model>` means the model answered, and `rules (fallback: ...)` tells you why it did not.

Use `EDITOR_SKIP_DOTENV=1` to ignore a local `.env` and reproduce the offline path. Never print a key, and never paste `.env` into an issue.

## Groq 403 or "model not found"

- Check that the key belongs to Groq, the account has billing disabled, and the free tier is active. A 403 is an account/quota problem, not a prompt problem.
- Model names change. Set `EDITOR_LLM_MODEL` to a model Groq currently offers; the default in `src/editor/llm/providers.py` is only a starting point.
- `.env` values win over stale shell variables, so edit `.env` (or use `EDITOR_SKIP_DOTENV=1`) rather than only exporting a new value.
- The editor catches the failure and falls back to `rules`. To see the reason, run:

```bash
python -m editor.agent "cut the dead air" --verbose
```

`--verbose` logs the raw model reply with keys redacted.

## OpenCV 5 / CascadeClassifier missing

Haar face detection uses `cv2.CascadeClassifier`, which OpenCV 5 removed. Reinstall the pinned extra:

```bash
pip install -e ".[vision]"
```

`opencv-python-headless` is constrained to `<5` in `pyproject.toml`. MediaPipe is optional and needs a local `blaze_face_short_range.tflite`; the editor never downloads it.

## Audio-only input

`python -m editor.index` needs a video stream to sample frames and the agent needs one to render. If `ffprobe` shows only an audio stream, supply a file with a picture. The failure is reported clearly rather than producing an empty video.

## Captions stuck, missing or blank

- If captions were asked for but none appear, check that the index has `words`. Without a transcript the planner skips `add_captions` by design.
- If captions ran but the `.srt` is empty, inspect the times: ASR can place a word a few milliseconds past the media end. `add_captions` clamps captions at creation; older hand-edited JSON may still need repair.
- Use `--no-burn-captions` to inspect `reel.srt` without re-encoding.
- Blank boxes in the picture usually mean the font lacks the script. Set `EDITOR_CAPTION_FONT` to a font that covers it (on Windows, `Nirmala UI` handles Telugu and Hindi) or pass `--caption-font`.
- `--clean-captions` only proofreads spelling through the configured LLM and never changes timings. It can invent plausible but wrong words in Telugu and Hindi; do not use it to measure transcription accuracy. If no LLM is configured it is skipped with a message.
- If no font works, confirm ffmpeg was built with `libass`: `ffmpeg -filters | findstr subtitles` on Windows.

## "over_removal" after 95% deletion

`check_edit` returns an `error` when more than half the video disappears without a trim intent. Add words like `reel`, `short`, `highlight`, `best part`, `trim`, `summar` or a duration to the request, or fix the plan if the intent already had them. The agent retries once with the findings fed back; inspect the printed steps to see whether the repair ran.

## Preview warnings

`frozen_preview`, `black_frame`, `missing_audio` and `caption_out_of_range` come from ffmpeg signal checks, not image understanding. A static slideshow correctly warns about frozen frames. A broken preview is a warning and never discards the first valid result. Use `--no-verify-preview` only when you know the proxy check is wrong for your source.

## UTF-8 on Windows

Kannada/Telugu text printed as `?????` in the console usually does not mean the `.srt` is broken: the default Windows console encoding cannot display it. The CLI reconfigures stdout/stderr to UTF-8. Open the `.srt` as UTF-8, or run `chcp 65001` before the command. If the picture still shows boxes, it is a caption-font problem (above), not a console problem.

## Telugu/Hindi transcribed as Kannada

With `--engine groq`, each chunk auto-detects its language, so Telugu or Hindi speech can come back as Kannada. Pass `--languages te,hi,en` to allow those codes: a chunk detected outside the list is re-run once per allowed language and the result with the best mean `avg_logprob` wins (word count when that is absent). `--language te` still forces one language and ignores `--languages`.

## Still stuck

Capture the command, the planner field, the `steps`/`findings` lines and the `--verbose` output with keys redacted. Add the failing case to [ADDING_THINGS.md](ADDING_THINGS.md) rules if it is a missing extension point, or to `evals/` if it is a quality regression.
