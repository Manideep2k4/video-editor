# FLEURS ASR benchmark (Groq Whisper)

Measures how Groq's hosted Whisper handles Telugu, Hindi and English speech under
three language-selection conditions. No `.env` is read; the key comes only from
`GROQ_API_KEY` (or `EDITOR_LLM_API_KEY`) in the process environment.

## Setup

```bash
python -m pip install datasets jiwer
```

`ffmpeg` and `ffprobe` must be on PATH.

## Run

```bash
python research/asr_benchmark/fetch_fleurs.py --n 50
python research/asr_benchmark/run_groq.py
python research/asr_benchmark/score.py
```

`fetch_fleurs.py` tries `datasets` streaming first and falls back to the
`google/fleurs` parquet branch on the Hub (`huggingface_hub` + `pyarrow`, no
`torchcodec` needed); it prints which strategy worked. It writes 16 kHz mono
PCM wav clips and `data/references.jsonl`.

`run_groq.py` iterates **clip-major** in a fixed shuffled order (`--seed 0`) so
te/hi/en stay balanced at any stopping point: for each clip it runs large-v3
auto, allowlist, forced, then turbo auto, allowlist, forced. That way a rate-limit
stop leaves complete clips rather than complete conditions. It writes
`data/runs.jsonl` (one row per finished clip/model/condition) and caches
**every** successful HTTP response under `data/cache/` keyed by the request body
hash, so re-running is cheap and resumable. On 429 it sleeps and backs off
(honouring `Retry-After` when present); if rate limits persist it stops cleanly
with a message and you can rerun the same command to resume.

`score.py` writes `results/table.md`, `results/table.json` and
`results/results.json`. Use `--reference raw|normalised` (default `raw`) to choose
the FLEURS reference field; the chosen field is printed in the table header.

`data/` and `results/` are git-ignored; only code is committed.

## Conditions
- **auto**: no `language` field sent; Groq auto-detects the language.
- **allowlist**: `python -m editor.index --engine groq` allowlist path
  (`GroqTranscriber._transcribe_chunk` with `allowed_languages=["te", "hi", "en"]`,
  script-family restriction, and script-mismatch retry; `compare_indic=False` to
  avoid tripling Indic request count).
- **forced**: `language` set to the clip's true code (`te`/`hi`/`en`); upper bound.

Models: `whisper-large-v3` and `whisper-large-v3-turbo`. 50 test clips per
config (`te_in`, `hi_in`, `en_us`) = 150 clips × 2 models × 3 conditions = 900 cells.

## Metric definitions
- **Reference field**: FLEURS has `raw_transcription` (punctuation, casing, as
  spoken) and `transcription` (FLEURS' pre-normalised lowercase text, no
  punctuation). The default `--reference raw` uses `raw_transcription` so the
  reference has the same raw style as Whisper's output; identical normalisation
  is then applied to both reference and hypothesis. `--reference normalised`
  uses FLEURS' `transcription`.
- **Paired table**: includes only clips where all three large-v3 conditions
  (`auto`, `allowlist`, `forced`) are finished, so conditions are comparable on
  the exact same clips; complete-clip counts per language are printed.
- **Normalisation**: Unicode NFC, lowercase, punctuation and symbols stripped
  (letters, combining marks, digits and whitespace kept), whitespace collapsed.
- **WER** (`jiwer.wer`): word error rate = (S + D + I) / N of reference words,
  in percent, averaged over the clips in each cell (corpus-level).
- **CER** (`jiwer.cer`): character error rate = (S + D + I) / N of reference
  characters, in percent (corpus-level). CER is the more meaningful number for
  Telugu and Hindi, where word boundaries depend on segmentation.
- **Language-ID accuracy**: share of clips where the detected language (`auto`)
  or the selected language (`allowlist`) equals the true config language (`-` for
  `forced`, where the true language is supplied to the model).
- **Confusion table**: counts of `true -> predicted` for misdetected clips.
