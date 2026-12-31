# Language router evaluation (stage B)

Offline evaluation of `--engine router --languages te,hi,en` on synthetic
code-switched clips built from local FLEURS `te_in` / `hi_in` / `en_us` wavs.

## Prerequisites

1. Local FLEURS wavs and `references.jsonl` under `research/asr_benchmark/data`
   (produced by `research/asr_benchmark/fetch_fleurs.py`; never downloaded here).
2. `.venv-indic` with `ai4bharat/indic-conformer-600m-multilingual` cached for
   Telugu/Hindi ASR (see README "ASR engines"). Note: IndicConformer ONNX loading
   creates sessions for all 22 language heads before pruning unused ones, so it
   needs roughly 2.5 GB of free RAM (CPU) or enough free VRAM to hold all CUDA
   sessions at load time (4 GB GPUs can stall during session creation).
3. `faster-whisper` installed in the main venv and a cached Whisper model for
   local LID and English ASR (defaults: `small` for LID, `small` for English in
   `run_router.py`; pass `--en-model large-v3-turbo` to match CLI default).

## Steps (run from repo root)

```bash
# 1. Build mixed-language clips + ground-truth segment manifest (CPU, seconds)
python research/language_routing/build_mixed.py --n 2

# 2. Run RouterTranscriber (set HF_HUB_OFFLINE=1 once models are cached)
#    CUDA_VISIBLE_DEVICES="" forces CPU for both faster-whisper and IndicConformer
HF_HUB_OFFLINE=1 D:/ai\ tools/.venv/Scripts/python.exe \
  research/language_routing/run_router.py --limit 6 --lid-model small --en-model small

# 3. Score language coverage / dominant-span LID accuracy / per-language WER & CER
python research/language_routing/score.py
```

Outputs (`data/`, `results/`) are git-ignored. `run_router.py` resumes from
`data/router_runs.jsonl`, so partial runs are never lost.

## Metrics

- `lang_coverage_mean`: share of reference speech duration covered by
  `lang_segments` of the reference language (time-weighted LID recall).
- `dominant_span_lang_accuracy`: percent of reference segments whose
  max-overlap `LangSpan.lang` equals the true language.
- `wer` / `cer`: per-language word/character error rate on reference words vs
  words carrying the matching `Word.lang` inside each reference segment window.
