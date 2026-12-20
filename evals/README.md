# Evals

Offline, free-tier checks of edit quality. No network, no paid APIs, no VLM.

```bash
python -m evals.make_fixtures          # generate evals/fixtures/*.mp4 if missing
python -m evals.run --synthetic        # writes evals/report.json and baseline.json
python -m evals.run --synthetic --compare evals/baseline.json
```

`--synthetic` skips `real_talk`, which needs your own media at
`evals/fixtures/real_talk.mp4` plus `real_talk.index.json` and
`real_talk.reference.json`. The harness exits 1 on a failed threshold or a
regression against the baseline.

Fixtures:
- `gaps`: 12 s tone video, silence at 3–5 s and 8–9 s, transcript with one filler.
- `moving`: 10 s landscape clip, a bright box stepping left to right with a tracked face path; checks that the vertical crop keeps the subject in frame.
- `real_talk`: optional, requires media; WER is measured against its reference transcript.

Metrics are pure functions in `evals/metrics.py` (unit-tested in
`tests/test_evals_metrics.py`). `framing_score` is gated for `moving`.
