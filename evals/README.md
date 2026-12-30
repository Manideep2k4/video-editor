# Evals

Offline, free-tier checks of edit quality. No network, no paid APIs, no VLM.

```bash
python -m evals.make_fixtures          # generate evals/fixtures/*.mp4 if missing
python -m evals.run --synthetic        # writes evals/report.json (and baseline.json if missing)
python -m evals.run --synthetic --compare evals/baseline.json
```

`--synthetic` skips `real_talk`, which needs your own media at
`evals/fixtures/real_talk.mp4` plus `real_talk.index.json` and
`real_talk.reference.json`. The harness exits 1 on a failed threshold or a
regression against the baseline (`REGRESSION_TOLERANCE = 0.02` in `evals/run.py`,
applied to numeric `metrics` only; `steps`, `edl` and `render` in `baseline.json`
are informational and not compared).

Fixtures:
- `gaps`: 12 s tone video, silence at 3–5 s and 8–9 s, transcript with one filler.
- `moving`: 10 s landscape clip, a bright box stepping left to right with a tracked face path; checks that the vertical crop keeps the subject in frame.
- `real_talk`: optional, requires media; WER is measured against its reference transcript.

Metrics are pure functions in `evals/metrics.py` (unit-tested in
`tests/test_evals_metrics.py`). `framing_score` is gated for `moving`.

## Why `gaps.caption_coverage` baseline is `0.9774` (not `1.0`)

`python -m evals.run --synthetic --compare evals/baseline.json` exits **0**
(`no regressions`, both `gaps` and `moving` `PASS`). `evals/baseline.json` records
`gaps.caption_coverage = 0.9774` and `edl.captions = 5`. This was re-baselined from
`1.0` because the drop comes from two intended, unit-tested caption behaviours —
not from lost words.

How the metric works (`evals/metrics.py: caption_coverage`): it takes `gaps`'s
reference `speech` spans, intersects them with time still kept in `edl.clips`,
and checks which 0.02 s bins fall inside some `edl.captions` `[start, end]` (in
source time). The fixture's `speech` spans are coarse phrase envelopes from the
first word's start to the last word's end (`0.0–2.8025`, `5.15–7.805`,
`9.15–11.9033`), so they include pauses and the filler word `"um"`
(`1.425–1.8525`), whereas `remove_fillers` cuts the narrower `fillers` span
`[1.55, 1.75]`.

Two commits lowered the metric on `gaps` (rule-planner intent `"cut the dead air, remove fillers, add captions and make it vertical"`, whose kept clips are `0–1.55`, `1.75–3.15`, `4.85–8.15`, `8.85–12`):

1. **`671dd2f` (`Split captions at clip boundaries`) — first dip, `1.0 → 0.9825`**
   (−0.0175, still inside the 0.02 tolerance, so `--compare` stayed green).
   `add_captions` now splits groups at clip boundaries and clamps caption `end`
   to the clip end, and `program_cues` no longer repeats a cross-cut caption in
   later clips (covered by `tests/test_tools.py` and `tests/test_render.py`).
   Before this, caption 1 was `0.0–2.8025` (`"Today we test um edit pipeline"`)
   stretched across the filler cut, and its text was shown over the next clip
   too. Now caption 1 ends at clip 1's end (`"Today we test um"`, `0.0–1.55`) and
   clip 2 gets its own caption `"edit pipeline"` starting at its first word
   (`edit` at `1.9`, so `1.9–2.8025`).
   - **What is left uncaptioned:** source `1.75–1.9` s (bins 88–94, 7 bins ≈ 0.14 s)
     — the **0.10 s tail of `"um"` after the `1.55–1.75` cut** (`1.75–1.8525`; `"um"`
     is already shown in caption 1) plus the **0.05 s pause before `"edit"`**
     (`1.8525–1.9`). Neither `"edit"` nor `"pipeline"` is missing; starting
     `"edit pipeline"` at `1.75` would show it over the leftover `"um"` tail
     before `"edit"` is spoken.

2. **`906d91a` (`Breakpoint fixes`) — second dip, `0.9825 → 0.9774`**:
   `add_captions` gained the `max_chars` budget (applied both when grouping words and when merging tiny captions, covered by `tests/test_task2_fixes.py`). Default budget is 32 visible
   characters for 16:9 (24 for 9:16); in this rule plan `add_captions` runs before
   `set_aspect`, so the 32-char budget applies. Phrase 3 `"Finally we verify the rendered result"` is 37 visible characters, so it now splits into
   `"Finally we verify the rendered"` (`9.15–11.4367`) and `"result"` (starts
   `11.4833`, extended to `12.0` by the anti-flash hold), giving 5 captions total.
   - **What is left uncaptioned:** source `11.44–11.48` s (bins 572–573, 2 bins
     ≈ 0.04 s) — just the **0.047 s pause between `"rendered"` (`e = 11.4367`) and
     `"result"` (`s = 11.4833`)**. Both words are fully inside their own captions.
   - Because `0.9774` is `0.0226` below the old `1.0` baseline (> `0.02`), this
     commit is the one `git bisect` with `--compare evals/baseline.json` flags as
     first bad, even though `671dd2f` caused most of the drop.

Net effect: all **17 non-filler words** that remain in the edit are fully covered
while spoken (`word_error_rate` stays `0.0`, `caption_edge_error_s` stays `0.0`).
Only ~0.19 s of post-cut filler tail and inter-word pauses (9 of 400 retained
speech bins, all still above the manifest's `caption_coverage >= 0.90` threshold)
fall between caption cues. Forcing `1.0` here would mean stretching captions
across cuts or over filler tails and pauses, which makes burned-in captions worse.
`tests/test_evals_baseline.py` locks in these invariants and checks both synthetic
cases against `baseline.json`.

Refreshing the baseline after an intentional change: run
`python -m evals.run --synthetic`, verify the metric changes and `failures` are
expected, then copy `evals/report.json` to `evals/baseline.json` (or delete
`evals/baseline.json` before running `--synthetic` so the harness recreates it) and
explain the change in commit notes and here.
