## WHY: Measure whether the audio guard protects -40 dB song spans from cut_silence
## WHAT: Runs "remove the silences" on base + audio indexes of the 3 quiet clips
## RAISES: FileNotFoundError when clips or indexes are missing
## CHANGE HERE: Quiet window, clip count, index folder
"""Compare quiet-section deletion with and without --audio-classes."""
from __future__ import annotations

from pathlib import Path

from editor.agent.factory import make_planner
from editor.agent.loop import run_agent
from editor.edl import Source, new_edl
from editor.index import MediaIndex

CLIPS = Path(__file__).resolve().parent / "my_clips"
QUIET_S, QUIET_E = 10.0, 20.0


def deleted_ranges(duration: float, kept: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Complement of kept source ranges inside [0, duration]."""
    out: list[tuple[float, float]] = []
    cur = 0.0
    for a, b in sorted(kept):
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if duration > cur:
        out.append((cur, duration))
    return [(a, b) for a, b in out if b > a]


def main() -> int:
    planner = make_planner(env={})  # offline keyword planner; never reads .env
    for i in range(3):
        name = f"quiet_{i:02d}"
        video = str(CLIPS / f"{name}.mp4")
        results = {}
        for tag in ("base", "audio"):
            idx = MediaIndex.model_validate_json(
                (CLIPS / f"{name}.{tag}.index.json").read_text(encoding="utf-8")
            )
            edl = new_edl([Source(id=idx.source_id, path=video, duration_s=idx.duration_s)])
            res = run_agent("remove the silences", edl, {idx.source_id: idx}, planner)
            deleted = deleted_ranges(idx.duration_s, [(c.start, c.end) for c in res.edl.clips])
            quiet_del = sum(
                min(b, QUIET_E) - max(a, QUIET_S)
                for a, b in deleted if min(b, QUIET_E) > max(a, QUIET_S)
            )
            results[tag] = (quiet_del, [(round(a, 3), round(b, 3)) for a, b in deleted])
            if tag == "audio":
                classes = [(c.s, c.e, c.label, c.conf) for c in idx.audio_classes
                           if c.e > QUIET_S and c.s < QUIET_E]
                silences = [(round(s.s, 3), round(s.e, 3)) for s in idx.silences]
                print(f"{name} classes={[(round(a,2),round(b,2),l,round(c,3)) for a,b,l,c in classes]} "
                      f"base_sil={[(round(s.s,3),round(s.e,3)) for s in MediaIndex.model_validate_json((CLIPS / f'{name}.base.index.json').read_text(encoding='utf-8')).silences]} "
                      f"audio_sil={silences}")
        print(f"{name} quiet_deleted_s base={results['base'][0]:.3f} audio={results['audio'][0]:.3f} "
              f"base_cuts={results['base'][1]} audio_cuts={results['audio'][1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
