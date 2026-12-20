## WHY: Turn noisy per-frame detections into stable subject tracks
## WHAT: Nearest-neighbour matching groups nearby detections into FaceTracks
## RAISES: no raises; malformed detections are skipped
## CHANGE HERE: Match distance and gap rules
"""Join sampled detections into short subject tracks without a tracking model."""

from __future__ import annotations

import statistics
from collections.abc import Iterable

from ..schema import Face, FaceTrack
from .base import Detection


def _median(values: list[float]) -> float:
    return statistics.median(values)


def build_tracks(
    detections: Iterable[Detection],
    *,
    fps: float = 2.0,
    max_gap_s: float = 1.25,
    max_step: float = 0.25,
) -> list[FaceTrack]:
    """Greedy nearest-neighbour tracking on normalized positions.

    A new detection joins an active track when it appears soon enough and has
    not jumped too far. This is deliberately simple: it removes single-frame
    false positives and gives `set_aspect` a stable subject position, but it is
    not a replacement for a motion model or re-identification.
    """
    ordered = sorted(detections, key=lambda d: d.t)
    tracks: list[dict] = []
    for det in ordered:
        best = None
        best_dist = float("inf")
        for track in tracks:
            if det.t - track["last_t"] > max_gap_s:
                continue
            dist = ((det.cx - track["cx"]) ** 2 + (det.cy - track["cy"]) ** 2) ** 0.5
            if dist < best_dist:
                best, best_dist = track, dist
        if best is None or best_dist > max_step:
            best = {"id": len(tracks) + 1, "points": [], "last_t": -1e9, "cx": 0.5, "cy": 0.5}
            tracks.append(best)
        best["points"].append(det.to_face())
        best["last_t"] = det.t
        # Smooth the position used for matching so one jittery box does not
        # break the track. The reported crop still uses the median of all points.
        weight = 0.35
        best["cx"] = (1 - weight) * best["cx"] + weight * det.cx
        best["cy"] = (1 - weight) * best["cy"] + weight * det.cy

    out: list[FaceTrack] = []
    for track in tracks:
        points: list[Face] = track["points"]
        if not points:
            continue
        out.append(
            FaceTrack(
                id=int(track["id"]),
                s=points[0].t,
                e=points[-1].t + 1 / fps,
                cx=min(1.0, max(0.0, _median([p.cx for p in points]))),
                cy=min(1.0, max(0.0, _median([p.cy for p in points]))),
                size=min(1.0, max(0.0001, _median([p.size for p in points]))),
                samples=len(points),
                points=points,
            )
        )
    return sorted(out, key=lambda t: t.s)
