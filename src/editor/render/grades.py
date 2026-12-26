## WHY: Keep the six named colour grades as stock ffmpeg filter strings
## WHAT: GRADES maps each look name to a video filter chain applied to the whole output
## RAISES: no raises; unknown names are rejected by the EDL validator
## CHANGE HERE: Filter strings (test with ffmpeg before changing)
"""Named colour grades applied to the concatenated output video."""

from __future__ import annotations

GRADES: dict[str, str] = {
    "warm": "colorbalance=rs=.08:rm=.06:bs=-.08:bm=-.06,eq=saturation=1.08",
    "cool": "colorbalance=rs=-.06:rm=-.04:bs=.08:bm=.06",
    "cinematic": "eq=contrast=1.12:saturation=0.9:gamma=0.97,colorbalance=rs=.04:bs=-.03:bh=.04:rh=-.02",
    "vintage": "curves=preset=vintage",
    "bw": "hue=s=0,eq=contrast=1.1",
    "vivid": "eq=saturation=1.35:contrast=1.05",
}
