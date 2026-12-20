"""MVP tools: cut silence, remove fillers, add captions, set aspect ratio, pick a reel, summarize."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..edl import AddCaptions, DeleteRange, Patch, SetClipCrops, SetOutput
from ..edl.schema import MIN_CLIP_S, AspectName, Caption, Crop
from ..index.highlights import best_windows
from .registry import ToolContext, tool


class CutSilenceParams(BaseModel):
    min_gap_s: float = Field(
        default=0.6, gt=0, description="Only cut silences at least this long."
    )
    keep_s: float = Field(
        default=0.15, ge=0, description="Silence kept on each side of a cut, so speech is not clipped."
    )


@tool(
    "cut_silence",
    "Remove long silent gaps from the speech, keeping a short pause on each side.",
    CutSilenceParams,
)
def cut_silence(ctx: ToolContext, p: CutSilenceParams) -> Patch:
    ops = []
    for idx in ctx.indexes.values():
        for sp in idx.silences:
            if sp.e - sp.s < p.min_gap_s:
                continue
            start, end = sp.s + p.keep_s, sp.e - p.keep_s
            if end - start >= MIN_CLIP_S:
                ops.append(DeleteRange(source_id=idx.source_id, start=start, end=end))
    return Patch(ops=ops, note=f"cut {len(ops)} silent gaps of {p.min_gap_s}s or more")


class RemoveFillersParams(BaseModel):
    pad_s: float = Field(default=0.0, ge=0, description="Extra time removed around each filler.")


@tool(
    "remove_fillers",
    "Remove filler words such as um and uh.",
    RemoveFillersParams,
)
def remove_fillers(ctx: ToolContext, p: RemoveFillersParams) -> Patch:
    ops = []
    for idx in ctx.indexes.values():
        for f in idx.fillers:
            start = max(0.0, f.s - p.pad_s)
            end = min(idx.duration_s, f.e + p.pad_s)
            if end - start >= MIN_CLIP_S:
                ops.append(DeleteRange(source_id=idx.source_id, start=start, end=end))
    return Patch(ops=ops, note=f"removed {len(ops)} filler words")


class AddCaptionsParams(BaseModel):
    max_words: int = Field(default=6, ge=1, le=20)
    max_gap_s: float = Field(
        default=0.8, gt=0, description="Start a new caption after a pause this long."
    )
    max_on_screen_s: float = Field(
        default=4.0, gt=0, description="A caption never stays on screen longer than this."
    )


@tool(
    "add_captions",
    "Add word-timed captions, grouped into short lines. Replaces existing captions.",
    AddCaptionsParams,
)
def add_captions(ctx: ToolContext, p: AddCaptionsParams) -> Patch:
    captions: list[Caption] = []
    for idx in ctx.indexes.values():
        group: list = []

        def flush() -> None:
            if group:
                captions.append(
                    Caption(
                        source_id=idx.source_id,
                        start=group[0].s,
                        end=min(group[-1].e, group[0].s + p.max_on_screen_s),
                        text=" ".join(w.w for w in group),
                    )
                )
                group.clear()

        for w in idx.words:
            if group and (len(group) >= p.max_words or w.s - group[-1].e > p.max_gap_s):
                flush()
            group.append(w)
        flush()
    return Patch(
        ops=[AddCaptions(captions=captions, replace=True)] if captions else [],
        note=f"added {len(captions)} captions",
    )


class SetAspectParams(BaseModel):
    aspect: AspectName
    follow_face: bool = Field(
        default=True,
        description="Keep the speaker's face in frame when cropping (needs face data in the index).",
    )


_RATIO = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0}


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _crop_for(clip, source, faces, target_ar: float):
    """Crop window with the target aspect that keeps the face in frame, or None."""
    if not (source.width and source.height):
        return None
    src_ar = source.width / source.height
    if abs(src_ar - target_ar) / target_ar < 0.02:
        return None  # already the right shape
    inside = [f for f in faces if clip.start <= f.t < clip.end] or faces
    cx = _median([f.cx for f in inside]) if inside else 0.5
    cy = _median([f.cy for f in inside]) if inside else 0.5
    if target_ar < src_ar:  # narrower than the source: slide a window sideways
        w = target_ar / src_ar
        return Crop(x=min(max(cx - w / 2, 0.0), 1 - w), y=0.0, w=w, h=1.0)
    h = src_ar / target_ar  # wider than the source: slide a window up/down
    return Crop(x=0.0, y=min(max(cy - h * 0.4, 0.0), 1 - h), w=1.0, h=h)


@tool(
    "set_aspect",
    "Set the output aspect ratio. 9:16 for reels, shorts, TikTok, stories or any vertical/portrait video; 1:1 for square posts; 16:9 for normal landscape. Crops around the speaker's face when face data exists, otherwise a centered crop.",
    SetAspectParams,
)
def set_aspect(ctx: ToolContext, p: SetAspectParams) -> Patch:
    ops: list = [SetOutput(aspect=p.aspect)]
    note = f"output set to {p.aspect}"
    if p.follow_face:
        crops = []
        for clip in ctx.edl.clips:
            source = next(s for s in ctx.edl.sources if s.id == clip.source_id)
            idx = ctx.indexes.get(clip.source_id)
            faces = idx.faces if idx else []
            crops.append(_crop_for(clip, source, faces, _RATIO[p.aspect]))
        if any(crops):
            ops.append(SetClipCrops(crops=crops))
            has_faces = any(i.faces for i in ctx.indexes.values())
            note += " (cropped around the speaker)" if has_faces else " (no face data, centered crop)"
    return Patch(ops=ops, note=note)


class SuggestReelParams(BaseModel):
    min_s: float = Field(default=20.0, gt=0, description="Shortest reel, in seconds.")
    max_s: float = Field(default=60.0, gt=0, description="Longest reel, in seconds.")
    rank: int = Field(
        default=1, ge=1, le=5, description="1 = the best moment, 2 = the second best, and so on."
    )


@tool(
    "suggest_reel",
    "Pick the best moment of a long spoken video for a short reel and keep only that part (everything else is cut). Use for 'best part', 'highlight', 'make a 45 second reel from this talk'. Needs highlight data in the index. Set min_s and max_s to match a requested length. Combine with set_aspect and add_captions for a finished reel.",
    SuggestReelParams,
)
def suggest_reel(ctx: ToolContext, p: SuggestReelParams) -> Patch:
    ops: list = []
    notes: list[str] = []
    for idx in ctx.indexes.values():
        if not idx.highlights:
            notes.append(
                f"{idx.source_id} has no highlight data. Run: python -m editor.index.highlights <index.json>"
            )
            continue
        max_s = max(p.max_s, p.min_s)
        windows = best_windows(idx.highlights, min_s=p.min_s, max_s=max_s, top_n=p.rank)
        if len(windows) < p.rank:
            notes.append(f"{idx.source_id}: only {len(windows)} separate moments of that length exist")
            continue
        w = windows[p.rank - 1]
        if w.s - 0.0 >= MIN_CLIP_S:
            ops.append(DeleteRange(source_id=idx.source_id, start=0.0, end=w.s))
        if idx.duration_s - w.e >= MIN_CLIP_S:
            ops.append(DeleteRange(source_id=idx.source_id, start=w.e, end=idx.duration_s))
        why = w.segments[0].reason
        notes.append(
            f"kept {w.s:.0f}s to {w.e:.0f}s of {idx.source_id} ({w.e - w.s:.0f}s)"
            + (f", opens with: {why}" if why else "")
        )
    return Patch(ops=ops, note="; ".join(notes))


class SummarizeParams(BaseModel):
    pass


@tool(
    "summarize",
    "List the main points of the video with timestamps. Does not change the video. Use for 'what are the main points', 'summarize this'. Needs highlight data in the index.",
    SummarizeParams,
)
def summarize(ctx: ToolContext, p: SummarizeParams) -> Patch:
    lines: list[str] = []
    for idx in ctx.indexes.values():
        if not idx.main_points:
            lines.append(
                f"{idx.source_id}: no main points yet. Run: python -m editor.index.highlights <index.json>"
            )
            continue
        for mp in idx.main_points:
            lines.append(f"{int(mp.s // 60)}:{int(mp.s % 60):02d} {mp.point}")
    return Patch(ops=[], note="main points: " + " | ".join(lines))