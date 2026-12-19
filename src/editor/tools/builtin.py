"""MVP tools: cut silence, remove fillers, add captions, set aspect ratio."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..edl import AddCaptions, DeleteRange, Patch, SetOutput
from ..edl.schema import MIN_CLIP_S, AspectName, Caption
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
                        end=group[-1].e,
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


@tool(
    "set_aspect",
    "Set the output aspect ratio. 9:16 for reels, shorts, TikTok, stories or any vertical/port" \
    "rait video; 1:1 for square posts; 16:9 for normal landscape. Uses a centered crop until subject tracking exists.",
    SetAspectParams,
)
def set_aspect(ctx: ToolContext, p: SetAspectParams) -> Patch:
    return Patch(ops=[SetOutput(aspect=p.aspect)], note=f"output set to {p.aspect}")
