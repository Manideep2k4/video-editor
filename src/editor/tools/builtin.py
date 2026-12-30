## WHY: Give the LLM a small set of deterministic, typed edits
## WHAT: Registers cut_silence, remove_fillers, add_captions, set_aspect, grade, denoise, suggest_reel and summarize
## RAISES: ToolError when required index data is missing
## CHANGE HERE: Add tools here and keep their params explicit
"""MVP tools: cut silence, remove fillers, add captions, set aspect ratio, grade, denoise, pick a reel, summarize."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..edl import (
    AddCaptions,
    DeleteRange,
    Patch,
    SetClipCrops,
    SetDenoise,
    SetGrade,
    SetOutput,
)
from ..edl.schema import MIN_CLIP_S, AspectName, Caption, Crop
from ..index.highlights import best_windows
from ..text import visible_len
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
        # Music/singing is content to keep, never dead air: skip any silence
        # range that overlaps a music segment, regardless of confidence.
        music = [(c.s, c.e) for c in idx.audio_classes if c.label == "music"]
        for sp in idx.silences:
            if sp.e - sp.s < p.min_gap_s:
                continue
            start, end = sp.s + p.keep_s, sp.e - p.keep_s
            # Never cut through a transcript word: grow the kept pause on
            # whichever side a word crosses. With no transcript, keep the
            # original padding exactly as before.
            for w in sorted(idx.words, key=lambda w: w.s):
                if w.e <= start or w.s >= end:
                    continue
                if w.s <= start:
                    start = w.e
                else:
                    end = w.s
                if end <= start:
                    break
            if end - start < MIN_CLIP_S:
                continue
            if any(ms < end and start < me for ms, me in music):
                continue
            ops.append(DeleteRange(source_id=idx.source_id, start=start, end=end))
    return Patch(ops=ops, note=f"cut {len(ops)} silent gaps of {p.min_gap_s}s or more")


class RemoveFillersParams(BaseModel):
    level: Literal["hesitations", "all"] = Field(
        default="hesitations",
        description=(
            "'hesitations' removes only hesitation fillers (um, uh, ...); "
            "'all' also removes discourse markers (basically, matlab, ante, ...)."
        ),
    )
    pad_s: float = Field(default=0.0, ge=0, description="Extra time removed around each filler.")


@tool(
    "remove_fillers",
    "Remove filler words. level='hesitations' (default) removes only hesitations (um, uh, उम, ఉమ్); level='all' also removes discourse markers like basically, matlab and ante.",
    RemoveFillersParams,
)
def remove_fillers(ctx: ToolContext, p: RemoveFillersParams) -> Patch:
    ops = []
    hesitations = 0
    markers = 0
    for idx in ctx.indexes.values():
        for f in idx.fillers:
            kind = f.kind or "hesitation"
            if p.level == "hesitations" and kind != "hesitation":
                continue
            start = max(0.0, f.s - p.pad_s)
            end = min(idx.duration_s, f.e + p.pad_s)
            if end - start >= MIN_CLIP_S:
                ops.append(DeleteRange(source_id=idx.source_id, start=start, end=end))
                if kind == "marker":
                    markers += 1
                else:
                    hesitations += 1
    return Patch(
        ops=ops,
        note=(
            f"removed {len(ops)} filler words "
            f"({hesitations} hesitations, {markers} markers)"
        ),
    )


class AddCaptionsParams(BaseModel):
    max_words: int = Field(default=6, ge=1, le=20)
    max_chars: int | None = Field(
        default=None,
        gt=0,
        description="Max visible characters per caption (default 32 for 16:9, 24 for 9:16).",
    )
    max_gap_s: float = Field(
        default=0.8, gt=0, description="Start a new caption after a pause this long."
    )
    max_on_screen_s: float = Field(
        default=4.0, gt=0, description="A caption never stays on screen longer than this."
    )


def _clip_index_at(clips: list[tuple[float, float]], t: float) -> int | None:
    for i, (start, end) in enumerate(clips):
        if start <= t < end:
            return i
    return None


def _flush_caption_group(
    raw: list[tuple[Caption, str | None, int, int, float]],
    group: list,
    group_lang: str | None,
    group_clip: int | None,
    clips: list[tuple[float, float]],
    limit: float,
    max_on_screen_s: float,
    source_id: str,
) -> None:
    """Append the pending caption group to `raw` (clamped to source/clip) and clear it."""
    if not group:
        return
    start = group[0].s
    if start < limit:
        clip_end = clips[group_clip][1] if group_clip is not None else limit
        raw.append((
            Caption(
                source_id=source_id,
                start=start,
                end=min(group[-1].e, start + max_on_screen_s, clip_end, limit),
                text=" ".join(w.w for w in group),
            ),
            group_lang,
            len(group),
            group_clip if group_clip is not None else -1,
            clip_end,
        ))
    group.clear()


@tool(
    "add_captions",
    "Add word-timed captions, grouped into short lines. Replaces existing captions.",
    AddCaptionsParams,
)
def add_captions(ctx: ToolContext, p: AddCaptionsParams) -> Patch:
    max_chars = p.max_chars or (32 if ctx.edl.output.aspect == "16:9" else 24)
    # (caption, language, word count, clip index, clip end)
    raw: list[tuple[Caption, str | None, int, int, float]] = []
    durations = {s.id: s.duration_s for s in ctx.edl.sources}
    for idx in ctx.indexes.values():
        # ASR timestamps can run a few milliseconds past the media. The EDL
        # validator rejects any caption beyond its source, so clamp at creation
        # instead of losing every caption over one late word.
        limit = durations.get(idx.source_id, idx.duration_s)
        clips = sorted(
            (c.start, c.end) for c in ctx.edl.clips if c.source_id == idx.source_id
        )

        group: list = []
        group_vis = 0
        group_clip: int | None = None
        group_lang: str | None = None

        for w in idx.words:
            if w.s >= limit:
                continue
            current = _clip_index_at(clips, w.s)
            if current is None:  # the word sits inside a deleted range
                continue
            w_vis = visible_len(w.w)
            if group and (
                current != group_clip
                or (w.lang is not None and group_lang is not None and w.lang != group_lang)
                or len(group) >= p.max_words
                or group_vis + 1 + w_vis > max_chars
                or w.s - group[-1].e > p.max_gap_s
            ):
                _flush_caption_group(
                    raw, group, group_lang, group_clip, clips, limit,
                    p.max_on_screen_s, idx.source_id,
                )
                group_vis = 0
            group_vis += w_vis + (1 if group else 0)
            group.append(w)
            group_clip = current
            group_lang = w.lang
        _flush_caption_group(
            raw, group, group_lang, group_clip, clips, limit,
            p.max_on_screen_s, idx.source_id,
        )

    # Avoid flashing a one-word caption for a fraction of a second: merge it
    # into the previous one when they belong together, or hold it slightly
    # longer without covering the next caption.
    kept: list[tuple[Caption, str | None, int, int, float]] = []
    for j, (cap, lang, nwords, clip, clip_end) in enumerate(raw):
        prev = kept[-1] if kept else None
        if (
            cap.end - cap.start < 0.8
            and prev is not None
            and prev[0].source_id == cap.source_id
            and lang == prev[1]
            and clip == prev[3]
            and 0 <= cap.start - prev[0].end < 0.6
            and prev[2] + nwords <= p.max_words
            and visible_len(prev[0].text + " " + cap.text) <= max_chars
            and max(prev[0].end, cap.end) - prev[0].start <= p.max_on_screen_s
        ):
            prev[0].text = f"{prev[0].text} {cap.text}"
            prev[0].end = max(prev[0].end, cap.end)
            kept[-1] = (prev[0], prev[1], prev[2] + nwords, prev[3], prev[4])
            continue
        if cap.end - cap.start < 0.8:
            next_start = (
                raw[j + 1][0].start
                if j + 1 < len(raw) and raw[j + 1][0].source_id == cap.source_id
                else clip_end
            )
            cap.end = min(
                cap.end + 0.4, max(next_start, cap.end), clip_end,
                cap.start + p.max_on_screen_s,
            )
        kept.append((cap, lang, nwords, clip, clip_end))
    captions = [item[0] for item in kept]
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
            faces = idx.face_samples(clip.start, clip.end) if idx else []
            crops.append(_crop_for(clip, source, faces, _RATIO[p.aspect]))
        if any(crops):
            ops.append(SetClipCrops(crops=crops))
            has_faces = any(i.faces or i.face_tracks for i in ctx.indexes.values())
            note += " (cropped around the speaker)" if has_faces else " (no face data, centered crop)"
    return Patch(ops=ops, note=note)


class GradeParams(BaseModel):
    look: Literal["warm", "cool", "cinematic", "vintage", "bw", "vivid"] = Field(
        description="Colour grade for the whole output."
    )


@tool(
    "grade",
    "Apply a colour grade to the whole video: warm, cool, cinematic, vintage, bw (black and white) or vivid.",
    GradeParams,
)
def grade(ctx: ToolContext, p: GradeParams) -> Patch:
    return Patch(ops=[SetGrade(look=p.look)], note=f"grade: {p.look}")


class DenoiseParams(BaseModel):
    level: Literal["light", "medium", "strong", "off"] = Field(
        default="medium",
        description=(
            "Noise reduction strength for background hiss/hum: light, medium (default) "
            "or strong (strong can make speech sound watery); 'off' disables it."
        ),
    )


@tool(
    "denoise",
    "Reduce background noise in the output audio at render time. Use for denoise, remove noise, clean audio or reduce background noise. Use level medium by default, light for mild hiss and strong only when the user asks for strong/heavy reduction.",
    DenoiseParams,
)
def denoise(ctx: ToolContext, p: DenoiseParams) -> Patch:
    return Patch(ops=[SetDenoise(level=p.level)], note=f"denoise: {p.level}")


class SuggestReelParams(BaseModel):
    min_s: float = Field(default=20.0, gt=0, description="Shortest reel, in seconds.")
    max_s: float = Field(default=60.0, gt=0, description="Longest reel, in seconds.")
    rank: int = Field(
        default=1, ge=1, le=5, description="1 = the best moment, 2 = the second best, and so on."
    )


def _reel_windows(idx, p: SuggestReelParams) -> tuple[list, bool]:
    """Find `rank` windows, relaxing the length only when no exact one exists.

    Highlight segments end at sentence boundaries, so a request for exactly 45 s
    often has no fitting window. Widen gradually and pick the closest length
    rather than silently keeping the whole video.
    """
    target = (p.min_s + p.max_s) / 2
    upper = max(p.min_s, p.max_s)
    for tolerance in (0.0, 0.25, 0.5, 1.0):
        lower_bound = max(1.0, p.min_s * (1 - tolerance))
        upper_bound = upper * (1 + tolerance)
        windows = best_windows(
            idx.highlights,
            min_s=lower_bound,
            max_s=upper_bound,
            target_s=target,
            top_n=max(p.rank, 5),
        )
        near = [w for w in windows if lower_bound <= w.e - w.s <= upper_bound]
        if len(near) >= p.rank:
            if tolerance:
                near.sort(key=lambda w: (abs((w.e - w.s) - target), -w.value))
            return near[: p.rank], tolerance > 0
    return [], False


def _visual_rescore(ctx: ToolContext, idx):
    """Blend in CLIP visual scores when a <video>.clip.npz sidecar exists."""
    from ..index.visual_importance import (
        _GENERIC_QUERY,
        fuse_highlights,
        load_sidecar,
        score_query,
    )

    src = next((s for s in ctx.edl.sources if s.id == idx.source_id), None)
    if src is None:
        return idx
    emb = load_sidecar(src.path)
    if emb is None:
        return idx
    query = (ctx.intent or "").strip()[:200] or _GENERIC_QUERY
    scores = score_query(emb, query)
    if scores is None:
        return idx
    return idx.model_copy(update={"highlights": fuse_highlights(idx.highlights, scores)})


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
        idx = _visual_rescore(ctx, idx)
        windows, relaxed = _reel_windows(idx, p)
        if len(windows) < p.rank:
            notes.append(
                f"{idx.source_id}: no {p.min_s:g}-{p.max_s:g}s moment exists in the scored segments"
            )
            continue
        w = windows[p.rank - 1]
        if w.s - 0.0 >= MIN_CLIP_S:
            ops.append(DeleteRange(source_id=idx.source_id, start=0.0, end=w.s))
        if idx.duration_s - w.e >= MIN_CLIP_S:
            ops.append(DeleteRange(source_id=idx.source_id, start=w.e, end=idx.duration_s))
        why = w.segments[0].reason
        note = f"kept {w.s:.0f}s to {w.e:.0f}s of {idx.source_id} ({w.e - w.s:.0f}s)"
        if relaxed:
            note += f", closest available to {p.min_s:g}s"
        notes.append(note + (f", opens with: {why}" if why else ""))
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