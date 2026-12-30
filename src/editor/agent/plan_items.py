## WHY: Turn an agent's applied steps into inspectable, individually selectable plan items
## WHAT: plan_items labels steps and computes seconds saved; apply_selected replays a subset
## RAISES: no raises from apply_selected (dependency failures are returned in .skipped)
## CHANGE HERE: Step label rules and skip handling
"""Pure helpers for showing and re-applying individual steps of an edit plan."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..edl import (
    DeleteRange,
    Edl,
    Patch,
    PatchError,
    SetDenoise,
    SetGrade,
    SetOutput,
    apply_patch,
)


class PlanItem(BaseModel):
    id: str
    label: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    seconds_saved: float = 0.0
    patch: Patch
    selected: bool = True
    flagged: bool = False


class SelectedEdl(Edl):
    """An Edl plus the items that had to be skipped during selected replay."""

    skipped: list[PlanItem] = Field(default_factory=list)


def _get(step: Any, key: str, default: Any = None) -> Any:
    if isinstance(step, dict):
        return step.get(key, default)
    return getattr(step, key, default)


def _step_patch(step: Any, tool: str, args: dict[str, Any]) -> Patch | None:
    patch = _get(step, "patch")
    if isinstance(patch, Patch):
        return patch
    if isinstance(patch, dict):
        return Patch(**patch)
    if patch is not None:
        return None
    # Steps created before `patch` was recorded still replay for pure output tools.
    if tool == "grade" and args.get("look"):
        return Patch(ops=[SetGrade(look=str(args["look"]))])
    if tool == "set_aspect" and args.get("aspect"):
        return Patch(ops=[SetOutput(aspect=args["aspect"])])
    if tool == "denoise" and args.get("level"):
        return Patch(ops=[SetDenoise(level=args["level"])])
    return None


def _label(tool: str, args: dict[str, Any], patch: Patch, note: str) -> str:
    cuts = sum(isinstance(op, DeleteRange) for op in patch.ops)
    if tool == "cut_silence":
        return f"cut {cuts} pauses"
    if tool == "remove_fillers":
        return f"remove {cuts} fillers"
    if tool == "add_captions":
        return "captions"
    if tool == "set_aspect":
        aspect = args.get("aspect", "16:9")
        return f"{aspect} crop" if aspect != "16:9" else "16:9 output"
    if tool == "grade":
        return f"grade: {args.get('look', '?')}"
    if tool == "denoise":
        return f"denoise: {args.get('level', 'medium')}"
    return note or tool


def plan_items(edl_before: Edl, steps: list[Any]) -> list[PlanItem]:
    """Describe steps and time savings; skipped/guarded steps are flagged, not selected."""
    current = edl_before
    items: list[PlanItem] = []
    for n, step in enumerate(steps, 1):
        status = str(_get(step, "status", "applied") or "applied")
        flagged = bool(_get(step, "flagged", False)) or status == "skipped"
        if status in ("rejected", "no_change") and not flagged:
            continue
        tool = str(_get(step, "tool", ""))
        args = dict(_get(step, "params") or _get(step, "args") or {})
        patch = _step_patch(step, tool, args)
        if patch is None or not patch.ops:
            continue
        before = current.duration_s
        saved = 0.0
        if not flagged:
            try:
                current = apply_patch(current, patch)
            except PatchError:
                flagged = True
            else:
                saved = max(0.0, before - current.duration_s) if any(
                    isinstance(op, DeleteRange) for op in patch.ops
                ) else 0.0
        items.append(
            PlanItem(
                id=f"step-{n}",
                label=_label(tool, args, patch, str(_get(step, "note") or "")),
                tool=tool,
                args=args,
                seconds_saved=round(saved, 6),
                patch=patch,
                selected=not flagged and bool(_get(step, "selected", True)),
                flagged=flagged,
            )
        )
    return items


def apply_selected(edl_before: Edl, items: list[PlanItem], selected_ids: set[str] | list[str] | tuple[str, ...]) -> Edl:
    """Re-apply selected items in original order; return skipped dependent items in `.skipped`."""
    wanted = set(selected_ids)
    current = SelectedEdl(**edl_before.model_dump())
    for item in items:
        if item.id not in wanted:
            continue
        try:
            current = apply_patch(current, item.patch)
        except PatchError:
            current = current.model_copy(update={"skipped": [*current.skipped, item]})
    return current
