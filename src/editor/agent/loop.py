## WHY: Keep one deterministic plan/run/verify/repair path for every caller
## WHAT: run_agent applies tool patches, validates each version and verifies before render
## RAISES: tool/patch errors become rejected Steps; findings/warnings are reported, not raised
## CHANGE HERE: Step order, retry policy, over-removal guard and AgentResult shape
"""The agent loop: plan, run tools, validate each patch, then verify the result.

After the tools run, verify.check_edit compares the edit with the request. With
verify_preview=True it also renders a cheap proxy and checks it for freezes, black
frames, missing audio and caption range. The planner is asked once more when either
check finds a problem; the retry replaces the first result only if its
(error, warning) score is strictly lower, so the loop can never make things worse.
If `over_removal` still stands after repair (and intent is not trim/shorter), the
cut step is skipped (unless allow_large_cut=True) and reported as a warning.

TODO: have a VLM look at frames of the result, and ask a clarifying question when the
intent is ambiguous.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from ..edl import DeleteRange, Edl, Patch, PatchError, apply_patch
from ..index import MediaIndex
from ..preview import PreviewResult, render_preview
from ..tools import ToolContext, ToolError, run_tool
from .planner import Plan, Planner
from .verify import (
    _CAPTION_INTENT,
    _TRIM_INTENT,
    PREVIEW_FINDING_CODES,
    Finding,
    check_edit,
    feedback,
    preview_findings,
    score,
)


class Step(BaseModel):
    tool: str
    params: dict
    status: Literal["applied", "no_change", "rejected", "skipped"]
    note: str = ""
    ops: int = 0
    error: str = ""
    patch: Patch | None = None  # kept so the user can inspect or re-apply individual steps


class AgentResult(BaseModel):
    edl: Edl
    steps: list[Step]
    clarification: str | None = None
    planner: str = ""  # which planner produced the plan, for debugging
    findings: list[Finding] = []  # what verification found in the final edit
    repaired: bool = False  # True when a second attempt replaced the first
    preview: PreviewResult | None = None  # metadata from the cheap proxy render
    warnings: list[str] = []  # user-facing warnings (printed as `warning: ...` by the CLI)


def _checks(
    intent: str,
    before: Edl,
    after: Edl,
    indexes: dict[str, MediaIndex],
    *,
    verify_preview: bool,
    preview_dir: Path,
    attempt: int,
) -> tuple[list[Finding], PreviewResult | None]:
    findings = check_edit(intent, before, after, indexes)
    if not verify_preview:
        return findings, None
    path = preview_dir / f"preview_{attempt}.mp4"
    try:
        preview = render_preview(after, path)
        findings += preview_findings(after, str(path), preview=preview)
    # a broken preview must never lose the first result
    except Exception as exc:  # noqa: BLE001
        findings.append(
            Finding(
                severity="warn",
                code="preview_render_failed",
                message=f"preview could not be checked: {str(exc)[:180]}",
            )
        )
        preview = None
    return findings, preview


def _should_repair(findings: list[Finding]) -> bool:
    if any(f.severity == "error" for f in findings):
        return True
    return any(f.code in PREVIEW_FINDING_CODES for f in findings)


def _has_over_removal(findings: list[Finding]) -> bool:
    return any(f.severity == "error" and f.code == "over_removal" for f in findings)


def _replay_applied(
    edl: Edl,
    steps: list[Step],
    skip_ids: set[int],
    indexes: dict[str, MediaIndex] | None = None,
    *,
    intent: str = "",
) -> tuple[Edl, list[Step]]:
    """Rebuild the timeline by re-running non-skipped applied tools on the current timeline.

    Re-running (instead of replaying stored patches) recomputes timeline-dependent
    ops such as set_aspect's SetClipCrops for the current clip count. A step whose
    re-run fails is returned with status 'rejected' and the reason in `error`.
    """
    current = edl
    new_steps: list[Step] = []
    for i, step in enumerate(steps):
        if i in skip_ids or step.status != "applied":
            new_steps.append(step)
            continue
        ctx = ToolContext(edl=current, indexes=indexes or {}, intent=intent)
        try:
            patch = run_tool(step.tool, step.params, ctx)
            if patch.ops:
                current = apply_patch(current, patch)
        except (ToolError, PatchError, ValidationError) as exc:
            new_steps.append(
                step.model_copy(
                    update={"status": "rejected", "error": str(exc), "ops": 0, "patch": None}
                )
            )
            continue
        new_steps.append(
            step.model_copy(
                update={
                    "status": "applied" if patch.ops else "no_change",
                    "note": patch.note,
                    "ops": len(patch.ops),
                    "patch": patch,
                }
            )
        )
    return current, new_steps


def _step_removal_ratio(edl: Edl, step: Step, fallback: float) -> float:
    if edl.duration_s <= 0 or step.patch is None:
        return fallback
    try:
        after_d = apply_patch(edl, step.patch).duration_s
    except PatchError:
        return fallback
    return max(0.0, 1.0 - after_d / edl.duration_s)


def _skip_over_removing_cuts(
    intent: str,
    edl: Edl,
    current: Edl,
    steps: list[Step],
    findings: list[Finding],
    indexes: dict[str, MediaIndex],
) -> tuple[Edl, list[Step], list[Finding], list[str]]:
    """Drop cut steps causing unresolved over_removal; return kept timeline + warnings."""
    if _TRIM_INTENT.search(intent) or not _has_over_removal(findings):
        return current, steps, findings, []
    overall_removed = (
        max(0.0, 1.0 - current.duration_s / edl.duration_s) if edl.duration_s > 0 else 0.0
    )
    ratios = {
        i: _step_removal_ratio(edl, s, overall_removed)
        for i, s in enumerate(steps)
        if s.status == "applied"
        and s.patch is not None
        and any(isinstance(op, DeleteRange) for op in s.patch.ops)
    }
    if not ratios:
        return current, steps, findings, []

    skipped_ids: set[int] = set()
    cand, cand_steps, cand_findings = current, steps, findings
    for idx in sorted(ratios, key=lambda i: ratios[i], reverse=True):
        skipped_ids.add(idx)
        cand, cand_steps = _replay_applied(
            edl, steps, skipped_ids, indexes, intent=intent
        )
        cand_findings = check_edit(intent, edl, cand, indexes)
        if not _has_over_removal(cand_findings):
            break

    warnings: list[str] = []
    new_steps: list[Step] = []
    for i, s in enumerate(cand_steps):
        if i in skipped_ids:
            orig = steps[i]
            body = (
                f"skipped '{orig.tool}': it would remove {ratios[i]:.0%} of the video "
                "(mostly non-speech). Re-run with --allow-large-cut to apply."
            )
            warnings.append(body)
            s = orig.model_copy(update={"status": "skipped", "error": body})
        new_steps.append(s)
    return cand, new_steps, cand_findings, warnings


def _no_speech_caption_warnings(
    intent: str, plan_calls: list, steps: list[Step], indexes: dict[str, MediaIndex], after: Edl
) -> list[str]:
    if after.captions or any(i.words for i in indexes.values()):
        return []
    asked = (
        bool(_CAPTION_INTENT.search(intent))
        or any(getattr(c, "name", None) == "add_captions" for c in plan_calls)
        or any(s.tool == "add_captions" for s in steps)
    )
    return ["no speech found; captions not added"] if asked else []


def run_agent(
    intent: str,
    edl: Edl,
    indexes: dict[str, MediaIndex],
    planner: Planner,
    *,
    max_repairs: int = 1,
    verify_preview: bool = False,
    preview_dir: str | Path | None = None,
    allow_large_cut: bool = False,
) -> AgentResult:
    plan = planner.plan(intent, edl, indexes)
    if not plan.calls:
        return AgentResult(
            edl=edl,
            steps=[],
            clarification=plan.clarification
            or (
                "I could not map that to an edit. Try something like: cut the "
                "silences, remove filler words, add captions, or make it vertical."
            ),
            planner=plan.source,
            warnings=_no_speech_caption_warnings(intent, plan.calls, [], indexes, edl),
        )

    tmp: tempfile.TemporaryDirectory[str] | None = None
    if verify_preview and preview_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="editor-preview-")
        preview_dir = Path(tmp.name)
    preview_path = Path(preview_dir) if preview_dir is not None else Path(".")

    try:
        current, steps = _execute(plan, edl, indexes, intent=intent)
        findings, preview = _checks(
            intent, edl, current, indexes,
            verify_preview=verify_preview, preview_dir=preview_path, attempt=0,
        )
        repaired = False

        for _ in range(max_repairs):
            if not _should_repair(findings):
                break
            try:
                retry = planner.plan(f"{intent}\n\n{feedback(findings)}", edl, indexes)
            # a failing planner must not lose the first result
            except Exception:  # noqa: BLE001
                break
            if not retry.calls:
                break
            cand, cand_steps = _execute(retry, edl, indexes, intent=intent)
            cand_findings, cand_preview = _checks(
                intent, edl, cand, indexes,
                verify_preview=verify_preview, preview_dir=preview_path, attempt=1,
            )
            if score(cand_findings) < score(findings):
                current, steps, findings, repaired = cand, cand_steps, cand_findings, True
                preview, plan = cand_preview, retry
            else:
                break

        warnings: list[str] = []
        if not allow_large_cut:
            current, steps, findings, cut_warnings = _skip_over_removing_cuts(
                intent, edl, current, steps, findings, indexes
            )
            if cut_warnings:
                warnings.extend(cut_warnings)
                preview = None
        warnings.extend(_no_speech_caption_warnings(intent, plan.calls, steps, indexes, current))

        return AgentResult(
            edl=current,
            steps=steps,
            clarification=plan.clarification,
            planner=plan.source,
            findings=findings,
            repaired=repaired,
            preview=preview,
            warnings=warnings,
        )
    finally:
        if tmp is not None:
            tmp.cleanup()


def _execute(
    plan: Plan, edl: Edl, indexes: dict[str, MediaIndex], *, intent: str = ""
) -> tuple[Edl, list[Step]]:
    current = edl
    steps: list[Step] = []
    for call in plan.calls:
        ctx = ToolContext(edl=current, indexes=indexes, intent=intent)
        try:
            patch = run_tool(call.name, call.params, ctx)
        except (ToolError, PatchError) as exc:
            steps.append(
                Step(tool=call.name, params=call.params, status="rejected", error=str(exc))
            )
            continue
        except ValidationError as exc:
            steps.append(
                Step(
                    tool=call.name,
                    params=call.params,
                    status="rejected",
                    error=str(PatchError.from_validation(exc)),
                )
            )
            continue

        if not patch.ops:
            steps.append(
                Step(tool=call.name, params=call.params, status="no_change", note=patch.note)
            )
            continue

        try:
            current = apply_patch(current, patch)
        except PatchError as exc:
            steps.append(
                Step(
                    tool=call.name,
                    params=call.params,
                    status="rejected",
                    ops=len(patch.ops),
                    error=str(exc),
                )
            )
            continue

        steps.append(
            Step(
                tool=call.name,
                params=call.params,
                status="applied",
                note=patch.note,
                ops=len(patch.ops),
                patch=patch,
            )
        )

    return current, steps
