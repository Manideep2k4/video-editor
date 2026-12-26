## WHY: Keep one deterministic plan/run/verify/repair path for every caller
## WHAT: run_agent applies tool patches, validates each version and verifies before render
## RAISES: ToolError or PatchError from tools/patches; findings are reported, not raised
## CHANGE HERE: Step order, retry policy and AgentResult shape
"""The agent loop: plan, run tools, validate each patch, then verify the result.

After the tools run, verify.check_edit compares the edit with the request. With
verify_preview=True it also renders a cheap proxy and checks it for freezes, black
frames, missing audio and caption range. The planner is asked once more when either
check finds a problem; the retry replaces the first result only if its
(error, warning) score is strictly lower, so the loop can never make things worse.

TODO: have a VLM look at frames of the result, and ask a clarifying question when the
intent is ambiguous.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..edl import Edl, Patch, PatchError, apply_patch
from ..index import MediaIndex
from ..preview import PreviewResult, render_preview
from ..tools import ToolContext, ToolError, run_tool
from .planner import Plan, Planner
from .verify import (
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
    status: Literal["applied", "no_change", "rejected"]
    note: str = ""
    ops: int = 0
    error: str = ""
    patch: "Patch | None" = None  # kept so the user can inspect or re-apply individual steps


class AgentResult(BaseModel):
    edl: Edl
    steps: list[Step]
    clarification: str | None = None
    planner: str = ""  # which planner produced the plan, for debugging
    findings: list[Finding] = []  # what verification found in the final edit
    repaired: bool = False  # True when a second attempt replaced the first
    preview: PreviewResult | None = None  # metadata from the cheap proxy render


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
    except Exception as exc:  # a broken preview must never lose the first result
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


def run_agent(
    intent: str,
    edl: Edl,
    indexes: dict[str, MediaIndex],
    planner: Planner,
    *,
    max_repairs: int = 1,
    verify_preview: bool = False,
    preview_dir: str | Path | None = None,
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
            except Exception:  # a failing planner must not lose the first result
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

        return AgentResult(
            edl=current,
            steps=steps,
            clarification=plan.clarification,
            planner=plan.source,
            findings=findings,
            repaired=repaired,
            preview=preview,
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
        except ToolError as exc:
            steps.append(
                Step(tool=call.name, params=call.params, status="rejected", error=str(exc))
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