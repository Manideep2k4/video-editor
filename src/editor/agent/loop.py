"""The agent loop: plan, run tools, validate each patch, then verify the result.

After the tools run, verify.check_edit compares the edit with the request. If it finds
an error (captions missing, most of the video gone, wrong aspect) the planner is asked
once more, with the problems in its prompt. The new attempt replaces the first only if
it has fewer errors, so the loop can never make things worse.

TODO: have a VLM look at frames of the result, and ask a clarifying question when the
intent is ambiguous.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from ..edl import Edl, PatchError, apply_patch
from ..index import MediaIndex
from ..tools import ToolContext, ToolError, run_tool
from .planner import Plan, Planner
from .verify import Finding, check_edit, feedback, score


class Step(BaseModel):
    tool: str
    params: dict
    status: Literal["applied", "no_change", "rejected"]
    note: str = ""
    ops: int = 0
    error: str = ""


class AgentResult(BaseModel):
    edl: Edl
    steps: list[Step]
    clarification: str | None = None
    planner: str = ""  # which planner produced the plan, for debugging
    findings: list[Finding] = []  # what verification found in the final edit
    repaired: bool = False  # True when a second attempt replaced the first


def run_agent(
    intent: str,
    edl: Edl,
    indexes: dict[str, MediaIndex],
    planner: Planner,
    *,
    max_repairs: int = 1,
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

    current, steps = _execute(plan, edl, indexes)
    findings = check_edit(intent, edl, current, indexes)
    repaired = False

    for _ in range(max_repairs):
        if not any(f.severity == "error" for f in findings):
            break
        try:
            retry = planner.plan(f"{intent}\n\n{feedback(findings)}", edl, indexes)
        except Exception:  # a failing planner must not lose the first result
            break
        if not retry.calls:
            break
        cand, cand_steps = _execute(retry, edl, indexes)
        cand_findings = check_edit(intent, edl, cand, indexes)
        if score(cand_findings) < score(findings):
            current, steps, findings, repaired = cand, cand_steps, cand_findings, True
            plan = retry
        else:
            break

    return AgentResult(
        edl=current,
        steps=steps,
        clarification=plan.clarification,
        planner=plan.source,
        findings=findings,
        repaired=repaired,
    )


def _execute(plan: Plan, edl: Edl, indexes: dict[str, MediaIndex]) -> tuple[Edl, list[Step]]:
    current = edl
    steps: list[Step] = []
    for call in plan.calls:
        ctx = ToolContext(edl=current, indexes=indexes)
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
            )
        )

    return current, steps