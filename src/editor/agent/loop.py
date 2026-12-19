"""The agent loop: plan, run tools, validate each patch, keep what passes.

TODO (in order): feed rejected-patch errors back to an LLM planner for one retry,
render a preview and have a VLM verify it against the intent, and ask a
clarifying question when the intent is ambiguous.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from ..edl import Edl, PatchError, apply_patch
from ..index import MediaIndex
from ..tools import ToolContext, ToolError, run_tool
from .planner import Planner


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


def run_agent(
    intent: str,
    edl: Edl,
    indexes: dict[str, MediaIndex],
    planner: Planner,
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

    return AgentResult(
        edl=current, steps=steps, clarification=plan.clarification, planner=plan.source
    )
