## WHY: Define the extension point for planning strategies
## WHAT: Holds the Planner interface, Plan/ToolCall types and the keyword planner
## RAISES: no raises directly; implementations may raise planner-specific errors
## CHANGE HERE: The Planner interface or keyword intent mapping
"""Planner interface, the plan type, and the keyword planner.

A planner turns an intent into a Plan: tool calls to run, or a clarification
when it cannot (or should not) act. RuleBasedPlanner is the free, offline
baseline and the fallback when an LLM is unavailable.
"""

from __future__ import annotations

import re

from typing import Any, Protocol

from pydantic import BaseModel, Field

from ..edl import Edl
from ..index import MediaIndex


class ToolCall(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    calls: list[ToolCall] = Field(default_factory=list)
    clarification: str | None = None
    source: str = ""  # which planner produced it, kept for debugging


class Planner(Protocol):
    name: str

    def plan(
        self, intent: str, edl: Edl, indexes: dict[str, MediaIndex]
    ) -> Plan: ...


class RuleBasedPlanner:
    name = "rules"

    def plan(
        self, intent: str, edl: Edl, indexes: dict[str, MediaIndex]
    ) -> Plan:
        text = intent.lower()
        calls: list[ToolCall] = []

        if any(k in text for k in ("best part", "best moment", "highlight")):
            calls.append(ToolCall(name="suggest_reel"))
        if any(k in text for k in ("summar", "main point", "key point")):
            calls.append(ToolCall(name="summarize"))
        if any(k in text for k in ("silence", "dead air", "pause", "tighten")):
            calls.append(ToolCall(name="cut_silence"))
        if ("filler" in text or re.search(r"\b(um+|uh+)\b", text)):
            calls.append(ToolCall(name="remove_fillers"))
        if any(k in text for k in ("caption", "subtitle")):
            calls.append(ToolCall(name="add_captions"))
        if any(k in text for k in ("reel", "vertical", "9:16", "shorts", "tiktok")):
            calls.append(ToolCall(name="set_aspect", params={"aspect": "9:16"}))
        elif any(k in text for k in ("square", "1:1")):
            calls.append(ToolCall(name="set_aspect", params={"aspect": "1:1"}))
        return Plan(calls=calls, source=self.name)