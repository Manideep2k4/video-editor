"""Planners turn an intent into tool calls.

RuleBasedPlanner is a keyword stand-in so the whole loop runs end to end with no
LLM. The real planner (LLMPlanner, not written yet) will use the same interface:
send the intent, an index summary and tool_schemas() to a hosted model with
structured outputs, and return validated ToolCalls.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from ..edl import Edl
from ..index import MediaIndex


class ToolCall(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Planner(Protocol):
    def plan(
        self, intent: str, edl: Edl, indexes: dict[str, MediaIndex]
    ) -> list[ToolCall]: ...


class RuleBasedPlanner:
    def plan(
        self, intent: str, edl: Edl, indexes: dict[str, MediaIndex]
    ) -> list[ToolCall]:
        text = intent.lower()
        calls: list[ToolCall] = []

        if any(k in text for k in ("silence", "dead air", "pause", "tighten")):
            calls.append(ToolCall(name="cut_silence"))
        if any(k in text for k in ("filler", " um", "umm", "uh ")):
            calls.append(ToolCall(name="remove_fillers"))
        if any(k in text for k in ("caption", "subtitle")):
            calls.append(ToolCall(name="add_captions"))
        if any(k in text for k in ("reel", "vertical", "9:16", "shorts", "tiktok")):
            calls.append(ToolCall(name="set_aspect", params={"aspect": "9:16"}))
        elif any(k in text for k in ("square", "1:1")):
            calls.append(ToolCall(name="set_aspect", params={"aspect": "1:1"}))
        return calls
