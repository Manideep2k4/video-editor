## WHY: Validate tool names and params before any patch is applied
## WHAT: Holds the @tool decorator, ToolSpec, run_tool and tool_schemas
## RAISES: ToolError for unknown tools or bad params; PatchError for bad patch ops built by tools
## CHANGE HERE: Registration and parameter validation only
"""Tool registry. Every tool is deterministic, typed, and returns a Patch.

Tools never run ffmpeg and never write video. The registry also produces JSON
schemas, ready to hand to an LLM's function-calling interface.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from ..edl import Edl, Patch, PatchError
from ..index import MediaIndex


class ToolError(Exception):
    pass


@dataclass
class ToolContext:
    edl: Edl
    indexes: dict[str, MediaIndex]
    intent: str = ""  # user request, for opt-in query-conditioned visual scoring


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Patch]


_REGISTRY: dict[str, ToolSpec] = {}


def tool(name: str, description: str, params_model: type[BaseModel]):
    def deco(fn: Callable[[ToolContext, Any], Patch]):
        _REGISTRY[name] = ToolSpec(name, description, params_model, fn)
        return fn

    return deco


def get_tool(name: str) -> ToolSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ToolError(f"unknown tool '{name}'") from None


def run_tool(name: str, params: dict[str, Any], ctx: ToolContext) -> Patch:
    spec = get_tool(name)
    try:
        parsed = spec.params_model(**params)
    except ValidationError as exc:
        raise ToolError(f"bad params for '{name}': {exc}") from exc
    try:
        return spec.fn(ctx, parsed)
    except ValidationError as exc:
        raise PatchError.from_validation(exc) from exc


def tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "description": s.description,
            "input_schema": s.params_model.model_json_schema(),
        }
        for s in _REGISTRY.values()
    ]
