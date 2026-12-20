## WHY: Register built-in tools when the package is imported
## WHAT: Exports ToolContext, ToolError, ToolSpec, get_tool, run_tool and tool_schemas
## RAISES: re-export errors follow the imported modules
## CHANGE HERE: Add a name here when it becomes part of the public tool API
from . import builtin  # noqa: F401  (registers the built-in tools)
from .registry import ToolContext, ToolError, ToolSpec, get_tool, run_tool, tool_schemas

__all__ = [
    "ToolContext",
    "ToolError",
    "ToolSpec",
    "get_tool",
    "run_tool",
    "tool_schemas",
]
