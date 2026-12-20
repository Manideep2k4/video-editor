## WHY: Use one JSON-reply parser for planner and highlight calls
## WHAT: Strips fences, then parses the whole reply or its first {...} block
## RAISES: ValueError/JSONDecodeError when no object can be parsed
## CHANGE HERE: Extraction rules shared by all model replies
"""Shared parsing of one JSON value from a chat model reply."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(
    text: str,
    *,
    require_braces: bool = False,
    empty_error: str = "no JSON object in the reply",
) -> Any:
    """Parse the whole reply, then fall back to its first ``{...}`` block.

    ``require_braces=True`` keeps callers that only accept an object from
    treating a bare JSON list as a reply with no object at all.
    """
    cleaned = _FENCE.sub("", text.strip()).strip()
    if not require_braces:
        try:
            return json.loads(cleaned)
        except ValueError:
            pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(empty_error)
    return json.loads(cleaned[start : end + 1])
