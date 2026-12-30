## WHY: Keep provider selection in one place
## WHAT: Builds the configured LLM planner or the offline keyword planner
## RAISES: ConfigError for an unknown provider or missing key
## CHANGE HERE: Provider-to-planner selection logic
"""Pick the planner from the environment.

No EDITOR_LLM_PROVIDER set: keyword planner only (free, offline).
Provider set: LLM planner with the keyword planner as fallback.
A bad configuration raises ConfigError at startup instead of failing later.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..llm import client_from_env
from ..llm.dotenv import load_dotenv
from .llm_planner import FallbackPlanner, LLMPlanner
from .planner import Planner, RuleBasedPlanner


def make_planner(env: Mapping[str, str] | None = None) -> Planner:
    if env is None:
        load_dotenv()
    client = client_from_env(env)
    if client is None:
        return RuleBasedPlanner()
    return FallbackPlanner(LLMPlanner(client), RuleBasedPlanner())
