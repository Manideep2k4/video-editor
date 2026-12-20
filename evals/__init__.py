## WHY: Keep the offline eval harness separate from app code
## WHAT: Exports no names; package marker only
## RAISES: no raises
## CHANGE HERE: Add shared harness markers/constants here only
"""Offline evaluation harness for the agentic editor.

No network, no paid APIs, no VLM: fixtures are generated with ffmpeg and the
default planner is RuleBasedPlanner.
"""
