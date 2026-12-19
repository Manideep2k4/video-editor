"""Smoke-test the planner from the command line, with no video needed.

    python -m editor.agent "cut the dead air and make it a reel"
    python -m editor.agent "add captions" --verbose        # shows the raw model reply
    python -m editor.agent "tighten it" --index v1.index.json

Uses the planner chosen by the EDITOR_LLM_* environment variables (see
docs/LLM_PLANNER.md). Without them it uses the keyword planner.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..edl import Source, new_edl
from ..index import MediaIndex
from ..index.schema import Filler, Span, Word
from ..llm import ConfigError
from .factory import make_planner
from .loop import run_agent


def _demo_index() -> MediaIndex:
    words = [
        Word(w="So", s=1.0, e=1.2),
        Word(w="um", s=1.3, e=1.5),
        Word(w="today", s=1.6, e=2.0),
        Word(w="we", s=2.1, e=2.2),
        Word(w="build", s=2.3, e=2.7),
        Word(w="this", s=8.0, e=8.3),
        Word(w="works", s=8.4, e=8.8),
    ]
    return MediaIndex(
        source_id="v1",
        duration_s=20.0,
        words=words,
        silences=[Span(s=3.0, e=7.5), Span(s=10.0, e=10.3)],
        fillers=[Filler(s=1.3, e=1.5, type="um")],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m editor.agent", description=__doc__)
    parser.add_argument("intent")
    parser.add_argument("--index", help="a MediaIndex JSON file (default: a built-in demo)")
    parser.add_argument("--verbose", action="store_true", help="log raw model replies")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    index = (
        MediaIndex(**json.loads(Path(args.index).read_text())) if args.index else _demo_index()
    )
    edl = new_edl([Source(id=index.source_id, path="demo.mp4", duration_s=index.duration_s)])

    try:
        planner = make_planner()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    result = run_agent(args.intent, edl, {index.source_id: index}, planner)

    print(f"planner:       {result.planner or planner.name}")
    if result.clarification:
        print(f"clarification: {result.clarification}")
    for step in result.steps:
        detail = step.error or step.note
        print(f"step:          {step.tool} {json.dumps(step.params)} -> {step.status} ({detail})")
    print(
        f"timeline:      {edl.duration_s:.1f}s -> {result.edl.duration_s:.1f}s, "
        f"{len(result.edl.clips)} clips, {len(result.edl.captions)} captions, "
        f"aspect {result.edl.output.aspect}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
