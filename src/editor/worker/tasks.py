## WHY: Sketch future background jobs without adding runtime dependencies by default
## WHAT: Contains index_source and render_project Celery task stubs
## RAISES: NotImplementedError from render_project; not covered by tests
## CHANGE HERE: Implement only after API storage and queues exist
"""Celery task stubs. Not wired to the API yet and not covered by tests.

Install the extra first:  pip install -e ".[workers]"
Run a worker:             celery -A editor.worker.tasks worker -l info

Plan: the API enqueues these, workers write results to Postgres and object
storage, and progress is pushed to the browser over SSE.
"""

from __future__ import annotations

import os

from celery import Celery

app = Celery(
    "editor",
    broker=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    backend=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
)


@app.task(name="editor.index_source")
def index_source(source_id: str, path: str) -> dict:
    from ..index import build_index

    return build_index(source_id, path).model_dump()


@app.task(name="editor.render_project")
def render_project(project_id: str, version: int) -> str:
    # TODO: load the EDL version, build the command with render.build_command,
    # run ffmpeg on a worker, upload the file, return its URL.
    raise NotImplementedError
