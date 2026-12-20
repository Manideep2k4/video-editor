## WHY: Expose the in-memory prototype API around the agent
## WHAT: FastAPI routes for health, projects, EDL chat and undo
## RAISES: HTTP 404/422 from FastAPI or validation; agent errors become API errors
## CHANGE HERE: Routes and models; replace the store with durable storage later
"""HTTP API. The store is in memory for now; swap it for Postgres.

Run:  uvicorn editor.api.main:app --reload
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..agent import AgentResult, make_planner, run_agent
from ..edl import Edl, Source, new_edl
from ..index import MediaIndex

app = FastAPI(title="editor", version="0.1.0")
# Keyword planner unless EDITOR_LLM_PROVIDER is set (see docs/LLM_PLANNER.md).
planner = make_planner()


@dataclass
class Project:
    indexes: dict[str, MediaIndex]
    history: list[Edl] = field(default_factory=list)  # every accepted version


PROJECTS: dict[str, Project] = {}


class ProjectIn(BaseModel):
    sources: list[Source] = Field(min_length=1)
    indexes: list[MediaIndex] = Field(default_factory=list)


class ChatIn(BaseModel):
    intent: str = Field(min_length=1)


def _get(project_id: str) -> Project:
    project = PROJECTS.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return project


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "planner": planner.name}


@app.post("/projects")
def create_project(body: ProjectIn) -> dict:
    project_id = uuid.uuid4().hex[:12]
    edl = new_edl(body.sources)
    PROJECTS[project_id] = Project(
        indexes={i.source_id: i for i in body.indexes}, history=[edl]
    )
    return {"project_id": project_id, "edl": edl}


@app.get("/projects/{project_id}/edl", response_model=Edl)
def get_edl(project_id: str) -> Edl:
    return _get(project_id).history[-1]


@app.post("/projects/{project_id}/chat", response_model=AgentResult)
def chat(project_id: str, body: ChatIn) -> AgentResult:
    project = _get(project_id)
    result = run_agent(body.intent, project.history[-1], project.indexes, planner)
    if result.edl.version != project.history[-1].version:
        project.history.append(result.edl)
    return result


@app.post("/projects/{project_id}/undo", response_model=Edl)
def undo(project_id: str) -> Edl:
    project = _get(project_id)
    if len(project.history) > 1:
        project.history.pop()
    return project.history[-1]
