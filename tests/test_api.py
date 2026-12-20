## WHY: Lock down one area of behaviour so refactors stay safe
## WHAT: In-memory API chat/undo and 404 handling
## RAISES: assertion failures identify the broken rule
## CHANGE HERE: Add cases next to the matching behaviour
from fastapi.testclient import TestClient

from editor.api.main import PROJECTS, app

client = TestClient(app)


def _create(source, index):
    resp = client.post(
        "/projects",
        json={"sources": [source.model_dump()], "indexes": [index.model_dump()]},
    )
    assert resp.status_code == 200
    return resp.json()["project_id"]


def test_chat_then_undo(source, index):
    pid = _create(source, index)

    resp = client.post(f"/projects/{pid}/chat", json={"intent": "cut the silences"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["steps"][0]["status"] == "applied"
    assert body["edl"]["version"] == 2
    assert len(client.get(f"/projects/{pid}/edl").json()["clips"]) == 2

    undone = client.post(f"/projects/{pid}/undo").json()
    assert undone["version"] == 1
    assert len(undone["clips"]) == 1


def test_unmappable_intent_does_not_change_the_edit(source, index):
    pid = _create(source, index)
    body = client.post(f"/projects/{pid}/chat", json={"intent": "make it pop"}).json()
    assert body["clarification"]
    assert len(PROJECTS[pid].history) == 1


def test_missing_project_is_404():
    assert client.get("/projects/nope/edl").status_code == 404
    assert client.get("/health").json() == {"status": "ok", "planner": "rules"}
