"""Tests for project coordinator rotation and archive-time worktree cleanup."""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
import subprocess
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from openhands.agent_server.api import add_domain_error_handler
from openhands.agent_server.config import Config
from openhands.agent_server.conversation_router import conversation_router
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.dependencies import get_conversation_service
from openhands.agent_server.models import StartConversationRequest
from openhands.agent_server.persistence import ServerStores
from openhands.agent_server.projects_router import projects_router
from openhands.sdk import LLM, Agent
from openhands.sdk.profiles import OpenHandsAgentProfile
from openhands.sdk.tool.spec import Tool
from openhands.sdk.workspace import LocalWorkspace
from tests.agent_server.conftest import install_test_context, update_test_context


pytestmark = pytest.mark.projects_on


@pytest.fixture
def persistence_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "persist"
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(path))
    yield path


@pytest.fixture
def stores(persistence_dir: Path) -> ServerStores:
    s = ServerStores.from_config(Config())
    llm = LLM(model="openai/gpt-4o-mini", api_key=SecretStr("sk-test"))
    s.llm_profiles.save("default-test", llm, include_secrets=True)
    profile = OpenHandsAgentProfile(
        id=uuid4(),
        name="project-coordinator",
        llm_profile_ref="default-test",
        tools=[Tool(name="terminal")],
    )
    s.agent_profiles.save(profile)
    return s


@pytest.fixture
async def service(tmp_path: Path, stores: ServerStores) -> AsyncIterator[ConversationService]:
    async with ConversationService(
        conversations_dir=tmp_path / "conversations",
        conversation_worktree_root=tmp_path / "worktrees",
        stores=stores,
    ) as svc:
        yield svc


@pytest.fixture
async def client(
    service: ConversationService, stores: ServerStores
) -> AsyncIterator[httpx.AsyncClient]:
    app = FastAPI()
    add_domain_error_handler(app)
    install_test_context(
        app,
        Config(static_files_path=None, session_api_keys=[], secret_key=None),
        conversation_service=service,
    )
    update_test_context(app, stores=stores)
    app.include_router(projects_router, prefix="/api")
    app.include_router(conversation_router, prefix="/api")
    app.dependency_overrides[get_conversation_service] = lambda: service
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_rotate_project_coordinator_swaps_pointer_and_archives_old(
    client: httpx.AsyncClient,
    service: ConversationService,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    create_resp = await client.post(
        "/api/projects",
        json={
            "name": "Demo Swarm",
            "description": "Test project",
            "coordinator": {
                "working_dir": str(workspace),
                "title": "Supervisor v1",
            },
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    project_id = created["id"]
    old_coord_id = created["coordinator_conversation_id"]
    assert old_coord_id is not None

    rot_resp = await client.post(
        f"/api/projects/{project_id}/rotate-coordinator",
        json={
            "title": "Supervisor v2",
            "initial_note": "Read ledger.json first.",
            "run_initial_note": False,
            "archive_previous": True,
            "max_iterations": 80,
        },
    )
    assert rot_resp.status_code == 200, rot_resp.text
    body = rot_resp.json()
    new_coord_id = body["coordinator_conversation_id"]
    assert new_coord_id != old_coord_id
    assert body["previous_coordinator_conversation_id"] == old_coord_id
    assert body["archived_previous"] is True
    assert body["project"]["coordinator_conversation_id"] == new_coord_id

    # Verify new coordinator holds project tag, coordinator tools, and seeded note.
    new_info = await service.get_conversation(UUID(new_coord_id))
    assert new_info is not None
    assert new_info.title == "Supervisor v2"
    assert new_info.tags.get("project") == project_id.replace("-", "")
    assert new_info.max_iterations == 80
    ev_svc = await service.get_event_service(UUID(new_coord_id))
    assert ev_svc is not None
    tool_names = {t.name for t in ev_svc.get_conversation().agent.tools}
    assert "start_child_conversation" in tool_names

    # Verify old coordinator is archived.
    assert await service.is_conversation_archived(UUID(old_coord_id)) is True


async def test_archive_cleanup_worktree_removes_dedicated_checkout(
    client: httpx.AsyncClient,
    service: ConversationService,
    tmp_path: Path,
) -> None:
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    agent = Agent(llm=LLM(model="openai/gpt-4o-mini", api_key=SecretStr("sk-test")))
    info, _ = await service.start_conversation(
        StartConversationRequest(
            agent=agent,
            workspace=LocalWorkspace(working_dir=str(repo)),
            worktree=True,
        )
    )
    wt_path = Path(info.workspace.working_dir)
    assert wt_path.exists()
    assert wt_path != repo

    resp = await client.post(
        f"/api/conversations/{info.id}/archive",
        params={"cleanup_worktree": "true"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["archived_at"] is not None
    assert not wt_path.exists()
