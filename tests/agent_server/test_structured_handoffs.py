"""Tests for schema-validated structured handoff receipts on child conversations."""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

import openhands.tools.child_conversation  # noqa: F401
import openhands.tools.conversation_mentions  # noqa: F401
import openhands.tools.project  # noqa: F401
from openhands.agent_server.api import add_domain_error_handler
from openhands.agent_server.config import Config
from openhands.agent_server.conversation_router import conversation_router
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.dependencies import get_conversation_service
from openhands.agent_server.persistence import PersistedProjects, ProjectItem, ServerStores
from openhands.agent_server.project_wake import notify_coordinator
from openhands.agent_server.projects_router import projects_router
from openhands.sdk import LLM
from openhands.sdk.conversation.request import StartChildConversationRequest
from openhands.sdk.conversation.types import conversation_sender
from openhands.sdk.profiles import OpenHandsAgentProfile
from openhands.sdk.tool.spec import Tool
from tests.agent_server.conftest import install_test_context, update_test_context


pytestmark = pytest.mark.projects_on


WORKER_RECEIPT_SCHEMA = {
    "type": "object",
    "required": ["branch", "sha", "tests_passed", "verdict"],
    "properties": {
        "branch": {"type": "string", "minLength": 1},
        "sha": {"type": "string", "minLength": 7},
        "tests_passed": {"type": "integer", "minimum": 0},
        "verdict": {"type": "string", "enum": ["ACCEPT", "REVISE", "BLOCK"]},
    },
    "additionalProperties": False,
}


@pytest.fixture
def persistence_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "persist"
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(path))
    yield path


@pytest.fixture
def stores(persistence_dir: Path) -> ServerStores:
    s = ServerStores.from_config(Config())
    llm = LLM(model="openai/gpt-4o-mini", api_key=SecretStr("sk-test"), num_retries=0)
    s.llm_profiles.save("default-test", llm, include_secrets=True)
    for name in ("project-coordinator", "project-worker"):
        s.agent_profiles.save(
            OpenHandsAgentProfile(
                id=uuid4(),
                name=name,
                llm_profile_ref="default-test",
                tools=[Tool(name="terminal")],
            )
        )
    return s


@pytest.fixture
async def service(
    tmp_path: Path, stores: ServerStores
) -> AsyncIterator[ConversationService]:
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


async def test_handoff_schema_enforced_persisted_and_delivered_on_wakeup(
    client: httpx.AsyncClient,
    service: ConversationService,
    stores: ServerStores,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    project = ProjectItem(id=uuid4(), name="Typed Handoffs", description="")
    stores.projects.save(PersistedProjects(projects=[project]))

    coord = await service.projects.start_coordinator(
        project.id.hex,
        str(workspace),
        title="Coordinator",
    )
    stores.projects.save(
        PersistedProjects(
            projects=[project.model_copy(update={"coordinator_conversation_id": coord.id})]
        )
    )

    worker = await service.start_child_conversation(
        coord.id,
        StartChildConversationRequest(
            task="Implement feature X",
            title="dev-feature-x",
            isolation="shared",
            handoff_schema=WORKER_RECEIPT_SCHEMA,
        ),
    )
    assert worker is not None

    # 1. Missing receipt is rejected with 422.
    missing_resp = await client.post(
        f"/api/projects/{project.id}/conversations/{worker.conversation_id}/resolve",
        json={"by": "agent"},
    )
    assert missing_resp.status_code == 422

    # 2. Schema-violating receipt is rejected with 422.
    bad_resp = await client.post(
        f"/api/projects/{project.id}/conversations/{worker.conversation_id}/resolve",
        json={
            "by": "agent",
            "receipt": {"branch": "feat/x", "sha": "abc1234", "tests_passed": -1, "verdict": "MAYBE"},
        },
    )
    assert bad_resp.status_code == 422

    # 3. Valid receipt is accepted, persisted, and queryable via GET /api/conversations/{id}/handoff.
    valid_receipt = {
        "branch": "feat/x",
        "sha": "1a2b3c4d",
        "tests_passed": 42,
        "verdict": "ACCEPT",
    }
    ok_resp = await client.post(
        f"/api/projects/{project.id}/conversations/{worker.conversation_id}/resolve",
        json={"by": "agent", "receipt": valid_receipt},
    )
    assert ok_resp.status_code == 202, ok_resp.text

    get_resp = await client.get(f"/api/conversations/{worker.conversation_id}/handoff")
    assert get_resp.status_code == 200, get_resp.text
    handoff_body = get_resp.json()
    assert handoff_body["receipt"] == valid_receipt
    assert handoff_body["handoff_schema"] == WORKER_RECEIPT_SCHEMA

    # 4. Coordinator wake-up delivers the compact JSON receipt instead of free-text prose.
    coord_svc = await service.get_event_service(coord.id)
    assert coord_svc is not None
    mock_send = AsyncMock()
    coord_svc.send_message = mock_send  # type: ignore[method-assign]

    delivered = await notify_coordinator(
        service,
        worker.conversation_id,
        project.id.hex,
        "finished",
        "Long verbose markdown prose that should be replaced by the receipt...",
        conversation_sender(coord.id),
    )
    assert delivered is True
    mock_send.assert_awaited_once()
    sent_message = mock_send.await_args.args[0]
    combined = "\n".join(part.text for part in sent_message.content)
    assert "[Structured Handoff Receipt]" in combined
    assert '"sha": "1a2b3c4d"' in combined
    assert "Long verbose markdown prose" not in combined
