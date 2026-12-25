"""Tests for 2-tier nested project workers, parent-scoped wake-ups, and per-child max_iterations."""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import SecretStr

from openhands.agent_server.config import Config
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.persistence import PersistedProjects, ProjectItem, ServerStores
from openhands.agent_server.project_wake import notify_coordinator
from openhands.sdk import LLM
from openhands.sdk.conversation.request import StartChildConversationRequest
from openhands.sdk.conversation.types import SUBCOORDINATOR_TAG_KEY, conversation_sender
from openhands.sdk.errors import Conflict
from openhands.sdk.profiles import OpenHandsAgentProfile
import openhands.tools.child_conversation  # noqa: F401
import openhands.tools.conversation_mentions  # noqa: F401
import openhands.tools.project  # noqa: F401
from openhands.sdk.tool.spec import Tool


pytestmark = pytest.mark.projects_on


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


async def test_two_tier_subcoordinator_spawns_leaf_with_custom_iterations_and_parent_wakeup(
    service: ConversationService,
    stores: ServerStores,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    project = ProjectItem(id=uuid4(), name="Two-Tier Swarm", description="")
    stores.projects.save(PersistedProjects(projects=[project]))

    coord = await service.projects.start_coordinator(
        project.id.hex,
        str(workspace),
        title="Root Supervisor",
        options={"max_iterations": 60},
    )
    stores.projects.save(
        PersistedProjects(
            projects=[project.model_copy(update={"coordinator_conversation_id": coord.id})]
        )
    )

    lead_resp = await service.start_child_conversation(
        coord.id,
        StartChildConversationRequest(
            task="Coordinate subsystem work",
            title="SW Delivery Lead",
            isolation="shared",
            max_iterations=90,
            allow_subworkers=True,
        ),
    )
    assert lead_resp is not None
    lead_info = await service.get_conversation(lead_resp.conversation_id)
    assert lead_info is not None
    assert lead_info.max_iterations == 90
    assert lead_info.tags.get(SUBCOORDINATOR_TAG_KEY) == "true"
    lead_svc = await service.get_event_service(lead_resp.conversation_id)
    assert lead_svc is not None
    lead_tools = {t.name for t in lead_svc.get_conversation().agent.tools}
    assert "start_child_conversation" in lead_tools
    assert "resolve_conversation" in lead_tools

    with pytest.raises(Conflict, match="Delegation depth limit"):
        await service.start_child_conversation(
            lead_resp.conversation_id,
            StartChildConversationRequest(
                task="Nested lead should be refused",
                isolation="shared",
                allow_subworkers=True,
            ),
        )

    leaf_resp = await service.start_child_conversation(
        lead_resp.conversation_id,
        StartChildConversationRequest(
            task="Implement module A",
            title="dev-module-a",
            isolation="shared",
            max_iterations=120,
        ),
    )
    assert leaf_resp is not None
    assert leaf_resp.parent_conversation_id == lead_resp.conversation_id
    leaf_info = await service.get_conversation(leaf_resp.conversation_id)
    assert leaf_info is not None
    assert leaf_info.max_iterations == 120
    assert SUBCOORDINATOR_TAG_KEY not in leaf_info.tags

    with pytest.raises(Conflict):
        await service.start_child_conversation(
            leaf_resp.conversation_id,
            StartChildConversationRequest(task="Depth 3 blocked", isolation="shared"),
        )

    coord_svc = await service.get_event_service(coord.id)
    assert coord_svc is not None
    coord_send = AsyncMock()
    lead_send = AsyncMock()
    coord_svc.send_message = coord_send  # type: ignore[method-assign]
    lead_svc.send_message = lead_send  # type: ignore[method-assign]

    delivered = await notify_coordinator(
        service,
        leaf_resp.conversation_id,
        project.id.hex,
        "finished",
        "Module A implemented and tested.",
        conversation_sender(lead_resp.conversation_id),
    )
    assert delivered is True
    lead_send.assert_awaited_once()
    coord_send.assert_not_awaited()
