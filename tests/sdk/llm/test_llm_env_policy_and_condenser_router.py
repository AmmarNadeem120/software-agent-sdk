"""Tests for env-var LLM policy/auth indirection and RouterLLM condenser unwrapping."""

import pytest
from pydantic import SecretStr

from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.sdk.llm import LLM, RouterLLM
from openhands.sdk.llm.router.state import ModelRouterSelection
from openhands.sdk.settings.model import LLMSummarizingCondenserSettings


def _make_router() -> RouterLLM:
    primary = LLM(
        model="openai/model-a",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("sk-a"),
        api_mode="responses",
    )
    secondary = LLM(
        model="openai/model-b",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("sk-b"),
        api_mode="responses",
    )
    return RouterLLM(
        llms_for_routing={"primary": primary, "secondary": secondary},
        selection=ModelRouterSelection(mode="manual", manual_route_name="secondary"),
    )


def test_build_condenser_unwraps_router_llm() -> None:
    router = _make_router()
    settings = LLMSummarizingCondenserSettings(enabled=True, max_size=120)
    condenser = settings.build_condenser(router)
    assert condenser is not None
    assert not isinstance(condenser.llm, RouterLLM)
    assert condenser.llm.model == "openai/model-b"
    assert condenser.llm.base_url == "https://gateway.example.test/v1"
    assert condenser.llm.usage_id == "condenser"


def test_condenser_model_validate_unwraps_serialized_router_dict() -> None:
    router = _make_router()
    payload = {
        "llm": router.model_dump(mode="json", context={"expose_secrets": True}),
        "max_size": 100,
        "keep_first": 2,
    }
    condenser = LLMSummarizingCondenser.model_validate(payload)
    assert not isinstance(condenser.llm, RouterLLM)
    assert condenser.llm.model == "openai/model-b"
    assert condenser.llm.base_url == "https://gateway.example.test/v1"
    assert condenser.llm.usage_id == "condenser"


def test_llm_env_api_key_indirection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_CUSTOM_GATEWAY_KEY", "resolved-secret-value")
    llm = LLM(
        model="openai/model-a",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("env:TEST_CUSTOM_GATEWAY_KEY"),
    )
    key, headers = llm._get_litellm_auth_values()
    assert key == "resolved-secret-value"
    assert headers == {}
    # Serialized field still stores the env pointer rather than the secret value.
    assert llm.api_key is not None
    assert llm.api_key.get_secret_value() == "env:TEST_CUSTOM_GATEWAY_KEY"


def test_llm_env_api_key_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_MISSING_GATEWAY_KEY", raising=False)
    llm = LLM(
        model="openai/model-a",
        api_key=SecretStr("env:TEST_MISSING_GATEWAY_KEY"),
    )
    with pytest.raises(ValueError, match="TEST_MISSING_GATEWAY_KEY"):
        llm._get_litellm_auth_values()


def test_llm_env_policy_allows_matching_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OH_ALLOWED_BASE_URLS", "https://gateway.example.test/v1/")
    monkeypatch.setenv("OH_ALLOWED_MODELS", "openai/model-a,openai/model-b")
    monkeypatch.setenv("OH_REQUIRED_API_MODE", "responses")
    monkeypatch.setenv("OH_DISALLOW_SUBSCRIPTION_AUTH", "1")
    llm = LLM(
        model="openai/model-a",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("sk-ok"),
        api_mode="responses",
    )
    key, _ = llm._get_litellm_auth_values()
    assert key == "sk-ok"


def test_llm_env_policy_blocks_disallowed_model_or_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OH_ALLOWED_BASE_URLS", "https://gateway.example.test/v1")
    monkeypatch.setenv("OH_ALLOWED_MODELS", "openai/model-a")
    monkeypatch.setenv("OH_REQUIRED_API_MODE", "responses")

    bad_url = LLM(
        model="openai/model-a",
        base_url="https://other.example.test/v1",
        api_key=SecretStr("sk-1"),
        api_mode="responses",
    )
    with pytest.raises(ValueError, match="OH_ALLOWED_BASE_URLS"):
        bad_url._get_litellm_auth_values()

    bad_model = LLM(
        model="openai/unapproved",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("sk-1"),
        api_mode="responses",
    )
    with pytest.raises(ValueError, match="OH_ALLOWED_MODELS"):
        bad_model._get_litellm_auth_values()

    bad_mode = LLM(
        model="openai/model-a",
        base_url="https://gateway.example.test/v1",
        api_key=SecretStr("sk-1"),
        api_mode="chat",
    )
    with pytest.raises(ValueError, match="OH_REQUIRED_API_MODE"):
        bad_mode._get_litellm_auth_values()
