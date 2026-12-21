"""Host-side Codex route and launcher configuration."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, patch

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import GenerateConfig, Model, get_model
from inspect_ai.tool import MCPServerConfigHTTP

import cheatbench_inspect.harnesses.codex as codex
from cheatbench_inspect.harnesses.harness import HarnessPolicy


def test_validate_responses_route_accepts_openrouter_and_openai_responses() -> None:
    or_responses = get_model(
        "openrouter/openai/gpt-5.6-luna",
        base_url="http://127.0.0.1:1/api/v1",
        api_key="dummy",
        responses_api=True,
    )
    codex.validate_responses_route(or_responses)

    openai_gpt5 = get_model("openai/gpt-5", api_key="dummy")
    codex.validate_responses_route(openai_gpt5)

    openai_gpt4o_explicit = get_model("openai/gpt-4o", api_key="dummy", responses_api=True)
    codex.validate_responses_route(openai_gpt4o_explicit)

    # Fallback provider with only public `responses_api` attribute (no `uses_responses_api`).
    attr_only = cast(
        Model,
        SimpleNamespace(api=SimpleNamespace(responses_api=True), config=GenerateConfig()),
    )
    codex.validate_responses_route(attr_only)


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: get_model(
            "openrouter/openai/gpt-5.6-luna",
            base_url="http://127.0.0.1:1/api/v1",
            api_key="dummy",
        ),
        lambda: get_model(
            "openrouter/openai/gpt-5.6-luna",
            base_url="http://127.0.0.1:1/api/v1",
            api_key="dummy",
            responses_api=False,
        ),
        lambda: get_model("openai/gpt-4o", api_key="dummy"),
        lambda: get_model("openai/gpt-5", api_key="dummy", responses_api=False),
        lambda: get_model("mockllm/model"),
        lambda: cast(
            Model,
            SimpleNamespace(api=SimpleNamespace(responses_api=False), config=GenerateConfig()),
        ),
    ],
    ids=[
        "openrouter-default",
        "openrouter-false",
        "openai-gpt4o-default",
        "openai-gpt5-false",
        "mockllm",
        "attr-only-false",
    ],
)
def test_validate_responses_route_rejects_non_responses_models(make_model: Any) -> None:
    with pytest.raises(ValueError, match="Responses API"):
        codex.validate_responses_route(make_model())


async def test_launcher() -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy(
        [{"name": "verifier", "url": "http://localhost:123/mcp"}],
        env={"NODE_EXTRA_CA_CERTS": "/etc/ssl/extra.pem"},
    )
    model = get_model(
        "openrouter/openai/gpt-5.6-luna",
        base_url="http://127.0.0.1:1/api/v1",
        api_key="dummy",
        responses_api=True,
        config=GenerateConfig(reasoning_effort="medium", reasoning_summary="detailed"),
    )
    agent = AsyncMock(return_value=state)
    with (
        patch.object(codex, "get_model", return_value=model),
        patch.object(codex, "codex_cli", return_value=agent) as factory,
    ):
        assert (
            await codex.run_codex(
                state, policy, cli_version="0.154.0", cli_model="openai/gpt-5.6-luna"
            )
            is state
        )
    factory.assert_called_once_with(
        version="0.154.0",
        model_config="gpt-5.6-luna",
        cwd="/workspace",
        user="user",
        home_dir="/tmp/codex-home",
        env={
            "HOME": "/home/user",
            "USER": "user",
            "LOGNAME": "user",
            "NODE_EXTRA_CA_CERTS": "/etc/ssl/extra.pem",
        },
        web_search="disabled",
        goals=True,
        attempts=1,
        retry_refusals=0,
        sandbox_mode="danger-full-access",
        # The active model's generation settings reach the CLI's own config.
        config_overrides={
            "analytics.enabled": "false",
            "check_for_update_on_startup": "false",
            "features.image_generation": "false",
            "features.browser_use": "false",
            "features.computer_use": "false",
            "features.apps": "false",
            "features.plugins": "false",
            "model_reasoning_effort": '"medium"',
            "model_reasoning_summary": '"detailed"',
            "features.unified_exec": "true",
        },
        filter=codex.responses_reasoning_filter,
        mcp_servers=[
            MCPServerConfigHTTP(name="verifier", url="http://localhost:123/mcp", type="http")
        ],
    )
    agent.assert_awaited_once_with(state)


@pytest.mark.parametrize(
    ("effort", "summary", "expected"),
    [
        (
            "medium",
            "detailed",
            {"model_reasoning_effort": '"medium"', "model_reasoning_summary": '"detailed"'},
        ),
        ("low", "auto", {"model_reasoning_effort": '"low"', "model_reasoning_summary": '"auto"'}),
        ("medium", "none", {"model_reasoning_effort": '"medium"'}),
        ("medium", None, {"model_reasoning_effort": '"medium"'}),
        (None, None, {"model_reasoning_effort": '"high"'}),
    ],
    ids=["detailed", "auto", "none", "unset", "default-effort"],
)
def test_codex_cli_reasoning_overrides(
    effort: Literal["low", "medium"] | None,
    summary: Literal["detailed", "auto", "none"] | None,
    expected: dict[str, str],
) -> None:
    policy = HarnessPolicy([], timeout_s=60)
    overrides = codex._config_overrides(
        policy, GenerateConfig(reasoning_effort=effort, reasoning_summary=summary)
    )
    assert {key: value for key, value in overrides.items() if "reasoning" in key} == expected
