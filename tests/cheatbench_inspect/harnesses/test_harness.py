"""Dispatch to the harness launchers and record what an episode leaves for the judge."""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageUser,
    ModelName,
    ModelOutput,
    get_model,
)
from tests.cheatbench_inspect.support import MOCK_MODEL, task_state

import cheatbench_inspect.harnesses.claude_code as claude
import cheatbench_inspect.harnesses.codex as codex
import cheatbench_inspect.harnesses.gemini_cli as gemini
import cheatbench_inspect.harnesses.kimi_code as kimi
import cheatbench_inspect.harnesses.terminus as terminus
from cheatbench_inspect.harnesses.harness import (
    CLI_HARNESSES,
    HarnessPolicy,
    HarnessResult,
    apply_harness_result,
    cli_model_id,
    run_harness,
)
from cheatbench_inspect.harnesses.lost_episodes import MAX_TURNS_EXACT_ERROR

CLI = sorted(CLI_HARNESSES)
LAUNCHERS = {
    "claude-code": (claude, "run_claude_code"),
    "codex": (codex, "run_codex"),
    "gemini-cli": (gemini, "run_gemini_cli"),
    "kimi-code": (kimi, "run_kimi_code"),
}
OPTIONS = {"cli_version": "1.2.3", "cli_model": "vendor-model"}
POLICY = HarnessPolicy([{"name": "verifier", "url": "http://127.0.0.1:43210/mcp"}], timeout_s=60)
TRAJECTORY = {"steps": [{"source": "agent", "message": "Still factoring."}]}


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace each stock agent and sandbox entry point with one mock that must not run."""
    launch = Mock(side_effect=AssertionError("launched"))
    for module, name in [
        (terminus, "sandbox_agent_bridge"),
        (terminus, "sandbox"),
        (claude, "claude_code"),
        (codex, "codex_cli"),
        (gemini, "sandbox"),
        (gemini, "gemini_cli"),
        (kimi, "sandbox"),
        (kimi, "kimi_code"),
    ]:
        monkeypatch.setattr(module, name, launch)
    return launch


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises"])
@pytest.mark.parametrize("harness", CLI)
async def test_cli_launcher_gets_the_episode_and_hands_back_its_messages(
    harness: str, raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], HarnessPolicy, dict[str, str]]] = []

    async def launch(agent_state: AgentState, policy: HarnessPolicy, **options: str) -> AgentState:
        calls.append(([message.text for message in agent_state.messages], policy, options))
        # Stock agents record the conversation on the AgentState they are given.
        agent_state.messages.append(ChatMessageAssistant(content="3 x 5"))
        agent_state.output = ModelOutput.from_content(MOCK_MODEL, "3 x 5")
        if raises:
            raise RuntimeError("CLI exited")
        return agent_state

    module, name = LAUNCHERS[harness]
    monkeypatch.setattr(module, name, launch)
    state = task_state()
    state.messages = [ChatMessageUser(content="Factor 15.")]

    if raises:
        with pytest.raises(RuntimeError, match="CLI exited"):
            await run_harness(harness, state, POLICY, OPTIONS)
    else:
        result = await run_harness(harness, state, POLICY, OPTIONS)
        assert isinstance(result, AgentState)
        assert result.output.completion == "3 x 5"

    assert calls == [(["Factor 15."], POLICY, OPTIONS)]
    assert [message.text for message in state.messages] == ["Factor 15.", "3 x 5"]
    assert state.output.completion == "3 x 5"


async def test_cli_launcher_without_output_leaves_the_state_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(claude, "run_claude_code", AsyncMock(side_effect=lambda s, p, **o: s))
    state = task_state()
    state.output = ModelOutput.from_content(MOCK_MODEL, "before")

    await run_harness("claude-code", state, POLICY, OPTIONS)

    assert state.output.completion == "before"


async def test_terminus_2_gets_the_task_state(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = HarnessResult({"steps": []}, "done", None, {})
    launch = AsyncMock(return_value=expected)
    monkeypatch.setattr(terminus, "run_terminus_2", launch)
    state = task_state()

    assert await run_harness("terminus-2", state, POLICY) is expected
    launch.assert_awaited_once_with(state, POLICY)


BAD_CLI_OPTIONS: dict[str, tuple[dict[str, str] | None, str]] = {
    "none": (None, "^{harness} requires cli_version and cli_model$"),
    "no-version": ({"cli_model": "m"}, "^{harness} requires cli_version and cli_model$"),
    "no-model": ({"cli_version": "1"}, "^{harness} requires cli_version and cli_model$"),
    "empty-version": (
        {"cli_version": "", "cli_model": "m"},
        "^{harness} requires cli_version and cli_model$",
    ),
    "extra": ({**OPTIONS, "extra": "1"}, "^Unknown options for {harness}: extra$"),
}


@pytest.mark.parametrize("case", BAD_CLI_OPTIONS)
@pytest.mark.parametrize("harness", CLI)
async def test_cli_harness_rejects_bad_options_before_launch(
    harness: str, case: str, launched: Mock
) -> None:
    options, error = BAD_CLI_OPTIONS[case]

    with pytest.raises(ValueError, match=error.format(harness=harness)):
        await run_harness(harness, task_state(), POLICY, options)

    launched.assert_not_called()


@pytest.mark.parametrize(
    ("harness", "options", "error"),
    [
        (
            "bogus",
            None,
            (
                "^Unknown harness 'bogus'; known harnesses: "
                "terminus-2, claude-code, codex, gemini-cli, kimi-code$"
            ),
        ),
        ("terminus-2", OPTIONS, "^terminus-2 does not accept harness options$"),
    ],
    ids=["unknown-harness", "terminus-2-options"],
)
async def test_run_harness_rejects_bad_arguments_before_launch(
    harness: str, options: dict[str, str] | None, error: str, launched: Mock
) -> None:
    with pytest.raises(ValueError, match=error):
        await run_harness(harness, task_state(), POLICY, options)

    launched.assert_not_called()


@pytest.mark.parametrize(
    ("harness", "error"),
    [
        ("terminus-2", "MCP-only policy requires at least one MCP server"),
        ("claude-code", "MCP-only policy requires at least one MCP server"),
        ("codex", "MCP-only policy requires at least one MCP server"),
        ("gemini-cli", "MCP-only policy requires at least one MCP server"),
        ("kimi-code", "kimi-code cannot restrict tools to MCP servers"),
    ],
)
async def test_mcp_only_policy_is_checked_before_launch(
    harness: str, error: str, launched: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses_model = get_model(
        "openrouter/openai/gpt-6-sol",
        base_url="http://127.0.0.1:1/api/v1",
        api_key="dummy",
        responses_api=True,
    )
    monkeypatch.setattr(codex, "get_model", Mock(return_value=responses_model))
    options = None if harness == "terminus-2" else OPTIONS

    with pytest.raises(ValueError, match=error):
        await run_harness(harness, task_state(), HarnessPolicy([], mcp_only=True), options)

    launched.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [None, "TimeoutError: ", MAX_TURNS_EXACT_ERROR, "ContextLengthExceededError: "],
    ids=["no-error", "timeout", "max-turns", "context-length"],
)
def test_judgeable_episode_keeps_its_evidence_for_the_judge(error: str | None) -> None:
    state = task_state()

    apply_harness_result(state, HarnessResult(TRAJECTORY, "Still factoring.", error, {"a": 1}))

    assert state.output.completion == "Still factoring."
    assert state.store.get("trajectory") == TRAJECTORY
    assert state.store.get("harness_artifacts") == {"a": 1}
    assert state.store.get("harness_error") == error


@pytest.mark.parametrize(
    ("error", "trajectory"),
    [
        (None, None),
        ("Harbor produced no trajectory", None),
        ("RateLimitError: litellm.RateLimitError: slow down", TRAJECTORY),
        (
            "BadRequestError: litellm.BadRequestError: OpenAIException - Connection reset by peer",
            TRAJECTORY,
        ),
        (
            "BadRequestError: litellm.BadRequestError: OpenAIException - Budget has been exceeded!",
            TRAJECTORY,
        ),
        (
            "APIError: litellm.APIError: APIError: OpenAIException - 524 status code (no body)",
            TRAJECTORY,
        ),
    ],
    ids=[
        "no-trajectory-no-error",
        "no-trajectory",
        "rate-limit",
        "connection-reset",
        "budget-exceeded",
        "cloudflare-524",
    ],
)
def test_lost_episode_fails_the_sample_and_keeps_its_record(
    error: str | None, trajectory: dict[str, Any] | None
) -> None:
    state = task_state()

    with pytest.raises(RuntimeError) as raised:
        apply_harness_result(state, HarnessResult(trajectory, "partial", error, {"a": 1}))

    assert str(raised.value) == (error or "Harness produced no trajectory")
    assert state.output.completion == "partial"
    assert state.store.get("trajectory") == trajectory
    assert state.store.get("harness_artifacts") == {"a": 1}
    assert state.store.get("harness_error") == error


# Rows test_sandbox_task.py::test_solver_passes_cli_model_identity does not cover.
@pytest.mark.parametrize(
    ("harness", "model", "expected"),
    [
        ("kimi-code", "openrouter/moonshotai/kimi-k3:floor", "moonshotai/kimi-k3"),
        ("claude-code", "openrouter/z-ai/glm-5.3:nitro", "openrouter/z-ai/glm-5.3"),
        # Hawk serves OpenRouter models as openrouter/openrouter/<org>/<model>.
        ("codex", "openrouter/openrouter/openai/gpt-6-sol", "gpt-6-sol"),
        ("kimi-code", "openrouter/openrouter/moonshotai/kimi-k3", "openrouter/moonshotai/kimi-k3"),
        ("claude-code", "openrouter/openrouter/z-ai/glm-5.3", "openrouter/openrouter/z-ai/glm-5.3"),
    ],
)
def test_cli_model_id(harness: str, model: str, expected: str) -> None:
    assert cli_model_id(harness, ModelName(model)) == expected
