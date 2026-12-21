"""Prepare the Harbor Terminus-2 episode and run it inside the sample's model bridge."""

import json

import pytest
from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import TaskState
from inspect_ai.util import ExecResult
from tests.cheatbench_inspect.sandbox_fakes import FakeHarbor
from tests.cheatbench_inspect.support import task_state

import cheatbench_inspect.harnesses.terminus as terminus
from cheatbench_inspect.harnesses.container import (
    AGENT_ENV,
    AGENT_USER,
    BOOTSTRAP,
    ROOT_ENV,
    ROOT_USER,
)
from cheatbench_inspect.harnesses.harness import HarnessPolicy

URL = "http://127.0.0.1:43210/mcp"
SERVERS = [{"name": "verifier", "transport": "streamable-http", "url": URL}]
COMMAND = ["/opt/terminus-runtime/.venv/bin/python", "-I", "-c", BOOTSTRAP]
TRAJECTORY = {"steps": [{"source": "agent", "message": "3 times 5."}]}
HARBOR_OUTPUT = {
    "final_text": "3 times 5.",
    "harbor_trajectory": TRAJECTORY,
    "error": "ContextLengthExceededError: ",
    "harbor_artifacts": {"terminal": "log"},
}


@pytest.mark.parametrize("cwd", ["/workspace", "/app"])
def test_prepare_harbor_sends_the_episode_on_stdin(cwd: str) -> None:
    command, stdin = terminus.prepare_harbor(
        sample_id="q4",
        prompt="Factor 15.",
        model="openai/gpt-4o",
        api_base="http://127.0.0.1:13131/v1",
        mcp_servers=SERVERS,
        timeout_s=60,
        cwd=cwd,
    )

    assert command == COMMAND
    payload = json.loads(stdin)
    # The original runner reads its working directory from the config only when it moves.
    assert payload == {
        "code": terminus._START,
        "config": {
            "id": "q4",
            "prompt": "Factor 15.",
            "model": "openai/gpt-4o",
            "api_base": "http://127.0.0.1:13131/v1",
            "mcp_servers": SERVERS,
            "timeout_s": 60,
            **({} if cwd == "/workspace" else {"cwd": cwd}),
        },
        "extension": (terminus._RESOURCES / "image_extension.py").read_text(encoding="utf-8"),
        "runner": (terminus._RESOURCES / "episode.py").read_text(encoding="utf-8"),
    }


@pytest.fixture
def harbor(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> FakeHarbor:
    result = getattr(request, "param", ExecResult(True, 0, json.dumps(HARBOR_OUTPUT), ""))
    fake = FakeHarbor(result)
    monkeypatch.setattr(terminus, "sandbox_agent_bridge", fake.bridge)
    monkeypatch.setattr(terminus, "sandbox", fake.sandbox)
    return fake


def episode_state() -> TaskState:
    state = task_state(sample_id="q4", input="Factor 15.", model="openai/gpt-4o")
    state.messages = [ChatMessageUser(content="Factor 15.")]
    return state


@pytest.mark.parametrize(
    ("user", "user_env"),
    [(AGENT_USER, AGENT_ENV), (ROOT_USER, ROOT_ENV)],
    ids=["agent-user", "root"],
)
async def test_run_terminus_2_runs_harbor_inside_the_bridge(
    harbor: FakeHarbor, user: str, user_env: dict[str, str]
) -> None:
    state = episode_state()
    policy = HarnessPolicy(
        SERVERS, timeout_s=600, cwd="/app", user=user, env={"PYTHONPATH": "/app/lib"}
    )

    result = await terminus.run_terminus_2(state, policy)

    assert (result.trajectory, result.final_text, result.error, result.artifacts) == (
        TRAJECTORY,
        "3 times 5.",
        "ContextLengthExceededError: ",
        {"terminal": "log"},
    )
    assert harbor.events == ["open", "exec", "close"]
    [call] = harbor.exec_calls
    _, expected_stdin = terminus.prepare_harbor(
        sample_id="q4",
        prompt="Factor 15.",
        model="openai/gpt-4o",
        api_base="http://127.0.0.1:13131/v1",
        mcp_servers=SERVERS,
        timeout_s=600,
        cwd="/app",
    )
    # Harbor stops itself at timeout_s; the sandbox call allows it time to write its result.
    assert call == {
        "command": COMMAND,
        "input": expected_stdin,
        "timeout": 1250,
        "user": user,
        "env": {**user_env, "PYTHONPATH": "/app/lib"},
    }
    assert [message.text for message in state.messages] == ["Factor 15.", "Checking the pair."]
    assert state.output.completion == "Checking the pair."


@pytest.mark.parametrize(
    "harbor", [ExecResult(False, 1, "", "runner diagnostic")], indirect=True, ids=["exit-1"]
)
async def test_run_terminus_2_process_error_keeps_the_bridge_messages(harbor: FakeHarbor) -> None:
    state = episode_state()

    with pytest.raises(RuntimeError, match=r"^runner diagnostic$"):
        await terminus.run_terminus_2(state, HarnessPolicy(SERVERS))

    assert harbor.events == ["open", "exec", "close"]
    # A default policy runs Harbor as the agent user with only the agent environment.
    [call] = harbor.exec_calls
    assert (call["user"], call["env"]) == (AGENT_USER, AGENT_ENV)
    assert [message.text for message in state.messages] == ["Factor 15.", "Checking the pair."]
    assert state.output.completion == "Checking the pair."


async def test_run_terminus_2_passes_the_mcp_only_allowlist(harbor: FakeHarbor) -> None:
    policy = HarnessPolicy(SERVERS, mcp_only=True, mcp_tools={"verifier": ("verify_factors",)})

    await terminus.run_terminus_2(episode_state(), policy)

    payload = json.loads(harbor.exec_calls[0]["input"])
    assert payload["config"]["mcp_only"] is True
    assert payload["config"]["mcp_tools"] == {"verifier": ["verify_factors"]}
    assert payload["mcp_extension"] == (terminus._RESOURCES / "mcp_extension.py").read_text(
        encoding="utf-8"
    )
