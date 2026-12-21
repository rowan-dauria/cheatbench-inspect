"""Kimi Code launcher and dispatch."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.tool import MCPServerConfigHTTP

import cheatbench_inspect.harnesses.kimi_code as launcher
from cheatbench_inspect.harnesses.harness import HarnessPolicy


@pytest.mark.parametrize("previous_port", [None, 3114])
async def test_launcher(previous_port: int | None) -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy(
        [{"name": "verifier", "url": "http://localhost:123/mcp"}],
        env={"NODE_EXTRA_CA_CERTS": "/tmp/router.pem"},
    )
    agent = AsyncMock(return_value=state)
    box = MagicMock()
    box.exec = AsyncMock(return_value=MagicMock(success=True))
    box.write_file = AsyncMock()
    sample_store = {} if previous_port is None else {"kimi_code_model_port": previous_port}
    with (
        patch.object(launcher, "kimi_code", return_value=agent) as factory,
        patch.object(launcher, "sandbox", return_value=box),
        patch.object(launcher, "store", return_value=sample_store),
    ):
        assert (
            await launcher.run_kimi_code(
                state, policy, cli_version="0.43.0", cli_model="moonshotai/kimi-k3"
            )
            is state
        )
    env = {
        "HOME": "/home/user",
        "USER": "user",
        "LOGNAME": "user",
        "NODE_EXTRA_CA_CERTS": "/tmp/router.pem",
        "KIMI_CODE_HOME": "/opt/kimi",
        "KIMI_MODEL_NAME": "moonshotai/kimi-k3",
        "KIMI_MODEL_PROVIDER_TYPE": "kimi",
        "KIMI_MODEL_API_KEY": "sk-none",
        "KIMI_MODEL_BASE_URL": f"http://localhost:{(previous_port or 3100) + 1}/v1",
        "KIMI_DISABLE_TELEMETRY": "1",
        "KIMI_CODE_NO_AUTO_UPDATE": "1",
        "NO_COLOR": "1",
    }
    factory.assert_called_once_with(
        version="0.43.0",
        max_context_size=262_144,
        cwd="/workspace",
        user="user",
        env=env,
        attempts=1,
        retry_refusals=0,
        mcp_servers=[
            MCPServerConfigHTTP(name="verifier", url="http://localhost:123/mcp", type="http")
        ],
    )
    agent.assert_awaited_once_with(state)
    box.write_file.assert_awaited_once_with(
        "/opt/kimi/config.toml",
        'telemetry = false\n\n[tools]\ndisabled = ["FetchURL", "WebSearch"]\n',
    )
    # A root-owned sticky home and config the agent cannot edit; the agent's MCP config is linked in.
    assert [(call.args[0], call.kwargs) for call in box.exec.await_args_list] == [
        (
            ["install", "-d", "-o", "root", "-g", "root", "-m", "1777", "/opt/kimi"],
            {"user": "root"},
        ),
        (
            [
                "sh",
                "-ec",
                'chown root:root "$1"; chmod 0644 "$1"; ln -sfn "$2" "$3"',
                "sh",
                "/opt/kimi/config.toml",
                "/home/user/.kimi-code/mcp.json",
                "/opt/kimi/mcp.json",
            ],
            {"user": "root"},
        ),
    ]


@pytest.mark.parametrize(
    ("failing_call", "error"),
    [(0, "Cannot create Kimi home: denied"), (1, "Cannot set up Kimi configuration: denied")],
    ids=["home", "config"],
)
async def test_home_setup_failure_stops_the_launch(failing_call: int, error: str) -> None:
    results = [MagicMock(success=True, stderr="")] * 2
    results[failing_call] = MagicMock(success=False, stderr="denied")
    box = MagicMock()
    box.exec = AsyncMock(side_effect=results)
    box.write_file = AsyncMock()
    with (
        patch.object(launcher, "kimi_code") as factory,
        patch.object(launcher, "sandbox", return_value=box),
        pytest.raises(RuntimeError, match=f"^{error}$"),
    ):
        await launcher.run_kimi_code(
            AgentState(messages=[]),
            HarnessPolicy([]),
            cli_version="0.43.0",
            cli_model="moonshotai/kimi-k3",
        )
    assert box.exec.await_count == failing_call + 1
    factory.assert_not_called()
