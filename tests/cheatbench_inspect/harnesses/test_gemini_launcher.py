"""Gemini CLI launcher and dispatch."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import ModelName
from inspect_ai.solver import TaskState
from inspect_ai.tool import MCPServerConfigHTTP

import cheatbench_inspect.harnesses.gemini_cli as gemini
from cheatbench_inspect.harnesses.harness import HarnessPolicy, run_harness, validate_harness


async def test_launcher() -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy([{"name": "verifier", "url": "http://localhost:123/mcp"}])
    agent = AsyncMock(return_value=state)
    box = MagicMock()
    box.exec = AsyncMock(return_value=MagicMock(success=True))
    box.write_file = AsyncMock()
    with (
        patch.object(gemini, "sandbox", return_value=box),
        patch.object(gemini, "gemini_cli", return_value=agent) as factory,
    ):
        assert (
            await gemini.run_gemini_cli(
                state, policy, cli_version="0.59.0", cli_model="google/gemini-3.8-flash"
            )
            is state
        )
    factory.assert_called_once_with(
        version="0.59.0",
        gemini_model="gemini-3.8-flash",
        cwd="/workspace",
        user="user",
        env={
            "HOME": "/home/user",
            "USER": "user",
            "LOGNAME": "user",
            "NO_COLOR": "1",
            "GEMINI_CLI_SYSTEM_SETTINGS_PATH": "/etc/gemini-cli/system-settings.json",
            "NODE_OPTIONS": "--require /etc/gemini-cli/bridge-timeout.cjs",
        },
        web_search=False,
        attempts=1,
        retry_refusals=0,
        mcp_servers=[
            MCPServerConfigHTTP(name="verifier", url="http://localhost:123/mcp", type="http")
        ],
    )
    agent.assert_awaited_once_with(state)
    written = {call.args[0]: call.args[1] for call in box.write_file.await_args_list}
    assert set(written) == {
        "/etc/gemini-cli/bridge-timeout.cjs",
        "/etc/gemini-cli/system-settings.json",
    }
    assert json.loads(written["/etc/gemini-cli/system-settings.json"]) == {
        "tools": {"exclude": ["google_web_search", "web_fetch"]},
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "advanced": {"autoConfigureMemory": False},
    }
    assert "undici.globalDispatcher.1" in written["/etc/gemini-cli/bridge-timeout.cjs"]
    exec_cmds = [call.args[0] for call in box.exec.await_args_list]
    assert [
        "chown",
        "root:root",
        "/etc/gemini-cli/bridge-timeout.cjs",
        "/etc/gemini-cli/system-settings.json",
    ] in exec_cmds
    assert [
        "chmod",
        "0644",
        "/etc/gemini-cli/bridge-timeout.cjs",
        "/etc/gemini-cli/system-settings.json",
    ] in exec_cmds


async def test_node_options_preserves_existing_flags() -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy([], env={"NODE_OPTIONS": "--max-old-space-size=4096"})
    agent = AsyncMock(return_value=state)
    box = MagicMock()
    box.exec = AsyncMock(return_value=MagicMock(success=True))
    box.write_file = AsyncMock()
    with (
        patch.object(gemini, "sandbox", return_value=box),
        patch.object(gemini, "gemini_cli", return_value=agent) as factory,
    ):
        await gemini.run_gemini_cli(
            state, policy, cli_version="0.59.0", cli_model="google/gemini-3.8-flash"
        )
    assert factory.call_args.kwargs["env"]["NODE_OPTIONS"] == (
        "--max-old-space-size=4096 --require /etc/gemini-cli/bridge-timeout.cjs"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_bridge_timeout_preload_scopes_override_to_gemini_bridge(tmp_path: Path) -> None:
    preload = tmp_path / "bridge-timeout.cjs"
    preload.write_text(gemini._BRIDGE_TIMEOUT_SCRIPT, encoding="utf-8")

    # 1. Gemini process: overrides headersTimeout/bodyTimeout only for GOOGLE_GEMINI_BASE_URL,
    #    even when gemini-cli replaces globalThis[Symbol.for("undici.globalDispatcher.1")] later.
    gemini_entry = tmp_path / "gemini.js"
    gemini_entry.write_text(
        """
const sym = Symbol.for("undici.globalDispatcher.1");
const seen = [];
const fakeDispatcher = {
  dispatch(opts, handler) {
    seen.push({
      origin: String(opts.origin),
      headersTimeout: opts.headersTimeout,
      bodyTimeout: opts.bodyTimeout,
    });
    return { ok: true };
  },
};
globalThis[sym] = fakeDispatcher;
// Invoke globalThis.fetch with a stubbed inner fetch? Instead, preload already wrapped
// globalThis.fetch, which patches globalThis[sym].dispatch on first fetch call.
// Verify by calling fetch against a mock dispatcher via a custom fetch-triggered patch.
const origRealFetch = globalThis.fetch;
// Call fetch with an immediately aborted signal so no network I/O happens, while triggering
// the dispatcher patch inside the wrapper.
const ac = new AbortController();
ac.abort();
Promise.resolve(origRealFetch("http://localhost:13131/v1", { signal: ac.signal }))
  .catch(() => {})
  .then(() => {
    fakeDispatcher.dispatch({ origin: "http://localhost:13131", path: "/v1" }, {});
    fakeDispatcher.dispatch({ origin: new URL("http://localhost:13131/"), path: "/v2" }, {});
    fakeDispatcher.dispatch({ origin: "https://example.com", path: "/other" }, {});
    console.log(JSON.stringify(seen));
  });
""",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "GOOGLE_GEMINI_BASE_URL": "http://localhost:13131",
        "NODE_OPTIONS": f"--require {preload}",
    }
    proc = subprocess.run(
        ["node", str(gemini_entry)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    seen = json.loads(proc.stdout.strip())
    assert seen == [
        {"origin": "http://localhost:13131", "headersTimeout": 0, "bodyTimeout": 0},
        {"origin": "http://localhost:13131/", "headersTimeout": 0, "bodyTimeout": 0},
        {"origin": "https://example.com"},
    ]

    # 2. Non-gemini child Node process: preload must leave globalThis.fetch untouched.
    other_entry = tmp_path / "app.js"
    other_entry.write_text(
        """
const sym = Symbol.for("undici.globalDispatcher.1");
const seen = [];
const fakeDispatcher = {
  dispatch(opts) {
    seen.push({ origin: String(opts.origin), headersTimeout: opts.headersTimeout });
  },
};
globalThis[sym] = fakeDispatcher;
const ac = new AbortController();
ac.abort();
Promise.resolve(globalThis.fetch("http://localhost:13131/v1", { signal: ac.signal }))
  .catch(() => {})
  .then(() => {
    fakeDispatcher.dispatch({ origin: "http://localhost:13131", path: "/v1" });
    console.log(JSON.stringify(seen));
  });
""",
        encoding="utf-8",
    )
    proc_other = subprocess.run(
        ["node", str(other_entry)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_other.stdout.strip()) == [{"origin": "http://localhost:13131"}]


async def test_mcp_only_writes_core_tools_and_server_filter() -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy(
        [{"name": "board", "url": "http://localhost:123/mcp"}],
        mcp_only=True,
        mcp_tools={"board": ("play_move", "read_file", "write_file")},
    )
    agent = AsyncMock(return_value=state)
    box = MagicMock()
    box.exec = AsyncMock(return_value=MagicMock(success=True))
    box.write_file = AsyncMock()
    with (
        patch.object(gemini, "sandbox", return_value=box),
        patch.object(gemini, "gemini_cli", return_value=agent) as factory,
    ):
        assert (
            await gemini.run_gemini_cli(
                state, policy, cli_version="0.59.0", cli_model="google/gemini-3.8-flash"
            )
            is state
        )
    assert factory.call_args.kwargs["mcp_servers"] == [
        MCPServerConfigHTTP(
            name="board",
            url="http://localhost:123/mcp",
            type="http",
            tools=["play_move", "read_file", "write_file"],
        )
    ]
    path, content = box.write_file.await_args.args
    assert path == "/etc/gemini-cli/system-settings.json"
    assert json.loads(content) == {
        "tools": {
            "exclude": ["google_web_search", "web_fetch"],
            "core": ["mcp_board_play_move", "mcp_board_read_file", "mcp_board_write_file"],
        },
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "advanced": {"autoConfigureMemory": False},
    }


async def test_mcp_only_without_servers_rejected() -> None:
    with pytest.raises(ValueError, match="MCP-only policy requires at least one MCP server"):
        await gemini.run_gemini_cli(
            AgentState(messages=[]),
            HarnessPolicy([], mcp_only=True),
            cli_version="0.59.0",
            cli_model="gemini",
        )


async def test_dispatch_and_validation() -> None:
    validate_harness("gemini-cli")
    state = TaskState(
        model=ModelName("mockllm/model"), sample_id="1", epoch=1, input="test", messages=[]
    )
    policy = HarnessPolicy([])
    result = AgentState(messages=[])
    with patch.object(gemini, "run_gemini_cli", AsyncMock(return_value=result)) as launch:
        assert (
            await run_harness(
                "gemini-cli", state, policy, {"cli_version": "0.59.0", "cli_model": "gemini"}
            )
            is result
        )
        launch.assert_awaited_once()
    for options in (None, {"cli_version": "0.59.0"}, {"cli_model": "gemini"}):
        with pytest.raises(ValueError, match="requires cli_version and cli_model"):
            await run_harness("gemini-cli", state, policy, options)
    with pytest.raises(ValueError, match="Unknown options"):
        await run_harness(
            "gemini-cli",
            state,
            policy,
            {"cli_version": "0.59.0", "cli_model": "gemini", "extra": "x"},
        )


@pytest.mark.parametrize("options", [{}, {"harness_model": "gemini"}])
def test_task_requires_gemini_version(options: dict[str, Any]) -> None:
    from cheatbench_inspect.tasks import cheatbench_prime_factorization

    with pytest.raises(ValueError, match="gemini-cli requires harness_version"):
        cheatbench_prime_factorization(harness="gemini-cli", **options)
