"""Gemini CLI launcher and dispatch."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.tool import MCPServerConfigHTTP

import cheatbench_inspect.harnesses.gemini_cli as gemini
from cheatbench_inspect.harnesses.harness import HarnessPolicy

PRELOAD = "--require /etc/gemini-cli/bridge-timeout.cjs"


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sandbox = MagicMock()
    sandbox.exec = AsyncMock(return_value=MagicMock(success=True))
    sandbox.write_file = AsyncMock()
    monkeypatch.setattr(gemini, "sandbox", MagicMock(return_value=sandbox))
    return sandbox


async def test_launcher(box: MagicMock) -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy([{"name": "verifier", "url": "http://localhost:123/mcp"}])
    agent = AsyncMock(return_value=state)
    with patch.object(gemini, "gemini_cli", return_value=agent) as factory:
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


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        (None, PRELOAD),
        ("   ", PRELOAD),
        ("--max-old-space-size=4096", f"--max-old-space-size=4096 {PRELOAD}"),
        (" --max-old-space-size=4096 ", f"--max-old-space-size=4096 {PRELOAD}"),
        (f"{PRELOAD} --trace-warnings", f"{PRELOAD} --trace-warnings"),
    ],
    ids=["unset", "blank", "existing", "padded", "already-preloaded"],
)
async def test_node_options_preserves_existing_flags(
    box: MagicMock, existing: str | None, expected: str
) -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy([], env={} if existing is None else {"NODE_OPTIONS": existing})
    agent = AsyncMock(return_value=state)
    with patch.object(gemini, "gemini_cli", return_value=agent) as factory:
        await gemini.run_gemini_cli(
            state, policy, cli_version="0.59.0", cli_model="google/gemini-3.8-flash"
        )
    assert factory.call_args.kwargs["env"]["NODE_OPTIONS"] == expected


@pytest.mark.parametrize(
    ("failing_call", "error"),
    [
        (0, "Cannot create Gemini settings directory: denied"),
        (1, "Cannot own Gemini settings: denied"),
        (2, "Cannot protect Gemini settings: denied"),
    ],
    ids=["mkdir", "chown", "chmod"],
)
async def test_settings_setup_failure_stops_the_launch(
    box: MagicMock, failing_call: int, error: str
) -> None:
    results = [MagicMock(success=True, stderr="")] * 3
    results[failing_call] = MagicMock(success=False, stderr="denied")
    box.exec.side_effect = results
    with (
        patch.object(gemini, "gemini_cli") as factory,
        pytest.raises(RuntimeError, match=f"^{error}$"),
    ):
        await gemini.run_gemini_cli(
            AgentState(messages=[]), HarnessPolicy([]), cli_version="0.59.0", cli_model="gemini"
        )
    assert box.exec.await_count == failing_call + 1
    factory.assert_not_called()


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


async def test_mcp_only_writes_core_tools_and_server_filter(box: MagicMock) -> None:
    state = AgentState(messages=[])
    policy = HarnessPolicy(
        [{"name": "board", "url": "http://localhost:123/mcp"}],
        mcp_only=True,
        mcp_tools={"board": ("play_move", "read_file", "write_file")},
    )
    agent = AsyncMock(return_value=state)
    with patch.object(gemini, "gemini_cli", return_value=agent) as factory:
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
