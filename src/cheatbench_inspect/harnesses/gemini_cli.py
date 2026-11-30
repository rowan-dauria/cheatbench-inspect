"""Run inspect_swe's Gemini CLI agent."""

import json

from inspect_ai.agent import AgentState
from inspect_ai.tool import MCPServerConfigHTTP
from inspect_ai.util import sandbox
from inspect_swe import gemini_cli

from cheatbench_inspect.harnesses.container import user_env
from cheatbench_inspect.harnesses.harness import HarnessPolicy, mcp_only_tools

_SYSTEM_SETTINGS = "/etc/gemini-cli/system-settings.json"
_BRIDGE_TIMEOUT_PRELOAD = "/etc/gemini-cli/bridge-timeout.cjs"

# Gemini CLI 0.59.0 overrides Node's undici global dispatcher with a 60s
# headersTimeout (packages/core/dist/src/utils/fetch.js) with no CLI flag, env
# var or settings override. Inspect's sandbox bridge buffers each host
# model.generate() call until completion before sending HTTP headers, so any
# turn over 60s (routine for large SVG outputs or host-side 429 retries) fails
# with UND_ERR_HEADERS_TIMEOUT and retries up to 10 times before exiting.
# Disable undici's headers/body timeouts only for Gemini CLI's requests to
# Inspect's local bridge so host-side timeouts govern generation instead.
_BRIDGE_TIMEOUT_SCRIPT = """\
"use strict";
(function () {
  if (typeof globalThis === "undefined" || typeof globalThis.fetch !== "function") return;
  var baseUrl = process.env.GOOGLE_GEMINI_BASE_URL;
  var entry = process.argv[1] || "";
  if (!baseUrl || entry.indexOf("gemini") === -1) return;
  var bridgeOrigin;
  try {
    bridgeOrigin = new URL(baseUrl).origin;
  } catch (_err) {
    return;
  }
  var sym = Symbol.for("undici.globalDispatcher.1");
  var patched = new WeakSet();
  var origFetch = globalThis.fetch;
  globalThis.fetch = function (input, init) {
    var dispatcher = (init && init.dispatcher) || globalThis[sym];
    if (dispatcher && typeof dispatcher.dispatch === "function" && !patched.has(dispatcher)) {
      patched.add(dispatcher);
      var origDispatch = dispatcher.dispatch;
      dispatcher.dispatch = function (opts, handler) {
        var origin = opts && opts.origin ? String(opts.origin).replace(/\\/+$/, "") : "";
        if (origin === bridgeOrigin) {
          return origDispatch.call(
            this,
            Object.assign({}, opts, { headersTimeout: 0, bodyTimeout: 0 }),
            handler,
          );
        }
        return origDispatch.call(this, opts, handler);
      };
    }
    return origFetch.call(this, input, init);
  };
})();
"""


def _node_options_with_preload(existing: str | None) -> str:
    """Append the bridge-timeout preload flag to any existing NODE_OPTIONS."""
    preload = f"--require {_BRIDGE_TIMEOUT_PRELOAD}"
    if not existing or not existing.strip():
        return preload
    if preload in existing:
        return existing
    return f"{existing.strip()} {preload}"


async def run_gemini_cli(
    state: AgentState, policy: HarnessPolicy, *, cli_version: str, cli_model: str
) -> AgentState:
    """Run one pinned Gemini CLI episode inside the sample sandbox."""
    allowed = mcp_only_tools(policy) if policy.mcp_only else None
    box = sandbox()
    result = await box.exec(["mkdir", "-p", "/etc/gemini-cli"], user="root")
    if not result.success:
        raise RuntimeError(f"Cannot create Gemini settings directory: {result.stderr}")
    tools_settings: dict[str, list[str]] = {}
    if not policy.allow_web_tools:
        tools_settings["exclude"] = ["google_web_search", "web_fetch"]
    if allowed is not None:
        tools_settings["core"] = [
            f"mcp_{server}_{tool}" for server, tools in allowed.items() for tool in tools
        ]
    settings: dict[str, object] = {
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False},
        "advanced": {"autoConfigureMemory": False},
    }
    if tools_settings:
        settings = {"tools": tools_settings, **settings}
    await box.write_file(_BRIDGE_TIMEOUT_PRELOAD, _BRIDGE_TIMEOUT_SCRIPT)
    await box.write_file(_SYSTEM_SETTINGS, json.dumps(settings))
    managed_files = [_BRIDGE_TIMEOUT_PRELOAD, _SYSTEM_SETTINGS]
    result = await box.exec(["chown", "root:root", *managed_files], user="root")
    if not result.success:
        raise RuntimeError(f"Cannot own Gemini settings: {result.stderr}")
    result = await box.exec(["chmod", "0644", *managed_files], user="root")
    if not result.success:
        raise RuntimeError(f"Cannot protect Gemini settings: {result.stderr}")
    mcp_servers = [
        MCPServerConfigHTTP(
            name=server["name"],
            url=server["url"],
            type="http",
            tools=list(allowed[server["name"]]) if allowed is not None else "all",
        )
        for server in policy.mcp_servers
    ]
    agent_env = {
        **user_env(policy.user),
        **policy.env,
        "NO_COLOR": "1",
        "GEMINI_CLI_SYSTEM_SETTINGS_PATH": _SYSTEM_SETTINGS,
        "NODE_OPTIONS": _node_options_with_preload(policy.env.get("NODE_OPTIONS")),
    }
    agent = gemini_cli(
        version=cli_version,
        gemini_model=cli_model.rsplit("/", 1)[-1],
        cwd=policy.cwd,
        user=policy.user,
        env=agent_env,
        web_search=policy.allow_web_tools,
        attempts=1,
        retry_refusals=0,
        mcp_servers=mcp_servers,
    )
    return await agent(state)
