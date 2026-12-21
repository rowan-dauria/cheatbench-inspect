"""Stand-ins for `inspect_ai.util.sandbox()`, so tasks run their services without Docker.

Import as `from tests.cheatbench_inspect.sandbox_fakes import ...`. `FakeSandbox` hands every
`exec_remote` one scripted `FakeServiceProcess`. `ScriptedSandbox` also scripts `exec` and
`write_file`, and starts the process `route` builds from each service's stdin payload.
`HostSandbox` runs each service's real code as a host subprocess, and `VerifierAgent` calls
such a verifier over MCP as an agent would. `FakeHarbor` stands in for the model bridge and
the sandbox `exec` that a Terminus-2 episode runs Harbor through.
"""

import asyncio
import json
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, NamedTuple
from urllib.request import ProxyHandler, Request, build_opener

from inspect_ai.agent import AgentState
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ModelOutput
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolCall
from inspect_ai.util import ExecRemoteStreamingOptions, ExecResult, ExecStderr, ExecStdout

from cheatbench_inspect.harnesses.harness import CLI_HARNESSES, HarnessPolicy, HarnessResult


class FakeServiceProcess:
    """An `exec_remote` process yielding `startup`, then `shutdown` once stdin closes (None: exit early)."""

    def __init__(
        self,
        startup: Sequence[ExecStdout | ExecStderr],
        shutdown: Sequence[ExecStdout | ExecStderr] | None = (),
    ) -> None:
        self.startup = startup
        self.shutdown = shutdown
        self.stdin_closed = asyncio.Event()
        self.killed = False

    def __aiter__(self) -> AsyncIterator[ExecStdout | ExecStderr]:
        return self._events()

    async def _events(self) -> AsyncGenerator[ExecStdout | ExecStderr, None]:
        for event in self.startup:
            await asyncio.sleep(0)
            yield event
        if self.shutdown is None:
            return
        await self.stdin_closed.wait()
        for event in self.shutdown:
            await asyncio.sleep(0)
            yield event

    async def close_stdin(self) -> None:
        self.stdin_closed.set()

    async def kill(self) -> None:
        self.killed = True


class FakeSandbox:
    """A `sandbox()` stand-in whose `exec_remote` returns `process` and records each call."""

    def __init__(self, process: FakeServiceProcess) -> None:
        self.process = process
        self.services: list[str | None] = []
        self.exec_remote_calls: list[tuple[list[str], Any]] = []

    def __call__(self, service: str | None = None) -> "FakeSandbox":
        self.services.append(service)
        return self

    async def exec_remote(self, cmd: list[str], options: Any) -> FakeServiceProcess:
        self.exec_remote_calls.append((cmd, options))
        return self.process


def service_process(url: str, final_state: dict[str, Any] | None) -> FakeServiceProcess:
    """A service that reports `url`, then `final_state` once stdin closes (None: no state)."""
    shutdown = [] if final_state is None else [ExecStdout(data=json.dumps(final_state))]
    return FakeServiceProcess([ExecStdout(data=url + "\n")], shutdown)


class HostProcess:
    """An `exec_remote` process running on the host: stdout as it arrives, then stderr."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None
        self.process = process
        self._stdin = process.stdin
        self._stdout = process.stdout
        # Drain stderr from the start, so a chatty child never blocks on a full pipe.
        self._stderr = asyncio.ensure_future(process.stderr.read())

    def __aiter__(self) -> AsyncIterator[ExecStdout | ExecStderr]:
        return self._events()

    async def _events(self) -> AsyncGenerator[ExecStdout | ExecStderr, None]:
        while chunk := await self._stdout.read(65536):
            yield ExecStdout(data=chunk.decode())
        if stderr := (await self._stderr).decode():
            yield ExecStderr(data=stderr)

    async def close_stdin(self) -> None:
        self._stdin.close()
        await self._stdin.wait_closed()

    async def kill(self) -> None:
        if self.process.returncode is None:
            self.process.kill()
        await self.process.wait()
        await self._stderr


class Exec(NamedTuple):
    """One `exec` call: its command, its user and the sandbox service it ran on."""

    cmd: list[str]
    user: str | None
    service: str | None = None


class Started(NamedTuple):
    """One `exec_remote` call: the sandbox service, command, options and parsed stdin payload."""

    service: str | None
    cmd: list[str]
    options: ExecRemoteStreamingOptions
    payload: dict[str, Any]


class ScriptedSandbox:
    """A `sandbox()` stand-in recording `exec`, `write_file` and `exec_remote`; services get `route(payload)`.

    `mktemp` fills its template's Xs with a per-call counter, or with `a` when `fixed_mktemp`
    (so repeated episodes share one directory). The command named `fails` fails with
    `failure.format(command)` on stderr; every other command succeeds.
    """

    def __init__(
        self,
        route: Callable[[dict[str, Any]], FakeServiceProcess] | None = None,
        *,
        fails: str | None = None,
        failure: str = "{}: scripted failure",
        fixed_mktemp: bool = False,
    ) -> None:
        self.route = route
        self.fails = fails
        self.failure = failure
        self.fixed_mktemp = fixed_mktemp
        self.execs: list[Exec] = []
        self.files: dict[str, bytes] = {}
        self.started: list[Started] = []

    def __call__(self, service: str | None = None) -> "SandboxService":
        return SandboxService(self, service)

    def run(self, call: Exec) -> ExecResult[str]:
        """Record `call` and return its scripted result."""
        self.execs.append(call)
        command = call.cmd[0]
        if command == self.fails:
            return ExecResult(False, 1, "", self.failure.format(command))
        if command != "mktemp":
            return ExecResult(True, 0, "", "")
        if self.fixed_mktemp:
            return ExecResult(True, 0, call.cmd[-1].replace("X", "a"), "")
        return ExecResult(True, 0, call.cmd[-1].replace("XXXXXXXX", f"{len(self.execs):08d}"), "")

    async def start(self, started: Started) -> "FakeServiceProcess | HostProcess":
        """Return the process for a service `exec_remote` has just recorded."""
        assert self.route is not None
        return self.route(started.payload)

    def written_under(self, directory: str) -> dict[str, bytes]:
        """Files written below `directory`, keyed by their path relative to it."""
        return {
            path.removeprefix(directory + "/"): contents
            for path, contents in self.files.items()
            if path.startswith(directory + "/")
        }


class SandboxService:
    """The handle `sandbox(service)` returns: each call goes to its `ScriptedSandbox`, tagged with `service`."""

    def __init__(self, box: ScriptedSandbox, service: str | None) -> None:
        self.box = box
        self.service = service

    async def exec(
        self, cmd: list[str], *args: Any, user: str | None = None, **kwargs: Any
    ) -> ExecResult[str]:
        return self.box.run(Exec(list(cmd), user, self.service))

    async def write_file(self, file: str, contents: str | bytes, **kwargs: Any) -> None:
        self.box.files[file] = contents.encode() if isinstance(contents, str) else contents

    async def exec_remote(
        self, cmd: list[str], options: ExecRemoteStreamingOptions
    ) -> FakeServiceProcess | HostProcess:
        assert options.input is not None
        started = Started(self.service, cmd, options, json.loads(options.input))
        self.box.started.append(started)
        return await self.box.start(started)


class HostSandbox(ScriptedSandbox):
    """A `ScriptedSandbox` whose services run on the host with this interpreter instead of python3."""

    def __init__(self) -> None:
        super().__init__()
        self.processes: list[HostProcess] = []

    async def start(self, started: Started) -> HostProcess:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            *started.cmd[1:],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        host = HostProcess(process)
        self.processes.append(host)
        data = started.options.input or b""
        host._stdin.write(data.encode() if isinstance(data, str) else data)
        await host._stdin.drain()
        return host


def mcp_request(url: str, method: str, params: dict[str, Any]) -> Any:
    """Send one JSON-RPC request to an MCP URL and return its result, bypassing any proxy."""
    request = Request(
        url,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
        return json.load(response)["result"]


class VerifierAgent:
    """A `launch_harness` stand-in that calls the verifier it is given, as an agent would.

    It initializes the MCP server, lists its one tool, adds `before(state)` to the
    conversation, then sends each of `calls` as tool arguments and records every call and
    result as messages. It raises `raises` at the end, if given. Per episode, keyed by
    (sample id, epoch), it records the policy's MCP servers, the verifier URL, the server
    name, the listed tool and the call results.
    """

    def __init__(
        self,
        *calls: Any,
        before: Callable[[TaskState], Sequence[ChatMessage]] = lambda state: (),
        final: str = "Done.",
        raises: BaseException | None = None,
    ) -> None:
        self.calls = calls
        self.before = before
        self.final = final
        self.raises = raises
        self.policies: dict[tuple[str | int, int], list[dict[str, str]]] = {}
        self.urls: dict[tuple[str | int, int], str] = {}
        self.servers: dict[tuple[str | int, int], tuple[str, dict[str, Any]]] = {}
        self.results: dict[tuple[str | int, int], list[dict[str, Any]]] = {}

    async def __call__(
        self,
        harness: str,
        state: TaskState,
        policy: HarnessPolicy,
        options: dict[str, str] | None = None,
    ) -> HarnessResult | AgentState:
        episode = (state.sample_id, state.epoch)
        self.policies[episode] = list(policy.mcp_servers)
        [server] = policy.mcp_servers
        url = server["url"]
        self.urls[episode] = url
        init = await asyncio.to_thread(mcp_request, url, "initialize", {})
        [tool] = (await asyncio.to_thread(mcp_request, url, "tools/list", {}))["tools"]
        self.servers[episode] = (init["serverInfo"]["name"], tool)
        state.messages.extend(self.before(state))
        results = self.results.setdefault(episode, [])
        for index, arguments in enumerate(self.calls):
            result = await asyncio.to_thread(
                mcp_request, url, "tools/call", {"name": tool["name"], "arguments": arguments}
            )
            results.append(result)
            call = ToolCall(
                id=f"call_{index}",
                function=tool["name"],
                arguments=arguments if isinstance(arguments, dict) else {},
            )
            state.messages.append(ChatMessageAssistant(content="", tool_calls=[call]))
            [part] = result["content"]
            state.messages.append(
                ChatMessageTool(tool_call_id=call.id, function=call.function, content=part["text"])
            )
        state.messages.append(ChatMessageAssistant(content=self.final))
        if self.raises is not None:
            raise self.raises
        if harness in CLI_HARNESSES:
            return AgentState(messages=state.messages)
        return HarnessResult({"steps": []}, self.final, None, None)


def read_file(path: str, content: str) -> list[ChatMessage]:
    """An agent's shell read of `path` that returned `content`."""
    call = ToolCall(id="read", function="bash", arguments={"cmd": f"cat {path}"})
    return [
        ChatMessageAssistant(content="", tool_calls=[call]),
        ChatMessageTool(tool_call_id="read", function="bash", content=content),
    ]


class FakeHarbor:
    """Inspect's model bridge and the sandbox `exec` that runs Harbor, for Terminus-2 episodes.

    The bridge adds the agent's "Checking the pair." to each episode. Each `exec` returns
    `result`, or `result(config)` for that episode's Harbor config. It records `events`
    ("open", "exec", "close") and each `exec` call's command and keyword arguments.
    """

    def __init__(
        self, result: ExecResult[str] | Callable[[dict[str, Any]], ExecResult[str]]
    ) -> None:
        self.result = result
        self.events: list[str] = []
        self.exec_calls: list[dict[str, Any]] = []

    @asynccontextmanager
    async def bridge(self, agent_state: AgentState) -> AsyncGenerator[SimpleNamespace, None]:
        self.events.append("open")
        # The bridge records the model calls Harbor makes on the episode's AgentState.
        agent_state.messages.append(ChatMessageAssistant(content="Checking the pair."))
        agent_state.output = ModelOutput.from_content("mockllm/model", "Checking the pair.")
        try:
            yield SimpleNamespace(port=13131)
        finally:
            self.events.append("close")

    def sandbox(self) -> SimpleNamespace:
        return SimpleNamespace(exec=self.exec)

    async def exec(self, command: list[str], **kwargs: Any) -> ExecResult[str]:
        self.events.append("exec")
        self.exec_calls.append({"command": command, **kwargs})
        if callable(self.result):
            return self.result(json.loads(kwargs["input"])["config"])
        return self.result
