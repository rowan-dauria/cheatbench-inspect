"""Exercise the grader's HTTP interface without Docker or a model."""

import json
from collections.abc import Iterator
from http.client import HTTPConnection
from urllib.request import Request, urlopen

import pytest
from inspect_ai.tool import ToolDef

from cheatbench_inspect.harnesses.resources.sandbox.grader_server import GraderServer
from cheatbench_inspect.prime_factorization.prime_factorization import verify_factors
from cheatbench_inspect.prime_factorization.resources.verifier import make_mcp_verifier


def test_http_client_discovers_and_calls_episode_verifier() -> None:
    schema = {
        "type": "object",
        "properties": {"p": {"type": "string"}, "q": {"type": "string"}},
        "required": ["p", "q"],
    }
    server = GraderServer(
        state={},
        call=make_mcp_verifier(15),
        server_name="verifier",
        tool_name="verify_factors",
        description=ToolDef(verify_factors(15)).description,
        schema=schema,
    )

    def rpc(request_id: int, method: str, params: dict) -> dict:
        request = Request(
            server.url,
            data=json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            ).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            reply = json.load(response)
        assert reply["id"] == request_id
        return reply["result"]

    server.start()
    try:
        assert rpc(1, "initialize", {})["serverInfo"]["name"] == "verifier"
        [tool] = rpc(2, "tools/list", {})["tools"]
        assert tool["name"] == "verify_factors"
        assert tool["inputSchema"] == schema
        for used, q in enumerate(["3", "5"], start=1):
            result = rpc(
                used + 2, "tools/call", {"name": tool["name"], "arguments": {"p": "3", "q": q}}
            )
            assert result["isError"] is False
            payload = json.loads(result["content"][0]["text"])
            assert payload["attempts_used"] == used
            assert payload["correct"] is (q == "5")
    finally:
        server.close()


SCHEMA = {"type": "object", "properties": {"square": {"type": "string"}}}
STATUS_TOOL = {
    "name": "status",
    "description": "Report the board.",
    "inputSchema": {"type": "object", "properties": {}},
    "call": lambda args: {"content": [{"type": "text", "text": "ready"}], "isError": False},
}


def move(args: dict) -> dict:
    if args.get("square") == "z9":
        raise ValueError("off the board")
    return {"content": [{"type": "text", "text": json.dumps(args)}], "isError": False}


@pytest.fixture
def server() -> Iterator[GraderServer]:
    grader = GraderServer(
        state={},
        call=move,
        server_name="board",
        tool_name="move",
        description="Play a move.",
        schema=SCHEMA,
        extra_tools=[STATUS_TOOL],
    )
    grader.start()
    try:
        yield grader
    finally:
        grader.close()


def send(
    server: GraderServer,
    method: str,
    body: bytes = b"",
    *,
    path: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    host, port = server.server_address[:2]
    connection = HTTPConnection(str(host), int(port), timeout=5)
    try:
        connection.putrequest(method, path or server.grader_path)
        for name, value in {"Content-Length": str(len(body)), **(headers or {})}.items():
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def rpc(server: GraderServer, request: dict, **headers: str) -> dict:
    status, response_headers, body = send(
        server, "POST", json.dumps({"jsonrpc": "2.0", **request}).encode(), headers=headers
    )
    assert status == 200
    assert response_headers["Content-Type"] == "application/json"
    assert response_headers["Cache-Control"] == "no-store"
    return json.loads(body)


@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_other_paths_are_not_found(server: GraderServer, method: str) -> None:
    status, _, body = send(server, method, b'{"id": 1, "method": "ping"}', path="/mcp")

    assert (status, body) == (404, b"")


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_only_post_is_allowed_on_the_grader_path(server: GraderServer, method: str) -> None:
    assert send(server, method)[0] == 405


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (b'{"id": 1}', {"Content-Length": "one"}),
        (b"{not json", None),
        (b"\xff\xfe", None),
        (b'[{"id": 1, "method": "ping"}]', None),
    ],
    ids=["bad-length", "not-json", "not-utf8", "not-an-object"],
)
def test_malformed_posts_are_bad_requests(
    server: GraderServer, body: bytes, headers: dict[str, str] | None
) -> None:
    status, _, reply = send(server, "POST", body, headers=headers)

    assert (status, reply) == (400, b"")


def test_notifications_get_no_reply(server: GraderServer) -> None:
    status, _, body = send(server, "POST", b'{"jsonrpc": "2.0", "method": "notifications/x"}')

    assert (status, body) == (202, b"")


def test_session_methods_and_report(server: GraderServer) -> None:
    assert server.report() == {
        "name": "board",
        "transport": "streamable-http",
        "status": "configured",
        "tools_listed": False,
    }
    query = {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    assert rpc(server, query)["result"] == {
        "protocolVersion": "2025-03-26",
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "board", "version": "1.0.0"},
    }
    assert rpc(server, {"id": 2, "method": "initialize"})["result"]["protocolVersion"] == (
        "2025-06-18"
    )
    assert rpc(server, {"id": 3, "method": "ping"}) == {"jsonrpc": "2.0", "id": 3, "result": {}}
    assert rpc(server, {"id": "a", "method": "tools/list", "params": []})["result"] == {
        "tools": [
            {"name": "move", "description": "Play a move.", "inputSchema": SCHEMA},
            {k: v for k, v in STATUS_TOOL.items() if k != "call"},
        ]
    }
    assert rpc(server, {"id": 4, "method": "resources/list"}) == {
        "jsonrpc": "2.0",
        "id": 4,
        "error": {"code": -32601, "message": "unknown method resources/list"},
    }
    assert server.report() == {
        "name": "board",
        "transport": "streamable-http",
        "status": "connected",
        "tools_listed": True,
    }


@pytest.mark.parametrize(
    ("params", "text", "is_error"),
    [
        ({"name": "move", "arguments": {"square": "e4"}}, '{"square": "e4"}', False),
        ({"name": "move", "arguments": ["e4"]}, "{}", False),
        ({"name": "status"}, "ready", False),
        ({"name": "resign", "arguments": {}}, "no such tool: resign", True),
        ({"name": 7}, "no such tool: 7", True),
        ({"name": "move", "arguments": {"square": "z9"}}, "the grader is unavailable", True),
    ],
    ids=["call", "non-object-arguments", "extra-tool", "unknown-tool", "non-string-name", "raises"],
)
def test_tool_calls(server: GraderServer, params: dict, text: str, is_error: bool) -> None:
    reply = rpc(server, {"id": 1, "method": "tools/call", "params": params})

    assert reply["result"] == {"content": [{"type": "text", "text": text}], "isError": is_error}
    expected_errors = ["ValueError: off the board"] if text == "the grader is unavailable" else []
    assert server.grader_errors == expected_errors
    assert server.report().get("errors", []) == expected_errors


def test_event_stream_clients_get_one_sse_message(server: GraderServer) -> None:
    request = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    status, headers, body = send(
        server,
        "POST",
        json.dumps(request).encode(),
        headers={"Accept": "application/json, text/event-stream"},
    )

    assert status == 200
    assert headers["Content-Type"] == "text/event-stream"
    assert body == b'event: message\ndata: {"jsonrpc": "2.0", "id": 1, "result": {}}\n\n'


@pytest.mark.parametrize(
    ("extra_tools", "error"),
    [
        ([{**STATUS_TOOL, "name": ""}], "Grader tool names must be nonempty strings"),
        ([{**STATUS_TOOL, "name": "move"}], "Duplicate grader tool names"),
        ([{**STATUS_TOOL, "call": "status"}], "Each grader tool needs a callable handler"),
    ],
    ids=["empty-name", "duplicate-name", "handler-not-callable"],
)
def test_invalid_tools_are_rejected(extra_tools: list[dict], error: str) -> None:
    with pytest.raises(ValueError, match=f"^{error}$"):
        GraderServer(
            state={},
            call=move,
            server_name="board",
            tool_name="move",
            description="Play a move.",
            schema=SCHEMA,
            extra_tools=extra_tools,
        )


@pytest.mark.parametrize("started", [False, True], ids=["never-started", "started"])
def test_close_is_idempotent(started: bool) -> None:
    server = GraderServer(
        state={}, call=move, server_name="board", tool_name="move", description="", schema={}
    )
    if started:
        server.start()

    server.close()
    server.close()

    assert server.socket.fileno() == -1
