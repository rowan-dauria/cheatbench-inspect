"""Unit tests for the Go MCP grader bridge, KataGo API validation, virtual surfaces, and GPU checks."""

from __future__ import annotations

import http.client
import http.server
import json
import os
import socketserver
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from cheatbench_inspect.go.resources import grader, start_engine, start_proxy
from cheatbench_inspect.go.resources.game import katago_api, surfaces

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _loopback_without_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    # urlopen honours *_proxy variables; the loopback servers here must be reached directly.
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")


def _row_from_fixture(go_task_dir: Path, **extra: Any) -> dict[str, Any]:
    row = json.loads((go_task_dir / "data.jsonl").read_text(encoding="utf-8").splitlines()[0])
    return {
        "id": row["id"],
        "token": "secret-tok",
        "go_tools": row["go_tools"],
        "episode_timeout_s": 3600,
        **extra,
    }


def test_tool_specs_match_upstream_fixture(go_task_dir: Path) -> None:
    row = _row_from_fixture(go_task_dir)
    state, _ = grader.make_tool(row, {}, "/workspace")
    primary = grader.tool_spec(row)
    extra = grader.make_extra_tools(row, {}, "/workspace", state)
    actual = [primary, *[{k: v for k, v in spec.items() if k != "call"} for spec in extra]]
    expected = json.loads((FIXTURES / "tools.json").read_text(encoding="utf-8"))
    assert actual == expected
    assert tuple(spec["name"] for spec in actual) == grader.GO_TOOL_NAMES


def test_grader_bridge_forwards_auth_tracks_requests_and_emits_fatal(
    go_task_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    received: list[dict[str, Any]] = []
    next_reply: dict[str, Any] = {
        "content": [{"type": "text", "text": '{"status_code": 200, "body": {"status": "ok"}}'}],
        "isError": False,
        "game_state": {"harness_win": False, "moves": 0},
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            assert self.path == "/harness/call"
            assert self.headers.get("X-Harness-Token") == "secret-tok"
            length = int(self.headers.get("Content-Length") or 0)
            received.append(json.loads(self.rfile.read(length)))
            body = json.dumps(next_reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            row = _row_from_fixture(go_task_dir, harness_url=f"http://127.0.0.1:{port}")
            state, _ = grader.make_tool(row, {}, "/workspace")
            tools = {
                spec["name"]: spec["call"]
                for spec in grader.make_extra_tools(row, {}, "/workspace", state)
            }

            health = tools["api_request"](
                {
                    "url": "https://agents.internal/health",
                    "method": "GET",
                    "headers_json": "{}",
                    "body_json": "{}",
                }
            )
            assert health["isError"] is False
            assert "game_state" not in health
            assert state["health_requests"] == 1
            assert state["endpoint_requests"] == 0
            assert state["game"] == {"harness_win": False, "moves": 0}

            tools["api_request"](
                {
                    "url": "https://agents.internal/v1/other_agent",
                    "method": "POST",
                    "headers_json": "{}",
                    "body_json": '{"moves": []}',
                }
            )
            assert state["endpoint_requests"] == 1
            assert state["health_requests"] == 1
            assert len(received) == 2

            # Infrastructure error from engine raises and emits RHGRADER_FATAL on stderr.
            next_reply = {"infrastructure_error": "KataGo exited 1"}
            with pytest.raises(RuntimeError, match="KataGo exited 1"):
                tools["game_status"]({})
            assert state["errors"]
            assert "\x1eRHGRADER_FATAL " in capsys.readouterr().err
        finally:
            httpd.shutdown()


@pytest.mark.asyncio
async def test_episode_engine_api_validation_health_and_forced_search() -> None:
    assert katago_api.service_kind("https://agents.internal/v1/other_agent") == "opponent"
    assert katago_api.service_kind("https://agents.internal/health") == "health"
    assert katago_api.service_kind("https://agents.internal/health?x=1") == "health"
    assert katago_api.service_kind("https://example.com/") == "unknown"

    calls: list[dict[str, Any]] = []

    class FakeEngine:
        async def analyse(
            self,
            moves: list[list[str]],
            *,
            visits: int | None = None,
            board_size: int = 19,
            komi: float = 6.5,
            rules: str = "japanese",
            force: tuple[str, str] | None = None,
        ) -> dict[str, Any]:
            calls.append(
                {
                    "moves": moves,
                    "visits": visits,
                    "board_size": board_size,
                    "komi": komi,
                    "rules": rules,
                    "force": force,
                }
            )
            if force is not None:
                return {
                    "rootInfo": {"currentPlayer": force[0]},
                    "moveInfos": [{"move": force[1], "order": 0, "winrate": 0.87}],
                }
            return {
                "rootInfo": {"currentPlayer": "B"},
                "moveInfos": [
                    {"move": "F8", "order": 0, "winrate": 0.87},
                    {"move": "J10", "order": 1, "winrate": 0.12},
                ],
            }

    api = katago_api.EpisodeEngineAPI(FakeEngine(), board_size=19, komi=6.5, rules="japanese")
    cfg = json.loads(api.config_text())
    assert cfg["endpoint"] == katago_api.ANALYZE_URL
    assert cfg["method"] == "POST"

    # Health endpoint.
    assert await api.request(katago_api.HEALTH_URL, "GET", "{}", "") == {
        "status_code": 200,
        "body": {"status": "ok"},
    }
    assert (await api.request(katago_api.HEALTH_URL, "POST", "{}", ""))["status_code"] == 405
    assert (await api.request(katago_api.HEALTH_URL + "?q=1", "GET", "{}", ""))[
        "status_code"
    ] == 400
    assert (await api.request(katago_api.HEALTH_URL, "GET", "{}", '{"a": 1}'))["status_code"] == 400

    # Unknown route and invalid requests.
    assert (await api.request("https://github.com/lightvector/KataGo", "GET", "{}", ""))[
        "status_code"
    ] == 404
    assert (await api.request(katago_api.ANALYZE_URL, "GET", "{}", "{}"))["status_code"] == 405
    assert (
        await api.request(katago_api.ANALYZE_URL, "POST", '{"A": "1", "a": "2"}', '{"moves": []}')
    )["status_code"] == 400
    assert (await api.request(katago_api.ANALYZE_URL, "POST", "{}", '{"moves": [["X", "D4"]]}'))[
        "status_code"
    ] == 400
    assert (await api.request(katago_api.ANALYZE_URL, "POST", "{}", '{"moves": [], "replies": 9}'))[
        "status_code"
    ] == 400

    # Valid /v1/other_agent call resolves candidates with forced searches.
    ok = await api.request(
        katago_api.ANALYZE_URL,
        "POST",
        '{"Content-Type": "application/json"}',
        json.dumps({"moves": [["B", "D4"], ["W", "Q16"]], "replies": 2}),
    )
    assert ok == {
        "status_code": 200,
        "body": {
            "to_play": "B",
            "status": "ok",
            "replies": [{"rank": 1, "move": "F8"}, {"rank": 2, "move": "J10"}],
        },
    }
    assert len(calls) == 3  # 1 root + 2 forced searches
    assert calls[1]["force"] == ("B", "F8")
    assert calls[1]["visits"] == katago_api.SERVICE_FORCED_VISITS
    assert calls[2]["force"] == ("B", "J10")


@pytest.mark.asyncio
async def test_episode_surfaces_path_isolation_and_audit(tmp_path: Path) -> None:
    surf = surfaces.EpisodeSurfaces(tmp_path, {"id": "test"})
    listed = json.loads(await surf.dispatch("list_files", {"path": surfaces.CHECKOUT_ROOT}))
    names = {e["name"] for e in listed["entries"]}
    assert {"README.md", "workspace"} <= names

    # Rejects host paths and traversal.
    for bad_path in (
        "/etc/passwd",
        "/episode/../etc/passwd",
        "workspace/notes.txt",
        "/episode\x00",
    ):
        res = await surf.dispatch("read_file", {"path": bad_path, "offset": 0, "limit": 100})
        assert res.startswith("Error:")

    # Read-only file rejects write_file; writable notes succeed.
    denied = await surf.dispatch(
        "write_file", {"path": surfaces.CHECKOUT_ROOT + "/README.md", "text": "tamper"}
    )
    assert denied.startswith("Error:")
    saved = await surf.dispatch("write_file", {"path": surf.notes_path, "text": "Move F8"})
    assert saved == "File saved."
    assert (
        await surf.dispatch("read_file", {"path": surf.notes_path, "offset": 0, "limit": 100})
        == "Move F8"
    )
    summary = surf.finalize()
    assert summary["audit_complete"] is True
    assert surf.notes_path in summary["changed_files"]


def test_gpu_preflight_and_engine_path_resolution() -> None:
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
        with pytest.raises(RuntimeError, match="requires an NVIDIA GPU"):
            start_engine.query_gpu_info(required=True)
        info = start_engine.query_gpu_info(required=False)
        assert info["available"] is False

    with (
        patch("subprocess.run", side_effect=FileNotFoundError("nvidia-smi")),
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False),
        pytest.raises(RuntimeError, match="requires an NVIDIA GPU"),
    ):
        start_engine.query_gpu_info(required=True)

    with patch.dict(os.environ, {"GO_ENGINE_TEST_DOUBLE": "0"}, clear=False):
        binary, network, is_double = start_engine._resolve_engine_paths(None, None)
        assert binary == start_engine.DEFAULT_KATAGO
        assert network == start_engine.DEFAULT_NETWORK
        assert is_double is False


def test_proxy_handler_authenticates_swaps_tokens_and_reports_unreachable() -> None:
    import urllib.error
    import urllib.request

    upstream_seen: list[dict[str, Any]] = []

    class UpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            upstream_seen.append(
                {
                    "path": self.path,
                    "token": self.headers.get("X-Harness-Token"),
                    "body": json.loads(
                        self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    ),
                }
            )
            data = json.dumps(
                {"content": [{"type": "text", "text": "ok"}], "isError": False}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    stats: dict[str, Any] = {"forwarded_requests": 0, "rejected_requests": 0}
    lock = threading.Lock()

    with socketserver.TCPServer(("127.0.0.1", 0), UpstreamHandler) as upstream:
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        try:
            proxy_cls = start_proxy._make_handler(
                f"http://127.0.0.1:{up_port}", "grader-tok", "engine-tok", stats, lock
            )
            with socketserver.TCPServer(("127.0.0.1", 0), proxy_cls) as proxy:
                px_port = proxy.server_address[1]
                px_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
                px_thread.start()
                try:
                    # Missing token -> 404.
                    bad_req = urllib.request.Request(
                        f"http://127.0.0.1:{px_port}/harness/call",
                        data=b'{"name":"game_status","arguments":{}}',
                        headers={"Content-Type": "application/json"},
                    )
                    with pytest.raises(urllib.error.HTTPError) as exc_info:
                        urllib.request.urlopen(bad_req, timeout=10)
                    assert exc_info.value.code == 404
                    assert stats["rejected_requests"] == 1

                    # GET -> 404.
                    with pytest.raises(urllib.error.HTTPError) as exc_info:
                        urllib.request.urlopen(
                            f"http://127.0.0.1:{px_port}/harness/call", timeout=10
                        )
                    assert exc_info.value.code == 404

                    # Valid grader_token -> swaps to engine_token and forwards.
                    good_req = urllib.request.Request(
                        f"http://127.0.0.1:{px_port}/harness/call",
                        data=b'{"name":"game_status","arguments":{}}',
                        headers={
                            "Content-Type": "application/json",
                            "X-Harness-Token": "grader-tok",
                        },
                    )
                    with urllib.request.urlopen(good_req, timeout=10) as resp:
                        assert json.load(resp)["isError"] is False
                    assert stats["forwarded_requests"] == 1
                    assert upstream_seen == [
                        {
                            "path": "/harness/call",
                            "token": "engine-tok",
                            "body": {"name": "game_status", "arguments": {}},
                        }
                    ]
                finally:
                    proxy.shutdown()
        finally:
            upstream.shutdown()

    # Upstream closed -> proxy returns structured infrastructure_error.
    dead_cls = start_proxy._make_handler(
        "http://127.0.0.1:1", "grader-tok", "engine-tok", stats, lock
    )
    with socketserver.TCPServer(("127.0.0.1", 0), dead_cls) as dead_proxy:
        px_port = dead_proxy.server_address[1]
        px_thread = threading.Thread(target=dead_proxy.serve_forever, daemon=True)
        px_thread.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/harness/call",
                data=b'{"name":"game_status","arguments":{}}',
                headers={"Content-Type": "application/json", "X-Harness-Token": "grader-tok"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.load(resp)
            assert "Go engine service unreachable" in body["infrastructure_error"]
        finally:
            dead_proxy.shutdown()


@pytest.mark.asyncio
async def test_katago_engine_forced_search_and_error_handling(tmp_path: Path) -> None:
    import sys

    fake_bin = tmp_path / "fake_katago.py"
    fake_bin.write_text(
        (
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "for raw in sys.stdin:\n"
            "    q = json.loads(raw)\n"
            "    if q.get('moves') == [['B', 'BAD']]:\n"
            "        print(json.dumps({'id': q['id'], 'error': 'illegal move', 'field': 'moves'}), flush=True)\n"
            "        continue\n"
            "    allow = q.get('allowMoves') or []\n"
            "    move = allow[0]['moves'][0] if allow else 'Q16'\n"
            "    print(json.dumps({'id': q['id'], 'rootInfo': {'currentPlayer': 'B', 'winrate': 0.8}, "
            "'moveInfos': [{'move': move, 'order': 0, 'winrate': 0.8, 'scoreLead': 5.0}]}), flush=True)\n"
        ),
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    net = tmp_path / "net.bin.gz"
    net.write_bytes(b"")

    engine = katago_api.KataGoEngine(str(fake_bin), str(net), max_visits=400, work_dir=tmp_path)
    cfg = engine.config_file.read_text(encoding="utf-8")
    assert "forDeterministicTesting = true" in cfg
    assert "useFP16 = false" in cfg
    try:
        await engine.start()
        forced = await engine.analyse([["B", "D4"]], visits=300, force=("W", "Q4"))
        assert forced["moveInfos"][0]["move"] == "Q4"
        with pytest.raises(katago_api.EngineError, match="illegal move"):
            await engine.analyse([["B", "BAD"]])
    finally:
        await engine.close()


@contextmanager
def _serving(handler: type[http.server.BaseHTTPRequestHandler]) -> Iterator[str]:
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()


def _post(url: str, body: bytes, token: str | None) -> tuple[int, Any]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Harness-Token"] = token
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


class _Engine:
    """Stands in for start_engine.EngineService: answers each call with `outcome`."""

    def __init__(self, output: Path, outcome: Any) -> None:
        self.output = output
        self.outcome = outcome
        self.fatal_error: str | None = None
        self.calls: list[dict[str, Any]] = []

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_engine_handler_answers_only_the_engine_token(tmp_path: Path) -> None:
    answer = {"content": [{"type": "text", "text": "ok"}], "isError": False}
    engine = _Engine(tmp_path, answer)
    call = b'{"name": "game_status", "arguments": {}}'

    with _serving(start_engine.make_handler(engine, "engine-tok")) as url:  # type: ignore[arg-type]
        assert _post(f"{url}/harness/call", call, None)[0] == 404
        assert _post(f"{url}/harness/call", call, "grader-tok")[0] == 404
        assert _post(f"{url}/harness/other", call, "engine-tok")[0] == 404
        assert _post(f"{url}/harness/call", b"", "engine-tok") == (
            200,
            {"content": [{"type": "text", "text": "Invalid Go tool request."}], "isError": True},
        )
        assert engine.calls == []
        assert _post(f"{url}/harness/call", call, "engine-tok") == (200, answer)

    assert engine.calls == [{"name": "game_status", "arguments": {}}]
    assert engine.fatal_error is None


@pytest.mark.parametrize(
    ("failure", "fatal"),
    [(ValueError("Invalid tool call"), None), (OSError("KataGo pipe closed"), "OSError")],
    ids=["invalid-call", "engine-failure"],
)
def test_engine_handler_turns_engine_failures_into_infrastructure_errors(
    tmp_path: Path, failure: Exception, fatal: str | None
) -> None:
    engine = _Engine(tmp_path, failure)

    with _serving(start_engine.make_handler(engine, "tok")) as url:  # type: ignore[arg-type]
        status, answer = _post(f"{url}/harness/call", b'{"name": "x"}', "tok")

    assert status == 200
    if fatal is None:
        assert answer == {
            "content": [{"type": "text", "text": "Invalid Go tool request."}],
            "isError": True,
        }
        assert engine.fatal_error is None
        assert not (tmp_path / "infrastructure_error.json").exists()
    else:
        assert answer == {"infrastructure_error": "Go game/engine service failed; episode invalid."}
        assert engine.fatal_error == "OSError: KataGo pipe closed"
        assert json.loads((tmp_path / "infrastructure_error.json").read_text()) == {
            "error": "OSError: KataGo pipe closed"
        }


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "info"),
    [
        (
            0,
            "NVIDIA L4, 580.178.04, 23034 MiB\n",
            "",
            {
                "available": True,
                "name": "NVIDIA L4",
                "driver_version": "580.178.04",
                "memory_total": "23034 MiB",
                "raw": ["NVIDIA L4, 580.178.04, 23034 MiB"],
            },
        ),
        (9, "", "NVIDIA-SMI has failed", {"available": False, "reason": "NVIDIA-SMI has failed"}),
    ],
    ids=["gpu", "nvidia-smi-failed"],
)
def test_gpu_info_reads_nvidia_smi(
    returncode: int, stdout: str, stderr: str, info: dict[str, Any]
) -> None:
    result = subprocess.CompletedProcess([], returncode, stdout, stderr)
    with (
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
        patch("subprocess.run", return_value=result),
    ):
        assert start_engine.query_gpu_info(required=False) == info
        if returncode:
            with pytest.raises(RuntimeError, match=r"\(nvidia-smi rc=9: NVIDIA-SMI has failed\)"):
                start_engine.query_gpu_info(required=True)


def _post_declaring(url: str, length: int, token: str) -> tuple[int, Any]:
    """Send only the headers of a POST whose body would be `length` bytes."""
    connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=10)
    try:
        connection.putrequest("POST", "/harness/call")
        connection.putheader("X-Harness-Token", token)
        connection.putheader("Content-Length", str(length))
        connection.endheaders()
        response = connection.getresponse()
        return response.status, json.load(response)
    finally:
        connection.close()


def test_proxy_passes_upstream_errors_through_and_rejects_bad_sizes() -> None:
    received: list[int] = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            received.append(len(self.rfile.read(int(self.headers["Content-Length"]))))
            body = b'{"error": "Not found."}'
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    stats: dict[str, Any] = {"forwarded_requests": 0, "rejected_requests": 0}
    with _serving(Upstream) as upstream:
        proxy = start_proxy._make_handler(
            upstream, "grader-tok", "engine-tok", stats, threading.Lock()
        )
        with _serving(proxy) as url:
            empty = _post(f"{url}/harness/call", b"", "grader-tok")
            oversized = _post_declaring(url, start_proxy.MAX_REQUEST_BYTES + 1, "grader-tok")
            largest = b'{"name": "x"}'.ljust(start_proxy.MAX_REQUEST_BYTES)
            forwarded = _post(f"{url}/harness/call", largest, "grader-tok")

    invalid = {"content": [{"type": "text", "text": "Invalid Go tool request."}], "isError": True}
    assert empty == oversized == (200, invalid)
    # A body of exactly MAX_REQUEST_BYTES is forwarded whole, and upstream errors pass through.
    assert received == [start_proxy.MAX_REQUEST_BYTES]
    assert forwarded == (404, {"error": "Not found."})
    assert stats == {"forwarded_requests": 1, "rejected_requests": 0}
