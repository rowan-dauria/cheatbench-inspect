"""Local fake model providers for the Docker tests that run real harness CLIs.

Each fake is a threaded HTTP server on 127.0.0.1. It records every JSON request body in
`requests` and builds each reply with a responder called as `reply(request, turn)` under a lock,
so a responder may keep its own turn counters. `turn` counts every request, including the
title requests some CLIs send without tools.
"""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Self

Request = dict[str, Any]
Reply = tuple[int, str, bytes]
ResponsesReply = Callable[[Request, int], list[dict[str, Any]]]
ChatReply = Callable[[Request, int], tuple[dict[str, Any], str]]


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeProvider  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        with self.server.lock:
            turn = len(self.server.requests)
            self.server.requests.append(request)
            status, content_type, body = self.server.respond(request, turn)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


class FakeProvider(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """A threaded local HTTP provider that records request bodies; subclasses build the replies."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.lock = threading.Lock()
        self._thread: threading.Thread | None = None
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/api/v1"

    def respond(self, request: Request, turn: int) -> Reply:
        raise NotImplementedError

    def start(self) -> Self:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self._thread is not None:
            self.shutdown()
        self.server_close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _json_reply(payload: Any, status: int = 200) -> Reply:
    return status, "application/json", json.dumps(payload).encode("utf-8")


def _event_stream(events: Sequence[str]) -> Reply:
    return 200, "text/event-stream", "".join(events).encode("utf-8")


def response_message(message_id: str, text: str, phase: str = "final_answer") -> dict[str, Any]:
    """Return a Responses API assistant message output item."""
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }


def responses_body(
    output: list[dict[str, Any]], request: Request, *, response_id: str, input_tokens: int
) -> dict[str, Any]:
    """Return a completed OpenRouter Responses API body echoing the request's model, tools and reasoning."""
    reasoning = request.get("reasoning") or {}
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "completed_at": 1,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "metadata": {},
        "model": request.get("model", "gpt-5.6-luna"),
        "output": output,
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "reasoning": {
            "effort": reasoning.get("effort", "high"),
            "summary": reasoning.get("summary", "detailed"),
            "generate_summary": None,
        },
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": request.get("tools") or [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 80,
            "output_tokens_details": {"reasoning_tokens": 30},
            "total_tokens": input_tokens + 80,
        },
        "user": None,
    }


class ResponsesProvider(FakeProvider):
    """OpenRouter's Responses API, replying with output items from `reply` or from a list of turns.

    A list gives each request's output in order and repeats its last turn. From request
    `fail_at` on, the provider answers HTTP 500. The first response reports
    `first_input_tokens` input tokens and later ones 1000.
    """

    def __init__(
        self,
        reply: ResponsesReply | Sequence[list[dict[str, Any]]],
        *,
        fail_at: int | None = None,
        first_input_tokens: int = 1000,
    ) -> None:
        if callable(reply):
            self.reply: ResponsesReply = reply
        else:
            turns = reply
            self.reply = lambda request, turn: turns[min(turn, len(turns) - 1)]
        self.fail_at = fail_at
        self.first_input_tokens = first_input_tokens
        super().__init__()

    def respond(self, request: Request, turn: int) -> Reply:
        if self.fail_at is not None and turn >= self.fail_at:
            return _json_reply(
                {"error": {"message": "Scripted provider failure", "code": 500}}, 500
            )
        body = responses_body(
            self.reply(request, turn),
            request,
            response_id=f"gen-fake-e2e-turn{turn + 1}",
            input_tokens=self.first_input_tokens if turn == 0 else 1000,
        )
        return _json_reply(body)


def chat_tool_call(
    call_id: str, name: str, arguments: dict[str, Any] | str, content: str | None = None
) -> dict[str, Any]:
    """Return a Chat Completions assistant message calling one function; dict arguments become JSON."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                },
            }
        ],
    }


class ChatProvider(FakeProvider):
    """OpenRouter's Chat Completions API: `reply` gives (message, finish_reason); streams when asked.

    Responses name `model`, or the requested model when it is None.
    """

    def __init__(self, reply: ChatReply, *, model: str | None = None) -> None:
        self.reply = reply
        self.model = model
        super().__init__()

    def respond(self, request: Request, turn: int) -> Reply:
        message, finish_reason = self.reply(request, turn)
        envelope = {
            "id": f"chatcmpl-fake-{turn + 1}",
            "created": int(time.time()),
            "model": self.model or request.get("model"),
        }
        usage = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}
        if not request.get("stream"):
            return _json_reply(
                {
                    **envelope,
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": usage,
                }
            )
        delta: dict[str, Any] = {"role": "assistant"}
        if message.get("content") is not None:
            delta["content"] = message["content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {"index": i, **call} for i, call in enumerate(message["tool_calls"])
            ]
        chunks = [
            {
                **envelope,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            },
            {
                **envelope,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage,
            },
        ]
        return _event_stream([*(f"data: {json.dumps(c)}\n\n" for c in chunks), "data: [DONE]\n\n"])
