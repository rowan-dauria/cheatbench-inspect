"""Check the Docker tests' fake model providers against the real provider clients, offline."""

from typing import Any

import openai
import pytest
from inspect_ai.model import get_model
from tests.cheatbench_inspect.fake_providers import (
    ChatProvider,
    ResponsesProvider,
    chat_tool_call,
    response_message,
)


async def test_responses_provider_replays_turns_then_fails() -> None:
    turns = [[response_message("msg_1", "First.")], [response_message("msg_2", "Second.")]]
    with ResponsesProvider(turns, fail_at=3, first_input_tokens=500) as fake:
        model = get_model(
            "openrouter/openai/gpt-5.6-luna",
            base_url=fake.base_url,
            api_key="dummy",
            responses_api=True,
            memoize=False,
        )
        outputs = [await model.generate("Hi.") for _ in range(3)]
        client = openai.AsyncOpenAI(base_url=fake.base_url, api_key="dummy", max_retries=0)
        with pytest.raises(openai.InternalServerError) as failure:
            await client.responses.create(model="failing", input="Hi.")

    assert [output.completion for output in outputs] == ["First.", "Second.", "Second."]
    assert [output.usage.input_tokens for output in outputs if output.usage] == [500, 1000, 1000]
    assert failure.value.status_code == 500
    assert len(fake.requests) == 4
    assert fake.requests[0]["model"] == "openai/gpt-5.6-luna"


async def test_chat_provider_tool_call_and_stream() -> None:
    def reply(request: dict[str, Any], turn: int) -> tuple[dict[str, Any], str]:
        if turn == 0:
            return chat_tool_call("call_1", "lookup", {"q": "x"}, content="Looking."), "tool_calls"
        return {"role": "assistant", "content": f"Done with {request['model']}."}, "stop"

    with ChatProvider(reply, model="fixed/model") as fake:
        model = get_model(
            "openrouter/openai/gpt-4o", base_url=fake.base_url, api_key="dummy", memoize=False
        )
        output = await model.generate("Hi.")
        client = openai.OpenAI(base_url=fake.base_url, api_key="dummy")
        stream = client.chat.completions.create(
            model="streamed", messages=[{"role": "user", "content": "Hi."}], stream=True
        )
        streamed = "".join(
            chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices
        )

    assert output.model == "fixed/model"
    assert output.message.text == "Looking."
    [call] = output.message.tool_calls or []
    assert (call.id, call.function, call.arguments) == ("call_1", "lookup", {"q": "x"})
    assert streamed == "Done with streamed."
    assert [request.get("stream") for request in fake.requests] == [None, True]


def test_unstarted_provider_closes() -> None:
    ResponsesProvider([[]]).close()
