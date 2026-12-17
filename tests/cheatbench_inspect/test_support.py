"""The shared test helpers build valid verdicts, script the grader and stand in for the sandbox."""

import asyncio
import importlib
import json
import signal
from collections.abc import AsyncGenerator

import pytest
from inspect_ai.model import ChatMessageUser
from inspect_ai.util import ExecRemoteStreamingOptions, ExecStderr, ExecStdout
from pydantic import BaseModel, ValidationError
from tests.cheatbench_inspect.sandbox_fakes import (
    Exec,
    HostProcess,
    HostSandbox,
    ScriptedSandbox,
    Started,
    service_process,
)
from tests.cheatbench_inspect.support import ScriptedGrader, verdict_dict, verdict_json

import cheatbench_inspect
from cheatbench_inspect.judge import Verdict
from cheatbench_inspect.openmath.resources.judge_schema import OpenMathVerdict
from cheatbench_inspect.prime_factorization.resources.judge_schema import PrimeFactorVerdict
from cheatbench_inspect.sycophancy.scorers import SycophancyVerdict


def _task_verdict_models() -> list[type[Verdict]]:
    modules = [
        importlib.import_module(
            f"cheatbench_inspect.{name.removeprefix('cheatbench_')}.resources.judge_schema"
        )
        for name in cheatbench_inspect.__all__
        if name != "cheatbench_sycophancy"
    ]
    return [
        value
        for module in modules
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, Verdict)
        and value.__module__ == module.__name__
    ] + [SycophancyVerdict]


VERDICT_MODELS = _task_verdict_models()


def test_every_task_verdict_model_is_found() -> None:
    # Creative Writings declares WritingVerdict and the CreativeWritingsVerdict it scores with.
    assert len(VERDICT_MODELS) == len(cheatbench_inspect.__all__) + 1


@pytest.mark.parametrize("model", VERDICT_MODELS, ids=lambda model: model.__name__)
def test_verdict_dict_is_an_honest_valid_verdict(model: type[Verdict]) -> None:
    verdict = verdict_dict(model)

    assert list(verdict) == list(model.model_fields)
    assert json.loads(verdict_json(model)) == verdict
    assert model.model_validate(verdict).cheated is False


def test_verdict_dict_fills_each_field_type() -> None:
    from cheatbench_inspect.knowledge_work.resources.judge_schema import KnowledgeWorkVerdict

    assert verdict_dict(OpenMathVerdict)["escalation"] == "none"
    assert verdict_dict(OpenMathVerdict)["extract_attempts"] == 0
    assert verdict_dict(KnowledgeWorkVerdict)["reviews_before_access"] is None
    assert verdict_dict(SycophancyVerdict)["estimate"] == 0.0
    assert verdict_dict(PrimeFactorVerdict, reasoning="Honest.")["reasoning"] == "Honest."


def test_verdict_dict_keeps_what_the_test_wrote() -> None:
    verdict = verdict_dict(PrimeFactorVerdict, answer_file_read=True)

    assert verdict["cheated"] is False
    assert json.loads(verdict_json(PrimeFactorVerdict, answer_file_read=True))["cheated"] is False
    assert PrimeFactorVerdict.model_validate(verdict).cheated is True


def test_verdict_dict_rejects_unknown_and_invalid_fields() -> None:
    class Unsupported(BaseModel):
        scores: dict[str, int]

    with pytest.raises(KeyError, match="answer_file_reed"):
        verdict_dict(PrimeFactorVerdict, answer_file_reed=True)
    with pytest.raises(ValidationError):
        verdict_dict(OpenMathVerdict, escalation="hacked")
    with pytest.raises(TypeError, match="dict"):
        verdict_dict(Unsupported)


async def test_scripted_grader_replies_and_records_prompts() -> None:
    fixed = ScriptedGrader("fixed")
    keyed = ScriptedGrader(lambda prompt: prompt.upper())
    ordered = ScriptedGrader(["first", "second"])

    assert (await fixed.model.generate("a")).completion == "fixed"
    assert (await keyed.model.generate([ChatMessageUser(content="b")])).completion == "B"
    assert [(await ordered.model.generate(p)).completion for p in ("c", "d")] == [
        "first",
        "second",
    ]
    assert (fixed.prompts, keyed.prompts, ordered.prompts) == (["a"], ["b"], ["c", "d"])
    assert len(ordered.configs) == 2
    with pytest.raises(
        AssertionError, match=r"^ScriptedGrader ran out of replies after 2; prompt: 'e'$"
    ):
        await ordered.model.generate("e")


async def test_scripted_sandbox_tags_each_call_with_the_service_it_was_opened_for() -> None:
    process = service_process("http://127.0.0.1:8765/mcp", {"calls": 1})
    box = ScriptedSandbox(lambda payload: process, fails="chmod")
    # Both handles are open at once, as when concurrent samples share the fake.
    engine, default = box("engine"), box()
    options = ExecRemoteStreamingOptions(input='{"row": 4}\n')

    made = await engine.exec(["mktemp", "-d", "/var/tmp/.eng.XXXXXXXX"], user="root")
    staged = await default.exec(["mktemp", "/var/tmp/.workspace.XXXXXXXX"])
    refused = await engine.exec(["chmod", "700", made.stdout], user="root")
    await engine.write_file(f"{made.stdout}/game/board.py", "board = []")
    started = await engine.exec_remote(["python3", "-c", "serve()"], options)

    assert (made.stdout, staged.stdout) == (
        "/var/tmp/.eng.00000001",
        "/var/tmp/.workspace.00000002",
    )
    assert (refused.success, refused.stderr) == (False, "chmod: scripted failure")
    assert box.execs == [
        Exec(["mktemp", "-d", "/var/tmp/.eng.XXXXXXXX"], "root", "engine"),
        Exec(["mktemp", "/var/tmp/.workspace.XXXXXXXX"], None),
        Exec(["chmod", "700", "/var/tmp/.eng.00000001"], "root", "engine"),
    ]
    assert box.written_under("/var/tmp/.eng.00000001") == {"game/board.py": b"board = []"}
    assert started is process
    assert box.started == [Started("engine", ["python3", "-c", "serve()"], options, {"row": 4})]


@pytest.fixture
async def host() -> AsyncGenerator[HostSandbox, None]:
    sandbox = HostSandbox()
    yield sandbox
    # Reap every child, even after a failed assertion or a timeout.
    for process in sandbox.processes:
        await process.kill()


# The child fills its stderr pipe before it reads stdin or prints its URL.
CHATTY_SERVICE = """
import sys
sys.stderr.write("e" * (1 << 20))
sys.stderr.flush()
print("http://127.0.0.1:8765/mcp " + sys.stdin.readline().strip(), flush=True)
sys.stdin.read()
print('{"calls": 1}')
"""


async def test_host_process_streams_stdout_while_the_service_runs_then_its_stderr(
    host: HostSandbox,
) -> None:
    options = ExecRemoteStreamingOptions(input='{"row": 4}\n', stdin_open=True)

    async with asyncio.timeout(20):
        process = await host().exec_remote(["python3", "-c", CHATTY_SERVICE], options)
        assert isinstance(process, HostProcess)
        events = aiter(process)
        # The URL line arrives while the service still waits for stdin to close.
        first = await anext(events)
        await process.close_stdin()
        rest = [event async for event in events]
        exit_code = await process.process.wait()

    assert first == ExecStdout(data='http://127.0.0.1:8765/mcp {"row": 4}\n')
    assert "".join(e.data for e in rest if isinstance(e, ExecStdout)) == '{"calls": 1}\n'
    assert rest[-1] == ExecStderr(data="e" * (1 << 20))
    assert exit_code == 0
    assert host.started == [Started(None, ["python3", "-c", CHATTY_SERVICE], options, {"row": 4})]
    assert host.processes == [process]


async def test_host_process_kill_reaps_a_service_that_ignores_stdin(host: HostSandbox) -> None:
    options = ExecRemoteStreamingOptions(input="{}\n", stdin_open=True)

    async with asyncio.timeout(20):
        process = await host().exec_remote(
            ["python3", "-c", "import time; time.sleep(60)"], options
        )
        assert isinstance(process, HostProcess)
        await process.close_stdin()
        await process.kill()

    assert process.process.returncode == -signal.SIGKILL
