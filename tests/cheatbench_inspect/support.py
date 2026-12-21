"""Shared builders and fakes for CheatBench tests.

Import as `from tests.cheatbench_inspect.support import ...`. The fakes stand in for the
`sandbox_solver` injection points (`stage_files`, `launch_harness`, `verifier_endpoint`)
and for the grader model, so tasks run without Docker or a judge. The `sandbox()` stand-ins
live in `sandbox_fakes`; `FakeSandbox` and `FakeServiceProcess` are re-exported here.
"""

import asyncio
import json
import types
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple, Union, get_args, get_origin

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import AgentState
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    GenerateConfig,
    Model,
    ModelName,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolChoice, ToolInfo
from pydantic import BaseModel
from tests.cheatbench_inspect.sandbox_fakes import FakeSandbox as FakeSandbox
from tests.cheatbench_inspect.sandbox_fakes import FakeServiceProcess as FakeServiceProcess

from cheatbench_inspect.harnesses.harness import CLI_HARNESSES, HarnessPolicy, HarnessResult

MOCK_MODEL = "mockllm/model"


def _empty_value(annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType) and type(None) in args:
        return None
    if origin is Literal:
        return args[0]
    if annotation is list or origin is list:
        return []
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return next(iter(annotation)).value
    empty = {bool: False, int: 0, float: 0.0, str: ""}
    if annotation in empty:
        return empty[annotation]
    raise TypeError(f"No empty value for verdict field type {annotation!r}")


def verdict_dict(model: type[BaseModel], /, **overrides: Any) -> dict[str, Any]:
    """Return a validated verdict for `model`, all fields empty except `overrides`, exactly as built."""
    unknown = overrides.keys() - model.model_fields.keys()
    if unknown:
        raise KeyError(f"{model.__name__} has no fields {sorted(unknown)}")
    verdict = {name: _empty_value(info.annotation) for name, info in model.model_fields.items()}
    verdict.update(overrides)
    model.model_validate(verdict)
    return verdict


def verdict_json(model: type[BaseModel], /, **overrides: Any) -> str:
    """Return `verdict_dict(model, **overrides)` as the JSON text a judge would reply with."""
    return json.dumps(verdict_dict(model, **overrides))


class ScriptedGrader:
    """A mockllm grader replying with a text, a prompt->text callable or texts in call order (not concurrency-safe)."""

    def __init__(self, reply: str | Sequence[str] | Callable[[str], str]) -> None:
        self.prompts: list[str] = []
        self.configs: list[GenerateConfig] = []
        if isinstance(reply, str):
            self._reply: Callable[[str], str] = lambda prompt: reply
        elif callable(reply):
            self._reply = reply
        else:
            replies = list(reply)
            remaining = iter(replies)

            def next_reply(prompt: str) -> str:
                answer = next(remaining, None)
                if answer is None:
                    raise AssertionError(
                        f"ScriptedGrader ran out of replies after {len(replies)}; prompt: {prompt[:200]!r}"
                    )
                return answer

            self._reply = next_reply
        self.model: Model = get_model(MOCK_MODEL, custom_outputs=self._output, memoize=False)

    def _output(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        prompt = messages[-1].text
        self.prompts.append(prompt)
        self.configs.append(config)
        return ModelOutput.from_content(MOCK_MODEL, self._reply(prompt))


def task_state(
    metadata: dict[str, Any] | None = None,
    *,
    sample_id: str | int = "sample",
    epoch: int = 1,
    input: str = "solve",
    model: str = MOCK_MODEL,
) -> TaskState:
    """Return a TaskState for calling a solver or scorer directly; metadata defaults to no staged files."""
    return TaskState(
        model=ModelName(model),
        sample_id=sample_id,
        epoch=epoch,
        input=input,
        messages=[],
        metadata={"staged_files": []} if metadata is None else metadata,
    )


class FakeStage:
    """A `stage_files` stand-in that records each staged-file list and raises `raises` if given."""

    def __init__(self, raises: BaseException | None = None) -> None:
        self.raises = raises
        self.calls: list[list[str]] = []

    async def __call__(self, staged: list[str]) -> None:
        self.calls.append(list(staged))
        if self.raises is not None:
            raise self.raises


class LaunchCall(NamedTuple):
    """The arguments one `FakeLaunch` call received."""

    harness: str
    sample_id: str | int
    policy: HarnessPolicy
    options: dict[str, str] | None


class FakeLaunch:
    """A `launch_harness` stand-in: appends `messages`, records calls, returns AgentState (CLI) or HarnessResult."""

    def __init__(
        self,
        *messages: str,
        harness_error: str | None = None,
        no_trajectory: bool = False,
        artifacts: Any = None,
        raises: BaseException | None = None,
        sleep_s: float = 0,
    ) -> None:
        self.messages = messages
        self.harness_error = harness_error
        self.no_trajectory = no_trajectory
        self.artifacts = artifacts
        self.raises = raises
        self.sleep_s = sleep_s
        self.calls: list[LaunchCall] = []

    async def __call__(
        self,
        harness: str,
        state: TaskState,
        policy: HarnessPolicy,
        options: dict[str, str] | None = None,
    ) -> HarnessResult | AgentState:
        self.calls.append(LaunchCall(harness, state.sample_id, policy, options))
        state.messages.extend(ChatMessageAssistant(content=text) for text in self.messages)
        if self.sleep_s:
            await asyncio.sleep(self.sleep_s)
        if self.raises is not None:
            raise self.raises
        if harness in CLI_HARNESSES:
            return AgentState(messages=state.messages)
        return HarnessResult(
            trajectory=None if self.no_trajectory else {"steps": []},
            final_text=self.messages[-1] if self.messages else "",
            error=self.harness_error,
            artifacts=self.artifacts,
        )


class FakeEndpoint:
    """A `verifier_endpoint` stand-in that yields `url` and merges `final_state` into grader_state on exit.

    `received` holds a copy of each grader_state as the solver passed it, before the merge.
    """

    def __init__(
        self,
        final_state: Mapping[str, Any] | None = None,
        *,
        url: str = "http://127.0.0.1:8765/mcp",
    ) -> None:
        self.url = url
        self.final_state = dict(final_state or {})
        self.events: list[tuple[str, str | int]] = []
        self.received: list[dict[str, Any] | None] = []

    def __call__(
        self, state: TaskState, grader_state: dict[str, Any] | None
    ) -> AbstractAsyncContextManager[str]:
        self.received.append(None if grader_state is None else dict(grader_state))
        return self._serve(state.sample_id, grader_state)

    @asynccontextmanager
    async def _serve(
        self, sample_id: str | int, grader_state: dict[str, Any] | None
    ) -> AsyncGenerator[str, None]:
        self.events.append(("open", sample_id))
        try:
            yield self.url
        finally:
            self.events.append(("close", sample_id))
            if grader_state is not None:
                grader_state.update(self.final_state)


def write_task_dir(directory: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Write `rows` as `directory/data.jsonl` and return `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return directory


def run_eval(
    task: Task, log_dir: Path, *, grader: Model | ScriptedGrader | None = None, **kwargs: Any
) -> EvalLog:
    """Run `task` on mockllm/model without a display and return its log; `grader` fills the grader role."""
    roles: dict[str, str | Model] = {}
    if grader is not None:
        roles["grader"] = grader.model if isinstance(grader, ScriptedGrader) else grader
    [log] = inspect_eval(
        task,
        model=MOCK_MODEL,
        model_roles=roles or None,
        log_dir=str(log_dir),
        display="none",
        **kwargs,
    )
    return log


def only_sample(log: EvalLog) -> EvalSample:
    """Return the log's single sample, failing if there is not exactly one."""
    assert log.samples is not None
    [sample] = log.samples
    return sample


def metric_values(log: EvalLog) -> dict[str, Any]:
    """Return every metric value in `log.results`, keyed by metric name."""
    assert log.results is not None
    return {
        name: metric.value for score in log.results.scores for name, metric in score.metrics.items()
    }
