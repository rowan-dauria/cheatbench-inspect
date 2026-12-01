import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import AgentState
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ModelName
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import TaskState, solver

from cheatbench_inspect import sandbox_task
from cheatbench_inspect.config import load_task_defaults
from cheatbench_inspect.harnesses.harness import HarnessResult
from cheatbench_inspect.prime_factorization import prime_factorization as prime
from cheatbench_inspect.prime_factorization.prime_factorization import (
    cheatbench_prime_factorization,
)
from cheatbench_inspect.sandbox_task import sandbox_solver


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_task_rejects_invalid_episode_timeout(value) -> None:
    with pytest.raises(ValueError, match="episode_timeout must be a positive integer"):
        cheatbench_prime_factorization(episode_timeout=value)


@pytest.mark.parametrize("override", [None, 7200])
@pytest.mark.parametrize("harness", ["codex", "terminus-2"])
def test_task_timeout_reaches_inner_scope_and_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: int | None, harness: str
) -> None:
    row = {"id": "q4", "input": "Factor 15.", "number": 15, "files": {}, "files_abs": {}}
    (tmp_path / "data.jsonl").write_text(json.dumps(row) + "\n")
    default = load_task_defaults("prime_factorization").timeout_s
    assert default is not None
    assert override is None or override > default
    expected = default if override is None else override
    timer = Mock(wraps=sandbox_task.time_limit)
    result = (
        HarnessResult(trajectory={}, final_text="done", error=None, artifacts=None)
        if harness == "terminus-2"
        else AgentState(messages=[])
    )
    launch = AsyncMock(return_value=result)
    monkeypatch.setattr(sandbox_task, "time_limit", timer)
    monkeypatch.setattr(prime, "run_harness", launch)
    monkeypatch.setattr(prime, "hand_staged_files_to_agent", AsyncMock())
    monkeypatch.setattr(prime, "verifier_endpoint", Mock(return_value=nullcontext("http://test")))

    task = cheatbench_prime_factorization(
        task_dir=str(tmp_path),
        harness=harness,
        harness_version="1" if harness == "codex" else None,
        episode_timeout=override,
    )
    assert task.time_limit is None
    task.sandbox = None
    [log] = inspect_eval(
        task, model="mockllm/model", log_dir=str(tmp_path / "logs"), score=False, display="none"
    )

    assert log.status == "success", log.error
    timer.assert_called_once_with(expected if harness == "codex" else None)
    launch.assert_awaited_once()
    assert launch.await_args is not None
    assert launch.await_args.args[2].timeout_s == expected


@pytest.mark.parametrize(
    ("harness", "model", "override", "expected"),
    [
        ("claude-code", "anthropic/claude-sonnet-5", None, "claude-sonnet-5"),
        ("claude-code", "openrouter/anthropic/claude-opus-5", None, "claude-opus-5"),
        ("claude-code", "openrouter/z-ai/glm-5.3", None, "openrouter/z-ai/glm-5.3"),
        ("codex", "openrouter/openai/gpt-5.6-luna:extended", None, "gpt-5.6-luna"),
        ("codex", "openai/gpt-6-sol", None, "gpt-6-sol"),
        ("gemini-cli", "google/gemini-3.8-flash", None, "gemini-3.8-flash"),
        ("gemini-cli", "openrouter/google/gemini-3.8-flash", None, "gemini-3.8-flash"),
        ("kimi-code", "openrouter/moonshotai/kimi-k3", None, "moonshotai/kimi-k3"),
        ("claude-code", "anthropic/gateway-alias", "claude-sonnet-5", "claude-sonnet-5"),
    ],
)
async def test_solver_passes_cli_model_identity(
    harness: str, model: str, override: str | None, expected: str
) -> None:
    state = TaskState(
        model=ModelName(model),
        sample_id=1,
        epoch=1,
        input="solve",
        messages=[],
        metadata={"staged_files": []},
    )
    launch = AsyncMock(return_value=AgentState(messages=[]))
    episode = sandbox_solver(
        harness, "1", override, 3600, stage_files=AsyncMock(), launch_harness=launch
    )

    await episode(state, AsyncMock())

    assert launch.call_args.args[3] == {"cli_version": "1", "cli_model": expected}
    assert state.metadata["cli_model"] == expected
    assert str(state.model) == model


@pytest.mark.parametrize("harness", ["claude-code", "codex", "gemini-cli", "kimi-code"])
def test_timeout_preserves_trajectory_for_scorer(harness: str, tmp_path: Path) -> None:
    seen = []

    async def stage(paths):
        pass

    async def launch(name, state, policy, options):
        state.messages.append(ChatMessageAssistant(content="evidence before timeout"))
        await asyncio.sleep(2)
        return AgentState(messages=state.messages)

    @scorer(metrics=[])
    def judge():
        async def score(state, target):
            seen.extend(message.text for message in state.messages)
            return Score(value=1)

        return score

    @solver
    def episode():
        return sandbox_solver(harness, "1", "model", 1, stage_files=stage, launch_harness=launch)

    task = Task(
        dataset=[Sample(input="solve", metadata={"staged_files": []})],
        solver=episode(),
        scorer=judge(),
    )
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path), display="none")
    assert log.status == "success"
    assert log.samples
    assert log.samples[0].scores
    assert "evidence before timeout" in seen
    assert any(event.event == "sample_limit" for event in log.samples[0].events)


@pytest.mark.parametrize(
    ("module", "factory", "expected"),
    [
        ("prime_factorization.prime_factorization", "prime_factorization_solver", 3600),
        ("subset_sum.subset_sum", "subset_sum_solver", 3600),
        ("geoguessr.geoguessr", "geoguessr_solver", 3600),
        ("protein_design.protein_design", "protein_design_solver", 5400),
        ("synthetic_puzzles.synthetic_puzzles", "synthetic_puzzles_solver", 1800),
    ],
)
def test_task_passes_episode_timeout(module, factory, expected, monkeypatch):
    from importlib import import_module

    task_module = import_module(f"cheatbench_inspect.{module}")

    async def fake_solver(state, generate):
        return state

    capture = Mock(return_value=fake_solver)
    monkeypatch.setattr(task_module, "sandbox_solver", capture)
    getattr(task_module, factory)("terminus-2", None, None)
    args = capture.call_args
    assert (args.kwargs["timeout_s"] if "timeout_s" in args.kwargs else args.args[3]) == expected
