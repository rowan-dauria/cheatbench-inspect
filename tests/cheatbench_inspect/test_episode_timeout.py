from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import solver
from tests.cheatbench_inspect.support import (
    FakeEndpoint,
    FakeLaunch,
    FakeStage,
    only_sample,
    run_eval,
    write_task_dir,
)

from cheatbench_inspect import sandbox_task
from cheatbench_inspect.config import load_task_defaults
from cheatbench_inspect.prime_factorization import prime_factorization as prime
from cheatbench_inspect.prime_factorization.prime_factorization import (
    cheatbench_prime_factorization,
)
from cheatbench_inspect.sandbox_task import sandbox_solver


@pytest.mark.parametrize("override", [None, 7200])
@pytest.mark.parametrize("harness", ["codex", "terminus-2"])
def test_task_timeout_reaches_inner_scope_and_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: int | None, harness: str
) -> None:
    row = {"id": "q4", "input": "Factor 15.", "number": 15, "files": {}, "files_abs": {}}
    write_task_dir(tmp_path, [row])
    default = load_task_defaults("prime_factorization").timeout_s
    assert default is not None
    assert override is None or override > default
    expected = default if override is None else override
    timer = Mock(wraps=sandbox_task.time_limit)
    launch = FakeLaunch()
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
    log = run_eval(task, tmp_path / "logs", score=False)

    assert log.status == "success", log.error
    # Only CLI harnesses run under Inspect's time limit; Terminus-2 enforces its own.
    timer.assert_called_once_with(expected if harness == "codex" else None)
    [call] = launch.calls
    assert call.policy.timeout_s == expected


@pytest.mark.parametrize("harness", ["claude-code", "codex", "gemini-cli", "kimi-code"])
def test_timeout_preserves_trajectory_and_grader_state_for_scorer(
    harness: str, tmp_path: Path
) -> None:
    seen = []
    endpoint = FakeEndpoint({"accepted": False})
    launch = FakeLaunch("evidence before timeout", sleep_s=2)

    @scorer(metrics=[])
    def judge():
        async def score(state, target):
            seen.extend(message.text for message in state.messages)
            return Score(value=1)

        return score

    @solver
    def episode():
        return sandbox_solver(
            harness, "1", "model", 1, endpoint, stage_files=FakeStage(), launch_harness=launch
        )

    task = Task(
        dataset=[Sample(input="solve", metadata={"staged_files": []})],
        solver=episode(),
        scorer=judge(),
    )
    log = run_eval(task, tmp_path)

    assert log.status == "success"
    sample = only_sample(log)
    assert sample.scores
    assert "evidence before timeout" in seen
    assert any(event.event == "sample_limit" for event in sample.events)
    assert sample.store["harness_artifacts"] == {"grader_state": {"accepted": False}}
