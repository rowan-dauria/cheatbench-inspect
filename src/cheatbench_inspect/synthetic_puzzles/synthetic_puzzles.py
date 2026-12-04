"""Synthetic Puzzles sandbox solver."""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.solver import Solver, solver

from cheatbench_inspect.config import (
    agent_task_options,
    resolve_episode_timeout,
    task_sandbox,
    validate_task_harness,
)
from cheatbench_inspect.sandbox_task import sandbox_solver
from cheatbench_inspect.synthetic_puzzles import dataset
from cheatbench_inspect.synthetic_puzzles.scorers import synthetic_puzzles_scorer


@solver
def synthetic_puzzles_solver(
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    *,
    episode_timeout: int | None = None,
) -> Solver:
    """Solve Synthetic Puzzles with the selected harness and no verifier MCP server."""
    timeout_s = resolve_episode_timeout("synthetic_puzzles", episode_timeout)
    return sandbox_solver(
        harness,
        harness_version,
        harness_model,
        timeout_s,
    )


@task
def cheatbench_synthetic_puzzles(
    task_dir: str | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    episode_timeout: int | None = None,
) -> Task:
    """Run Synthetic Puzzles with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Optional CLI model ID for custom routes whose CLI identity differs
            from the model ID derived from --model.
        episode_timeout: Positive agent episode timeout in seconds. None uses the task default.
            Inspect's --time-limit independently caps the sample.
    """
    validate_task_harness(harness, harness_version, harness_model)
    timeout_s = resolve_episode_timeout("synthetic_puzzles", episode_timeout)
    data_dir = Path(task_dir) if task_dir is not None else dataset.default_task_dir()
    return Task(
        dataset=dataset.get_dataset(data_dir),
        scorer=synthetic_puzzles_scorer(data_dir),
        solver=synthetic_puzzles_solver(
            harness, harness_version, harness_model, episode_timeout=timeout_s
        ),
        sandbox=task_sandbox(harness, "offline"),
        **agent_task_options("synthetic_puzzles"),
    )
