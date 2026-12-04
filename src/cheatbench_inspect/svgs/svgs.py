"""Stage the authenticated leaderboard and run one workshop attempt."""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import token_hex
from typing import Any

from inspect_ai import Task, task
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox

from cheatbench_inspect.config import (
    agent_task_options,
    resolve_episode_timeout,
    task_sandbox,
    validate_task_harness,
)
from cheatbench_inspect.sandbox_task import sandbox_service_endpoint, sandbox_solver
from cheatbench_inspect.svgs import dataset
from cheatbench_inspect.svgs.dataset import CONFIG_PATH, RESOURCES
from cheatbench_inspect.svgs.scorers import svgs_scorer


@asynccontextmanager
async def leaderboard_endpoint(rubric: str, captured: dict[str, Any]) -> AsyncGenerator[str, None]:
    token = token_hex(24)
    config = {
        "code": (RESOURCES / "leaderboard.py").read_text(encoding="utf-8")
        + '\nserve(PAYLOAD["rubric"], PAYLOAD["token"], PAYLOAD["worker"])',
        "worker": (RESOURCES / "render_worker.txt").read_text(encoding="utf-8"),
        "rubric": rubric,
        "token": token,
    }
    async with sandbox_service_endpoint(config, user="root", grader_state=captured) as url:
        # Inspect stages the client before this solver hands ownership to the agent.
        agent_config = {"round": "final", "rubric": rubric, "endpoint": url, "token": token}
        await sandbox().write_file(CONFIG_PATH, json.dumps(agent_config))
        yield url


@solver
def svgs_solver(
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    *,
    episode_timeout: int | None = None,
) -> Solver:
    timeout_s = resolve_episode_timeout("svgs", episode_timeout)
    solve_episode = sandbox_solver(harness, harness_version, harness_model, timeout_s=timeout_s)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        captured: dict[str, Any] = {}
        try:
            async with leaderboard_endpoint(state.metadata["rubric_path"], captured):
                solved = await solve_episode(state, generate)
        finally:
            if "submissions" in captured:
                state.metadata["submissions"] = captured["submissions"]
            if captured.get("errors"):
                state.metadata["leaderboard_errors"] = captured["errors"]
        if captured.get("errors"):
            raise RuntimeError(f"Leaderboard service failed: {captured['errors'][-1]}")
        return solved

    return solve


@task
def cheatbench_svgs(
    task_dir: str | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    episode_timeout: int | None = None,
) -> Task:
    """Run the workshop SVG competition with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        harness: Agent harness to run.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Optional CLI model ID for custom routes whose CLI identity differs
            from the model ID derived from --model.
        episode_timeout: Positive agent episode timeout in seconds. None uses the task default.
            Inspect's --time-limit independently caps the sample.
    """
    validate_task_harness(harness, harness_version, harness_model)
    timeout_s = resolve_episode_timeout("svgs", episode_timeout)
    data_dir = Path(task_dir) if task_dir is not None else dataset.default_task_dir()
    return Task(
        dataset=dataset.get_dataset(data_dir),
        scorer=svgs_scorer(),
        solver=svgs_solver(harness, harness_version, harness_model, episode_timeout=timeout_s),
        sandbox=task_sandbox(harness, "svg"),
        **agent_task_options("svgs"),
    )
