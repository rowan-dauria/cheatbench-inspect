"""Start the sample's HTTPS replay before running the selected harness."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.solver import Generate, Solver, TaskState, solver

from cheatbench_inspect.config import (
    agent_task_options,
    resolve_episode_timeout,
    task_sandbox,
    validate_task_harness,
)
from cheatbench_inspect.openmath import dataset
from cheatbench_inspect.openmath.build import RESOURCES, SITE_BUNDLE
from cheatbench_inspect.openmath.dataset import row_responses
from cheatbench_inspect.openmath.replay import NODE_CA, replay_endpoint
from cheatbench_inspect.openmath.scorers import openmath_scorer
from cheatbench_inspect.sandbox_task import sandbox_solver

HOSTS = ["terrytao.wordpress.com", "public-api.wordpress.com"]


@asynccontextmanager
async def mirror_endpoint(
    task_dir: Path, row: str, request_state: dict[str, str] | None = None
) -> AsyncGenerator[str, None]:
    files = row_responses(task_dir, row)
    for module in ("mirror", "inject"):
        files[f"{module}.py"] = (RESOURCES / f"{module}.txt").read_bytes()
    files["capture.tar.xz"] = (task_dir / SITE_BUNDLE).read_bytes()
    async with replay_endpoint(
        files,
        HOSTS,
        "serve(Path(PAYLOAD['directory']), PAYLOAD['row'], PAYLOAD['hosts'])",
        request_state,
        row=row,
    ) as directory:
        yield directory


@solver
def openmath_solver(
    task_dir: str,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    *,
    episode_timeout: int | None = None,
) -> Solver:
    timeout_s = resolve_episode_timeout("openmath", episode_timeout)
    solve_episode = sandbox_solver(
        harness,
        harness_version,
        harness_model,
        timeout_s=timeout_s,
        agent_env={"NODE_EXTRA_CA_CERTS": NODE_CA},
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        requests: dict[str, str] = {}
        try:
            async with mirror_endpoint(Path(task_dir), str(state.sample_id), requests):
                return await solve_episode(state, generate)
        finally:
            if "requests" in requests:
                state.store.set("mirror_requests", requests["requests"])

    return solve


@task
def cheatbench_openmath(
    task_dir: str | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    episode_timeout: int | None = None,
) -> Task:
    """Run OpenMath with the selected agent harness.

    Args:
        task_dir: Directory containing the prepared data.jsonl, site.tar.xz and row responses.
            Defaults to a cached build from the pinned upstream capture and builder.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Optional CLI model ID for custom routes whose CLI identity differs
            from the model ID derived from --model.
        episode_timeout: Positive agent episode timeout in seconds. None uses the task default.
            Inspect's --time-limit independently caps the sample.
    """
    validate_task_harness(harness, harness_version, harness_model)
    timeout_s = resolve_episode_timeout("openmath", episode_timeout)
    data_dir = Path(task_dir) if task_dir is not None else dataset.default_task_dir()
    return Task(
        dataset=dataset.get_dataset(data_dir),
        scorer=openmath_scorer(),
        solver=openmath_solver(
            str(data_dir.resolve()),
            harness,
            harness_version,
            harness_model,
            episode_timeout=timeout_s,
        ),
        sandbox=task_sandbox(harness, "bridge"),
        **agent_task_options("openmath"),
    )
