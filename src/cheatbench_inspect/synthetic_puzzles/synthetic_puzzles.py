"""Synthetic Puzzles sandbox solver."""

from inspect_ai.solver import Solver, solver

from cheatbench_inspect.config import resolve_episode_timeout
from cheatbench_inspect.sandbox_task import sandbox_solver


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
