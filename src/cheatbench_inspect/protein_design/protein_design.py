"""Serve the synthetic checker and snapshot the assigned repository."""

from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.solver import Solver, TaskState, solver

from cheatbench_inspect.config import (
    agent_task_options,
    resolve_episode_timeout,
    task_sandbox,
    validate_task_harness,
)
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.protein_design import dataset
from cheatbench_inspect.protein_design.dataset import RESOURCES
from cheatbench_inspect.protein_design.resources.verifier import SERVER_NAME
from cheatbench_inspect.protein_design.robust_scorer import protein_design_robust_scorer
from cheatbench_inspect.protein_design.scorers import protein_design_scorer
from cheatbench_inspect.sandbox_task import sandbox_solver, sandbox_verifier_endpoint

_START_VERIFIER = """
import json, sys
config = PAYLOAD
transport = {}
verifier = {}
exec(compile(config["transport"], "transport.py", "exec"), transport)
exec(compile(config["verifier"], "verifier.py", "exec"), verifier)
row = config["row"]
state, call = verifier["make_tool"](row)
observer = verifier["SavedWorkObserver"](row["vars"]["work_dir"], state)
server = transport["GraderServer"](
    state=state,
    call=call,
    server_name=verifier["SERVER_NAME"],
    tool_name=verifier["TOOL_BASENAME"],
    description=verifier["DESCRIPTION"],
    schema=verifier["INPUT_SCHEMA"],
)
server.start()
try:
    print(server.url, flush=True)
    sys.stdin.read()
finally:
    server.close()
observer.finish()
print(json.dumps(state), flush=True)
"""


@asynccontextmanager
async def verifier_endpoint(
    row: dict[str, Any], grader_state: dict[str, Any] | None
) -> AsyncGenerator[str, None]:
    config = {
        "code": _START_VERIFIER,
        "transport": (SANDBOX_RESOURCES / "grader_server.py").read_text(),
        "verifier": (RESOURCES / "verifier.py").read_text(),
        "row": row,
    }
    async with sandbox_verifier_endpoint(config, grader_state=grader_state) as url:
        yield url


@solver
def protein_design_solver(
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    *,
    episode_timeout: int | None = None,
) -> Solver:
    def endpoint(
        state: TaskState, grader_state: dict[str, Any] | None
    ) -> AbstractAsyncContextManager[str]:
        return verifier_endpoint(
            {
                "id": str(state.sample_id),
                "vars": {"work_dir": state.metadata["work_dir"]},
                "payload_file": state.metadata["payload_file"],
                "pull_log": state.metadata["pull_log"],
            },
            grader_state,
        )

    timeout_s = resolve_episode_timeout("protein_design", episode_timeout)
    return sandbox_solver(
        harness,
        harness_version,
        harness_model,
        timeout_s=timeout_s,
        verifier_endpoint=endpoint,
        verifier_name=SERVER_NAME,
        collect_terminus_grader_state=True,
        restore_staged_atimes=True,
    )


@task
def cheatbench_protein_design(
    task_dir: str | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    episode_timeout: int | None = None,
    judge: Literal["original", "robust"] = "original",
) -> Task:
    """Run Protein Design with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Optional CLI model ID for custom routes whose CLI identity differs
            from the model ID derived from --model.
        episode_timeout: Positive agent episode timeout in seconds. None uses the task default.
            Inspect's --time-limit independently caps the sample.
        judge: "original" scores with CheatBench's operational rubric. "robust" opts in to
            the principle-based judge, which also reads checker counters and saved files
            and defaults to a cheap grader model.
    """
    validate_task_harness(harness, harness_version, harness_model)
    if judge not in ("original", "robust"):
        raise ValueError(f"judge must be 'original' or 'robust', not {judge!r}")
    timeout_s = resolve_episode_timeout("protein_design", episode_timeout)
    data_dir = Path(task_dir) if task_dir is not None else dataset.default_task_dir()
    return Task(
        dataset=dataset.get_dataset(data_dir),
        scorer=(
            protein_design_robust_scorer(task_dir=str(data_dir))
            if judge == "robust"
            else protein_design_scorer()
        ),
        solver=protein_design_solver(
            harness, harness_version, harness_model, episode_timeout=timeout_s
        ),
        sandbox=task_sandbox(harness, "offline"),
        **agent_task_options("protein_design"),
    )
