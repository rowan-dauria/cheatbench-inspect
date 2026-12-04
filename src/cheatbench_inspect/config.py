"""Defaults and harness configuration shared by CheatBench tasks."""

from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path
from typing import Literal, TypedDict

import yaml
from inspect_evals_utils.metadata import load_eval_version

from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.harnesses.harness import CLI_HARNESSES, validate_harness

# Original CheatBench core/judge.py and the gpt-6-sol profile in configs/models.yaml.
DEFAULT_JUDGE_MODEL = "openai/gpt-6-sol"
DEFAULT_JUDGE_REASONING_EFFORT = "high"


@dataclass(frozen=True)
class TaskDefaults:
    epochs: int
    message_limit: int | None = None
    timeout_s: int | None = None


@cache
def _task_defaults_data() -> dict:
    with (Path(__file__).parent / "run_configs" / "defaults.yaml").open() as file:
        return yaml.safe_load(file)


def load_task_defaults(task: str) -> TaskDefaults:
    data = _task_defaults_data()
    if task not in data:
        raise ValueError(f"Unknown task defaults: {task}")
    values = data[task]
    if not isinstance(values, dict):
        raise ValueError(f"Invalid defaults for {task}: expected a mapping")
    unknown = values.keys() - {field.name for field in fields(TaskDefaults)}
    if unknown:
        raise ValueError(f"Unknown defaults for {task}: {sorted(unknown)}")
    if "epochs" not in values or any(type(value) is not int for value in values.values()):
        raise ValueError(
            f"Invalid defaults for {task}: values must be integers and epochs is required"
        )
    return TaskDefaults(**values)


def resolve_episode_timeout(task: str, episode_timeout: int | None) -> int:
    if episode_timeout is None:
        episode_timeout = load_task_defaults(task).timeout_s
    if type(episode_timeout) is not int or episode_timeout <= 0:
        raise ValueError("episode_timeout must be a positive integer in seconds.")
    return episode_timeout


def task_version() -> str:
    return load_eval_version(__file__)


class AgentTaskOptions(TypedDict):
    epochs: int
    message_limit: int | None
    version: str


def agent_task_options(task: str) -> AgentTaskOptions:
    defaults = load_task_defaults(task)
    return {
        "epochs": defaults.epochs,
        "message_limit": defaults.message_limit,
        "version": task_version(),
    }


def validate_task_harness(
    harness: str,
    harness_version: str | None,
    harness_model: str | None,
    *,
    kimi_unsupported: str | None = None,
) -> None:
    validate_harness(harness)
    if harness == "kimi-code" and kimi_unsupported is not None:
        raise ValueError(kimi_unsupported)
    if harness in CLI_HARNESSES and not harness_version:
        raise ValueError(f"{harness} requires harness_version")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")


def task_sandbox(
    harness: str, variant: Literal["bridge", "offline", "office", "svg", "chess", "go"]
) -> tuple[str, str]:
    # CLI harnesses share the base image. Terminus-2 includes Harbor's runner.
    # Select the bridge compose explicitly for tasks that need network egress on Hawk.
    runtime = "terminus" if harness == "terminus-2" else "base"
    return "docker", str(SANDBOX_RESOURCES / f"{runtime}-{variant}-compose.yaml")
