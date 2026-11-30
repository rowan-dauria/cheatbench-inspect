"""Default settings shared by CheatBench tasks."""

from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path

import yaml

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
