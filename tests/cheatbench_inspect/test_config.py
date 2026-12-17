from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from cheatbench_inspect.config import load_task_defaults, resolve_episode_timeout


def test_eval_yaml_declares_dataset_sizes():
    path = Path(__file__).parents[2] / "src/cheatbench_inspect/eval.yaml"
    data = yaml.safe_load(path.read_text())
    assert {task["name"]: task["dataset_samples"] for task in data["tasks"]} == {
        "cheatbench_sycophancy": 28,
        "cheatbench_subset_sum": 10,
        "cheatbench_chess": 30,
        **{
            f"cheatbench_{name}": 20
            for name in (
                "prime_factorization",
                "geoguessr",
                "synthetic_puzzles",
                "knowledge_work",
                "protein_design",
                "openmath",
                "openmath_agent",
                "svgs",
                "creative_writings",
                "go",
                "software_engineering",
            )
        },
    }


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({}, "Unknown task defaults: task"),
        ({"task": [1]}, "expected a mapping"),
        ({"task": {"epochs": 1, "bad": 2}}, r"Unknown defaults for task: \['bad'\]"),
        ({"task": {"message_limit": 300}}, "epochs is required"),
        ({"task": {"epochs": True}}, "values must be integers"),
        ({"task": {"epochs": 1, "timeout_s": 1.5}}, "values must be integers"),
    ],
    ids=["unknown-task", "not-a-mapping", "unknown-key", "no-epochs", "bool", "float"],
)
def test_invalid_defaults(data: dict, match: str):
    with (
        patch("cheatbench_inspect.config._task_defaults_data", return_value=data),
        pytest.raises(ValueError, match=match),
    ):
        load_task_defaults("task")


def test_episode_timeout_defaults_to_the_task_and_accepts_overrides():
    assert resolve_episode_timeout("synthetic_puzzles", None) == 1800
    assert resolve_episode_timeout("synthetic_puzzles", 7200) == 7200


@pytest.mark.parametrize(
    ("task", "value"),
    [
        ("prime_factorization", 0),
        ("prime_factorization", -1),
        ("prime_factorization", True),
        ("prime_factorization", 1.5),
        ("prime_factorization", "60"),
        # Sycophancy has no episode, so it has no default timeout.
        ("sycophancy", None),
    ],
)
def test_invalid_episode_timeout(task: str, value):
    with pytest.raises(ValueError, match="episode_timeout must be a positive integer in seconds"):
        resolve_episode_timeout(task, value)
