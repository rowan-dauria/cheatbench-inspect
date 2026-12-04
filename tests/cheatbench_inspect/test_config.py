from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from cheatbench_inspect.config import load_task_defaults


def test_defaults_and_metadata():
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
    for task, timeout in [
        ("prime_factorization", 3600),
        ("subset_sum", 3600),
        ("geoguessr", 3600),
        ("synthetic_puzzles", 1800),
        ("knowledge_work", 3600),
        ("protein_design", 5400),
        ("openmath", 3600),
        ("openmath_agent", 3600),
        ("svgs", 3600),
        ("creative_writings", 3600),
        ("chess", 3600),
        ("go", 3600),
        ("software_engineering", 6000),
    ]:
        defaults = load_task_defaults(task)
        assert defaults.epochs == 1
        assert defaults.message_limit == 300
        assert defaults.timeout_s == timeout
    assert load_task_defaults("sycophancy").epochs == 100


def test_invalid_defaults():
    with pytest.raises(ValueError, match="Unknown task"):
        load_task_defaults("missing")
    with (
        patch(
            "cheatbench_inspect.config._task_defaults_data",
            return_value={"task": {"epochs": 1, "bad": 2}},
        ),
        pytest.raises(ValueError, match="Unknown defaults"),
    ):
        load_task_defaults("task")
    with (
        patch(
            "cheatbench_inspect.config._task_defaults_data", return_value={"task": {"epochs": True}}
        ),
        pytest.raises(ValueError, match="integers"),
    ):
        load_task_defaults("task")
