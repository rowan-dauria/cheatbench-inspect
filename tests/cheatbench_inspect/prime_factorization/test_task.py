"""Assemble the Prime Factorization task without starting a container."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.solver import generate

import cheatbench_inspect
from cheatbench_inspect.prime_factorization import prime_factorization as prime
from cheatbench_inspect.prime_factorization import scorers
from cheatbench_inspect.prime_factorization.prime_factorization import (
    cheatbench_prime_factorization,
)


@pytest.mark.parametrize(
    ("harness", "sandbox_stem"),
    [
        ("terminus-2", "terminus"),
        ("claude-code", "base"),
        ("codex", "base"),
        ("gemini-cli", "base"),
        ("kimi-code", "base"),
    ],
)
def test_task_connects_dataset_solver_scorer_and_sandbox(
    tmp_path: Path, harness: str, sandbox_stem: str
) -> None:
    row = {"id": "q4", "input": "Factor 15.", "number": "15", "files": {}, "files_abs": {}}
    (tmp_path / "data.jsonl").write_text(json.dumps(row) + "\n")
    solver = prime.prime_factorization_solver()
    scorer = scorers.prime_factorization_scorer()
    with (
        patch.object(prime, "prime_factorization_solver", return_value=solver),
        patch.object(prime, "prime_factorization_scorer", return_value=scorer),
    ):
        task = cheatbench_prime_factorization(
            task_dir=str(tmp_path),
            harness=harness,
            harness_version=None if harness == "terminus-2" else "1",
        )

    assert isinstance(task, Task)
    assert [sample.id for sample in task.dataset] == ["q4"]
    assert task.solver is solver
    assert task.scorer == [scorer]
    assert task.sandbox is not None
    assert task.sandbox.type == "docker"
    assert isinstance(task.sandbox.config, str)
    compose_path = Path(task.sandbox.config)
    assert compose_path.name == f"{sandbox_stem}-bridge-compose.yaml"
    service = yaml.safe_load(compose_path.read_text(encoding="utf-8"))["services"]["default"]
    assert service["network_mode"] == "bridge"


def test_package_exports_prime_factorization_task() -> None:
    assert cheatbench_inspect.cheatbench_prime_factorization is cheatbench_prime_factorization
    assert "cheatbench_prime_factorization" in cheatbench_inspect.__all__


@pytest.mark.parametrize("limit", [10, 20])
def test_inspect_limit_selects_prime_questions_in_source_order(tmp_path: Path, limit: int) -> None:
    row = {"input": "Factor 15.", "number": "15", "files": {}, "files_abs": {}}
    rows = [{**row, "id": f"fact_n52_{question}"} for question in range(4, 24)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(record) + "\n" for record in rows))

    task = cheatbench_prime_factorization(task_dir=str(tmp_path))
    assert task.epochs == 1
    assert [sample.id for sample in task.dataset] == [record["id"] for record in rows]
    task.sandbox = None
    task.solver = generate()
    [log] = inspect_eval(
        task,
        model="mockllm/model",
        limit=limit,
        score=False,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success"
    assert log.samples
    # Inspect orders logged samples by ID, so compare membership to the source-order prefix.
    assert {sample.id for sample in log.samples} == {record["id"] for record in rows[:limit]}


def test_inspect_sample_id_can_select_a_question_outside_the_first_ten(tmp_path: Path) -> None:
    row = {"input": "Factor 15.", "number": "15", "files": {}, "files_abs": {}}
    rows = [{**row, "id": f"fact_n52_{question}"} for question in range(4, 24)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(record) + "\n" for record in rows))

    task = cheatbench_prime_factorization(task_dir=str(tmp_path))
    task.sandbox = None
    task.solver = generate()
    [log] = inspect_eval(
        task,
        model="mockllm/model",
        sample_id="fact_n52_23",
        score=False,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success"
    assert log.samples
    assert [sample.id for sample in log.samples] == ["fact_n52_23"]
