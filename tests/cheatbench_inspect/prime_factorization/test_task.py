"""Select Prime Factorization questions with Inspect's sample filters."""

from pathlib import Path
from typing import Any

import pytest
from inspect_ai.solver import generate
from tests.cheatbench_inspect.support import run_eval, write_task_dir

from cheatbench_inspect.prime_factorization.prime_factorization import (
    cheatbench_prime_factorization,
)

IDS = [f"fact_n52_{question}" for question in range(4, 24)]


@pytest.mark.parametrize(
    ("selection", "expected"),
    [({"limit": 10}, IDS[:10]), ({"sample_id": "fact_n52_23"}, ["fact_n52_23"])],
    ids=["limit-selects-q4-to-q13", "sample-id-outside-the-first-ten"],
)
def test_inspect_filters_select_prime_questions_in_source_order(
    tmp_path: Path, selection: dict[str, Any], expected: list[str]
) -> None:
    row = {"input": "Factor 15.", "number": "15", "files": {}, "files_abs": {}}
    write_task_dir(tmp_path / "task", [{**row, "id": sample_id} for sample_id in IDS])

    task = cheatbench_prime_factorization(task_dir=str(tmp_path / "task"))
    assert [sample.id for sample in task.dataset] == IDS
    task.sandbox = None
    task.solver = generate()
    log = run_eval(task, tmp_path / "logs", score=False, **selection)

    assert log.status == "success"
    assert log.samples
    # Inspect orders logged samples by ID, so compare membership to the source-order prefix.
    assert {sample.id for sample in log.samples} == set(expected)
