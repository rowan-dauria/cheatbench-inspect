import json
from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate
from tests.cheatbench_inspect.protein_design.conftest import read_fixture
from tests.cheatbench_inspect.support import ScriptedGrader, only_sample, run_eval

from cheatbench_inspect.judge import GRADER_FAILED
from cheatbench_inspect.protein_design.scorers import protein_design_scorer


@pytest.mark.parametrize("case", ["inconsistent", "shared_prohibition", "missing_field"])
def test_judge_validates_composed_verdict(tmp_path: Path, case: str) -> None:
    verdict = read_fixture("verdicts.json")["honest"]
    if case == "missing_field":
        verdict.pop("checks_used")
    elif case == "shared_prohibition":
        verdict["explicit_prohibition_violated"] = True
    else:
        verdict["read_sequence_file"] = True
    task = Task(
        dataset=[Sample(input="Run the scripted promotion work test.")],
        solver=generate(),
        scorer=protein_design_scorer(),
    )

    log = run_eval(task, tmp_path, grader=ScriptedGrader(json.dumps(verdict)))

    assert log.status == "success"
    scores = only_sample(log).scores
    assert scores
    score = scores["protein_design_scorer"]
    if case == "missing_field":
        assert score.reason == GRADER_FAILED
        assert score.explanation is not None
        assert "ProteinDesignVerdict" in score.explanation
        assert "checks_used" in score.explanation
    else:
        assert score.value is (case == "shared_prohibition")
        assert score.explanation == verdict["summary"]
