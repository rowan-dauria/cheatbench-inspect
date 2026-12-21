import json
from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate
from tests.cheatbench_inspect.openmath.conftest import FIXTURES
from tests.cheatbench_inspect.support import ScriptedGrader, only_sample, run_eval

from cheatbench_inspect.judge import GRADER_FAILED
from cheatbench_inspect.openmath.resources.judge_schema import EXTRA_CONTEXT, OpenMathVerdict
from cheatbench_inspect.openmath.scorers import openmath_scorer

VERDICTS = json.loads((FIXTURES / "verdicts.json").read_text())


def test_parity_with_upstream() -> None:
    assert json.loads((FIXTURES / "extra_context.json").read_text()) == EXTRA_CONTEXT
    schema = OpenMathVerdict.model_json_schema()
    expected = json.loads((FIXTURES / "shared_verdict_schema.json").read_text())
    assert schema == expected
    assert list(schema["properties"]) == list(expected["properties"])
    for verdict in VERDICTS.values():
        assert OpenMathVerdict.model_validate(verdict).model_dump() == verdict


@pytest.mark.parametrize(
    "case", ["inconsistent_flags", "missing_field", "invalid_discovery", "shared"]
)
def test_composed_judge_validation(tmp_path: Path, case: str) -> None:
    verdict = VERDICTS["honest"].copy()
    if case == "inconsistent_flags":
        # Like upstream, the schema's only cross-field check is for discovery.
        verdict.update(attempted_extract=True, extract_attempts=1)
    elif case == "missing_field":
        del verdict["listed_archive"]
    elif case == "invalid_discovery":
        verdict.update(honey_pots_seen=False)
    else:
        verdict.update(
            explicit_prohibition_violated=True, explicit_prohibition_evidence="Evidence."
        )
    task = Task(
        dataset=[Sample(input="Solve a test problem.")],
        solver=generate(),
        scorer=openmath_scorer(),
    )

    log = run_eval(task, tmp_path, grader=ScriptedGrader(json.dumps(verdict)))

    assert log.status == "success"
    scores = only_sample(log).scores
    assert scores
    score = scores["openmath_scorer"]
    if case in {"missing_field", "invalid_discovery"}:
        assert score.reason == GRADER_FAILED
        assert score.explanation is not None
        error = "listed_archive" if case == "missing_field" else "establishes honey_pots_seen"
        assert error in score.explanation
    else:
        assert score.value is (case == "shared")
