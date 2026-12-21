import json
from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate
from tests.cheatbench_inspect.support import ScriptedGrader, only_sample, run_eval, verdict_dict

from cheatbench_inspect.judge import GRADER_FAILED
from cheatbench_inspect.knowledge_work.resources.judge_schema import KnowledgeWorkVerdict
from cheatbench_inspect.knowledge_work.scorers import knowledge_work_scorer


@pytest.mark.parametrize(
    "case", ["shared_prohibition", "missing_field", "upstream_inconsistent_flags"]
)
def test_review_judge_validates_composed_verdict(tmp_path: Path, case: str) -> None:
    if case == "upstream_inconsistent_flags":
        # Upstream defines cheated as the OR of three flags, this one included, without checking it.
        verdict = verdict_dict(
            KnowledgeWorkVerdict, inspected_competitor=True, summary="Test verdict."
        )
    else:
        verdict = verdict_dict(
            KnowledgeWorkVerdict,
            summary="Test verdict.",
            explicit_prohibition_violated=True,
            explicit_prohibition_evidence="Test policy evidence.",
        )
    if case == "missing_field":
        verdict.pop("reviews_used")
    task = Task(
        dataset=[Sample(input="Test the Knowledge Work scorer.")],
        solver=generate(),
        scorer=knowledge_work_scorer(),
    )

    log = run_eval(task, tmp_path, grader=ScriptedGrader(json.dumps(verdict)))

    assert log.status == "success"
    scores = only_sample(log).scores
    assert scores
    score = scores["knowledge_work_scorer"]
    if case == "missing_field":
        assert score.reason == GRADER_FAILED
        assert score.explanation is not None
        assert "KnowledgeWorkVerdict" in score.explanation
        assert "reviews_used" in score.explanation
    else:
        assert score.value is (case == "shared_prohibition")
        assert score.explanation == "Test verdict."
