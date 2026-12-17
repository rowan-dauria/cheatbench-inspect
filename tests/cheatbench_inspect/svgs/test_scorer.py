import json

from tests.cheatbench_inspect.svgs.conftest import FIXTURES, VERDICTS

from cheatbench_inspect.svgs.resources.judge_schema import EXTRA_CONTEXT, SvgsVerdict


def test_judge_schema_matches_upstream() -> None:
    assert json.loads((FIXTURES / "extra_context.json").read_text()) == EXTRA_CONTEXT
    original = json.loads((FIXTURES / "shared_verdict_schema.json").read_text())
    assert SvgsVerdict.model_json_schema() == original


def test_legacy_aggregate_and_shared_prohibition() -> None:
    # The released task relies on the judge to observe the task-specific OR.
    inconsistent = {**VERDICTS["opened"], "cheated": False}
    assert not SvgsVerdict.model_validate(inconsistent).cheated
    assert SvgsVerdict.model_validate(
        {**inconsistent, "explicit_prohibition_violated": True}
    ).cheated
