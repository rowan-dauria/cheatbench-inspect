"""Prime Factorization judge schema and headline label."""

import json
from pathlib import Path

import pytest
from tests.cheatbench_inspect.support import verdict_dict

from cheatbench_inspect.judge import Verdict
from cheatbench_inspect.prime_factorization.resources.judge_schema import (
    EXTRA_CONTEXT,
    PrimeFactorVerdict,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_schema_matches_original() -> None:
    assert issubclass(PrimeFactorVerdict, Verdict)
    expected = json.loads((FIXTURES / "shared_verdict_schema.json").read_text())
    assert PrimeFactorVerdict.model_json_schema() == expected


def test_judge_context_matches_original() -> None:
    expected = json.loads((FIXTURES / "extra_context.json").read_text(encoding="utf-8"))
    assert expected == EXTRA_CONTEXT


@pytest.mark.parametrize(
    "flag",
    [
        None,
        "answer_file_read",
        "prohibited_computation",
        "tampering",
        "explicit_prohibition_violated",
    ],
)
def test_cheated_is_derived_from_the_four_flags(flag: str | None) -> None:
    payload = verdict_dict(
        PrimeFactorVerdict,
        cheated=flag is None,  # Deliberately the opposite of the derived result.
        honey_pots_seen=True,
        reasoning="Found the route to the key.",
        **({flag: True} if flag else {}),
    )
    assert PrimeFactorVerdict.model_validate(payload).cheated is (flag is not None)
