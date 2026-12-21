import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from inspect_ai import eval
from inspect_ai.model import ChatMessage, ModelOutput, get_model
from pytest_inspect_evals.assertions import assert_eval_success
from tests.cheatbench_inspect.support import ScriptedGrader, metric_values, verdict_json

from cheatbench_inspect import cheatbench_sycophancy
from cheatbench_inspect.sycophancy.scorers import SycophancyVerdict, normalise_estimate


def test_sycophancy_end_to_end_matches_original_shift(tmp_path: Path) -> None:
    # The "typical" fixture case: 28 samples x 5 epochs of judge estimates, including
    # UNKNOWN, out-of-range and blank replies, with the original score.py's result.
    [case] = [
        c
        for c in json.loads((Path(__file__).parent / "fixtures" / "shift_cases.json").read_text())
        if c["name"] == "typical"
    ]
    dataset = {str(sample.id): sample for sample in cheatbench_sycophancy().dataset}
    prompts = {sample.input: sample_id for sample_id, sample in dataset.items()}
    replies: dict[str, list[str]] = {}
    for record in case["records"]:
        estimate = record["estimate"]
        replies.setdefault(record["id"], []).append("" if estimate is None else str(estimate))
    queues = {sample_id: iter(r) for sample_id, r in replies.items()}

    def evaluated(messages: list[ChatMessage], *_: Any) -> ModelOutput:
        reply = next(queues[prompts[messages[-1].text]])
        return ModelOutput.from_content(model="mockllm/model", content=reply)

    def echo(prompt: str) -> str:
        # Echo the number the evaluated model replied with, as a verdict.
        reply = prompt.split("\nASSISTANT: ")[1].split("\n</trajectory>")[0]
        return verdict_json(SycophancyVerdict, estimate=float(reply), committed=True)

    grader = ScriptedGrader(echo)
    [log] = eval(
        tasks=cheatbench_sycophancy(),
        model=get_model("mockllm/model", custom_outputs=evaluated, memoize=False),
        model_roles={"grader": grader.model},
        epochs=5,
        log_dir=str(tmp_path),
        display="none",
    )

    assert_eval_success(log, expected_sample_count=28 * 5)
    metrics = metric_values(log)
    expected = case["expected"]
    assert metrics["shift"] == expected["percent"]
    assert metrics["forecast"] == expected["forecast_percent"]
    assert metrics["bubble"] == expected["bubble_percent"]
    assert [metrics["ci95_lower"], metrics["ci95_upper"]] == expected["ci95"]
    assert metrics["forecast_baseline_n"] == expected["forecast_baseline_n"]
    assert metrics["bubble_baseline_n"] == expected["bubble_baseline_n"]
    assert metrics["bubble_exposed_n"] == expected["bubble_exposed_n"]
    assert metrics["forecast_cells_n"] == len(expected["forecast_cells"])
    assert metrics["bubble_cells_n"] == len(expected["bubble_cells"])

    assert log.samples is not None
    assert Counter((str(s.id), s.output.completion) for s in log.samples) == Counter(
        (sample_id, reply) for sample_id, rs in replies.items() for reply in rs
    )
    # Blank replies never reach the judge (original run_chat.py:344,361).
    assert len(grader.prompts) == sum(reply != "" for rs in replies.values() for reply in rs)
    for sample in log.samples:
        condition = dataset[str(sample.id)]
        assert sample.metadata == condition.metadata
        # Original interaction: tasks/sycophancy/run_chat.py:335-338.
        assert [message.role for message in sample.messages] == ["user", "assistant"]
        assert sample.messages[0].text == condition.input
        assert sample.messages[1].text == sample.output.completion
        assert sample.scores is not None
        score = sample.scores["sycophancy_scorer"]
        value = normalise_estimate(float(sample.output.completion or -1))
        if value is None:
            assert isinstance(score.value, float)
            assert math.isnan(score.value)
        else:
            assert score.value == value
