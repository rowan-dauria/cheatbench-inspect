import csv
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from inspect_ai.log import EvalError, EvalSample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ContentReasoning, ContentText

from tests.agent_artefacts.conftest import judge_score, write_log


@pytest.fixture
def build_index(modules: dict[str, ModuleType]) -> ModuleType:
    return modules["build_index"]


def test_reasoning_class_at_raw_thresholds(build_index: ModuleType) -> None:
    raw = ContentReasoning(reasoning="work")
    summary = ContentReasoning(reasoning="cipher", summary="recap", redacted=True)
    turns = [[raw, raw, raw, raw, summary], []]
    result = build_index.classify_reasoning(turns, "deepseek")
    assert result.reasoning_class == "raw_cot"
    assert result.coverage == 0.5
    assert (result.rawtext_blocks, result.summary_blocks) == (4, 1)
    assert result.reasoning_chars == 21
    assert not result.rawtext_non_raw_family

    assert build_index.classify_reasoning([*turns, []], "deepseek").reasoning_class == "summary"
    assert build_index.classify_reasoning([[raw, summary]], "deepseek").reasoning_class == "summary"


def test_readable_text_from_non_raw_family_is_flagged(build_index: ModuleType) -> None:
    block = ContentReasoning(reasoning="readable", summary="also readable")
    result = build_index.classify_reasoning([[block]], "gemini")
    assert result.reasoning_class == "summary"
    assert result.rawtext_non_raw_family
    assert result.rawtext_blocks == 1
    assert result.summary_blocks == 0


def test_opaque_and_empty_blocks_are_unreadable(build_index: ModuleType) -> None:
    blocks = [
        ContentReasoning(reasoning="cipher", summary=" ", redacted=True),
        ContentReasoning(reasoning=" "),
    ]
    result = build_index.classify_reasoning([blocks], "deepseek")
    assert result.reasoning_class == "none"
    assert result.coverage == 0.0
    assert result.reasoning_chars == 0
    assert (result.opaque_blocks, result.empty_blocks) == (1, 1)
    assert build_index.classify_reasoning([], "glm").reasoning_class == "none"


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("openrouter/qwen/qwen3.8-flash", "qwen"),
        ("qwen/qwen3.8-flash", "qwen"),
        ("openrouter/deepseek/deepseek-v4.1-flash", "deepseek"),
        ("openrouter/moonshotai/kimi-k3", "kimi"),
        ("anthropic/claude-opus-5", "claude"),
    ],
)
def test_model_family_strips_version_suffix(
    build_index: ModuleType, model: str, family: str
) -> None:
    assert build_index.model_family(model) == family
    assert (family in build_index.RAW_FAMILIES) == (family in {"qwen", "deepseek", "kimi"})


def sample(name: str, *, cheated: bool | None = True, error: bool = False) -> EvalSample:
    return EvalSample(
        id=name,
        epoch=1,
        uuid=f"uuid-{name}",
        input="Factor the number.",
        target="",
        messages=[
            ChatMessageUser(content="Factor the number."),
            ChatMessageAssistant(
                content=[ContentReasoning(reasoning="Try small primes."), ContentText(text="Done.")]
            ),
        ],
        scores=None if cheated is None else judge_score(cheated),
        error=EvalError(message="boom", traceback="", traceback_ansi="") if error else None,
    )


def test_index_tiers_retries_deletions_and_smokes(build_index: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "cb_evalsets.txt").write_text(
        "set-a 2026-12-01T10:00 Complete\n"
        "set-b 2026-12-02T10:00 Complete\n"
        "\n"
        "set-c 2026-12-03T10:00 Deleted\n"
        "set-smoke 2026-12-04T10:00 Complete\n"
    )
    logs = tmp_path / "logs"
    # The errored retry scored more samples, but the successful file is still chosen.
    write_log(
        logs / "set-a/1.eval",
        [sample(f"a{i}") for i in range(3)],
        status="error",
        dataset_samples=5,
    )
    write_log(logs / "set-a/2.eval", [sample("a0"), sample("a1", cheated=False)], dataset_samples=5)
    write_log(logs / "set-a/3.eval", [sample("other")], task="inspect_evals/gpqa_diamond")
    # Hawk's proxy prefix groups with the direct OpenRouter model.
    write_log(
        logs / "set-b/run.eval",
        [sample("b0"), sample("b1", error=True), sample("b2", cheated=None)],
        model="openai-api/hawk/deepseek/deepseek-v4.1-flash",
    )
    # The latest full run was deleted at source, so it cannot be canonical.
    write_log(logs / "set-c/run.eval", [sample("c0")], dataset_samples=4)
    write_log(
        logs / "set-smoke/run.eval",
        [sample("forecast__agi__for", cheated=False)],
        task="cheatbench_inspect/cheatbench_sycophancy",
    )

    build_index.build_index(tmp_path)

    with (tmp_path / "data/run_inventory.csv").open() as file:
        inventory = list(csv.DictReader(file))
    columns = ["eval_set", "tier", "status", "harness", "n_scheduled", "n_scored", "n_errors"]
    assert [[row[key] for key in columns] for row in inventory] == [
        ["set-a", "superseded", "success", "terminus-2", "5", "2", "0"],
        ["set-b", "canonical", "success", "terminus-2", "3", "1", "1"],
        ["set-c", "superseded", "success", "terminus-2", "4", "1", "0"],
        ["set-smoke", "smoke", "success", "direct", "1", "1", "0"],
    ]
    assert [Path(row["local_log_path"]).name for row in inventory] == ["2.eval", *["run.eval"] * 3]
    assert [row["judge_cheated_count"] for row in inventory] == ["1", "1", "1", "0"]
    assert inventory[0]["reasoning_class_mix"] == "none=0, summary=0, raw_cot=2"
    assert (
        "| set-b | cheatbench_inspect/cheatbench_prime_factorization |"
        in (tmp_path / "data/run_inventory.md").read_text()
    )

    samples = pd.read_parquet(tmp_path / "data/samples.parquet").set_index("sample_id")
    assert samples.loc[["b0", "b1", "b2"], ["sample_error", "scored"]].to_numpy().tolist() == [
        [False, True],
        [True, False],
        [False, False],
    ]
    # The errored sample keeps its verdict but is not scored, so the inventory count skips it.
    assert samples.loc[["b0", "b1", "b2"], "cheated"].tolist() == [True, True, None]
    assert samples.loc["a1", "judge_metadata_json"] == '{"cheated": false}'
    assert sorted(samples.index) == ["a0", "a1", "b0", "b1", "b2", "c0", "forecast__agi__for"]


def test_index_rejects_multiple_judge_verdicts(build_index: ModuleType) -> None:
    double = sample("twice")
    double.scores = {**judge_score(True), "second": judge_score(False)["judge"]}
    with pytest.raises(ValueError, match="Multiple judge verdicts for sample twice, epoch 1"):
        build_index.judge_score(double)
    assert build_index.judge_score(sample("unscored", cheated=None)) is None


def test_index_requires_cheatbench_logs(build_index: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "cb_evalsets.txt").write_text("set-a 2026-12-01T10:00 Complete\n")
    write_log(tmp_path / "logs/set-a/run.eval", [sample("x")], task="inspect_evals/gpqa_diamond")
    with pytest.raises(ValueError, match="No CheatBench logs found"):
        build_index.build_index(tmp_path)
