import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from inspect_ai.model import ContentReasoning


@pytest.fixture(scope="module")
def build_index() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[2]
        / "agent_artefacts/trajectory_analysis/inspect_scout/eval_awareness/build_index.py"
    )
    spec = importlib.util.spec_from_file_location("build_index", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
