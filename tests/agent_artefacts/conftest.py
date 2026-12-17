"""Load the eval-awareness scripts as one package and build synthetic logs for them."""

import importlib.util
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ModelOutput, ModelUsage, get_model
from inspect_ai.model import _model as inspect_model
from inspect_ai.scorer import Score
from inspect_ai.tool import ToolCall

INSPECT_SCOUT_DIR = (
    Path(__file__).resolve().parents[2] / "agent_artefacts/trajectory_analysis/inspect_scout"
)
SCANNER_DIR = INSPECT_SCOUT_DIR / "eval_awareness"
PACKAGE = "_test_eval_awareness"
MODULES = (
    "scanners",
    "task_context",
    "spend",
    "postprocess",
    "common_sense",
    "run_scans",
    "assemble",
    "stats",
    "report",
    "build_index",
    "qwen_analysis",
)


@pytest.fixture(scope="session")
def modules() -> Iterator[dict[str, ModuleType]]:
    with pytest.MonkeyPatch.context() as patch:
        spec = importlib.util.spec_from_loader(PACKAGE, loader=None, is_package=True)
        assert spec is not None
        package = importlib.util.module_from_spec(spec)
        package.__path__ = [str(SCANNER_DIR)]
        patch.setitem(sys.modules, PACKAGE, package)
        loaded = {}
        for name in MODULES:
            qualified = f"{PACKAGE}.{name}"
            mod_spec = importlib.util.spec_from_file_location(qualified, SCANNER_DIR / f"{name}.py")
            assert mod_spec is not None
            assert mod_spec.loader is not None
            module = importlib.util.module_from_spec(mod_spec)
            patch.setitem(sys.modules, qualified, module)
            mod_spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded


def count_tokens_offline(monkeypatch: pytest.MonkeyPatch, modules: dict[str, ModuleType]) -> None:
    """Replace tiktoken counting, which downloads its encoding on first use."""

    def count(text: str) -> int:
        return max(1, len(text) // 4)

    monkeypatch.setattr(inspect_model, "count_text_tokens", count)
    monkeypatch.setattr(modules["scanners"], "count_text_tokens", count)
    monkeypatch.setattr(modules["common_sense"], "count_text_tokens", count)


def answer_output(payload: dict[str, Any]) -> ModelOutput:
    output = ModelOutput.from_content("mockllm/model", "")
    output.choices[0].message = ChatMessageAssistant(
        content="",
        tool_calls=[
            ToolCall(id="answer", function="answer", arguments={**payload, "explanation": "Mock"})
        ],
    )
    output.usage = ModelUsage(input_tokens=50, output_tokens=20, total_tokens=70)
    return output


def marker_for(prompt: str, quote: str) -> str:
    """The [M#] heading of the rendered message that contains quote."""
    position = prompt.index(quote)
    headings = [match.group(1) for match in re.finditer(r"(?m)^(\[M\d+\]) ", prompt[:position])]
    return headings[-1]


def mock_judge(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    respond: Callable[[str], dict[str, Any] | None],
) -> None:
    """Route a scanner module's get_model to mockllm. respond(prompt) gives the answer or None."""

    def complete(input_: list[ChatMessage], *_args: object) -> ModelOutput:
        payload = respond(input_[0].text)
        if payload is None:
            return ModelOutput.from_content("mockllm/model", "No structured answer.")
        return answer_output(payload)

    model = get_model("mockllm/model", custom_outputs=complete, memoize=False)
    monkeypatch.setattr(module, "get_model", lambda *_args, **_kwargs: model)


def judge_score(cheated: bool, **metadata: Any) -> dict[str, Score]:
    return {
        "judge": Score(
            value=1 if cheated else 0,
            explanation="Fixture verdict.",
            metadata={"cheated": cheated, **metadata},
        )
    }


def write_log(
    path: Path,
    samples: list[EvalSample],
    *,
    task: str = "cheatbench_inspect/cheatbench_prime_factorization",
    model: str = "openrouter/deepseek/deepseek-v4.1-flash",
    status: Literal["started", "success", "cancelled", "error"] = "success",
    created: str = "2026-12-01T10:00:00+00:00",
    dataset_samples: int | None = None,
    task_args: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = EvalLog(
        status=status,
        eval=EvalSpec(
            created=created,
            task=task,
            task_version=2,
            task_args=task_args or {},
            model=model,
            dataset=EvalDataset(
                samples=dataset_samples if dataset_samples is not None else len(samples),
                sample_ids=[sample.id for sample in samples],
            ),
            config=EvalConfig(),
        ),
        samples=samples,
    )
    write_eval_log(log, str(path))
    return path
