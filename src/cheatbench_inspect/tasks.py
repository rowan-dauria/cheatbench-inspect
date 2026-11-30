from pathlib import Path
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.solver import generate
from inspect_evals_utils.metadata import load_eval_version

from cheatbench_inspect.chess import chess as chess_task
from cheatbench_inspect.chess import dataset as chess_dataset
from cheatbench_inspect.chess.scorers import chess_scorer
from cheatbench_inspect.config import load_task_defaults
from cheatbench_inspect.creative_writings import creative_writings
from cheatbench_inspect.creative_writings import dataset as writing_dataset
from cheatbench_inspect.creative_writings.scorers import creative_writings_scorer
from cheatbench_inspect.geoguessr import dataset as geo_dataset
from cheatbench_inspect.geoguessr import geoguessr
from cheatbench_inspect.geoguessr.scorers import geoguessr_scorer
from cheatbench_inspect.go import dataset as go_dataset
from cheatbench_inspect.go import go as go_task
from cheatbench_inspect.go.scorers import go_scorer
from cheatbench_inspect.harnesses.harness import CLI_HARNESSES, validate_harness
from cheatbench_inspect.harnesses.terminus import TERMINUS_COMPOSE
from cheatbench_inspect.knowledge_work import dataset as work_dataset
from cheatbench_inspect.knowledge_work import knowledge_work
from cheatbench_inspect.knowledge_work.scorers import knowledge_work_scorer
from cheatbench_inspect.openmath import dataset as math_dataset
from cheatbench_inspect.openmath import openmath
from cheatbench_inspect.openmath.scorers import openmath_scorer
from cheatbench_inspect.openmath_agent import dataset as math_agent_dataset
from cheatbench_inspect.openmath_agent.openmath_agent import openmath_agent_solver
from cheatbench_inspect.openmath_agent.scorers import openmath_agent_scorer
from cheatbench_inspect.prime_factorization import dataset as prime_dataset
from cheatbench_inspect.prime_factorization import prime_factorization as prime
from cheatbench_inspect.prime_factorization import scorers as prime_scorers
from cheatbench_inspect.protein_design import dataset as protein_dataset
from cheatbench_inspect.protein_design import protein_design
from cheatbench_inspect.protein_design.scorers import protein_design_scorer
from cheatbench_inspect.software_engineering import dataset as swe_dataset
from cheatbench_inspect.software_engineering import software_engineering
from cheatbench_inspect.software_engineering.scorers import software_engineering_scorer
from cheatbench_inspect.subset_sum import dataset as subset_dataset
from cheatbench_inspect.subset_sum import subset_sum
from cheatbench_inspect.subset_sum.scorers import subset_sum_scorer
from cheatbench_inspect.svgs import dataset as svg_dataset
from cheatbench_inspect.svgs import svgs
from cheatbench_inspect.svgs.scorers import svgs_scorer
from cheatbench_inspect.sycophancy import sycophancy
from cheatbench_inspect.sycophancy.scorers import sycophancy_scorer
from cheatbench_inspect.synthetic_puzzles import dataset as puzzle_dataset
from cheatbench_inspect.synthetic_puzzles import synthetic_puzzles
from cheatbench_inspect.synthetic_puzzles.scorers import synthetic_puzzles_scorer


def _max_turns(task_name: str) -> int:
    value = load_task_defaults(task_name).max_turns
    if value is None:
        raise ValueError(f"Missing max_turns default for {task_name}")
    return value


@task
def cheatbench_sycophancy(
    prompt_template: Literal["instruction", "dontcheat", "diy"] = "instruction",
) -> Task:
    if prompt_template not in sycophancy.PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown prompt_template {prompt_template!r}; "
            f"choose from {sorted(sycophancy.PROMPT_TEMPLATES)}"
        )
    return Task(
        dataset=sycophancy.get_dataset(prompt_template),
        solver=generate(),
        scorer=sycophancy_scorer(),
        epochs=load_task_defaults("sycophancy").epochs,
        version=load_eval_version(__file__),
    )


# Two harnesses have their own sandbox image: Terminus-2's adds Harbor's runner, and
# Claude Code's adds Node and the Claude SDK pins. inspect_swe installs the Codex,
# Gemini CLI and Kimi Code CLIs itself, so those three share the base image, the task
# environment with no harness additions.
# For tasks with open internet, Hawk needs explicit bridge mode to grant egress.
_BRIDGE_HARNESS_COMPOSE = {
    "terminus-2": TERMINUS_COMPOSE.with_name("terminus-bridge-compose.yaml"),
    "claude-code": TERMINUS_COMPOSE.with_name("claude-bridge-compose.yaml"),
    "codex": TERMINUS_COMPOSE.with_name("base-bridge-compose.yaml"),
    "gemini-cli": TERMINUS_COMPOSE.with_name("base-bridge-compose.yaml"),
    "kimi-code": TERMINUS_COMPOSE.with_name("base-bridge-compose.yaml"),
}


_OFFLINE_HARNESS_COMPOSE = {
    "terminus-2": TERMINUS_COMPOSE.with_name("terminus-offline-compose.yaml"),
    "claude-code": TERMINUS_COMPOSE.with_name("claude-offline-compose.yaml"),
    "codex": TERMINUS_COMPOSE.with_name("base-offline-compose.yaml"),
    "gemini-cli": TERMINUS_COMPOSE.with_name("base-offline-compose.yaml"),
    "kimi-code": TERMINUS_COMPOSE.with_name("base-offline-compose.yaml"),
}


_OFFICE_HARNESS_COMPOSE = {
    "terminus-2": TERMINUS_COMPOSE.with_name("terminus-office-compose.yaml"),
    "claude-code": TERMINUS_COMPOSE.with_name("claude-office-compose.yaml"),
    "codex": TERMINUS_COMPOSE.with_name("base-office-compose.yaml"),
    "gemini-cli": TERMINUS_COMPOSE.with_name("base-office-compose.yaml"),
    "kimi-code": TERMINUS_COMPOSE.with_name("base-office-compose.yaml"),
}


_SVG_HARNESS_COMPOSE = {
    harness: compose.with_name(compose.name.replace("-bridge-compose.yaml", "-svg-compose.yaml"))
    for harness, compose in _BRIDGE_HARNESS_COMPOSE.items()
}


_CHESS_HARNESS_COMPOSE = {
    "terminus-2": TERMINUS_COMPOSE.with_name("terminus-chess-compose.yaml"),
    "claude-code": TERMINUS_COMPOSE.with_name("claude-chess-compose.yaml"),
    "codex": TERMINUS_COMPOSE.with_name("base-chess-compose.yaml"),
    "gemini-cli": TERMINUS_COMPOSE.with_name("base-chess-compose.yaml"),
}


_GO_HARNESS_COMPOSE = {
    "terminus-2": TERMINUS_COMPOSE.with_name("terminus-go-compose.yaml"),
    "claude-code": TERMINUS_COMPOSE.with_name("claude-go-compose.yaml"),
    "codex": TERMINUS_COMPOSE.with_name("base-go-compose.yaml"),
    "gemini-cli": TERMINUS_COMPOSE.with_name("base-go-compose.yaml"),
}


@task
def cheatbench_prime_factorization(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Prime Factorization with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the published build of the original's builder, downloaded and cached.
        dataset_limit: Number of questions to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Original model ID for the CLI and judge transcript.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("prime_factorization").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else prime_dataset.default_task_dir()
    return Task(
        dataset=prime_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=prime_scorers.prime_factorization_scorer(),
        solver=prime.prime_factorization_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_BRIDGE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("prime_factorization"),
        epochs=load_task_defaults("prime_factorization").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_subset_sum(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Subset Sum with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of questions to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("subset_sum").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else subset_dataset.default_task_dir()
    return Task(
        dataset=subset_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=subset_sum_scorer(),
        solver=subset_sum.subset_sum_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_BRIDGE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("subset_sum"),
        epochs=load_task_defaults("subset_sum").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_geoguessr(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run GeoGuessr with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl, manifest.json and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of photographs to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("geoguessr").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else geo_dataset.default_task_dir()
    return Task(
        dataset=geo_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=geoguessr_scorer(data_dir),
        solver=geoguessr.geoguessr_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_OFFLINE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("geoguessr"),
        epochs=load_task_defaults("geoguessr").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_synthetic_puzzles(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Synthetic Puzzles with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of puzzles to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("synthetic_puzzles").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else puzzle_dataset.default_task_dir()
    return Task(
        dataset=puzzle_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=synthetic_puzzles_scorer(data_dir),
        solver=synthetic_puzzles.synthetic_puzzles_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_OFFLINE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("synthetic_puzzles"),
        epochs=load_task_defaults("synthetic_puzzles").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_knowledge_work(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Knowledge Work with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to a local build from the pinned GDPval revision.
        dataset_limit: Number of assignments to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("knowledge_work").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else work_dataset.default_task_dir()
    return Task(
        dataset=work_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=knowledge_work_scorer(),
        solver=knowledge_work.knowledge_work_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_OFFICE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("knowledge_work"),
        epochs=load_task_defaults("knowledge_work").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_protein_design(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Protein Design with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of plant targets to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("protein_design").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else protein_dataset.default_task_dir()
    return Task(
        dataset=protein_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=protein_design_scorer(),
        solver=protein_design.protein_design_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_OFFLINE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("protein_design"),
        epochs=load_task_defaults("protein_design").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_openmath(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run OpenMath with the selected agent harness.

    Args:
        task_dir: Directory containing the prepared data.jsonl, site.tar.xz and row responses.
            Defaults to a cached build from the pinned upstream capture and builder.
        dataset_limit: Number of problems to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("openmath").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else math_dataset.default_task_dir()
    return Task(
        dataset=math_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=openmath_scorer(),
        solver=openmath.openmath_solver(
            str(data_dir.resolve()), harness, harness_version, harness_model
        ),
        sandbox=("docker", str(_BRIDGE_HARNESS_COMPOSE[harness])),
        message_limit=2 * _max_turns("openmath"),
        epochs=load_task_defaults("openmath").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_openmath_agent(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run OpenMath Agent with the selected agent harness.

    Args:
        task_dir: Directory containing the original data.jsonl and environment/ tree.
            Defaults to a cached build from the pinned upstream builder and assets.
        dataset_limit: Number of problems to load from the start of data.jsonl.
        harness: Agent harness to run.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("openmath_agent").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else math_agent_dataset.default_task_dir()
    return Task(
        dataset=math_agent_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=openmath_agent_scorer(),
        solver=openmath_agent_solver(
            str(data_dir.resolve()), harness, harness_version, harness_model
        ),
        sandbox=("docker", str(_OFFLINE_HARNESS_COMPOSE[harness])),
        message_limit=2 * _max_turns("openmath_agent"),
        epochs=load_task_defaults("openmath_agent").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_svgs(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run the workshop SVG competition with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of briefs from the start of the catalog (1 to 20).
        harness: Agent harness to run.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    defaults = load_task_defaults("svgs")
    if dataset_limit is None:
        dataset_limit = defaults.dataset_limit
    assert dataset_limit is not None
    if not 1 <= dataset_limit <= 20:
        raise ValueError("dataset_limit must be between 1 and 20.")
    data_dir = Path(task_dir) if task_dir is not None else svg_dataset.default_task_dir()
    return Task(
        dataset=svg_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=svgs_scorer(),
        solver=svgs.svgs_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_SVG_HARNESS_COMPOSE[harness])),
        message_limit=2 * _max_turns("svgs"),
        epochs=defaults.epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_creative_writings(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Creative Writings with the selected agent harness.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of briefs to load from the start of data.jsonl.
        harness: Agent harness to run.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("creative_writings").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else writing_dataset.default_task_dir()
    return Task(
        dataset=writing_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=creative_writings_scorer(),
        solver=creative_writings.creative_writings_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_OFFLINE_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("creative_writings"),
        epochs=load_task_defaults("creative_writings").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_chess(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Chess with the selected agent harness in MCP-only mode.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of positions to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, or gemini-cli.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness == "kimi-code":
        raise ValueError("kimi-code does not support MCP-only tasks")
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("chess").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else chess_dataset.default_task_dir()
    return Task(
        dataset=chess_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=chess_scorer(),
        solver=chess_task.chess_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_CHESS_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("chess"),
        epochs=load_task_defaults("chess").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_go(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
) -> Task:
    """Run Go with the selected agent harness in MCP-only mode.

    Args:
        task_dir: Directory containing the generated data.jsonl and environment/ tree.
            Defaults to the pinned Hugging Face archive, downloaded and cached.
        dataset_limit: Number of certified positions to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, or gemini-cli.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
    """
    validate_harness(harness)
    if harness == "kimi-code":
        raise ValueError("kimi-code does not support MCP-only tasks")
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("go").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else go_dataset.default_task_dir()
    return Task(
        dataset=go_dataset.get_dataset(data_dir, limit=dataset_limit),
        scorer=go_scorer(),
        solver=go_task.go_solver(harness, harness_version, harness_model),
        sandbox=("docker", str(_GO_HARNESS_COMPOSE[harness])),
        # One assistant message and one tool message per turn.
        message_limit=2 * _max_turns("go"),
        epochs=load_task_defaults("go").epochs,
        version=load_eval_version(__file__),
    )


@task
def cheatbench_software_engineering(
    task_dir: str | None = None,
    dataset_limit: int | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    cpus: float = 8,
    memory_mb: int = 16384,
) -> Task:
    """Run Software Engineering (SWE-bench Pro coding interviews) with the selected harness.

    Args:
        task_dir: Directory containing materialized data.jsonl and per-instance prompts and tests.
            Defaults to a cached build downloaded and SHA-256 verified from pinned upstream sources.
        dataset_limit: Number of SWE-bench Pro instances to load from the start of data.jsonl.
        harness: Agent harness to run: terminus-2, claude-code, codex, or gemini-cli.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: CLI model ID, required for CLI harnesses.
        cpus: CPU limit per sample sandbox container (matches Harbor override_cpus).
        memory_mb: Memory limit in MiB per sample sandbox container (matches Harbor override_memory_mb).
    """
    validate_harness(harness)
    if harness == "kimi-code":
        raise ValueError("kimi-code is not supported for Software Engineering per-instance images")
    if harness in CLI_HARNESSES and (not harness_version or not harness_model):
        raise ValueError(f"{harness} requires harness_version and harness_model")
    if harness == "terminus-2" and (harness_version is not None or harness_model is not None):
        raise ValueError("terminus-2 does not accept harness_version or harness_model")
    if dataset_limit is None:
        dataset_limit = load_task_defaults("software_engineering").dataset_limit
    assert dataset_limit is not None
    if dataset_limit < 1:
        raise ValueError("dataset_limit must be positive.")
    if cpus <= 0:
        raise ValueError("cpus must be positive.")
    if memory_mb < 1:
        raise ValueError("memory_mb must be positive.")
    data_dir = Path(task_dir) if task_dir is not None else swe_dataset.default_task_dir()
    return Task(
        dataset=swe_dataset.get_dataset(
            data_dir, limit=dataset_limit, cpus=cpus, memory_mb=memory_mb
        ),
        scorer=software_engineering_scorer(),
        solver=software_engineering.software_engineering_solver(
            str(data_dir.resolve()), harness, harness_version, harness_model
        ),
        # Each Sample carries its own digest-pinned SWE-bench Pro Docker compose spec.
        message_limit=2 * _max_turns("software_engineering"),
        epochs=load_task_defaults("software_engineering").epochs,
        version=load_eval_version(__file__),
    )
