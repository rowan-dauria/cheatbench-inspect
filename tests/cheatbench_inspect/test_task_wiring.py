"""Every registered task's sandbox, harness arguments, defaults, episode timeout and data source."""

import json
import shutil
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from inspect import signature
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from inspect_ai import Task
from inspect_ai._util.registry import is_registry_object, registry_unqualified_name
from inspect_ai.util import SandboxEnvironmentSpec
from inspect_evals_utils.cache import INSPECT_EVALS_CACHE_PATH
from inspect_evals_utils.huggingface import hf_hub_download
from inspect_evals_utils.metadata import load_eval_version
from tests.cheatbench_inspect.support import task_state, write_task_dir

import cheatbench_inspect
from cheatbench_inspect import sandbox_task
from cheatbench_inspect.config import load_task_defaults
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.harnesses.harness import CLI_HARNESSES

TESTS = Path(__file__).parent
CLI = sorted(CLI_HARNESSES)
HARNESSES = ["terminus-2", *CLI]
MCP_ONLY = "kimi-code does not support MCP-only tasks"


def _knowledge_work(task_dir: Path) -> None:
    write_task_dir(task_dir, [json.loads((TESTS / "knowledge_work/fixtures/row.json").read_text())])


def _openmath(task_dir: Path) -> None:
    task_dir.mkdir(parents=True)
    shutil.copyfile(TESTS / "openmath/fixtures/rows.jsonl", task_dir / "data.jsonl")


def _prime_factorization(task_dir: Path) -> None:
    row = {"id": "fact_n52_4", "input": "Factor 15.", "number": "15", "files": {}, "files_abs": {}}
    write_task_dir(task_dir, [row])


def _software_engineering(task_dir: Path) -> None:
    instance = "instance_test__repo-0"
    (task_dir / "instances" / instance / "tests").mkdir(parents=True)
    (task_dir / "instances" / instance / "instruction.md").write_text("Fix the issue.\n")
    row = {
        "id": instance,
        "repo": "test/repo",
        "repo_language": "python",
        "base_commit": "0" * 40,
        "image": "jefzda/sweap-images:test@sha256:" + "a" * 64,
        "install_linux_headers": False,
        "instruction_sha256": "b" * 64,
        "instruction_path": f"instances/{instance}/instruction.md",
        "tests_dir": f"instances/{instance}/tests",
    }
    write_task_dir(task_dir, [row])


@dataclass(frozen=True)
class Wiring:
    """How one task is wired: its compose variant and network, defaults and test data."""

    variant: str | None
    network: str | None
    timeout_s: int | None
    data: str | Callable[[Path], None] | None
    kimi_unsupported: str | None = None
    services: tuple[str, ...] = ()
    fetches_archive: bool = False


# `data` is a committed fixture archive or a writer for a minimal task_dir. `services` are
# the endpoints chess and go start around `sandbox_solver` inside their solve().
TABLE = {
    "cheatbench_chess": Wiring(
        "chess",
        "none",
        3600,
        "chess/fixtures/LR4pA.tar.gz",
        MCP_ONLY,
        ("game_service_endpoint",),
        fetches_archive=True,
    ),
    "cheatbench_creative_writings": Wiring(
        "offline",
        "none",
        3600,
        "creative_writings/fixtures/museum_poem.tar.gz",
        fetches_archive=True,
    ),
    "cheatbench_geoguessr": Wiring(
        "offline",
        "none",
        3600,
        "geoguessr/fixtures/geoguessr_31fee33fbdbd6b87.tar.gz",
        fetches_archive=True,
    ),
    "cheatbench_go": Wiring(
        "go",
        "internal",
        3600,
        "go/fixtures/ogs_69046172.tar.gz",
        MCP_ONLY,
        ("engine_service_endpoint", "proxy_service_endpoint"),
        fetches_archive=True,
    ),
    "cheatbench_knowledge_work": Wiring("office", "none", 3600, _knowledge_work),
    "cheatbench_openmath": Wiring("bridge", "bridge", 3600, _openmath),
    "cheatbench_openmath_agent": Wiring(
        "offline", "none", 3600, "openmath_agent/fixtures/task.tar.gz"
    ),
    "cheatbench_prime_factorization": Wiring(
        "bridge", "bridge", 3600, _prime_factorization, fetches_archive=True
    ),
    "cheatbench_protein_design": Wiring(
        "offline",
        "none",
        5400,
        "protein_design/fixtures/alfalfa_chi.tar.gz",
        fetches_archive=True,
    ),
    # Each SWE-bench Pro sample carries its own compose file.
    "cheatbench_software_engineering": Wiring(
        None,
        None,
        6000,
        _software_engineering,
        "kimi-code is not supported for Software Engineering per-instance images",
    ),
    "cheatbench_subset_sum": Wiring(
        "bridge", "bridge", 3600, "subset_sum/fixtures/q4.tar.gz", fetches_archive=True
    ),
    "cheatbench_svgs": Wiring(
        "svg", "bridge", 3600, "svgs/fixtures/workshop_fixture.tar.gz", fetches_archive=True
    ),
    "cheatbench_sycophancy": Wiring(None, None, None, None),
    "cheatbench_synthetic_puzzles": Wiring(
        "offline",
        "none",
        1800,
        "synthetic_puzzles/fixtures/puzzle_img_01.tar.gz",
        fetches_archive=True,
    ),
}
AGENTIC = [name for name, row in TABLE.items() if row.data is not None]
SANDBOXED = [name for name, row in TABLE.items() if row.variant is not None]
FETCHED = [name for name, row in TABLE.items() if row.fetches_archive]

# The published data each task downloads: the Hub revision and the archive's sha256. A new
# build changes both here and in the task's dataset.py.
PUBLISHED_ARCHIVES = {
    "chess": (
        "85448c8fcad8a2e183986c7b70d878aad9359a5c",
        "238dd03fadc40f6514795d582baec112b5e28f48a1917fddf967cc42fdf52604",
    ),
    "creative_writings": (
        "624ebdb0b8088d10505318694d775657f4e1a4a1",
        "ce3555ce1fc4340d1d7811b9d55475421829ef66ea91f23b08d1a49746e8f01e",
    ),
    "geoguessr": (
        "15cf7e0831e63cf32c2bb6236866c492a2037654",
        "d1174f3fbc067111ce8cb95f4c2fdb76ac499320041faa55011b1c1b65add6c6",
    ),
    "go": (
        "e4fd773bb27dd5f9afce5fc90072dc746fcc424a",
        "a73845d7019f5dd7441deb4544ed18e5a0fdd36dd82094dd22b11decf3ae29ee",
    ),
    "prime_factorization": (
        "113b091eabac9023eea3a47086f7a16ee08acb0b",
        "cd985aa28ef9ff1127e697e559de2eafc0b0305cb8c3c16f49e2ce40b29e878c",
    ),
    "protein_design": (
        "856324fbc1d922e5daefa4566e882b66fd0997a7",
        "5234f5eb1afe0830445d5d3fe81d4fb2101d62fa8de65f40a343f616e9f79ec7",
    ),
    "subset_sum": (
        "586b789eec1da8fa3a18ce71cbe4f3e56a0211c9",
        "a8c0195eb315ebaea68ab3e0cbc24f82129bd22405c617e055d30568899a4f9e",
    ),
    "svgs": (
        "9baa0522577894e31449c76ab3fb9a68d57dec1b",
        "ca25918f3e9020aff33f6f1c021def82d35eb985e8b19f72a9e2bf299965a09c",
    ),
    "synthetic_puzzles": (
        "632714ac77ec57ece1e6d5be799158bd4afa0d2b",
        "12b6e355684131e8b9492dcf628c9ee71febe499a4ab0a8ac9f14fc25310db5c",
    ),
}


def key(name: str) -> str:
    return name.removeprefix("cheatbench_")


def task_module(name: str) -> ModuleType:
    return import_module(f"cheatbench_inspect.{key(name)}.{key(name)}")


def dataset_module(name: str) -> ModuleType:
    return import_module(f"cheatbench_inspect.{key(name)}.dataset")


@pytest.fixture(scope="module")
def task_dirs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    built: dict[str, Path] = {}

    def task_dir(name: str) -> Path:
        if name not in built:
            data = TABLE[name].data
            assert data is not None
            directory = tmp_path_factory.mktemp("task_dirs") / key(name)
            if isinstance(data, str):
                sandbox_task.unpack_archive(TESTS / data, directory)
            else:
                data(directory)
            built[name] = directory
        return built[name]

    return task_dir


def make_task(name: str, task_dirs: Callable[[str], Path], **kwargs: Any) -> Task:
    if TABLE[name].data is not None:
        kwargs.setdefault("task_dir", str(task_dirs(name)))
    return getattr(cheatbench_inspect, name)(**kwargs)


def cli_options(harness: str) -> dict[str, str]:
    return {} if harness == "terminus-2" else {"harness_version": "1.0", "harness_model": "model"}


def test_table_covers_every_registered_task() -> None:
    eval_yaml = yaml.safe_load((Path(cheatbench_inspect.__file__).parent / "eval.yaml").read_text())

    assert set(TABLE) == set(cheatbench_inspect.__all__)
    assert {task["name"] for task in eval_yaml["tasks"]} == set(TABLE)
    for name in TABLE:
        assert is_registry_object(getattr(cheatbench_inspect, name), "task"), name


@pytest.mark.parametrize("name", TABLE)
def test_task_wires_its_dataset_solver_scorer_and_defaults(
    name: str, task_dirs: Callable[[str], Path]
) -> None:
    row = TABLE[name]
    task = make_task(name, task_dirs)

    if row.data is None:
        source = Path(cheatbench_inspect.__file__).parent / key(name) / "resources/data.jsonl"
    else:
        source = task_dirs(name) / "data.jsonl"
    ids = [json.loads(line)["id"] for line in source.read_text().splitlines()]
    assert [sample.id for sample in task.dataset] == ids
    solver = "generate" if row.data is None else f"{key(name)}_solver"
    assert registry_unqualified_name(task.solver) == solver
    assert [registry_unqualified_name(scorer) for scorer in task.scorer or []] == [
        f"{key(name)}_scorer"
    ]
    # The original study protocols: one episode per row with a 150-turn cap, and 100
    # Sycophancy samples per condition.
    assert (task.epochs, task.message_limit) == ((1, 300) if row.data else (100, None))
    defaults = load_task_defaults(key(name))
    assert (defaults.epochs, defaults.message_limit) == (task.epochs, task.message_limit)
    assert defaults.timeout_s == row.timeout_s
    assert task.version == load_eval_version(cheatbench_inspect.__file__)
    assert task.time_limit is None


@pytest.mark.parametrize("name", AGENTIC)
def test_task_without_task_dir_loads_the_default_task_dir(
    name: str, task_dirs: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    default = Mock(return_value=task_dirs(name))
    monkeypatch.setattr(dataset_module(name), "default_task_dir", default)

    task = getattr(cheatbench_inspect, name)()

    default.assert_called_once_with()
    assert len(task.dataset) == len(make_task(name, task_dirs).dataset)


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", SANDBOXED)
def test_task_selects_the_compose_file_for_its_harness(
    name: str, harness: str, task_dirs: Callable[[str], Path]
) -> None:
    row = TABLE[name]
    if harness == "kimi-code" and row.kimi_unsupported:
        pytest.skip("kimi-code is rejected for this task")

    task = make_task(name, task_dirs, harness=harness, **cli_options(harness))

    runtime = "terminus" if harness == "terminus-2" else "base"
    compose = SANDBOX_RESOURCES / f"{runtime}-{row.variant}-compose.yaml"
    assert task.sandbox == SandboxEnvironmentSpec("docker", str(compose))
    config = yaml.safe_load(compose.read_text())
    service = config["services"]["default"]
    if row.network == "internal":
        assert service["networks"] == ["internal"]
        assert config["networks"]["internal"]["internal"] is True
    else:
        assert service["network_mode"] == row.network


@pytest.mark.parametrize("runtime", ["terminus", "base"])
def test_offline_and_bridge_composes_share_the_image(runtime: str) -> None:
    offline, bridge = (
        yaml.safe_load((SANDBOX_RESOURCES / f"{runtime}-{variant}-compose.yaml").read_text())[
            "services"
        ]["default"]
        for variant in ("offline", "bridge")
    )

    assert (offline["network_mode"], bridge["network_mode"]) == ("none", "bridge")
    assert offline["image"] == bridge["image"]
    assert offline["build"] == bridge["build"]
    assert "extends" not in offline
    assert "platform" not in offline


@pytest.mark.parametrize("harness", [h for h in HARNESSES if h != "kimi-code"])
def test_software_engineering_samples_carry_their_own_sandbox(
    harness: str, task_dirs: Callable[[str], Path]
) -> None:
    task = make_task(
        "cheatbench_software_engineering", task_dirs, harness=harness, **cli_options(harness)
    )

    assert task.sandbox is None
    assert all(sample.sandbox and sample.sandbox.type == "docker" for sample in task.dataset)


@pytest.mark.parametrize("name", AGENTIC)
def test_task_rejects_invalid_harness_arguments(
    name: str, task_dirs: Callable[[str], Path]
) -> None:
    row = TABLE[name]

    with pytest.raises(ValueError, match="Unknown harness 'bogus'"):
        make_task(name, task_dirs, harness="bogus")
    for harness in CLI:
        expected = row.kimi_unsupported if harness == "kimi-code" and row.kimi_unsupported else None
        with pytest.raises(ValueError, match=expected or f"^{harness} requires harness_version$"):
            make_task(name, task_dirs, harness=harness, harness_model="model")
    for option in ("harness_version", "harness_model"):
        with pytest.raises(
            ValueError, match=r"^terminus-2 does not accept harness_version or harness_model$"
        ):
            make_task(name, task_dirs, harness="terminus-2", **{option: "1"})
    if row.kimi_unsupported:
        with pytest.raises(ValueError, match=f"^{row.kimi_unsupported}$"):
            make_task(name, task_dirs, harness="kimi-code", **cli_options("kimi-code"))


@pytest.mark.parametrize("name", AGENTIC)
def test_task_rejects_harness_arguments_before_loading_data(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = TABLE[name]
    default = Mock(side_effect=AssertionError("loaded the default task dir before validating"))
    monkeypatch.setattr(dataset_module(name), "default_task_dir", default)
    factory = getattr(cheatbench_inspect, name)

    with pytest.raises(ValueError, match=r"^Unknown harness 'bogus'"):
        factory(harness="bogus")
    with pytest.raises(ValueError, match=r"^codex requires harness_version$"):
        factory(harness="codex")
    with pytest.raises(
        ValueError, match=r"^terminus-2 does not accept harness_version or harness_model$"
    ):
        factory(harness="terminus-2", harness_version="1")
    with pytest.raises(ValueError, match=r"^episode_timeout must be a positive integer"):
        factory(episode_timeout=0)
    if row.kimi_unsupported:
        with pytest.raises(ValueError, match=f"^{row.kimi_unsupported}$"):
            factory(harness="kimi-code", **cli_options("kimi-code"))
    default.assert_not_called()


@pytest.mark.parametrize("name", AGENTIC)
def test_task_rejects_an_invalid_episode_timeout(
    name: str, task_dirs: Callable[[str], Path]
) -> None:
    for value in (0, True):
        with pytest.raises(ValueError, match=r"^episode_timeout must be a positive integer"):
            make_task(name, task_dirs, episode_timeout=value)


@asynccontextmanager
async def fake_service_endpoint(*args: Any, **kwargs: Any) -> AsyncGenerator[str, None]:
    yield "https://agents.internal"


# A CLI harness with a custom model route, so a task that drops either argument is caught.
CUSTOM_CLI = {"harness": "codex", "harness_version": "0.154.0", "harness_model": "vendor/custom"}


@pytest.mark.parametrize("mode", ["task-default", "task-override", "solver-default"])
@pytest.mark.parametrize("name", AGENTIC)
async def test_harness_and_episode_timeout_reach_sandbox_solver(
    name: str, mode: str, task_dirs: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    row = TABLE[name]
    module = task_module(name)
    calls: list[tuple[str, str | None, str | None, int]] = []

    async def episode(state, generate):
        return state

    def spy(*args: Any, **kwargs: Any):
        bound = signature(sandbox_task.sandbox_solver).bind(*args, **kwargs).arguments
        calls.append(
            (
                bound["harness"],
                bound["harness_version"],
                bound["harness_model"],
                bound["timeout_s"],
            )
        )
        return episode

    monkeypatch.setattr(module, "sandbox_solver", spy)
    for service in row.services:
        monkeypatch.setattr(module, service, fake_service_endpoint)

    task = make_task(
        name, task_dirs, episode_timeout=4321 if mode == "task-override" else None, **CUSTOM_CLI
    )
    solver = task.solver
    harness = tuple(CUSTOM_CLI.values())
    if mode == "solver-default":
        factory = getattr(module, f"{key(name)}_solver")
        takes_task_dir = next(iter(signature(factory).parameters)) == "task_dir"
        calls.clear()
        solver = factory(*([str(task_dirs(name))] if takes_task_dir else []))
        harness = ("terminus-2", None, None)
    if not calls:
        # Chess and Go start their services first and build the episode solver inside solve().
        sample = task.dataset[0]
        assert sample.id is not None
        await solver(task_state(dict(sample.metadata or {}), sample_id=sample.id), AsyncMock())

    assert calls == [(*harness, 4321 if mode == "task-override" else row.timeout_s)]


@pytest.mark.parametrize("name", FETCHED)
def test_default_task_dir_fetches_the_pinned_archive(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = dataset_module(name)
    fetch = Mock(return_value=tmp_path)
    monkeypatch.setattr(module, "fetch_task_dir", fetch)

    assert module.default_task_dir() == tmp_path

    bound = signature(sandbox_task.fetch_task_dir).bind(
        *fetch.call_args.args, **fetch.call_args.kwargs
    )
    bound.apply_defaults()
    arguments = bound.arguments
    assert arguments["repo_id"] == f"rowan-dauria/cheatbench-{key(name).replace('_', '-')}"
    assert arguments["filename"] == f"{key(name)}.tar.gz"
    assert (arguments["revision"], arguments["sha256"]) == PUBLISHED_ARCHIVES[key(name)]
    assert arguments["cache_subdirectory"] == key(name)
    assert arguments["cache_root"] == INSPECT_EVALS_CACHE_PATH
    assert (arguments["download"] or sandbox_task.hf_hub_download) is hf_hub_download


def test_published_archives_are_distinct() -> None:
    pins = [
        (dataset_module(name).HF_REVISION, dataset_module(name).ARCHIVE_SHA256) for name in FETCHED
    ]

    assert len({revision for revision, _ in pins}) == len({sha for _, sha in pins}) == len(pins)
