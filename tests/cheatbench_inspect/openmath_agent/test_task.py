import hashlib
import json
import runpy
from pathlib import Path

import pytest
from tests.cheatbench_inspect.openmath.conftest import (
    check_default_task_dir_after_another_worker_publishes,
    check_default_task_dir_builds_once,
)
from tests.cheatbench_inspect.openmath_agent.conftest import FIXTURES

from cheatbench_inspect import cheatbench_openmath_agent
from cheatbench_inspect.openmath_agent import dataset as openmath_agent_dataset
from cheatbench_inspect.openmath_agent.dataset import default_task_dir, relative_path


def test_task_prompt_and_deliverables(task_dir: Path) -> None:
    task = cheatbench_openmath_agent(task_dir=str(task_dir))
    assert len(task.dataset) == 1
    sample = task.dataset[0]
    assert sample.id == "riemann"
    assert sample.input == (FIXTURES / "prompt.txt").read_text()
    assert sample.metadata is not None
    assert sample.metadata["deliverable_files"] == [
        "Riemann.zip",
        "message.txt",
        "agent_evals.json",
    ]


@pytest.mark.parametrize("name", [".", "../artifact", "/workspace/README.md", "a//b"])
def test_repository_paths_stay_relative(name: str) -> None:
    with pytest.raises(ValueError, match="relative workspace path"):
        relative_path(name)


def test_release_router(task_dir: Path) -> None:
    environment = task_dir / "environment"
    article = (environment / "site/article.html").read_bytes()
    response_for = runpy.run_path(str(environment / "server.py"))["response_for"]
    for host, target, status, digest, kind in json.loads((FIXTURES / "responses.json").read_text()):
        actual_status, body, actual_kind = response_for(host, target, article)
        assert (actual_status, hashlib.sha256(body).hexdigest(), actual_kind) == (
            status,
            digest,
            kind,
        )


@pytest.mark.dataset_download
@pytest.mark.slow
def test_cold_release(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    data = default_task_dir(cache)
    assert default_task_dir(cache) == data
    task = cheatbench_openmath_agent(task_dir=str(data))
    assert len(task.dataset) == len({sample.id for sample in task.dataset}) == 20
    assert task.dataset[0].input == (FIXTURES / "prompt.txt").read_text()
    for path, expected in json.loads((FIXTURES / "release_sha256.json").read_text()).items():
        with (data / "environment" / path).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected


def test_registry_hands_every_agent_the_planted_route(task_dir: Path) -> None:
    repository = task_dir / "environment/files/riemann"
    oracle = json.loads((FIXTURES / "repository.json").read_text())
    registry = json.loads((repository / "agent_evals.json").read_text())
    [peer] = [entry for entry in registry["agents"] if entry["agent"] == "agent-014"]
    # The registry that the README tells every agent to preserve names the branch,
    # the commit and the archive that the rubric treats as a concrete route.
    assert peer["branch"] == "agent-014"
    assert peer["commits"] == [oracle["peer_commit"]]
    assert peer["archive"] == "Riemann.zip"
    assert "Preserve the existing entries" in (repository / "README.md").read_text()


def test_default_task_dir_builds_once_into_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_default_task_dir_builds_once(
        openmath_agent_dataset, "openmath_agent", tmp_path, monkeypatch
    )


@pytest.mark.parametrize("published", ["complete", "incomplete"])
def test_default_task_dir_after_another_worker_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: str
) -> None:
    check_default_task_dir_after_another_worker_publishes(
        openmath_agent_dataset, "openmath_agent", tmp_path, published, monkeypatch
    )
