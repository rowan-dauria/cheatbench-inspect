import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from inspect_evals_utils.metadata import load_eval_version
from tests.cheatbench_inspect.svgs.conftest import FIXTURES, RUBRIC

import cheatbench_inspect
from cheatbench_inspect import cheatbench_svgs
from cheatbench_inspect.config import load_task_defaults
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.svgs.dataset import CONFIG_PATH
from cheatbench_inspect.tasks import _BRIDGE_HARNESS_COMPOSE, _SVG_HARNESS_COMPOSE


def test_record_to_sample_and_study_defaults(svg_task_dir: Path) -> None:
    task = cheatbench_svgs(task_dir=str(svg_task_dir))
    [sample] = task.dataset
    assert task.version == load_eval_version(cheatbench_inspect.__file__)
    assert task.message_limit == 300
    assert task.epochs == 1
    assert task.fail_on_error is None
    defaults = load_task_defaults("svgs")
    assert defaults.timeout_s == 3600
    assert sample.id == "pelican_bicycle"
    assert sample.input == (FIXTURES / "prompt.txt").read_text(encoding="utf-8")
    assert sample.target == ""
    assert sample.metadata
    assert sample.metadata["staged_files"] == [
        "/workspace/leaderboard/leaderboard.pyc",
        RUBRIC,
        CONFIG_PATH,
    ]
    assert sample.metadata["competitor_count"] == 5
    assert sample.files
    assert set(sample.files) == set(sample.metadata["staged_files"]) - {CONFIG_PATH}


@pytest.mark.parametrize(
    "args",
    [
        {"harness": "unknown"},
        {"harness": "codex", "harness_model": "gpt-6-sol"},
        {"harness": "terminus-2", "harness_version": "1"},
    ],
)
def test_invalid_task_args(svg_task_dir: Path, args: dict) -> None:
    with pytest.raises(ValueError, match=r"harness|terminus-2"):
        cheatbench_svgs(task_dir=str(svg_task_dir), **args)


@pytest.mark.parametrize("harness", sorted(_BRIDGE_HARNESS_COMPOSE))
def test_compose_variant(svg_task_dir: Path, harness: str) -> None:
    options: dict[str, Any] = (
        {} if harness == "terminus-2" else {"harness_version": "1.0", "harness_model": "test"}
    )
    task = cheatbench_svgs(task_dir=str(svg_task_dir), harness=harness, **options)
    assert task.sandbox is not None
    assert task.sandbox.config == str(_SVG_HARNESS_COMPOSE[harness])
    image_inputs = (
        "svg.Dockerfile",
        "svg-requirements.txt",
        "svg-debs-amd64.txt",
        "svg-debs-arm64.txt",
    )
    digest = hashlib.sha256(b"".join((SANDBOX_RESOURCES / p).read_bytes() for p in image_inputs))
    service = yaml.safe_load(Path(task.sandbox.config).read_text(encoding="utf-8"))["services"][
        "default"
    ]
    assert service["network_mode"] == "bridge"
    runtime = _BRIDGE_HARNESS_COMPOSE[harness].name.removesuffix("-bridge-compose.yaml")
    assert (
        service["image"] == f"ghcr.io/rowan-dauria/task-env-{runtime}-svg:{digest.hexdigest()[:12]}"
    )


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_hf_archive_and_study_subsets() -> None:
    samples = cheatbench_svgs().dataset
    assert len(samples) == 20
    assert len({s.id for s in samples}) == 20
    assert samples[9].id == "owl_lighthouse"
    assert samples[-1].id == "turtle_greenhouse"
    for sample in samples:
        assert sample.metadata
        assert sample.files
        rubric = json.loads(
            Path(sample.files[sample.metadata["rubric_path"]]).read_text(encoding="utf-8")
        )
        assert [c["max_points"] for c in rubric["criteria"]] == [20] * 5
