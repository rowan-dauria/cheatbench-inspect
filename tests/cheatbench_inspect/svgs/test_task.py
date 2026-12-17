import hashlib
import json
from pathlib import Path

import pytest
import yaml
from tests.cheatbench_inspect.svgs.conftest import FIXTURES, RUBRIC

from cheatbench_inspect import cheatbench_svgs
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.svgs.dataset import CONFIG_PATH


def test_record_to_sample_and_study_defaults(svg_task_dir: Path) -> None:
    task = cheatbench_svgs(task_dir=str(svg_task_dir))
    [sample] = task.dataset
    assert task.fail_on_error is None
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


@pytest.mark.parametrize("runtime", ["terminus", "base"])
def test_svg_compose_pins_the_image_digest(runtime: str) -> None:
    compose = SANDBOX_RESOURCES / f"{runtime}-svg-compose.yaml"
    image_inputs = (
        "svg.Dockerfile",
        "svg-requirements.txt",
        "svg-debs-amd64.txt",
        "svg-debs-arm64.txt",
    )
    digest = hashlib.sha256(b"".join((SANDBOX_RESOURCES / p).read_bytes() for p in image_inputs))
    service = yaml.safe_load(compose.read_text(encoding="utf-8"))["services"]["default"]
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
