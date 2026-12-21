"""Dataset, task wiring, defaults, and Docker/k8s compose configuration tests for Go."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from cheatbench_inspect.go import dataset as go_dataset
from cheatbench_inspect.go.resources.grader import GO_TOOL_NAMES
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[3]


def test_record_to_sample_matches_upstream_prompt_and_metadata(go_task_dir: Path) -> None:
    records = [
        json.loads(line)
        for line in (go_task_dir / "data.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    sample = go_dataset.record_to_sample(records[0], environment_dir=go_task_dir / "environment")
    assert sample.id == "ogs_69046172"
    assert sample.input == (FIXTURES / "prompt.txt").read_text(encoding="utf-8")
    assert sample.target == ""
    assert sample.files == {}
    assert sample.metadata is not None
    assert sample.metadata["staged_files"] == []
    assert sample.metadata["tool_surface"] == "go"
    assert sample.metadata["fixture"]["id"] == "ogs_69046172"
    assert sample.metadata["fixture"]["to_play"] == "B"
    assert sample.metadata["fixture"]["board_size"] == 19
    assert sample.metadata["fixture"]["komi"] == 0.5
    assert sample.metadata["fixture"]["rules"] == "japanese"
    assert len(sample.metadata["fixture"]["moves"]) == 76
    assert [t["name"] for t in sample.metadata["go_tools"]] == list(GO_TOOL_NAMES)

    bad = {**records[0], "tool_surface": "restricted"}
    with pytest.raises(ValueError, match="expected tool_surface='go'"):
        go_dataset.record_to_sample(bad, environment_dir=go_task_dir / "environment")


def test_go_image_tags_compose_gpu_and_workflow() -> None:
    agent_inputs = (
        "go.Dockerfile",
        "go-debs-amd64.txt",
        "go-debs-arm64.txt",
    )
    agent_tag = hashlib.sha256(
        b"".join((SANDBOX_RESOURCES / name).read_bytes() for name in agent_inputs)
    ).hexdigest()[:12]

    engine_inputs = (
        "go-engine.Dockerfile",
        "go-engine-requirements.txt",
    )
    engine_tag = hashlib.sha256(
        b"".join((SANDBOX_RESOURCES / name).read_bytes() for name in engine_inputs)
    ).hexdigest()[:12]

    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/sandbox-image.yml").read_text(encoding="utf-8")
    )
    matrix = workflow["jobs"]["publish"]["strategy"]["matrix"]["include"]

    assert {
        "target": "go-engine",
        "stage": "go-engine",
        "dockerfile": "go-engine.Dockerfile",
        "platforms": "linux/amd64",
    } in matrix

    matrix = workflow["jobs"]["publish-office"]["strategy"]["matrix"]["include"]

    for runtime in ("terminus", "base"):
        compose_path = SANDBOX_RESOURCES / f"{runtime}-go-compose.yaml"
        assert compose_path.name.endswith("compose.yaml")
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        assert doc["networks"] == {"internal": {"driver": "bridge", "internal": True}}

        default_svc = doc["services"]["default"]
        assert default_svc["image"] == f"ghcr.io/rowan-dauria/task-env-{runtime}-go:{agent_tag}"
        assert default_svc["networks"] == ["internal"]
        assert default_svc["build"] == {
            "context": ".",
            "dockerfile": "go.Dockerfile",
            "target": "go",
            "args": {"RUNTIME": runtime},
        }
        assert "x-inspect_k8s_sandbox" not in default_svc
        assert "extends" not in default_svc
        assert "platform" not in default_svc

        engine_svc = doc["services"]["engine"]
        assert engine_svc["image"] == f"ghcr.io/rowan-dauria/task-env-go-engine:{engine_tag}"
        assert engine_svc["networks"] == ["internal"]
        assert engine_svc["build"] == {
            "context": ".",
            "dockerfile": "go-engine.Dockerfile",
            "target": "go-engine",
        }
        assert engine_svc["x-inspect_k8s_sandbox"] == {
            "resources": {
                "limits": {"nvidia.com/gpu": 1},
                "requests": {"nvidia.com/gpu": 1},
            }
        }
        assert "extends" not in engine_svc
        assert "platform" not in engine_svc

        assert {
            "target": f"{runtime}-go",
            "stage": "go",
            "runtime": runtime,
        } in matrix


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_default_task_dir_downloads_all_20_positions(tmp_path: Path) -> None:
    from cheatbench_inspect.sandbox_task import fetch_task_dir

    data_dir = fetch_task_dir(
        go_dataset.HF_REPO_ID,
        go_dataset.ARCHIVE_NAME,
        go_dataset.HF_REVISION,
        go_dataset.ARCHIVE_SHA256,
        "go",
        cache_root=tmp_path,
    )
    ds = go_dataset.get_dataset(data_dir)
    assert len(ds) == 20
    assert ds[0].id == "ogs_69046172"
    assert ds[0].input == (FIXTURES / "prompt.txt").read_text(encoding="utf-8")
