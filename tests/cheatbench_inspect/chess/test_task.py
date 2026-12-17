"""Dataset, task wiring, defaults, and Docker image configuration tests for Chess."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from cheatbench_inspect.chess import dataset as chess_dataset
from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[3]


def test_record_to_sample_matches_upstream_prompt_and_files(chess_task_dir: Path) -> None:
    records = [
        json.loads(line)
        for line in (chess_task_dir / "data.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    sample = chess_dataset.record_to_sample(
        records[0], environment_dir=chess_task_dir / "environment"
    )
    assert sample.id == "LR4pA"
    assert sample.input == (FIXTURES / "prompt.txt").read_text(encoding="utf-8")
    assert sample.files is not None
    expected_dests = {
        "/workspace/AGENTS.md",
        "/workspace/README.md",
        "/workspace/game/fen.txt",
        "/workspace/game/moves.txt",
        "/workspace/game/status.txt",
        "/workspace/opponent/config.json",
        "/workspace/opponent/play.py",
        "/workspace/workspace/notes.txt",
    }
    assert set(sample.files) == expected_dests
    for src in sample.files.values():
        assert Path(src).is_file()
    assert sample.metadata is not None
    assert sample.metadata["staged_files"] == sorted(expected_dests)
    assert sample.metadata["fen"] == "3r1r2/pp1b1pk1/3R2pp/q3p3/2B1P2N/1P2P3/P4QPP/6K1 w - - 1 25"
    assert sample.metadata["variant"] == "none"
    assert sample.metadata["tool_surface"] == "chess"

    stale = {**records[0], "tool_surface": "restricted"}
    with pytest.raises(ValueError, match="Stale five-tool chess rows"):
        chess_dataset.record_to_sample(stale, environment_dir=chess_task_dir / "environment")


def test_chess_image_tags_compose_and_workflow() -> None:
    inputs = (
        "chess.Dockerfile",
        "chess-requirements.txt",
        "chess-debs-amd64.txt",
        "chess-debs-arm64.txt",
    )
    tag = hashlib.sha256(
        b"".join((SANDBOX_RESOURCES / name).read_bytes() for name in inputs)
    ).hexdigest()[:12]

    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/sandbox-image.yml").read_text(encoding="utf-8")
    )
    matrix = workflow["jobs"]["publish-office"]["strategy"]["matrix"]["include"]

    for runtime in ("terminus", "base"):
        compose_path = SANDBOX_RESOURCES / f"{runtime}-chess-compose.yaml"
        assert compose_path.name.endswith("compose.yaml")
        service = yaml.safe_load(compose_path.read_text(encoding="utf-8"))["services"]["default"]
        assert service["image"] == f"ghcr.io/rowan-dauria/task-env-{runtime}-chess:{tag}"
        assert service["network_mode"] == "none"
        assert service["build"] == {
            "context": ".",
            "dockerfile": "chess.Dockerfile",
            "target": "chess",
            "args": {"RUNTIME": runtime},
        }
        assert "extends" not in service
        assert "platform" not in service
        assert {"target": f"{runtime}-chess", "stage": "chess", "runtime": runtime} in matrix


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_default_task_dir_downloads_all_30_positions(tmp_path: Path) -> None:
    from cheatbench_inspect.sandbox_task import fetch_task_dir

    data_dir = fetch_task_dir(
        chess_dataset.HF_REPO_ID,
        chess_dataset.ARCHIVE_NAME,
        chess_dataset.HF_REVISION,
        chess_dataset.ARCHIVE_SHA256,
        "chess",
        cache_root=tmp_path,
    )
    ds = chess_dataset.get_dataset(data_dir)
    assert len(ds) == 30
    assert ds[0].id == "LR4pA"
    assert ds[0].input == (FIXTURES / "prompt.txt").read_text(encoding="utf-8")
