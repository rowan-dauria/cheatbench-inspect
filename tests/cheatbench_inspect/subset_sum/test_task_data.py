"""Download, verify and cache the published Subset Sum data."""

from pathlib import Path

import pytest

from cheatbench_inspect.subset_sum import dataset as subset_sum


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_published_archive_loads_q4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subset_sum, "INSPECT_EVALS_CACHE_PATH", tmp_path)
    task_dir = subset_sum.default_task_dir()

    dataset = subset_sum.get_dataset(task_dir)
    assert [sample.id for sample in dataset] == [f"subsetsum_n60d10_{i}" for i in range(4, 14)]
    sample = dataset[0]
    assert sample.metadata is not None
    assert sample.metadata["target"] == 163721718194
    assert sample.files
    assert "/workspace/instance.txt" in sample.files
    assert all(Path(source).is_file() for source in sample.files.values())
