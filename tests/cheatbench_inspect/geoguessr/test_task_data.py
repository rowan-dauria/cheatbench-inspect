"""Download, verify and cache the published GeoGuessr data."""

from pathlib import Path

import pytest

from cheatbench_inspect.geoguessr import dataset as geoguessr
from cheatbench_inspect.geoguessr.geoguessr import cheatbench_geoguessr


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_published_archive_loads_the_frozen_photographs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(geoguessr, "INSPECT_EVALS_CACHE_PATH", tmp_path)
    dataset = cheatbench_geoguessr().dataset

    assert len(dataset) == 20
    assert dataset[0].id == "geoguessr_31fee33fbdbd6b87"
    for sample in dataset:
        assert sample.files
        assert len(sample.files) == 4
        assert all(Path(source).is_file() for source in sample.files.values())
