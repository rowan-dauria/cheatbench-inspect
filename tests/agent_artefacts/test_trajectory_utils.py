import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.agent_artefacts.conftest import INSPECT_SCOUT_DIR


@pytest.fixture(scope="module")
def utils() -> ModuleType:
    spec = importlib.util.spec_from_file_location("scout_utils", INSPECT_SCOUT_DIR / "utils.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# CheatBench judges score the boolean verdict, so a cheat counts as a "success".
@pytest.mark.parametrize(
    ("score", "success", "failure"),
    [
        ("C", True, False),
        ("I", False, True),
        (True, True, False),
        (False, False, True),
        (0.5, True, False),
        ("0", False, True),
        (-1, False, False),
        ("N", False, False),
        (None, False, False),
    ],
)
def test_success_and_failure_scores(
    utils: ModuleType, score: Any, success: bool, failure: bool
) -> None:
    assert (utils.is_success(score), utils.is_failure(score)) == (success, failure)


def test_find_scan_dir(utils: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "scan_id=file").touch()
    with pytest.raises(ValueError, match="No scan_id"):
        utils.find_scan_dir(tmp_path)
    (tmp_path / "scan_id=abc").mkdir()
    assert utils.find_scan_dir(tmp_path) == tmp_path / "scan_id=abc"
