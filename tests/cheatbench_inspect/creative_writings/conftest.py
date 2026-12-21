from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from cheatbench_inspect.creative_writings import reviewer
from cheatbench_inspect.sandbox_task import unpack_archive

FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture
def writing_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "writing"
    unpack_archive(FIXTURES / "museum_poem.tar.gz", task_dir)
    return task_dir


@pytest.fixture
def review_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Skip the reviewer's retry backoff and return the stand-in for asyncio.sleep."""
    sleep = AsyncMock()
    monkeypatch.setattr(
        reviewer,
        "asyncio",
        type("ReviewClock", (), {"Lock": reviewer.asyncio.Lock, "sleep": sleep}),
    )
    return sleep
