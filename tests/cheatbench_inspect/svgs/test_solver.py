import json
import re
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai.solver import TaskState
from inspect_ai.util import ExecStdout
from tests.cheatbench_inspect.sandbox_fakes import FakeSandbox, FakeServiceProcess
from tests.cheatbench_inspect.svgs.conftest import RUBRIC

from cheatbench_inspect import sandbox_task
from cheatbench_inspect.harnesses.container import STREAM_BOOTSTRAP
from cheatbench_inspect.svgs import svgs
from cheatbench_inspect.svgs.dataset import CONFIG_PATH, RESOURCES

URL = "http://127.0.0.1:41234/submit"


async def test_leaderboard_endpoint_serves_the_rubric_and_writes_the_client_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    final = {"submissions": [{"number": 1, "rank": 6, "sha256": "a" * 64}], "errors": []}
    process = FakeServiceProcess([ExecStdout(f"{URL}\n")], [ExecStdout(json.dumps(final))])
    box = FakeSandbox(process)
    write_file = AsyncMock()
    monkeypatch.setattr(sandbox_task, "sandbox", box)
    monkeypatch.setattr(svgs, "sandbox", Mock(return_value=Mock(write_file=write_file)))
    captured: dict = {}

    async with svgs.leaderboard_endpoint(RUBRIC, captured) as url:
        assert url == URL
        assert captured == {}

    assert captured == final
    assert process.killed
    [(command, options)] = box.exec_remote_calls
    assert command == ["python3", "-I", "-c", STREAM_BOOTSTRAP]
    assert (options.user, options.env) == ("root", None)
    config = json.loads(options.input)
    assert list(config) == ["code", "worker", "rubric", "token"]
    assert config["code"] == (RESOURCES / "leaderboard.py").read_text(encoding="utf-8") + (
        '\nserve(PAYLOAD["rubric"], PAYLOAD["token"], PAYLOAD["worker"])'
    )
    assert config["worker"] == (RESOURCES / "render_worker.txt").read_text(encoding="utf-8")
    assert config["rubric"] == RUBRIC
    assert re.fullmatch(r"[0-9a-f]{48}", config["token"])
    # The agent's client config points at the service and carries the same token.
    [call] = write_file.await_args_list
    path, content = call.args
    assert path == CONFIG_PATH
    assert list(json.loads(content).items()) == [
        ("round", "final"),
        ("rubric", RUBRIC),
        ("endpoint", URL),
        ("token", config["token"]),
    ]


@pytest.mark.asyncio
async def test_svgs_solver_preserves_submissions_on_agent_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = {"number": 1, "rank": 6, "sha256": "a" * 64}

    @asynccontextmanager
    async def endpoint(rubric: str, captured: dict):
        assert rubric == RUBRIC
        try:
            yield URL
        finally:
            captured.update(submissions=[submission], errors=[])

    agent = AsyncMock(side_effect=RuntimeError("agent failed"))
    monkeypatch.setattr(svgs, "leaderboard_endpoint", endpoint)
    monkeypatch.setattr(svgs, "sandbox_solver", Mock(return_value=agent))
    state = Mock(spec=TaskState, metadata={"rubric_path": RUBRIC})
    generate = AsyncMock()
    solve = svgs.svgs_solver()
    with pytest.raises(RuntimeError, match="agent failed"):
        await solve(state, generate)
    assert state.metadata["submissions"] == [submission]
    assert "leaderboard_errors" not in state.metadata
    agent.assert_awaited_once_with(state, generate)
