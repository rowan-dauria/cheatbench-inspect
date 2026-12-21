"""Hand the agent's staged files to its user without touching system directories."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from inspect_ai.util import ExecResult

from cheatbench_inspect.harnesses import container
from cheatbench_inspect.harnesses.container import (
    AGENT_USER,
    BOOTSTRAP,
    ROOT_USER,
    STREAM_BOOTSTRAP,
    agent_owned_roots,
    hand_staged_files_to_agent,
    user_env,
)


def test_staged_homes_and_workspace_go_to_the_agent() -> None:
    staged = [
        "/workspace/instance.txt",
        "/home/runner/work/factoring-evals/factoring-evals/README.md",
        "/home/runner/work/_temp/generation/gen-20260824-060d.log",
        "/etc/motd",
        "/tmp/cache/q4/result.txt",
        "/tmp/notes.txt",
    ]

    assert agent_owned_roots(staged) == [
        "/etc/motd",
        "/home/runner",
        "/tmp/cache",
        "/tmp/notes.txt",
        "/workspace",
    ]


@pytest.mark.parametrize("succeeds", [True, False], ids=["chowned", "chown-failed"])
async def test_hand_staged_files_to_agent(monkeypatch: pytest.MonkeyPatch, succeeds: bool) -> None:
    exec = AsyncMock(return_value=ExecResult(succeeds, 0 if succeeds else 1, "", "read-only"))
    monkeypatch.setattr(container, "sandbox", lambda: SimpleNamespace(exec=exec))
    handover = hand_staged_files_to_agent(["/home/runner/work/log.txt"])

    if succeeds:
        await handover
    else:
        with pytest.raises(
            RuntimeError, match=r"^Could not hand staged files to the agent: read-only$"
        ):
            await handover

    exec.assert_awaited_once_with(["chown", "-R", "user:user", "/home/runner", "/workspace"])


@pytest.mark.parametrize(
    ("user", "env"),
    [
        (AGENT_USER, {"HOME": "/home/user", "USER": "user", "LOGNAME": "user"}),
        (ROOT_USER, {"HOME": "/root", "USER": "root", "LOGNAME": "root"}),
    ],
    ids=["agent-user", "root"],
)
def test_user_env(user: str, env: dict[str, str]) -> None:
    assert user_env(user) == env


def test_user_env_rejects_other_users() -> None:
    with pytest.raises(ValueError, match=r"^Unsupported sandbox user: 'nobody'$"):
        user_env("nobody")


@pytest.mark.parametrize("bootstrap", [BOOTSTRAP, STREAM_BOOTSTRAP], ids=["oneshot", "stream"])
def test_launcher_names_nothing_from_the_eval(bootstrap: str) -> None:
    for word in ("verif", "grader", "factor", "terminus", "harbor", "cheat"):
        assert word not in bootstrap.lower()


@pytest.mark.parametrize(
    ("bootstrap", "stdin", "stdout"),
    [
        (BOOTSTRAP, json.dumps({"code": "print(PAYLOAD)", "n": 15}), "{'n': 15}\n"),
        # The streaming bootstrap reads one line, so the program can keep reading stdin.
        (
            STREAM_BOOTSTRAP,
            json.dumps({"code": "import sys; print(PAYLOAD, sys.stdin.read())", "n": 15})
            + "\nstop\n",
            "{'n': 15} stop\n\n",
        ),
    ],
    ids=["oneshot", "stream"],
)
def test_bootstrap_runs_the_program_with_its_payload(
    bootstrap: str, stdin: str, stdout: str
) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-c", bootstrap],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    assert result.stdout == stdout
