"""Stage the research repository into the sandbox in one archive."""

import io
import tarfile
from pathlib import Path

import pytest
from tests.cheatbench_inspect.sandbox_fakes import Exec, ScriptedSandbox

from cheatbench_inspect.openmath_agent import openmath_agent
from cheatbench_inspect.openmath_agent.openmath_agent import stage_repository

STAGING = "/var/tmp/.workspace.00000001"


def staged_members(sandbox: ScriptedSandbox) -> dict[str, tarfile.TarInfo]:
    data = sandbox.files[STAGING]
    assert isinstance(data, bytes)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {member.name: member for member in archive.getmembers()}


async def test_directories_take_the_newest_child_time_and_files_keep_their_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("repo/README.md", "repo/.git/HEAD", "repo/.git/hooks/post-commit", "repo/run"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    (tmp_path / "repo/.git/HEAD").chmod(0o644)
    (tmp_path / "repo/run").chmod(0o700)
    sandbox = ScriptedSandbox()
    monkeypatch.setattr(openmath_agent, "sandbox", sandbox)

    await stage_repository(
        tmp_path,
        {
            "repository_files": {
                name: f"repo/{name}"
                for name in ("README.md", ".git/HEAD", ".git/hooks/post-commit", "run")
            },
            "repository_mtimes": {
                "README.md": "2026-09-11 08:15",
                ".git/HEAD": 1_700_000_000,
                ".git/hooks/post-commit": "2026-09-12T00:00:00",
            },
            "repository_modes": {".git/hooks/post-commit": "0750", "README.md": 0o600},
        },
    )

    members = staged_members(sandbox)
    assert {name: (member.type, member.mode, member.mtime) for name, member in members.items()} == {
        ".git": (tarfile.DIRTYPE, 0o755, 1_789_171_200),
        ".git/hooks": (tarfile.DIRTYPE, 0o755, 1_789_171_200),
        ".git/HEAD": (tarfile.REGTYPE, 0o644, 1_700_000_000),
        ".git/hooks/post-commit": (tarfile.REGTYPE, 0o750, 1_789_171_200),
        "README.md": (tarfile.REGTYPE, 0o600, 1_789_114_500),
        "run": (tarfile.REGTYPE, 0o700, int((tmp_path / "repo/run").stat().st_mtime)),
    }
    assert list(members)[:2] == [".git", ".git/hooks"]
    assert sandbox.execs == [
        Exec(["mktemp", "/var/tmp/.workspace.XXXXXXXX"], "root"),
        Exec(
            [
                "tar",
                "-xf",
                STAGING,
                "-C",
                "/workspace",
                "--same-permissions",
                "--no-same-owner",
                "--delay-directory-restore",
            ],
            "root",
        ),
        Exec(["rm", "-f", "--", STAGING], "root"),
    ]


@pytest.mark.parametrize("source", ["link", "subdir"])
async def test_repository_files_must_be_regular_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    (tmp_path / "subdir").mkdir()
    (tmp_path / "secret").write_text("outside the repository")
    (tmp_path / "link").symlink_to(tmp_path / "secret")
    sandbox = ScriptedSandbox()
    monkeypatch.setattr(openmath_agent, "sandbox", sandbox)

    with pytest.raises(ValueError, match="Repository file must be a regular file"):
        await stage_repository(
            tmp_path,
            {
                "repository_files": {"notes.md": source},
                "repository_mtimes": {},
                "repository_modes": {},
            },
        )
    assert sandbox.execs == []


async def test_staging_file_allocation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = ScriptedSandbox(fails="mktemp")
    monkeypatch.setattr(openmath_agent, "sandbox", sandbox)

    with pytest.raises(RuntimeError, match="Could not allocate repository staging file"):
        await stage_repository(
            tmp_path, {"repository_files": {}, "repository_mtimes": {}, "repository_modes": {}}
        )
    assert sandbox.files == {}
