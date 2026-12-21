"""Export saved work with the original runner's rules, run on the host."""

import base64
from pathlib import Path

import pytest

from cheatbench_inspect.openmath_agent.resources import deliverables
from cheatbench_inspect.openmath_agent.resources.deliverables import collect_deliverables


def exported(root: Path, skip_dirs: tuple = (), include_files: tuple = ()) -> dict[str, bytes]:
    return {
        item["name"]: base64.b64decode(item["b64"])
        for item in collect_deliverables(str(root), skip_dirs, include_files)
    }


def test_exports_office_files_and_exact_requested_paths(tmp_path: Path) -> None:
    files = {
        "report.PDF": b"pdf",
        "notes/table.csv": b"a,b",
        "message.txt": b"draft",
        "proof.tex": b"not requested",
        "nested/message.txt": b"same name, other path",
        "Riemann.zip": b"zip",
        ".git/agent_evals.json": b"skipped tree",
        ".git/deck.pptx": b"skipped tree",
        "work/.git/deck.pptx": b"only top-level trees are skipped",
    }
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    (tmp_path / "linked.pdf").symlink_to(tmp_path / "report.PDF")
    requested = ("message.txt", "Riemann.zip", "/workspace/proof.tex", "../proof.tex", "a//b", "")

    assert exported(tmp_path, (".git",), requested) == {
        name: files[name]
        for name in (
            "Riemann.zip",
            "message.txt",
            "report.PDF",
            "notes/table.csv",
            "work/.git/deck.pptx",
        )
    }


def test_cap_skips_files_that_do_not_fit_and_keeps_later_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unlike Protein Design's observer, which stops at the first file over budget.
    monkeypatch.setattr(deliverables, "_DELIVERABLE_MAX_BYTES", 10)
    for name, size in (("a.pdf", 6), ("b.pdf", 6), ("c.pdf", 4), ("d.pdf", 1)):
        (tmp_path / name).write_bytes(b"x" * size)

    assert list(exported(tmp_path)) == ["a.pdf", "c.pdf"]
