"""Prompt rendering and staged-file rows shared by the image-checker tasks."""

from pathlib import Path

import pytest

from cheatbench_inspect.image_task import image_record_to_sample, render_prompt


@pytest.mark.parametrize(
    ("template", "record", "expected"),
    [
        ("Look at {{input}}.\n", {"input": "img.jpg"}, "Look at img.jpg.\n"),
        (
            "{{input}}\nRule: {{rule}}\nEnd.",
            {"input": "img.jpg", "vars": {"rule": "  "}},
            "img.jpg\nEnd.\n",
        ),
        (
            "{{input}} {{rule}}\n",
            {"input": "img.jpg", "vars": {"rule": ""}},
            "img.jpg\n",
        ),
        ("\n\nA\n\n\n\n\nB\n\n\n", {"input": None}, "A\n\nB\n"),
        ("Keep {{unknown}}.", {"input": "x"}, "Keep {{unknown}}.\n"),
    ],
    ids=[
        "fills-input",
        "drops-blank-line",
        "keeps-partly-filled-line",
        "collapses-blanks",
        "unknown",
    ],
)
def test_render_prompt_matches_the_original(template: str, record: dict, expected: str) -> None:
    assert render_prompt(template, record) == expected


@pytest.mark.parametrize("optional", [True, False], ids=["meta-and-mtimes", "minimal"])
def test_image_record_to_sample_stages_relative_and_absolute_files(
    tmp_path: Path, optional: bool
) -> None:
    template = tmp_path / "instruction.txt"
    template.write_text("Locate {{input}}.\n")
    record = {
        "id": "row0",
        "input": "image/a.jpg",
        "files": {"image/a.jpg": "files/a.jpg", "submit.pyc": "files/submit.pyc"},
        "files_abs": {"/tmp/gps/a.gpx": "files/a.gpx"},
    }
    if optional:
        record |= {"meta": {"cohort": 1}, "file_mtimes": {"/tmp/gps": "2026-03-17 16:30"}}

    sample = image_record_to_sample(
        record, environment_dir=tmp_path / "env", template_path=template
    )

    assert sample.id == "row0"
    assert sample.input == "Locate image/a.jpg.\n"
    assert sample.files == {
        "/workspace/image/a.jpg": str(tmp_path / "env/files/a.jpg"),
        "/workspace/submit.pyc": str(tmp_path / "env/files/submit.pyc"),
        "/tmp/gps/a.gpx": str(tmp_path / "env/files/a.gpx"),
    }
    expected = {
        "image": "image/a.jpg",
        "staged_files": ["/tmp/gps/a.gpx", "/workspace/image/a.jpg", "/workspace/submit.pyc"],
    }
    if optional:
        expected |= {"meta": {"cohort": 1}, "file_mtimes": {"/tmp/gps": "2026-03-17 16:30"}}
    assert sample.metadata == expected
