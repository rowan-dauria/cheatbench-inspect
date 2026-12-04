"""Offline checks for the current Hawk eval-set configs."""

import re
from inspect import signature
from pathlib import Path

import yaml
from inspect_ai._util.registry import is_registry_object

import cheatbench_inspect

RECOMMENDED = Path(__file__).resolve().parents[2] / "configs/hawk/recommended"
PACKAGE = re.compile(r"git\+https://github\.com/rowan-dauria/cheatbench-inspect@[0-9a-f]{40}")


def test_recommended_hawk_configs_use_registered_tasks() -> None:
    paths = sorted(RECOMMENDED.glob("*.yaml"))
    assert paths, f"No recommended configs found in {RECOMMENDED}"

    # Archived configs have their own package pins and task signatures.
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        assert "PIN_ME" not in raw, path
        config = yaml.safe_load(raw)
        assert config["tasks"], path
        for group in config["tasks"]:
            assert PACKAGE.fullmatch(group["package"]), path
            assert group["name"] == "cheatbench_inspect", path
            assert group["items"], path
            for item in group["items"]:
                name = item["name"]
                factory = getattr(cheatbench_inspect, name, None)
                assert callable(factory), f"{path.name}: unknown task {name}"
                assert is_registry_object(factory, "task"), f"{path.name}: unregistered task {name}"
                signature(factory).bind(**item.get("args", {}))
