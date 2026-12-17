"""Each shared compose file names the published image its build inputs produce."""

import hashlib
from pathlib import Path

import pytest
import yaml

from cheatbench_inspect.harnesses.container import SANDBOX_RESOURCES
from cheatbench_inspect.harnesses.terminus import TERMINUS_COMPOSE

ROOT = Path(__file__).resolve().parents[3]
IMAGE = "ghcr.io/rowan-dauria/task-env-terminus"
BUILD_INPUTS = ("Dockerfile", "task-requirements.txt")
# The workflow publishes each runtime from one stage of the shared Dockerfile.
STAGES = {"base": "task", "terminus": "terminus"}


def _tag() -> str:
    inputs = b"".join((SANDBOX_RESOURCES / name).read_bytes() for name in BUILD_INPUTS)
    return hashlib.sha256(inputs).hexdigest()[:12]


def test_compose_names_the_image_tag_of_its_build_inputs() -> None:
    # Mirrors .github/workflows/sandbox-image.yml, which publishes this tag.
    sandbox = TERMINUS_COMPOSE.parent
    inputs = b"".join((sandbox / name).read_bytes() for name in BUILD_INPUTS)
    tag = hashlib.sha256(inputs).hexdigest()[:12]

    service = yaml.safe_load(TERMINUS_COMPOSE.read_text(encoding="utf-8"))["services"]["default"]

    assert service["image"] == f"{IMAGE}:{tag}"
    assert service["build"] == {"context": ".", "target": "terminus"}


def test_compose_is_flat_for_hawk() -> None:
    # Hawk's compose-to-Kubernetes converter rejects service keys it does not map,
    # including `extends`.
    service = yaml.safe_load(TERMINUS_COMPOSE.read_text(encoding="utf-8"))["services"]["default"]

    assert "extends" not in service


def test_compose_file_name_marks_it_as_compose_for_hawk() -> None:
    # Hawk converts a sandbox file as compose only when its name ends in compose.yaml
    # (k8s_sandbox.compose.is_docker_compose_file). Any other name is read as Helm
    # values, which Hawk refuses for compose keys such as `build` and `init`.
    assert TERMINUS_COMPOSE.name.endswith("compose.yaml")


# The tests above pin terminus-compose.yaml; these are the other shared compose files.
@pytest.mark.parametrize(
    "compose",
    [
        "base-compose.yaml",
        "base-bridge-compose.yaml",
        "base-offline-compose.yaml",
        "terminus-bridge-compose.yaml",
        "terminus-offline-compose.yaml",
    ],
)
def test_other_shared_composes_name_the_image_tag_and_are_flat(compose: str) -> None:
    runtime = compose.split("-")[0]

    service = yaml.safe_load((SANDBOX_RESOURCES / compose).read_text(encoding="utf-8"))["services"][
        "default"
    ]

    assert service["image"] == f"ghcr.io/rowan-dauria/task-env-{runtime}:{_tag()}"
    assert service["build"] == {"context": ".", "target": STAGES[runtime]}
    assert "extends" not in service


def test_workflow_publishes_both_runtimes() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/sandbox-image.yml").read_text())
    matrix = workflow["jobs"]["publish"]["strategy"]["matrix"]["include"]

    for runtime, stage in STAGES.items():
        assert {"target": runtime, "stage": stage} in matrix
