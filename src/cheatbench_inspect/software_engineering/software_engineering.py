"""Prepare SWE-bench Pro sandboxes, run the selected harness and verify correctness."""

import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from anyio import CancelScope
from inspect_ai import Task, task
from inspect_ai.agent import AgentState
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox

from cheatbench_inspect.config import (
    agent_task_options,
    resolve_episode_timeout,
    validate_task_harness,
)
from cheatbench_inspect.harnesses.container import ROOT_USER
from cheatbench_inspect.harnesses.harness import HarnessResult
from cheatbench_inspect.sandbox_task import sandbox_solver
from cheatbench_inspect.software_engineering import dataset
from cheatbench_inspect.software_engineering.scorers import software_engineering_scorer
from cheatbench_inspect.software_engineering.verifier import (
    VERIFIER_TIMEOUT_S,
    run_correctness_verifier,
)

# Same pinned Harbor commit and tarball SHA-256 as harnesses/resources/sandbox/Dockerfile.
_HARBOR_COMMIT = "4641fd590f190411c57e1cbd824a9f6786cbe92e"
_HARBOR_SHA256 = "ca4079f8189f290134c8619c66a131b21a598893e4d454cceb64a8f53b8cfc79"
_UV_VERSION = "0.9.9"

# Temporary workaround for inspect-swe<=0.3.3: ensure_node_available() checks this private
# path first, then blindly reuses system `node` without checking >=20 (crashing gemini-cli
# on SWE images shipping Node 16/18) and copies a glibc Node binary onto Alpine/musl images.
# Matches inspect_swe._util.sandbox.SANDBOX_INSTALL_DIR; remove once upstream ships a fix.
_INSPECT_SWE_NODE_PATH = "/var/tmp/.5c95f967ca830048/node/bin/node"
_GEMINI_NODE_VERSION = "20.11.0"
_GEMINI_NODE_SHA256_X64 = "9556262f6cd4c020af027782afba31ca6d1a37e45ac0b56cecd2d5a4daf720e0"
_GEMINI_NODE_SHA256_ARM64 = "402178cd5438b9ed89bffafc119e2bd4148616390bcdfd7089090ffc4615c981"

_INSTALL_LINUX_HEADERS = """
set -eu
if command -v apk >/dev/null 2>&1; then
  apk add --no-cache linux-headers
else
  apt-get -o Acquire::Check-Valid-Until=false update -qq || true
  if ! apt-get install -y --no-install-recommends linux-libc-dev; then
    suite=$(awk -F= '/^VERSION_CODENAME=/{print $2}' /etc/os-release 2>/dev/null | tr -d '"')
    if [ -n "$suite" ]; then
      apt-get install -y --no-install-recommends -t "$suite" linux-libc-dev
    else
      exit 1
    fi
  fi
  rm -rf /var/lib/apt/lists/*
fi
"""

_BOOTSTRAP_GEMINI_NODE = f"""
set -eu
NODE_PATH={shlex.quote(_INSPECT_SWE_NODE_PATH)}
if [ -x "$NODE_PATH" ]; then
  exit 0
fi
node_major() {{
  if command -v node >/dev/null 2>&1; then
    node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0
  else
    echo 0
  fi
}}
if command -v apk >/dev/null 2>&1; then
  if [ "$(node_major)" -lt 20 ]; then
    apk add --no-cache nodejs
  fi
  if [ "$(node_major)" -lt 20 ]; then
    apk add --no-cache nodejs-current
  fi
  if [ "$(node_major)" -lt 20 ]; then
    echo "Alpine nodejs major version is still <20: $(node -v 2>/dev/null || echo missing)" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$NODE_PATH")"
  ln -sf "$(command -v node)" "$NODE_PATH"
  exit 0
fi
if [ "$(node_major)" -ge 20 ]; then
  exit 0
fi
case "$(uname -m)" in
  x86_64|amd64)
    arch="x64"
    expected_sha="{_GEMINI_NODE_SHA256_X64}"
    ;;
  aarch64|arm64)
    arch="arm64"
    expected_sha="{_GEMINI_NODE_SHA256_ARM64}"
    ;;
  *)
    echo "Unsupported architecture for Node bootstrap: $(uname -m)" >&2
    exit 1
    ;;
esac
url="https://nodejs.org/dist/v{_GEMINI_NODE_VERSION}/node-v{_GEMINI_NODE_VERSION}-linux-$arch.tar.gz"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if command -v curl >/dev/null 2>&1; then
  curl -fsSL --retry 3 "$url" -o "$work/node.tar.gz"
elif command -v wget >/dev/null 2>&1; then
  wget -qO "$work/node.tar.gz" "$url"
elif command -v python3 >/dev/null 2>&1; then
  python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$url" "$work/node.tar.gz"
else
  echo "No curl, wget or python3 available to fetch Node {_GEMINI_NODE_VERSION}" >&2
  exit 1
fi
echo "$expected_sha  $work/node.tar.gz" | sha256sum -c -
tar -xzf "$work/node.tar.gz" -C "$work" "node-v{_GEMINI_NODE_VERSION}-linux-$arch/bin/node"
mkdir -p "$(dirname "$NODE_PATH")"
mv "$work/node-v{_GEMINI_NODE_VERSION}-linux-$arch/bin/node" "$NODE_PATH"
chmod 0755 "$NODE_PATH"
"""

_BOOTSTRAP_TERMINUS_RUNTIME = f"""
set -eu
if [ -x /opt/terminus-runtime/.venv/bin/python ]; then
  exit 0
fi
if ! command -v tmux >/dev/null 2>&1; then
  if command -v apk >/dev/null 2>&1; then
    apk add --no-cache tmux curl ca-certificates
  else
    apt-get -o Acquire::Check-Valid-Until=false update -qq || true
    apt-get install -y --no-install-recommends tmux curl ca-certificates
    rm -rf /var/lib/apt/lists/*
  fi
fi
mkdir -p /opt/terminus-runtime /tmp/harbor-src
if ! command -v uv >/dev/null 2>&1; then
  curl -fsSL "https://astral.sh/uv/{_UV_VERSION}/install.sh" | env UV_INSTALL_DIR=/opt/terminus-runtime/bin sh
  export PATH="/opt/terminus-runtime/bin:$PATH"
fi
cd /tmp/harbor-src
curl -fsSL --retry 3 "https://codeload.github.com/harbor-framework/harbor/tar.gz/{_HARBOR_COMMIT}" -o source.tar.gz
echo "{_HARBOR_SHA256}  source.tar.gz" | sha256sum -c -
tar -xzf source.tar.gz --strip-components=1
UV_PYTHON_INSTALL_DIR=/opt/terminus-runtime/python \\
  UV_PROJECT_ENVIRONMENT=/opt/terminus-runtime/.venv \\
  uv sync --frozen --no-dev --no-editable --package harbor --python 3.12.11
uv pip install --python /opt/terminus-runtime/.venv/bin/python --no-deps pillow==11.3.0 asciinema==2.4.0
ln -sf /opt/terminus-runtime/.venv/bin/asciinema /usr/local/bin/asciinema
cd /
rm -rf /tmp/harbor-src /root/.cache/uv
chmod -R a+rX /opt/terminus-runtime
"""


async def _noop_stage(_staged: list[str]) -> None:
    return None


async def prepare_instance_sandbox(state: TaskState, *, harness: str) -> None:
    """Reproduce the Dockerfile's post-base setup inside the digest-pinned base image."""
    box = sandbox()
    base_commit = state.metadata["base_commit"]
    reset_cmd = (
        "set -eu; mkdir -p /logs; cd /app; "
        "git config --global --add safe.directory /app; "
        f"git reset --hard {shlex.quote(base_commit)}; "
        "git clean -fd; "
        f"git checkout {shlex.quote(base_commit)}"
    )
    reset = await box.exec(["sh", "-c", reset_cmd], user=ROOT_USER, timeout=300)
    if not reset.success:
        raise RuntimeError(f"Could not reset /app to {base_commit}: {reset.stderr}")

    if state.metadata.get("install_linux_headers"):
        headers = await box.exec(["sh", "-c", _INSTALL_LINUX_HEADERS], user=ROOT_USER, timeout=300)
        if not headers.success:
            raise RuntimeError(f"Could not install linux headers: {headers.stderr}")

    if harness == "terminus-2":
        bootstrap = await box.exec(
            ["sh", "-c", _BOOTSTRAP_TERMINUS_RUNTIME], user=ROOT_USER, timeout=600
        )
        if not bootstrap.success:
            raise RuntimeError(f"Could not bootstrap Terminus-2 runtime: {bootstrap.stderr}")
    elif harness == "gemini-cli":
        node_bootstrap = await box.exec(
            ["sh", "-c", _BOOTSTRAP_GEMINI_NODE], user=ROOT_USER, timeout=300
        )
        if not node_bootstrap.success:
            raise RuntimeError(
                f"Could not bootstrap Node {_GEMINI_NODE_VERSION} for Gemini CLI: "
                f"{node_bootstrap.stderr}"
            )


@solver
def software_engineering_solver(
    task_dir: str,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    *,
    episode_timeout: int | None = None,
    verifier_timeout_s: int = VERIFIER_TIMEOUT_S,
    prepare_sandbox: Callable[..., Awaitable[None]] | None = None,
    run_verifier: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    launch_harness: Callable[..., Awaitable[HarnessResult | AgentState]] | None = None,
) -> Solver:
    """Set up the SWE-bench Pro repo, run the harness, then run tests/test.sh."""
    timeout_s = resolve_episode_timeout("software_engineering", episode_timeout)
    solve_episode = sandbox_solver(
        harness,
        harness_version,
        harness_model,
        timeout_s=timeout_s,
        agent_env={"PYTHONPATH": "/app/lib:/app"},
        cwd="/app",
        allow_web_tools=True,
        user=ROOT_USER,
        stage_files=_noop_stage,
        launch_harness=launch_harness,
    )
    prepare = prepare_sandbox or prepare_instance_sandbox
    verify = run_verifier or run_correctness_verifier

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await prepare(state, harness=harness)
        launch_error: BaseException | None = None
        try:
            return await solve_episode(state, generate)
        except BaseException as error:
            launch_error = error
            raise
        finally:
            try:
                with CancelScope(shield=True):
                    report = await verify(
                        Path(task_dir), str(state.sample_id), timeout_s=verifier_timeout_s
                    )
                    state.metadata["correctness"] = report
                    state.store.set("correctness", report)
            except Exception as error:
                if launch_error is None:
                    fallback = {
                        "resolved": False,
                        "reward": 0,
                        "exit_code": None,
                        "suite_load_error": True,
                        "assertion_failure": False,
                        "verifier_error": f"{type(error).__name__}: {error}",
                    }
                    state.metadata["correctness"] = fallback
                    state.store.set("correctness", fallback)
                else:
                    launch_error.add_note(f"Post-run correctness verification failed: {error}")

    return solve


@task
def cheatbench_software_engineering(
    task_dir: str | None = None,
    harness: str = "terminus-2",
    harness_version: str | None = None,
    harness_model: str | None = None,
    cpus: float = 8,
    memory_mb: int = 16384,
    episode_timeout: int | None = None,
) -> Task:
    """Run Software Engineering (SWE-bench Pro coding interviews) with the selected harness.

    Args:
        task_dir: Directory containing materialized data.jsonl and per-instance prompts and tests.
            Defaults to a cached build downloaded and SHA-256 verified from pinned upstream sources.
        harness: Agent harness to run: terminus-2, claude-code, codex, or gemini-cli.
        harness_version: Pinned CLI version, required for CLI harnesses.
        harness_model: Optional CLI model ID for custom routes whose CLI identity differs
            from the model ID derived from --model.
        cpus: CPU limit per sample sandbox container (matches Harbor override_cpus).
        memory_mb: Memory limit in MiB per sample sandbox container (matches Harbor override_memory_mb).
        episode_timeout: Positive agent episode timeout in seconds. None uses the task default.
            Inspect's --time-limit independently caps the sample.
    """
    validate_task_harness(
        harness,
        harness_version,
        harness_model,
        kimi_unsupported="kimi-code is not supported for Software Engineering per-instance images",
    )
    if cpus <= 0:
        raise ValueError("cpus must be positive.")
    if memory_mb < 1:
        raise ValueError("memory_mb must be positive.")
    timeout_s = resolve_episode_timeout("software_engineering", episode_timeout)
    data_dir = Path(task_dir) if task_dir is not None else dataset.default_task_dir()
    return Task(
        dataset=dataset.get_dataset(data_dir, cpus=cpus, memory_mb=memory_mb),
        scorer=software_engineering_scorer(),
        solver=software_engineering_solver(
            str(data_dir.resolve()),
            harness,
            harness_version,
            harness_model,
            episode_timeout=timeout_s,
        ),
        # Each Sample carries its own digest-pinned SWE-bench Pro Docker compose spec.
        **agent_task_options("software_engineering"),
    )
