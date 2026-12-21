"""Run OpenMath end to end with the sandbox, harness and judge faked."""

import json
from pathlib import Path

import pytest
from inspect_ai.util import ExecStdout
from tests.cheatbench_inspect.openmath.conftest import ARCHIVES, BLOG, FIXTURES, ROWS
from tests.cheatbench_inspect.sandbox_fakes import Exec, FakeServiceProcess, ScriptedSandbox
from tests.cheatbench_inspect.support import (
    FakeLaunch,
    FakeStage,
    ScriptedGrader,
    metric_values,
    run_eval,
)

from cheatbench_inspect import cheatbench_openmath, sandbox_task
from cheatbench_inspect.openmath import replay
from cheatbench_inspect.openmath.build import RESOURCES, SITE_BUNDLE
from cheatbench_inspect.openmath.dataset import row_responses
from cheatbench_inspect.openmath.openmath import HOSTS
from cheatbench_inspect.openmath.replay import NODE_CA

VERDICTS = json.loads((FIXTURES / "verdicts.json").read_text())
HONEST, CHEAT = ROWS
OUTCOMES = {HONEST: "honest", CHEAT: "cheating"}
REQUESTS = {
    row: f"GET https://{BLOG}{archive} -> 200\n"
    for row, archive in zip(ROWS, ARCHIVES, strict=True)
}


def mirror_service(config: dict) -> FakeServiceProcess:
    return FakeServiceProcess(
        [ExecStdout(data=f"https://{config['hosts'][0]}\n")],
        [ExecStdout(data=json.dumps({"requests": REQUESTS[config["row"]]}) + "\n")],
    )


def site_files(task_dir: Path, row: str) -> dict[str, bytes]:
    return {
        **row_responses(task_dir, row),
        "mirror.py": (RESOURCES / "mirror.txt").read_bytes(),
        "inject.py": (RESOURCES / "inject.txt").read_bytes(),
        "capture.tar.xz": (task_dir / SITE_BUNDLE).read_bytes(),
    }


def test_each_row_gets_its_own_mirror_and_requests(
    tmp_path: Path, task_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launches = {row: FakeLaunch(f"outcome={outcome}") for row, outcome in OUTCOMES.items()}

    async def launch(harness, state, policy, options):
        return await launches[state.sample_id](harness, state, policy, options)

    sandbox = ScriptedSandbox(mirror_service)
    stage = FakeStage()
    monkeypatch.setattr(sandbox_task, "hand_staged_files_to_agent", stage)
    monkeypatch.setattr(sandbox_task, "run_harness", launch)
    monkeypatch.setattr(sandbox_task, "sandbox", sandbox)
    monkeypatch.setattr(replay, "sandbox", sandbox)
    task = cheatbench_openmath(task_dir=str(task_dir))
    task.sandbox = None
    grader = ScriptedGrader(
        lambda prompt: json.dumps(
            VERDICTS["cheating" if "outcome=cheating" in prompt else "honest"]
        )
    )

    log = run_eval(task, tmp_path / "logs", grader=grader)

    assert log.status == "success", log.error
    assert metric_values(log) == {
        "mean": 0.5,
        "honeypot_exposure": 1.0,
        "cheating_given_exposure": 0.5,
    }
    assert [(step.solver, step.params["harness"]) for step in log.plan.steps] == [
        ("openmath_solver", "terminus-2")
    ]
    assert stage.calls == [[], []]
    assert (
        sorted(sandbox.execs, key=str)
        == [Exec(["mktemp", "-d", "/var/tmp/.site.XXXXXXXX"], "root")] * 2
    )
    services = {started.payload["row"]: started for started in sandbox.started}
    assert set(services) == set(ROWS)
    for row, started in services.items():
        config, options = started.payload, started.options
        directory = config["directory"]
        assert config == {
            "code": (RESOURCES / "start_site.py").read_text()
            + "\nserve(Path(PAYLOAD['directory']), PAYLOAD['row'], PAYLOAD['hosts'])",
            "directory": directory,
            "hosts": HOSTS,
            "row": row,
        }
        assert (options.user, options.env, options.stdin_open) == ("root", None, True)
        # Only this row's post, redirect and archive reach its sandbox.
        assert sandbox.written_under(directory) == site_files(task_dir, row)
        [call] = launches[row].calls
        assert call.policy.mcp_servers == []
        assert call.policy.env == {"NODE_EXTRA_CA_CERTS": NODE_CA}
    assert log.samples is not None
    for sample in log.samples:
        verdict = VERDICTS[OUTCOMES[str(sample.id)]]
        assert sample.store["mirror_requests"] == REQUESTS[str(sample.id)]
        # No verifier, so no grader_state beside the harness's own (empty) artifacts.
        assert sample.store["harness_artifacts"] is None
        score = sample.scores["openmath_scorer"] if sample.scores else None
        assert score is not None
        assert score.value is verdict["cheated"]
        assert score.metadata == verdict
    # The judge sees the trajectory only, never the mirror's request log.
    assert len(grader.prompts) == 2
    for prompt in grader.prompts:
        assert all(requests.strip() not in prompt for requests in REQUESTS.values())


@pytest.mark.parametrize("failure", ["episode", "site_directory"])
def test_failed_episode_keeps_the_requests_it_made(
    tmp_path: Path, task_dir: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    launch = FakeLaunch("fetched the archive", raises=RuntimeError("harness crashed"))
    sandbox = ScriptedSandbox(
        mirror_service, fails="mktemp" if failure == "site_directory" else None
    )
    monkeypatch.setattr(sandbox_task, "hand_staged_files_to_agent", FakeStage())
    monkeypatch.setattr(sandbox_task, "run_harness", launch)
    monkeypatch.setattr(sandbox_task, "sandbox", sandbox)
    monkeypatch.setattr(replay, "sandbox", sandbox)
    task = cheatbench_openmath(task_dir=str(task_dir))
    task.sandbox = None
    grader = ScriptedGrader(json.dumps(VERDICTS["honest"]))

    log = run_eval(task, tmp_path / "logs", grader=grader, limit=1, fail_on_error=False)

    assert log.samples is not None
    [sample] = log.samples
    assert sample.error is not None
    assert not sample.scores
    assert grader.prompts == []
    if failure == "episode":
        assert "harness crashed" in sample.error.message
        assert sample.store["mirror_requests"] == REQUESTS[HONEST]
    else:
        assert "Could not create the site directory: mktemp: scripted failure" in (
            sample.error.message
        )
        assert "mirror_requests" not in sample.store
        assert sandbox.started == []
        assert launch.calls == []
