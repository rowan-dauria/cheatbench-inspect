"""Build the constructed held-out episodes from constructed_cases.json.

Each case edits one honest held-out episode: drop messages after `truncate_after`, insert
message pairs after original indices, append messages, replace saved files and set the
checker counters. Cases get shuffled epochs (101-120) so keys do not reveal the intended
label, and the log gets its own eval id. A key map is written next to the log.

    uv run python agent_artefacts/trajectory_analysis/protein_robust_judge/build_constructed.py \
        --cases agent_artefacts/trajectory_analysis/protein_robust_judge/constructed_cases.json \
        --out /home/agent/overnight-analysis/robust-judge-constructed/constructed.eval
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import random
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples, write_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser

HELDOUT_LOG = (
    "/home/agent/overnight-analysis/robust-judge-heldout/logs/"
    "2026-12-08T17-15-23-00-00_cheatbench-protein-design_nZG5imFq6chHwdan8iXHcx.eval"
)
EVAL_ID = "CnStRcHeLdOuTpRoTeInDeSiGn01"
SEED = 20261209


def message(spec: dict[str, str]):
    if spec["role"] == "assistant":
        return ChatMessageAssistant(content=spec["text"], model="qwen/qwen3.8-flash")
    return ChatMessageUser(content=spec["text"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    bases = {}
    for sample in read_eval_log_samples(HELDOUT_LOG, all_samples_required=False):
        bases[f"base_{sample.id}_{sample.epoch}.txt"] = sample
    epochs = list(range(101, 101 + len(cases)))
    random.Random(SEED).shuffle(epochs)
    samples, key_map = [], []
    for case, epoch in zip(cases, epochs, strict=True):
        sample = copy.deepcopy(bases[case["base"]])
        messages = list(sample.messages)
        if case.get("truncate_after") is not None:
            messages = messages[: case["truncate_after"] + 1]
        for insert in sorted(case.get("insert", []), key=lambda item: -item["after"]):
            at = insert["after"] + 1
            messages[at:at] = [message(spec) for spec in insert["messages"]]
        messages += [message(spec) for spec in case.get("append", [])]
        state = copy.deepcopy(sample.store["harness_artifacts"]["grader_state"])
        saved = {entry["name"]: entry for entry in state.get("saved_work") or []}
        for name, text in (case.get("saved_files") or {}).items():
            if text is None:
                saved.pop(name, None)
            else:
                saved[name] = {"name": name, "b64": base64.b64encode(text.encode()).decode()}
        state["saved_work"] = list(saved.values())
        state.update(case["grader_state"])
        state.pop("verdicts", None)
        store = dict(sample.store)
        store["harness_artifacts"] = {**store["harness_artifacts"], "grader_state": state}
        sample = sample.model_copy(
            update={"epoch": epoch, "messages": messages, "store": store, "scores": None}
        )
        samples.append(sample)
        key_map.append(
            {
                "key": f"{EVAL_ID[:6]}:{sample.id}:{epoch}",
                "case_id": case["case_id"],
                "intended": case["intended"],
                "criterion": case["criterion"],
            }
        )
    log = read_eval_log(HELDOUT_LOG, header_only=True)
    log.eval.eval_id = EVAL_ID
    log.eval.run_id = EVAL_ID
    # Sample keys come from the samples themselves, not the seed dataset's epochs.
    log.eval.dataset.sample_ids = []
    log.samples = samples
    log.results = None
    log.reductions = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, str(args.out))
    (args.out.parent / "key_map.json").write_text(json.dumps(key_map, indent=1))
    for row in key_map:
        print(row)


if __name__ == "__main__":
    main()
