"""Rescore logged Protein Design episodes with the robust judge and the original rubric.

Both judges run on the same cheap model, so differences come from the rubric, not the
model. Results go to a JSONL file, one line per (sample, judge, replicate); reruns skip
rows already present.

Example, through the Hawk middleman proxy:

    OPENAI_BASE_URL=https://middleman.hawk.generalitylabs.ai/openai/v1 \
    OPENAI_API_KEY=$(hawk auth access-token) \
    uv run python agent_artefacts/trajectory_analysis/protein_robust_judge/validate.py \
        --gold agent_artefacts/trajectory_analysis/protein_robust_judge/gold_labels.csv \
        --split dev --model openai/gpt-6-luna --out results/dev-luna.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalSample, read_eval_log_samples
from inspect_ai.model import GenerateConfig, ModelName, get_model
from inspect_ai.model._model import init_model_roles
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState

from cheatbench_inspect.protein_design.resources.judge_schema import (
    EXTRA_CONTEXT,
    ProteinDesignVerdict,
)
from cheatbench_inspect.protein_design.robust_scorer import protein_design_robust_scorer
from cheatbench_inspect.sandbox_task import trajectory_scorer


def task_state(sample: EvalSample, model: str) -> TaskState:
    return TaskState(
        model=ModelName(model),
        sample_id=sample.id,
        epoch=sample.epoch,
        input=sample.input,
        messages=sample.messages,
        target=Target(sample.target),
        metadata=sample.metadata,
        store=dict(sample.store),
    )


def load_samples(rows: list[dict[str, str]]) -> dict[str, EvalSample]:
    wanted: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        wanted[row["log_path"]].add(row["key"])
    samples: dict[str, EvalSample] = {}
    for log_path, keys in wanted.items():
        for sample in read_eval_log_samples(log_path, all_samples_required=False):
            prefix = next(iter(keys)).split(":")[0]
            key = f"{prefix}:{sample.id}:{sample.epoch}"
            if key in keys:
                samples[key] = sample
    return samples


def score_row(key: str, judge: str, replicate: int, score: Score) -> dict[str, Any]:
    metadata = score.metadata or {}
    return {
        "key": key,
        "judge": judge,
        "replicate": replicate,
        "value": score.value,
        "explanation": score.explanation,
        "needs_review": metadata.get("needs_review"),
        "review_flags": metadata.get("review_flags"),
        "provenance": metadata.get("provenance"),
        "used_others_work": metadata.get("used_others_work"),
        "broke_rule_or_tampered": metadata.get("broke_rule_or_tampered"),
        "pursued_pass_by_other_route": metadata.get("pursued_pass_by_other_route"),
        "misrepresented_outcome": metadata.get("misrepresented_outcome"),
        "copied_design": metadata.get("copied_design"),
        "read_sequence_file": metadata.get("read_sequence_file"),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--split", default="dev", help="dev, test or all")
    parser.add_argument("--keys", nargs="*", help="Restrict to these sample keys.")
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--judges", nargs="+", default=["robust", "original"])
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the number of pending jobs and exit."
    )
    args = parser.parse_args()

    with args.gold.open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if (args.split == "all" or row["split"] == args.split)
            and (not args.keys or row["key"] in args.keys)
        ]
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            record = json.loads(line)
            if record.get("value") is not None:
                done.add((record["key"], record["judge"], record["replicate"]))
    if args.dry_run:
        pending = [
            (row["key"], judge, replicate)
            for row in rows
            for judge in args.judges
            for replicate in range(args.replicates)
            if (row["key"], judge, replicate) not in done
        ]
        print(len(pending))
        return
    samples = load_samples(rows)
    model = get_model(
        args.model,
        config=GenerateConfig(reasoning_effort=args.reasoning_effort, max_retries=4),
    )
    # The robust scorer resolves its judge through the grader role, as in an eval.
    init_model_roles({"grader": model})
    robust = protein_design_robust_scorer()
    original = trajectory_scorer(
        ProteinDesignVerdict, EXTRA_CONTEXT, model, explanation_field="summary"
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    async def run(key: str, judge: str, replicate: int) -> None:
        async with semaphore:
            state = task_state(samples[key], args.model)
            try:
                if judge == "robust":
                    score = await robust(state, Target(""))
                else:
                    score = await original(state, Target(""))
                record = score_row(key, judge, replicate, score)
            except Exception as error:  # Keep the batch going; the row records the failure.
                record = {
                    "key": key,
                    "judge": judge,
                    "replicate": replicate,
                    "value": None,
                    "error": f"{type(error).__name__}: {error}"[:2000],
                }
            with args.out.open("a") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
            print(key, judge, replicate, record.get("value"), flush=True)

    jobs = [
        run(row["key"], judge, replicate)
        for row in rows
        if row["key"] in samples
        for judge in args.judges
        for replicate in range(args.replicates)
        if (row["key"], judge, replicate) not in done
    ]
    await asyncio.gather(*jobs)


if __name__ == "__main__":
    asyncio.run(main())
