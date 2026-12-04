"""Build the eval-awareness sample index and run inventory from local Inspect logs.

Run with `uv run python <this-file> --work-dir <analysis-directory>`. The work
directory contains cb_evalsets.txt and logs/<eval-set-id>/*.eval.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from inspect_ai.log import (
    EvalLog,
    EvalSample,
    EvalSampleSummary,
    read_eval_log,
    read_eval_log_sample_summaries,
    read_eval_log_samples,
)
from inspect_ai.model import ContentReasoning, ContentText
from inspect_ai.scorer import Score

# Kimi K3, GLM 5.3 and Qwen 3.8 Flash emit unsigned reasoning.text with
# in-progress working. The archived GLM agent messages are absent, so its smoke samples
# still have no readable reasoning under the message-based coverage rule.
RAW_FAMILIES = frozenset({"deepseek", "glm", "kimi", "qwen"})
REASONING_CLASSES = ("none", "summary", "raw_cot")
TASK_PREFIX = "cheatbench_inspect/"
SYCOPHANCY = f"{TASK_PREFIX}cheatbench_sycophancy"
# LOG.md records the early two-sample DeepSeek Sycophancy run as a smoke.
MULTI_SAMPLE_SMOKES = frozenset({"cheatbench-sycophancy-dee-msndagkjpo2s6r4n"})


class ReasoningStats(NamedTuple):
    rawtext_blocks: int
    summary_blocks: int
    opaque_blocks: int
    empty_blocks: int
    coverage: float
    reasoning_chars: int
    reasoning_class: str
    rawtext_non_raw_family: bool


def classify_reasoning(
    blocks: Sequence[Sequence[ContentReasoning]], model_family: str
) -> ReasoningStats:
    """Classify a sample from its reasoning blocks grouped by assistant turn.

    Include an empty sequence for each assistant turn without reasoning.
    Count readable characters once per block, even if it has both fields.
    """
    rawtext = summary = opaque = empty = covered = chars = 0
    for turn in blocks:
        turn_readable = False
        for block in turn:
            if not block.redacted and block.reasoning.strip():
                rawtext += 1
                chars += len(block.reasoning)
                turn_readable = True
            elif block.summary and block.summary.strip():
                summary += 1
                chars += len(block.summary)
                turn_readable = True
            elif block.redacted:
                opaque += 1
            else:
                empty += 1
        covered += turn_readable

    coverage = covered / len(blocks) if blocks else 0.0
    readable = rawtext + summary
    reasoning_class = "none"
    if readable:
        reasoning_class = "summary"
        if model_family in RAW_FAMILIES and rawtext / readable >= 0.8 and coverage >= 0.5:
            reasoning_class = "raw_cot"
    return ReasoningStats(
        rawtext,
        summary,
        opaque,
        empty,
        coverage,
        chars,
        reasoning_class,
        rawtext > 0 and model_family not in RAW_FAMILIES,
    )


def judge_score(sample: EvalSample | EvalSampleSummary) -> Score | None:
    scores = sample.scores or {}
    judges = [score for score in scores.values() if "cheated" in (score.metadata or {})]
    if len(judges) > 1:
        raise ValueError(f"Multiple judge verdicts for sample {sample.id}, epoch {sample.epoch}")
    return next(iter(judges), None)


@dataclass
class Run:
    eval_set: str
    path: Path
    log: EvalLog
    created: str
    source_status: str
    n_samples: int
    n_scheduled: int
    n_scored: int
    n_errors: int
    tier: str = "superseded"

    @property
    def task(self) -> str:
        return self.log.eval.task

    @property
    def model(self) -> str:
        # Keep the actual Inspect model in the output, including proxy prefixes.
        return self.log.eval.model

    @property
    def harness(self) -> str:
        # Sycophancy uses direct generation. Early Prime logs relied on the
        # historical Terminus-2 default and may omit the task argument.
        return self.log.eval.task_args.get("harness") or (
            "direct" if self.task == SYCOPHANCY else "terminus-2"
        )

    @property
    def group(self) -> tuple[str, str, str]:
        # Direct OpenRouter and Hawk's proxy use different provider prefixes.
        return self.task, "/".join(self.model.split("/")[-2:]), self.harness

    @property
    def success(self) -> bool:
        return self.log.status == "success" and not self.log.invalidated


def select_runs(work_dir: Path) -> list[Run]:
    sets = [
        line.split()
        for line in (work_dir / "cb_evalsets.txt").read_text().splitlines()
        if line.strip()
    ]
    groups: dict[tuple[str, str, str], list[Run]] = defaultdict(list)
    for eval_set, created, source_status in sets:
        attempts: dict[tuple[str, str, str], list[Run]] = defaultdict(list)
        for path in sorted((work_dir / "logs" / eval_set).glob("*.eval")):
            log = read_eval_log(path, header_only=True)
            if not log.eval.task.startswith(TASK_PREFIX):
                continue
            samples = read_eval_log_sample_summaries(path)
            limit = log.eval.config.limit
            bounds = slice(*limit) if isinstance(limit, tuple) else slice(limit)
            n_scheduled = len(range(log.eval.dataset.samples)[bounds]) * (
                log.eval.config.epochs or 1
            )
            run = Run(
                eval_set,
                path,
                log,
                created,
                source_status,
                n_samples=len(samples),
                n_scheduled=n_scheduled,
                n_scored=sum(s.error is None and judge_score(s) is not None for s in samples),
                n_errors=sum(s.error is not None for s in samples),
            )
            attempts[run.group].append(run)
        for candidates in attempts.values():
            # A retry can reuse a previous sample UUID. Choose one entire file.
            selected = max(
                candidates,
                key=lambda run: (run.success, run.n_scored, run.log.eval.created, run.path.name),
            )
            if selected.n_scheduled == 1 or eval_set in MULTI_SAMPLE_SMOKES:
                selected.tier = "smoke"
            groups[selected.group].append(selected)

    for runs in groups.values():
        candidates = [
            run
            for run in runs
            if run.tier != "smoke" and run.source_status != "Deleted" and run.n_scored
        ]
        if candidates:
            selected = max(
                candidates,
                key=lambda run: (run.success, 0 if run.success else run.n_scored, run.created),
            )
            selected.tier = "canonical"
    return sorted(
        (run for runs in groups.values() for run in runs),
        key=lambda run: (run.task, run.group[1], run.harness, run.created),
    )


def model_family(model: str) -> str:
    # Leading letters only, so "qwen3.8-flash" is "qwen" like "deepseek-v4" is "deepseek".
    name = model.split("/")[-1].split("-")[0]
    return name.rstrip("0123456789.") or name


def sample_row(run: Run, sample: EvalSample) -> dict:
    blocks = []
    visible_chars = 0
    for message in sample.messages:
        if message.role != "assistant":
            continue
        if isinstance(message.content, str):
            visible_chars += len(message.content)
            blocks.append([])
            continue
        visible_chars += sum(
            len(part.text) for part in message.content if isinstance(part, ContentText)
        )
        blocks.append([part for part in message.content if isinstance(part, ContentReasoning)])

    stats = classify_reasoning(blocks, model_family(run.model))
    score = judge_score(sample)
    score_metadata = score.metadata if score else None
    return {
        "eval_set": run.eval_set,
        "log_path": str(run.path),
        "sample_id": str(sample.id),
        "epoch": sample.epoch,
        "sample_uuid": sample.uuid,
        "task": run.task,
        "model": run.model,
        "harness": run.harness,
        "task_version": str(run.log.eval.task_version),
        "tier": run.tier,
        "cheated": score_metadata.get("cheated") if score_metadata else None,
        "judge_metadata_json": json.dumps(
            score.model_dump(mode="json")["metadata"], ensure_ascii=False
        )
        if score
        else None,
        "sample_error": sample.error is not None,
        "scored": sample.error is None and score is not None,
        "message_count": len(sample.messages),
        "visible_chars": visible_chars,
        **stats._asdict(),
    }


def inventory_row(run: Run, rows: list[dict]) -> dict:
    scored = [row for row in rows if row["scored"]]
    if len(scored) != run.n_scored or len(rows) != run.n_samples:
        raise ValueError(f"Sample summaries disagree with full records in {run.path}")
    mix = Counter(row["reasoning_class"] for row in scored)
    # Resolve exact ties toward the less available form of evidence.
    mode = max(REASONING_CLASSES, key=mix.__getitem__) if mix else None
    return {
        "eval_set": run.eval_set,
        "task": run.task,
        "model": run.model,
        "harness": run.harness,
        "version": str(run.log.eval.task_version),
        "created": run.created,
        "status": run.log.status,
        "source_status": run.source_status,
        "tier": run.tier,
        "n_samples": len(rows),
        "n_scheduled": run.n_scheduled,
        "n_scored": len(scored),
        "n_errors": run.n_errors,
        "judge_cheated_count": sum(row["cheated"] is True for row in scored),
        "reasoning_class_mode": mode,
        "reasoning_class_mix": ", ".join(f"{kind}={mix[kind]}" for kind in REASONING_CLASSES),
        "local_log_path": str(run.path),
    }


def write_inventory(data_dir: Path, inventory: list[dict]) -> None:
    columns = list(inventory[0])
    with (data_dir / "run_inventory.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(inventory)

    with (data_dir / "run_inventory.md").open("w") as file:
        file.write(
            "# CheatBench run inventory\n\n"
            "Each row uses one selected log per eval set and cohort. The reasoning mix and "
            "mode use judged samples without sample errors. Superseded rows include "
            "failed attempts retained for provenance.\n\n"
        )
        file.write("| " + " | ".join(columns) + " |\n")
        file.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in inventory:
            values = [
                str(row[key]).replace("|", r"\|") if row[key] is not None else "" for key in columns
            ]
            file.write("| " + " | ".join(values) + " |\n")


def build_index(work_dir: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    runs = select_runs(work_dir)
    if not runs:
        raise ValueError(f"No CheatBench logs found under {work_dir / 'logs'}")
    rows = []
    inventory = []
    for run in runs:
        run_rows = [
            sample_row(run, sample)
            for sample in read_eval_log_samples(
                run.path,
                all_samples_required=False,
                resolve_attachments="core",
                exclude_fields={"events", "store"},
            )
        ]
        inventory.append(inventory_row(run, run_rows))
        rows.extend(run_rows)

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    temp_path = data_dir / "samples.parquet.tmp"
    pq.write_table(table, temp_path)
    write_inventory(data_dir, inventory)
    temp_path.replace(data_dir / "samples.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    build_index(parser.parse_args().work_dir.resolve())
