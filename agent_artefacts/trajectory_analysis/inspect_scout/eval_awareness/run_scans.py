"""Select indexed samples, preflight the token budget and run one Scout scanner."""

import argparse
import asyncio
import fcntl
import json
import math
import os
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd
from inspect_ai.event import ModelEvent
from inspect_ai.log import transcript as scan_transcript
from inspect_ai.model import get_model
from inspect_scout import Transcript, TranscriptContent, columns, scan, transcripts_from

from .scanners import (
    BILLED_INPUT_RATIO,
    CONTEXT_WINDOW,
    GENERATION_CONFIG,
    MAX_TOKENS,
    MODEL,
    SCANNERS,
    STRUCTURED_ATTEMPTS,
    scanner_windows,
)
from .spend import token_cost, usage_from_scan
from .task_context import context_for

WORK_DIR = Path("/home/agent/overnight-analysis/eval-awareness")
PROJECT_MAX_USD = 60.0
OPENROUTER_URL = "https://openrouter.ai/api/v1"
FACTORIES = {factory.__name__: factory for factory in SCANNERS}


def _local_path(uri: str) -> str:
    parsed = urlsplit(uri)
    if parsed.scheme and (parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}):
        raise ValueError(f"Expected a local eval log path, got {uri}")
    return str(Path(unquote(parsed.path) if parsed.scheme else uri).resolve())


def _task_name(task: str) -> str:
    return task.rsplit("/", 1)[-1].replace("-", "_").removeprefix("cheatbench_")


def select_samples(
    samples: pd.DataFrame,
    *,
    track: str | None = None,
    tiers: list[str] | None = None,
    tasks: list[str] | None = None,
    models: list[str] | None = None,
    uuids: list[str] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    selected = samples[samples["scored"].fillna(False)] if "scored" in samples else samples
    if track:
        sycophancy = selected["task"].map(_task_name) == "sycophancy"
        reasoning = "summary" if track == "B" else "raw_cot"
        selected = selected[
            (selected["reasoning_class"] == reasoning) & (sycophancy == (track == "C"))
        ]
    if tiers:
        selected = selected[selected["tier"].isin(tiers)]
    if tasks:
        selected = selected[selected["task"].map(_task_name).isin(map(_task_name, tasks))]
    if models:
        selected = selected[selected["model"].isin(models)]
    if uuids:
        available = set(selected["sample_uuid"])
        if missing := set(uuids) - available:
            raise ValueError(f"Requested sample UUIDs absent after filtering: {sorted(missing)}")
        selected = selected[selected["sample_uuid"].isin(uuids)]
    if limit is not None:
        selected = selected.head(limit)
    if selected.empty:
        raise ValueError("No matching scored samples.")
    if selected["sample_uuid"].isna().any() or selected["sample_uuid"].duplicated().any():
        raise ValueError("Selected samples must have unique non-null UUIDs.")
    return selected


def _index_key(source: str, sample_id: str | int, epoch: int) -> tuple[str, str, int]:
    return _local_path(source), str(sample_id), int(epoch)


def onset_variables(rows: list[dict]):
    contexts = {}
    for row in rows:
        key = _index_key(row["log_path"], row["sample_id"], row["epoch"])
        verdict = json.loads(row["judge_metadata_json"])
        verdict["cheated"] = row["cheated"]
        if type(verdict["cheated"]) is not bool:
            raise ValueError(f"Missing boolean judge verdict for {key}")
        contexts[key] = {
            "task_context": context_for(row["task"]),
            "judge_verdict": json.dumps(verdict, ensure_ascii=False),
        }

    def lookup(transcript: Transcript) -> dict[str, str]:
        return contexts[
            _index_key(transcript.source_uri, transcript.task_id, transcript.task_repeat)
        ]

    return lookup


def request_reserve(local_tokens: int) -> float:
    return sum(
        token_cost(math.ceil(local_tokens * 1.60) + attempt * (MAX_TOKENS + 1024), MAX_TOKENS)
        for attempt in range(STRUCTURED_ATTEMPTS)
    )


class RequestBudget:
    """Reserve each in-flight window, then settle it against recorded requests."""

    def __init__(self) -> None:
        self.limit: float | None = None
        self.spent = 0.0
        self.in_flight = 0.0

    @contextmanager
    def window(self, local_tokens: int):
        reserve = request_reserve(local_tokens)
        if self.limit is not None and self.spent + self.in_flight + reserve > self.limit:
            raise ValueError("Paid request refused by the remaining tier-aware reserve.")
        events = scan_transcript()
        start = len(events.events)
        self.in_flight += reserve
        try:
            yield
        finally:
            self.in_flight -= reserve
            self.spent += sum(
                token_cost(event.output.usage.input_tokens, event.output.usage.output_tokens)
                for event in events.events[start:]
                if isinstance(event, ModelEvent) and event.model == MODEL and event.output.usage
            )


async def estimate_sample(
    transcript: Transcript, scanner: str, variables=None, context_window: int = CONTEXT_WINDOW
) -> dict:
    if scanner == "awareness_regex":
        return {"segments": 0, "input_tokens": 0, "request_input_tokens": []}
    sizes = [
        tokens
        async for _, _, _, _, tokens in scanner_windows(
            transcript,
            scanner,
            get_model("mockllm/model"),
            "deadbeef",
            variables,
            context_window=context_window,
        )
    ]
    return {"segments": len(sizes), "input_tokens": sum(sizes), "request_input_tokens": sizes}


async def preflight(
    transcripts,
    rows: list[dict],
    scanner: str,
    variables=None,
    context_window: int = CONTEXT_WINDOW,
) -> list[dict]:
    selected = {row["sample_uuid"]: row for row in rows}
    estimates = []
    async with transcripts.reader() as reader:
        async for info in reader.index():
            if info.transcript_id not in selected:
                raise ValueError(f"Unexpected transcript {info.transcript_id}")
            row = selected.pop(info.transcript_id)
            if _index_key(info.source_uri, info.task_id, info.task_repeat) != _index_key(
                row["log_path"], row["sample_id"], row["epoch"]
            ):
                raise ValueError(f"Index identity mismatch for {info.transcript_id}")
            content = TranscriptContent(messages="all", metadata=False)
            transcript = await reader.read(info, content)
            estimates.append(
                {
                    "sample_uuid": info.transcript_id,
                    "sample_id": info.task_id,
                    "epoch": info.task_repeat,
                    "model": info.model,
                    "task": info.task_set,
                    **await estimate_sample(transcript, scanner, variables, context_window),
                }
            )
    if selected:
        raise ValueError(f"{len(selected)} indexed UUIDs missing from the source logs.")
    return estimates


def enforce_budget(estimated: float, limit: float | None) -> None:
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        raise ValueError("--max-usd must be finite and nonnegative.")
    if limit is not None and estimated > limit:
        raise ValueError(f"Estimated cost ${estimated:.6f} exceeds --max-usd ${limit:.6f}.")


def project_spend(scan_root: Path) -> float:
    cost = 0.0
    for path in scan_root.glob("*/scan_id=*/_summary.json"):
        usage_path = path.with_name("usage.json")
        usage = json.loads(usage_path.read_text()) if usage_path.exists() else {}
        if usage.get("pricing") == "per_request_tiered":
            cost += usage["cost_usd"]
            continue
        summary = json.loads(path.read_text())
        for scanner, data in summary["scanners"].items():
            if MODEL in data["model_usage"]:
                cost += usage_from_scan(path.parent, scanner)["cost_usd"]
    return cost


def run(args: argparse.Namespace) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.tag):
        raise ValueError("Replicate tags must be single directory names.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if not 1 <= args.estimated_output_tokens <= MAX_TOKENS:
        raise ValueError(f"--estimated-output-tokens must be between 1 and {MAX_TOKENS}.")
    if not 8_000 <= args.context_window <= CONTEXT_WINDOW:
        raise ValueError(f"--context-window must be between 8000 and {CONTEXT_WINDOW}.")
    chargeable = args.scanner != "awareness_regex" and args.scanner_model == MODEL
    if args.scanner_model != MODEL and not args.scanner_model.startswith("mockllm/"):
        raise ValueError("This project permits Haiku on OpenRouter and offline mockllm only.")
    if chargeable and not args.dry_run and args.max_usd is None:
        raise ValueError("--max-usd is required for a paid scan.")

    uuids = args.sample_uuid or []
    if args.sample_list:
        uuids = [*uuids, *args.sample_list.read_text().split()]
        if not uuids:
            raise ValueError("--sample-list is empty.")
    rows = select_samples(
        pd.read_parquet(args.index),
        track=args.track,
        tiers=args.tier,
        tasks=args.task,
        models=args.model,
        uuids=uuids,
        limit=args.limit,
    ).to_dict("records")
    paths = sorted({_local_path(row["log_path"]) for row in rows})
    transcripts = transcripts_from(paths).where(
        columns.transcript_id.in_([row["sample_uuid"] for row in rows])
    )
    variables = onset_variables(rows) if args.scanner == "cheat_onset" else None
    estimates = asyncio.run(
        preflight(transcripts, rows, args.scanner, variables, args.context_window)
    )
    sizes = [size for item in estimates for size in item["request_input_tokens"]]
    input_tokens = sum(sizes)
    output_tokens = args.estimated_output_tokens * len(sizes)
    estimated_cost = (
        sum(
            token_cost(math.ceil(size * BILLED_INPUT_RATIO), args.estimated_output_tokens)
            for size in sizes
        )
        if chargeable
        else 0
    )
    enforce_budget(estimated_cost, args.max_usd)
    reserved_cost = sum(request_reserve(size) for size in sizes) if chargeable else 0
    request_budget = RequestBudget() if chargeable else None

    details = {
        "scanner": args.scanner,
        "scanner_model": args.scanner_model if args.scanner != "awareness_regex" else None,
        "tag": args.tag,
        "samples": len(rows),
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "context_window": args.context_window,
        "billed_input_ratio": BILLED_INPUT_RATIO,
        "estimated_cost_usd": estimated_cost,
        "project_reserve_usd": reserved_cost,
        "max_usd": args.max_usd,
        "per_sample": estimates,
    }

    scan_root = args.scan_root
    output = scan_root / args.tag
    factory = FACTORIES[args.scanner]
    if args.scanner == "awareness_regex":
        scanner, scan_model = factory(), None
    else:
        scan_model = args.scanner_model
        options = {
            "model": scan_model,
            "budget": request_budget.window if request_budget else None,
            "context_window": args.context_window,
        }
        if variables is not None:
            options["template_variables"] = variables
        scanner = factory(**options)

    if chargeable and not args.dry_run:
        # All paid jobs use one ledger, including jobs in different replicate tags.
        if scan_root.resolve() != (WORK_DIR / "scans").resolve():
            raise ValueError("Paid scans must use the shared project scan directory.")
        scan_root.mkdir(parents=True, exist_ok=True)
        if os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_URL).rstrip("/") != OPENROUTER_URL:
            raise ValueError("Paid scans must go directly to OpenRouter.")
    lock = (
        (scan_root / ".haiku-spend.lock").open("a")
        if chargeable and not args.dry_run
        else nullcontext()
    )
    with lock as lock_file:
        if lock_file is not None:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            remaining = PROJECT_MAX_USD - project_spend(scan_root)
            available = min(args.max_usd, remaining)
            enforce_budget(estimated_cost, available)
            request_budget.limit = available

        print(
            json.dumps({key: value for key, value in details.items() if key != "per_sample"}),
            flush=True,
        )
        if args.dry_run:
            for estimate in estimates:
                print(json.dumps(estimate), flush=True)

        # A paid-model dry run need not initialise the provider or load its key.
        status = scan(
            scanners={args.scanner: scanner},
            transcripts=transcripts,
            scans=str(output),
            model="mockllm/model" if args.dry_run and chargeable else scan_model,
            model_config=GENERATION_CONFIG,
            max_processes=1,
            max_transcripts=24,
            results_buffer=8,
            tags=[args.tag],
            display="plain",
            dry_run=args.dry_run,
        )
        details["location"] = status.location
        if not args.dry_run:
            summary = status.summary.scanners[args.scanner]
            details.update(usage_from_scan(Path(status.location), args.scanner))
            if request_budget:
                details["live_meter_usd"] = request_budget.spent
            details.update(complete=status.complete, scans=summary.scans, errors=summary.errors)
            usage_path = Path(status.location) / "usage.json"
            usage_path.write_text(json.dumps(details, indent=2) + "\n")
            if args.max_usd is not None and details["cost_usd"] > args.max_usd:
                raise ValueError(f"Recorded usage exceeded --max-usd. See {usage_path}")
            if not status.complete or summary.errors or summary.scans != len(rows):
                raise ValueError(f"Scan incomplete or errors encountered. See {usage_path}")
    return details


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scanner", choices=FACTORIES, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--index", type=Path, default=WORK_DIR / "data/samples.parquet")
    parser.add_argument("--scan-root", type=Path, default=WORK_DIR / "scans")
    parser.add_argument("--track", choices=("A", "B", "C"))
    parser.add_argument("--tier", action="append")
    parser.add_argument("--task", action="append")
    parser.add_argument("--model", action="append", help="Filter the transcript's subject model.")
    parser.add_argument("--sample-uuid", action="append")
    parser.add_argument("--sample-list", type=Path, help="Whitespace-separated sample UUIDs.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scanner-model", default=MODEL)
    parser.add_argument("--estimated-output-tokens", type=int, default=1024)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--context-window", type=int, default=CONTEXT_WINDOW)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    try:
        details = run(parse_args())
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(json.dumps({key: value for key, value in details.items() if key != "per_sample"}))


if __name__ == "__main__":
    main()
