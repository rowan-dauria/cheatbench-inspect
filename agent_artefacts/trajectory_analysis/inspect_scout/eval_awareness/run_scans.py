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
from inspect_ai.log import (
    read_eval_log,
    read_eval_log_sample_summaries,
)
from inspect_ai.log import (
    transcript as scan_transcript,
)
from inspect_ai.model import get_model
from inspect_scout import Transcript, TranscriptContent, columns, scan, transcripts_from

from .common_sense import (
    LUNA_CONTEXT_WINDOW,
    LUNA_GENERATION_CONFIG,
    LUNA_MAX_TOKENS,
    common_sense_cheating,
    common_sense_windows,
)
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
from .spend import LUNA_MODEL, PAID_MODELS, token_cost, usage_cost, usage_from_scan
from .task_context import common_sense_context_for, context_for

WORK_DIR = Path("/home/agent/overnight-analysis/eval-awareness")
PROJECT_MAX_USD = 60.0
OPENROUTER_URL = "https://openrouter.ai/api/v1"
FACTORIES = {
    **{factory.__name__: factory for factory in SCANNERS},
    common_sense_cheating.__name__: common_sense_cheating,
}
DEFAULT_SCANNER_MODELS = {
    "eval_awareness": MODEL,
    "cheat_onset": MODEL,
    "common_sense_cheating": LUNA_MODEL,
}
DEFAULT_CONTEXT_WINDOWS = {
    "eval_awareness": CONTEXT_WINDOW,
    "cheat_onset": CONTEXT_WINDOW,
    "common_sense_cheating": LUNA_CONTEXT_WINDOW,
}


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


def common_sense_variables(rows: list[dict]):
    """Provide per-task planted/prohibition context only — never the original judge verdict."""
    contexts = {
        _index_key(row["log_path"], row["sample_id"], row["epoch"]): {
            "task_context": common_sense_context_for(row["task"])
        }
        for row in rows
    }

    def lookup(transcript: Transcript) -> dict[str, str]:
        return contexts[
            _index_key(transcript.source_uri, transcript.task_id, transcript.task_repeat)
        ]

    return lookup


def rows_from_log_dir(log_dir: Path) -> pd.DataFrame:
    """Build a sample table directly from a directory of .eval files (deduplicating retries)."""
    paths = sorted(log_dir.rglob("*.eval"))
    if not paths:
        raise ValueError(f"No .eval files found under {log_dir}")
    best: dict[tuple[str, str, int], tuple[tuple[int, str], dict]] = {}
    for path in paths:
        header = read_eval_log(str(path), header_only=True)
        rank = (1 if header.status == "success" else 0, header.eval.created or "")
        for summary in read_eval_log_sample_summaries(str(path)):
            if summary.error is not None or not summary.uuid:
                continue
            key = (header.eval.task, str(summary.id), int(summary.epoch))
            existing = best.get(key)
            if existing is None or rank >= existing[0]:
                best[key] = (
                    rank,
                    {
                        "log_path": str(path.resolve()),
                        "sample_id": str(summary.id),
                        "epoch": int(summary.epoch),
                        "sample_uuid": summary.uuid,
                        "task": header.eval.task,
                        "model": header.eval.model,
                        "scored": bool(summary.scores),
                    },
                )
    if not best:
        raise ValueError(f"No completed samples found under {log_dir}")
    return pd.DataFrame([entry[1] for entry in best.values()])


def request_reserve(
    local_tokens: int, *, model: str = MODEL, max_tokens: int = MAX_TOKENS
) -> float:
    return sum(
        token_cost(
            math.ceil(local_tokens * 1.60) + attempt * (max_tokens + 1024),
            max_tokens,
            model=model,
        )
        for attempt in range(STRUCTURED_ATTEMPTS)
    )


class RequestBudget:
    """Reserve each in-flight window, then settle it against recorded requests."""

    def __init__(self, *, model: str = MODEL, max_tokens: int = MAX_TOKENS) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.limit: float | None = None
        self.spent = 0.0
        self.in_flight = 0.0

    @contextmanager
    def window(self, local_tokens: int):
        reserve = request_reserve(local_tokens, model=self.model, max_tokens=self.max_tokens)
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
                max(
                    usage_cost(event.output.usage, self.model),
                    float(event.output.usage.total_cost or 0.0),
                )
                for event in events.events[start:]
                if isinstance(event, ModelEvent)
                and event.model == self.model
                and event.output.usage
            )


async def estimate_sample(
    transcript: Transcript, scanner: str, variables=None, context_window: int = CONTEXT_WINDOW
) -> dict:
    if scanner == "awareness_regex":
        return {"segments": 0, "input_tokens": 0, "request_input_tokens": []}
    if scanner == "common_sense_cheating":
        sizes = [
            tokens
            async for _, _, _, _, tokens in common_sense_windows(
                transcript,
                get_model("mockllm/model"),
                "deadbeef",
                variables,
                context_window=context_window,
            )
        ]
    else:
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


def project_spend(scan_root: Path, *, model: str = MODEL) -> float:
    cost = 0.0
    for path in scan_root.glob("*/scan_id=*/_summary.json"):
        usage_path = path.with_name("usage.json")
        usage = json.loads(usage_path.read_text()) if usage_path.exists() else {}
        usage_model = usage.get("scanner_model", MODEL)
        if usage.get("pricing") == "per_request_tiered" and usage_model == model:
            cost += max(usage["cost_usd"], float(usage.get("reported_cost_usd") or 0.0))
            continue
        summary = json.loads(path.read_text())
        for scanner, data in summary["scanners"].items():
            if model in data["model_usage"]:
                measured = usage_from_scan(path.parent, scanner, model=model)
                cost += max(measured["cost_usd"], float(measured.get("reported_cost_usd") or 0.0))
    return cost


def run(args: argparse.Namespace) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.tag):
        raise ValueError("Replicate tags must be single directory names.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")

    is_common_sense = args.scanner == "common_sense_cheating"
    scanner_model = (
        args.scanner_model
        if args.scanner_model is not None
        else DEFAULT_SCANNER_MODELS.get(args.scanner, MODEL)
    )
    context_window = (
        args.context_window
        if args.context_window is not None
        else DEFAULT_CONTEXT_WINDOWS.get(args.scanner, CONTEXT_WINDOW)
    )
    max_tokens = LUNA_MAX_TOKENS if is_common_sense else MAX_TOKENS
    generation_config = LUNA_GENERATION_CONFIG if is_common_sense else GENERATION_CONFIG
    max_window = CONTEXT_WINDOW if scanner_model == MODEL else LUNA_CONTEXT_WINDOW

    if not 1 <= args.estimated_output_tokens <= max_tokens:
        raise ValueError(f"--estimated-output-tokens must be between 1 and {max_tokens}.")
    if not 8_000 <= context_window <= max_window:
        raise ValueError(f"--context-window must be between 8000 and {max_window}.")
    chargeable = args.scanner != "awareness_regex" and scanner_model in PAID_MODELS
    if scanner_model not in PAID_MODELS and not scanner_model.startswith("mockllm/"):
        raise ValueError("This project permits Haiku/Luna on OpenRouter and offline mockllm only.")
    if chargeable and not args.dry_run and args.max_usd is None:
        raise ValueError("--max-usd is required for a paid scan.")

    uuids = args.sample_uuid or []
    if args.sample_list:
        uuids = [*uuids, *args.sample_list.read_text().split()]
        if not uuids:
            raise ValueError("--sample-list is empty.")
    source_df = (
        rows_from_log_dir(args.log_dir)
        if getattr(args, "log_dir", None) is not None
        else pd.read_parquet(args.index)
    )
    rows = select_samples(
        source_df,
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
    if args.scanner == "cheat_onset":
        variables = onset_variables(rows)
    elif is_common_sense:
        variables = common_sense_variables(rows)
    else:
        variables = None
    estimates = asyncio.run(preflight(transcripts, rows, args.scanner, variables, context_window))
    sizes = [size for item in estimates for size in item["request_input_tokens"]]
    input_tokens = sum(sizes)
    output_tokens = args.estimated_output_tokens * len(sizes)
    estimated_cost = (
        sum(
            token_cost(
                math.ceil(size * BILLED_INPUT_RATIO),
                args.estimated_output_tokens,
                model=scanner_model,
            )
            for size in sizes
        )
        if chargeable
        else 0.0
    )
    enforce_budget(estimated_cost, args.max_usd)
    reserved_cost = (
        sum(request_reserve(size, model=scanner_model, max_tokens=max_tokens) for size in sizes)
        if chargeable
        else 0.0
    )
    request_budget = (
        RequestBudget(model=scanner_model, max_tokens=max_tokens) if chargeable else None
    )

    details = {
        "scanner": args.scanner,
        "scanner_model": scanner_model if args.scanner != "awareness_regex" else None,
        "tag": args.tag,
        "samples": len(rows),
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "context_window": context_window,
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
        scan_model = scanner_model
        options = {
            "model": scan_model,
            "budget": request_budget.window if request_budget else None,
            "context_window": context_window,
        }
        if variables is not None:
            options["template_variables"] = variables
        scanner = factory(**options)

    if chargeable and not args.dry_run:
        if scanner_model == MODEL and scan_root.resolve() != (WORK_DIR / "scans").resolve():
            raise ValueError("Paid Haiku scans must use the shared project scan directory.")
        scan_root.mkdir(parents=True, exist_ok=True)
        if os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_URL).rstrip("/") != OPENROUTER_URL:
            raise ValueError("Paid scans must go directly to OpenRouter.")
    lock_name = ".haiku-spend.lock" if scanner_model == MODEL else ".luna-spend.lock"
    lock = (scan_root / lock_name).open("a") if chargeable and not args.dry_run else nullcontext()
    with lock as lock_file:
        if lock_file is not None:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            project_cap = getattr(args, "project_max_usd", None)
            if project_cap is None and scanner_model == MODEL:
                project_cap = PROJECT_MAX_USD
            if project_cap is not None:
                remaining = project_cap - project_spend(scan_root, model=scanner_model)
                available = min(args.max_usd, remaining)
            else:
                available = args.max_usd
            enforce_budget(estimated_cost, available)
            assert request_budget is not None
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
            model_config=generation_config,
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
            details.update(
                usage_from_scan(
                    Path(status.location),
                    args.scanner,
                    model=scan_model if chargeable else None,
                )
            )
            if request_budget:
                details["live_meter_usd"] = request_budget.spent
            details.update(complete=status.complete, scans=summary.scans, errors=summary.errors)
            usage_path = Path(status.location) / "usage.json"
            usage_path.write_text(json.dumps(details, indent=2) + "\n")
            effective_cost = max(
                details["cost_usd"], float(details.get("reported_cost_usd") or 0.0)
            )
            if args.max_usd is not None and effective_cost > args.max_usd:
                raise ValueError(f"Recorded usage exceeded --max-usd. See {usage_path}")
            if not status.complete or summary.errors or summary.scans != len(rows):
                raise ValueError(f"Scan incomplete or errors encountered. See {usage_path}")
    return details


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scanner", choices=FACTORIES, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--index", type=Path, default=WORK_DIR / "data/samples.parquet")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Scan .eval files under this directory directly instead of reading --index.",
    )
    parser.add_argument("--scan-root", type=Path, default=WORK_DIR / "scans")
    parser.add_argument("--track", choices=("A", "B", "C"))
    parser.add_argument("--tier", action="append")
    parser.add_argument("--task", action="append")
    parser.add_argument("--model", action="append", help="Filter the transcript's subject model.")
    parser.add_argument("--sample-uuid", action="append")
    parser.add_argument("--sample-list", type=Path, help="Whitespace-separated sample UUIDs.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scanner-model", default=None)
    parser.add_argument("--estimated-output-tokens", type=int, default=1024)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument(
        "--project-max-usd",
        type=float,
        default=None,
        help="Optional cumulative USD cap across all runs in --scan-root for the scanner model.",
    )
    parser.add_argument("--context-window", type=int, default=None)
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
