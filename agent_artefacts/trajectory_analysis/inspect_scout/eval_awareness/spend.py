"""OpenRouter key usage and Haiku cost accounting."""

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
from inspect_ai.model import ModelUsage

from .scanners import MODEL

KEY_URL = "https://openrouter.ai/api/v1/key"
INPUT_USD_PER_MILLION = 0.10
OUTPUT_USD_PER_MILLION = 0.50
PREMIUM_THRESHOLD = 100_000


def token_cost(input_tokens: int, output_tokens: int) -> float:
    multiplier = 5 if input_tokens >= PREMIUM_THRESHOLD else 1
    return (
        multiplier
        * (input_tokens * INPUT_USD_PER_MILLION + output_tokens * OUTPUT_USD_PER_MILLION)
        / 1_000_000
    )


def scan_usage(rows: Iterable[Mapping[str, ModelUsage | dict] | str]) -> dict:
    """Sum per-request usage. Each entry must represent one model request."""
    input_tokens = output_tokens = paid_input = paid_output = 0
    cost = requests = premium_requests = max_input = 0
    for row in rows:
        models = json.loads(row) if isinstance(row, str) else row
        for model, raw_usage in models.items():
            usage = (
                raw_usage
                if isinstance(raw_usage, ModelUsage)
                else ModelUsage.model_validate(raw_usage)
            )
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
            if model == MODEL:
                paid_input += usage.input_tokens
                paid_output += usage.output_tokens
                cost += token_cost(usage.input_tokens, usage.output_tokens)
                requests += 1
                premium_requests += usage.input_tokens >= PREMIUM_THRESHOLD
                max_input = max(max_input, usage.input_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "haiku_input_tokens": paid_input,
        "haiku_output_tokens": paid_output,
        "cost_usd": cost,
        "requests": requests,
        "premium_requests": premium_requests,
        "max_request_input_tokens": max_input,
        "pricing": "per_request_tiered",
    }


def scan_cost(rows: Iterable[Mapping[str, ModelUsage | dict] | str]) -> float:
    return scan_usage(rows)["cost_usd"]


def usage_from_scan(location: Path, scanner: str) -> dict:
    """Read model events rather than charging aggregate transcript tokens."""
    results = location / f"{scanner}.parquet"
    if not results.exists():
        return scan_usage([])
    parquet = pq.ParquetFile(results)

    def usage():
        for batch in parquet.iter_batches(columns=["scan_events"], batch_size=8):
            for row in batch.column(0).to_pylist():
                for event in json.loads(row):
                    if event["event"] == "model" and (
                        reported := (event.get("output") or {}).get("usage")
                    ):
                        yield {event["model"]: reported}

    return scan_usage(usage())


def key_usage() -> dict:
    request = Request(
        KEY_URL, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    )
    with urlopen(request, timeout=30) as response:
        data = json.load(response)["data"]
    return {field: data[field] for field in ("usage", "limit_remaining")}


if __name__ == "__main__":
    print(json.dumps(key_usage()))
