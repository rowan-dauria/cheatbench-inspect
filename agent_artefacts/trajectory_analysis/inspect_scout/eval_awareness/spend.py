"""OpenRouter key usage and scanner model cost accounting (Haiku and GPT-6 Luna)."""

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

LUNA_MODEL = "openrouter/openai/gpt-6-luna"
LUNA_INPUT_USD_PER_MILLION = 0.10
LUNA_CACHE_READ_USD_PER_MILLION = 0.01
LUNA_OUTPUT_USD_PER_MILLION = 0.50

PAID_MODELS = frozenset({MODEL, LUNA_MODEL})


def token_cost(
    input_tokens: int,
    output_tokens: int,
    *,
    model: str = MODEL,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    if model == MODEL:
        total_input = input_tokens + cache_write_tokens + cache_read_tokens
        multiplier = 5 if total_input >= PREMIUM_THRESHOLD else 1
        return (
            multiplier
            * (total_input * INPUT_USD_PER_MILLION + output_tokens * OUTPUT_USD_PER_MILLION)
            / 1_000_000
        )
    if model == LUNA_MODEL:
        uncached_input = input_tokens + cache_write_tokens
        return (
            uncached_input * LUNA_INPUT_USD_PER_MILLION
            + cache_read_tokens * LUNA_CACHE_READ_USD_PER_MILLION
            + output_tokens * LUNA_OUTPUT_USD_PER_MILLION
        ) / 1_000_000
    raise ValueError(f"Unsupported paid model for cost accounting: {model}")


def usage_cost(usage: ModelUsage, model: str = MODEL) -> float:
    return token_cost(
        usage.input_tokens or 0,
        usage.output_tokens or 0,
        model=model,
        cache_read_tokens=usage.input_tokens_cache_read or 0,
        cache_write_tokens=usage.input_tokens_cache_write or 0,
    )


def scan_usage(
    rows: Iterable[Mapping[str, ModelUsage | dict] | str], *, model: str | None = None
) -> dict:
    """Sum per-request usage. Each entry must represent one model request."""
    input_tokens = output_tokens = 0
    haiku_input = haiku_output = 0
    luna_input = luna_output = luna_cache_read = luna_cache_write = 0
    cost = reported_cost = 0.0
    reported_cost_seen = False
    requests = premium_requests = max_input = 0
    allowed = {model} if model is not None else PAID_MODELS
    for row in rows:
        models = json.loads(row) if isinstance(row, str) else row
        for row_model, raw_usage in models.items():
            usage = (
                raw_usage
                if isinstance(raw_usage, ModelUsage)
                else ModelUsage.model_validate(raw_usage)
            )
            in_tok = usage.input_tokens or 0
            cw_tok = usage.input_tokens_cache_write or 0
            cr_tok = usage.input_tokens_cache_read or 0
            out_tok = usage.output_tokens or 0
            total_in = in_tok + cw_tok + cr_tok
            input_tokens += total_in
            output_tokens += out_tok
            if row_model in allowed and row_model in PAID_MODELS:
                cost += usage_cost(usage, row_model)
                if usage.total_cost is not None:
                    reported_cost += float(usage.total_cost)
                    reported_cost_seen = True
                requests += 1
                max_input = max(max_input, total_in)
                if row_model == MODEL:
                    haiku_input += total_in
                    haiku_output += out_tok
                    premium_requests += total_in >= PREMIUM_THRESHOLD
                elif row_model == LUNA_MODEL:
                    luna_input += in_tok + cw_tok
                    luna_cache_read += cr_tok
                    luna_cache_write += cw_tok
                    luna_output += out_tok
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "haiku_input_tokens": haiku_input,
        "haiku_output_tokens": haiku_output,
        "luna_input_tokens": luna_input,
        "luna_cache_read_tokens": luna_cache_read,
        "luna_cache_write_tokens": luna_cache_write,
        "luna_output_tokens": luna_output,
        "cost_usd": cost,
        "reported_cost_usd": reported_cost if reported_cost_seen else None,
        "requests": requests,
        "premium_requests": premium_requests,
        "max_request_input_tokens": max_input,
        "pricing": "per_request_tiered",
    }


def scan_cost(
    rows: Iterable[Mapping[str, ModelUsage | dict] | str], *, model: str | None = None
) -> float:
    return scan_usage(rows, model=model)["cost_usd"]


def usage_from_scan(location: Path, scanner: str, *, model: str | None = None) -> dict:
    """Read model events rather than charging aggregate transcript tokens."""
    results = location / f"{scanner}.parquet"
    if not results.exists():
        return scan_usage([], model=model)
    parquet = pq.ParquetFile(results)

    def usage():
        for batch in parquet.iter_batches(columns=["scan_events"], batch_size=8):
            for row in batch.column(0).to_pylist():
                for event in json.loads(row):
                    if event["event"] == "model" and (
                        reported := (event.get("output") or {}).get("usage")
                    ):
                        yield {event["model"]: reported}

    return scan_usage(usage(), model=model)


def key_usage() -> dict:
    request = Request(
        KEY_URL, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    )
    with urlopen(request, timeout=30) as response:
        data = json.load(response)["data"]
    return {field: data[field] for field in ("usage", "limit_remaining")}


if __name__ == "__main__":
    print(json.dumps(key_usage()))
