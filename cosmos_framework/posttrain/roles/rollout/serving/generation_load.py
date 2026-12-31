# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Engine measurements for Native session placement and throughput diagnostics."""

from __future__ import annotations

import json
import math
import re
from contextlib import suppress
from dataclasses import dataclass, field

# vLLM exposes one time series per engine. A service URL can cover more than one.
_LATENCIES = {
    "inter_token_latency_seconds": "itl_s",
    "request_time_per_output_token_seconds": "tpot_s",
    "request_queue_time_seconds": "queue_s",
    "request_prefill_time_seconds": "prefill_s",
}
_TOTALS = {"generation_tokens", "prefix_cache_hits", "prefix_cache_queries", "num_preemptions"}
_HISTOGRAMS = {f"{metric}_{suffix}" for metric in _LATENCIES for suffix in ("sum", "count")}
_GAUGES = {"num_requests_running", "num_requests_waiting", "gpu_cache_usage_perc", "kv_cache_usage_perc"}
_SAMPLE = re.compile(r"^vllm:(\w+)(?:\{.*\})?[ \t]+(\S+)", re.MULTILINE)


def report_generation_load(event: str, **fields: object) -> None:
    """Emit to the worker's captured stdout without making a failed write lose an acquired reservation."""
    with suppress(OSError):
        print(event, json.dumps(fields, separators=(",", ":")), flush=True)


@dataclass(frozen=True)
class EngineMetricsSample:
    running: int | None
    waiting: int | None
    kv: float | None
    counters: dict[str, float] = field(default_factory=dict)

    def window(self, previous: EngineMetricsSample, elapsed_s: float) -> dict[str, float]:
        """Keep missing samples and counter resets out of the diagnostic means."""
        if elapsed_s <= 0:
            return {}
        delta = {
            key: value - previous.counters[key]
            for key, value in self.counters.items()
            if key in previous.counters and value >= previous.counters[key]
        }
        out = {name: value for name, value in delta.items() if name in _TOTALS and name != "generation_tokens"}
        if "generation_tokens" in delta:
            out["tokens_per_s"] = delta["generation_tokens"] / elapsed_s
        for metric, label in _LATENCIES.items():
            count = delta.get(f"{metric}_count", 0)
            if count > 0 and f"{metric}_sum" in delta:
                out[label] = delta[f"{metric}_sum"] / count
        return out


def parse_engine_metrics(text: str) -> EngineMetricsSample:
    """One Prometheus scrape. Sum sequence counts and use peak KV utilization across engine labels."""
    values: dict[str, float] = {}
    for match in _SAMPLE.finditer(text):
        name, raw = match.groups()
        name = name.removesuffix("_total")
        if name not in _GAUGES and name not in _TOTALS and name not in _HISTOGRAMS:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value) or value < 0:
            continue
        if name in ("gpu_cache_usage_perc", "kv_cache_usage_perc"):
            if value <= 1:
                values["kv"] = max(values.get("kv", 0.0), value)
        else:
            values[name] = values.get(name, 0.0) + value

    def count(key: str) -> int | None:
        value = values.pop(key, None)
        return int(value) if value is not None and value.is_integer() and value < 2**31 else None

    running = count("num_requests_running")
    waiting = count("num_requests_waiting")
    return EngineMetricsSample(running, waiting, values.pop("kv", None), values)


@dataclass(frozen=True)
class GenerationLoad:
    """One engine just before reserving a new request. Unavailable or expired gauges are None."""

    active: int
    pending: int
    idle: int
    running: int | None
    waiting: int | None
    kv: float | None
    age_ms: int | None
    score: float
