#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Measure one already-running Reasoner. Never launch or stop a deployed service."""

import argparse
import base64
import hashlib
import json
import mimetypes
import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ASSETS = Path(__file__).resolve().parents[1] / "assets"
METHODS = ("none", "dflash", "ngram")
RESPONSE_ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError, IndexError)


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def options(parser):
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--prompts", type=Path, default=ASSETS / "prompts.jsonl")
    parser.add_argument("--modality", choices=("text", "image", "video"), help="Measure one slice (default: all)")
    parser.add_argument("--length", type=positive, default=7, help="DFlash speculative tokens")
    parser.add_argument("--ngram-length", type=positive, default=3)
    parser.add_argument("--max-tokens", type=positive, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=positive, default=1, help="Unmeasured full passes")
    parser.add_argument("--repeat", type=positive, default=3, help="Measured full passes")
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument(
        "--requests-per-pass", type=positive, help="Cycle all selected prompts to this many requests per pass"
    )
    parser.add_argument("--start-timeout", type=positive, default=900, help="Readiness deadline in seconds")
    parser.add_argument("--timeout", type=positive, default=180, help="Request socket timeout in seconds")


def text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_identity(method, identity):
    fields = ["model", "target", "precision", "hardware", "runtime"]
    if method == "dflash":
        fields.append("draft")
    if not isinstance(identity, dict) or not all(text(identity.get(k)) for k in fields):
        raise ValueError(f"{method} identity requires nonempty strings: {', '.join(fields)}")
    if method != "dflash" and "draft" in identity:
        raise ValueError(f"Unexpected draft checkpoint for {method}")
    if "max_num_seqs" in identity and (type(identity["max_num_seqs"]) is not int or identity["max_num_seqs"] < 1):
        raise ValueError("max_num_seqs must be a positive integer")


def endpoint(method, url, identity):
    validate_identity(method, identity)
    parsed = urlsplit(url or "")
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Provide an HTTP(S) service URL without credentials for {method}")
    return url.rstrip("/").removesuffix("/v1"), identity


def load_prompts(path, modality=None):
    prompts = []
    ids = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not all(text(item.get(k)) for k in ("id", "modality", "prompt")):
            raise ValueError(f"{path}:{number}: expected id, modality and prompt strings")
        kind = item["modality"]
        if item["id"] in ids or kind not in ("text", "image", "video") or not text(item.get("expected", "-")):
            raise ValueError(f"{path}:{number}: duplicate id, invalid modality or invalid expected answer")
        ids.add(item["id"])
        if modality and modality != kind:
            continue
        check = item.get("check", "contains")
        if check not in ("contains", "exact", "number", "json") or ("check" in item and not item.get("expected")):
            raise ValueError(f"{path}:{number}: invalid check or missing expected answer")
        if check == "json":
            json.loads(item["expected"])
        content = [{"type": "text", "text": item["prompt"]}]
        if kind != "text":
            media = item.get("media")
            if not text(media) or Path(media).is_absolute():
                raise ValueError(f"{path}:{number}: expected relative media path")
            file = (path.parent / media).resolve()
            mime = mimetypes.guess_type(file.name)[0] or ""
            if not file.is_relative_to(path.parent.resolve()) or not mime.startswith(kind + "/"):
                raise ValueError(f"{path}:{number}: invalid {kind} path")
            data = file.read_bytes()
            if not data or data.startswith(b"version https://git-lfs"):
                raise ValueError(f"Missing media bytes (empty file or Git LFS pointer): {file}")
            key = kind + "_url"
            uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            content.insert(0, {"type": key, key: {"url": uri}})
        elif "media" in item:
            raise ValueError(f"{path}:{number}: text must not have media")
        prompts.append(
            {"id": item["id"], "modality": kind, "expected": item.get("expected"), "check": check, "content": content}
        )
    if not prompts:
        raise ValueError("Empty prompt set")
    return prompts


def workload(args):
    prompts = load_prompts(args.prompts, args.modality)
    count = args.requests_per_pass or len(prompts)
    if count < len(prompts) or count < args.concurrency:
        raise ValueError(
            f"{len(prompts)} prompts, {count} requests per pass, requested concurrency {args.concurrency}. "
            "Supply more prompts or use --requests-per-pass >= max(prompt count, concurrency) for synthetic replay. "
            "--repeat runs separate passes."
        )
    return prompts


def wait_ready(url, model, timeout, process=None):
    deadline = time.monotonic() + timeout
    health = "/health"
    last = "not ready"
    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}; inspect server log")
        try:
            try:
                with urlopen(url + health, timeout=max(0.1, min(5, deadline - time.monotonic()))):
                    pass
            except HTTPError as exc:
                if exc.code == 404 and health == "/health":
                    health = "/v1/health/ready"
                    continue
                raise
            with urlopen(url + "/v1/models", timeout=max(0.1, min(5, deadline - time.monotonic()))) as reply:
                models = [m["id"] for m in json.load(reply)["data"]]
            if model not in models:
                raise RuntimeError(f"Expected model {model!r}, got {models!r}")
            return
        except RESPONSE_ERRORS as exc:
            last = str(exc)
            time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"Server not ready after {timeout}s: {last}")


def counters(url, model):
    """Keep engine labels separate: summing snapshots first can hide counter resets."""
    pattern = r"vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)(?:_total)?(\{.*\})?\s+(\S+)"
    for path in ("/metrics", "/v1/metrics"):
        try:
            with urlopen(url + path, timeout=5) as reply:
                values = {}
                for line in reply:
                    if match := re.match(pattern, line.decode()):
                        name, labels, value = match.groups()
                        labels = labels or ""
                        if "model_name=" in labels and f'model_name="{model}"' not in labels:
                            continue
                        count = float(value)
                        if count >= 0 and count.is_integer():
                            values.setdefault(labels, {})[name] = int(count)
                if values:
                    return values
        except RESPONSE_ERRORS:
            continue
    return {}


def stream(request, timeout):
    parts = []
    first = last = finish = tokens = prompt_tokens = None
    start = time.perf_counter()
    with urlopen(request, timeout=timeout) as reply:
        for line in reply:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(f"Stream error: {str(event['error'])[:250]}")
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
                prompt_tokens = event["usage"].get("prompt_tokens")
            if event.get("choices"):
                choice = event["choices"][0]
                finish = choice.get("finish_reason") or finish
                delta = choice["delta"]
                part = delta.get("content") or ""
                if part or delta.get("reasoning") or delta.get("reasoning_content"):
                    last = time.perf_counter()
                    first = first or last
                parts.append(part)
        else:
            raise ValueError("Incomplete SSE stream: missing [DONE]")
    answer = "".join(parts).rsplit("</think>", 1)[-1].strip()
    if not answer or "<think>" in answer or finish not in ("stop", "length"):
        raise ValueError(f"Missing final answer or invalid finish reason ({finish!r})")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("Missing or invalid usage.completion_tokens")
    return {
        "answer": answer,
        "finish_reason": finish,
        "prompt_tokens": prompt_tokens,
        "tokens": tokens,
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (last - first) * 1000 / (tokens - 1) if tokens > 1 and last > first else None,
        "elapsed_s": time.perf_counter() - start,
    }


def verify_engine(log):
    """Fail closed for the pinned controlled BF16 recipe, not arbitrary external endpoints."""
    required = (
        "dtype=torch.bfloat16",
        "quantization=None",
        "quantization_config=None",
        "kv_cache_dtype=bfloat16",
        "enable_flashinfer_autotune=False",
    )
    found = False
    with log.open(errors="replace") as stream:
        for line in stream:
            if "Running FlashInfer autotune" in line:
                raise ValueError(f"FlashInfer autotuning ran unexpectedly: {log}")
            if "Initializing a V1 LLM engine" in line:
                found = True
                for field in required:
                    if f", {field}," not in line:
                        raise ValueError(f"Missing resolved {field}; inspect {log}")
    if not found:
        raise ValueError(f"No vLLM engine configuration found. Check INFO logging and runtime version: {log}")


def measure(args, prompts, method, url, identity, process=None):
    model = identity["model"]
    wait_ready(url, model, args.start_timeout, process)
    if process is not None:
        verify_engine(args.out / f"{method}.log")
    sampling = {"seed": args.seed, "temperature": 0, "top_p": 1, "max_tokens": args.max_tokens}
    config = {
        **sampling,
        "repeat": args.repeat,
        "warmup": args.warmup,
        "concurrency": args.concurrency,
        "requests_per_pass": args.requests_per_pass or len(prompts),
        "unique_prompts": len(prompts),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
    }
    jobs = []
    for prompt in prompts:
        body = {
            **sampling,
            "model": model,
            "messages": [{"role": "user", "content": prompt["content"]}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        jobs.append(({k: prompt[k] for k in ("id", "modality", "expected", "check")}, json.dumps(body).encode()))

    # Replay references to prepared payloads; do not duplicate large base64 videos.
    jobs = [jobs[i % len(jobs)] for i in range(config["requests_per_pass"])]
    lock = Lock()
    active = peak = 0

    def send(job):
        nonlocal active, peak
        metadata, body = job
        request = Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            result = stream(request, args.timeout)
            if result["tokens"] > args.max_tokens:
                raise ValueError("Server exceeded max_tokens")
            return {**metadata, **result}
        except RESPONSE_ERRORS as exc:
            return {**metadata, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            with lock:
                active -= 1

    print(
        f"{method}: ready; {len(prompts)} prompts, {len(jobs)} requests/pass, "
        f"{args.warmup} warmup + {args.repeat} measured passes",
        flush=True,
    )
    with ThreadPoolExecutor(args.concurrency) as pool:
        warmups = []
        for _ in range(args.warmup):
            warmups.extend(pool.map(send, jobs))
        before = counters(url, model)
        passes = []
        peaks = []
        requests = []
        for _ in range(args.repeat):
            peak = 0
            start = time.perf_counter()
            requests.extend(pool.map(send, jobs))
            passes.append(time.perf_counter() - start)
            peaks.append(peak)
        after = counters(url, model)
    run = {
        "method": method,
        "length": {"none": 0, "dflash": args.length, "ngram": args.ngram_length}[method],
        "identity": identity,
        "config": config,
        "warmup_requests": warmups,
        "requests": requests,
        "pass_wall_s": passes,
        "pass_peak_concurrency": peaks,
        "wall_s": sum(passes),
        "before": before,
        "after": after,
    }
    with (args.out / f"{method}.json").open("x") as file:
        json.dump(run, file, indent=2, allow_nan=False)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--identity",
        type=json.loads,
        required=True,
        help="JSON with model, target, precision, hardware, runtime and (DFlash) draft",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / f"{args.method}.json").exists():
        parser.error("Use a fresh output directory")
    run = measure(args, workload(args), args.method, *endpoint(args.method, args.url, args.identity))
    if any("error" in r for r in run["warmup_requests"] + run["requests"]):
        raise SystemExit(f"Request errors: inspect {args.out / (args.method + '.json')}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
