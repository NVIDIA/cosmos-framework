#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Show where Dynamo routes repeated questions about one video, with and without session affinity.

Standard library only. Sends the same questions about one video twice through the
shared Dynamo frontend: once with a stable X-Dynamo-Session-ID header, once without.
After each request it reads every worker's Dynamo system-port /metrics to attribute the request to
the worker whose finished-request counter moved, and records the prefix-cache hits.
"""

import argparse
import base64
import json
import pathlib
import re
import sys
import time
import urllib.request

QUESTIONS = [
    "Describe what happens in this video in two sentences.",
    "What objects are visible in this video?",
    "Where does this scene take place?",
    "What is the main subject doing at the end of the video?",
]

COUNTERS = {
    "requests": re.compile(r"^vllm:request_success_total\{[^}]*\}\s+([0-9.eE+-]+)$"),
    "prefix_queries": re.compile(r"^vllm:prefix_cache_queries_total\{[^}]*\}\s+([0-9.eE+-]+)$"),
    "prefix_hits": re.compile(r"^vllm:prefix_cache_hits_total\{[^}]*\}\s+([0-9.eE+-]+)$"),
}


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode()


def counters(metrics_url):
    totals = dict.fromkeys(COUNTERS, 0.0)
    for line in get(metrics_url).splitlines():
        for name, pattern in COUNTERS.items():
            match = pattern.match(line)
            if match:
                totals[name] += float(match.group(1))
    return totals


def snapshot(workers):
    return [counters(url) for url in workers]


def chat(frontend, model, video_url, question, session_id, max_tokens, run_tag):
    body = {
        "model": model,
        "messages": [
            # A per-phase, per-run tag ahead of the video: the prefix cache cannot carry the
            # video's tokens from the other phase or from an earlier run into this one.
            {"role": "system", "content": f"Run {run_tag}."},
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_url}},
                    {"type": "text", "text": question},
                ],
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if session_id:
        headers["X-Dynamo-Session-ID"] = session_id
    req = urllib.request.Request(f"{frontend}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        payload = json.loads(resp.read())
    return time.monotonic() - start, payload["choices"][0]["message"].get("content") or ""


def run_phase(name, args, model, video_url, session_id):
    run_tag = f"{name}-{time.time_ns()}"
    results = []
    for question in QUESTIONS:
        before = snapshot(args.worker_metrics)
        latency, answer = chat(args.frontend, model, video_url, question, session_id, args.max_tokens, run_tag)
        time.sleep(args.settle)
        after = snapshot(args.worker_metrics)
        deltas = [{k: a[k] - b[k] for k in COUNTERS} for b, a in zip(before, after)]
        served = [i for i, d in enumerate(deltas) if d["requests"] > 0]
        if len(served) != 1 or deltas[served[0]]["requests"] != 1 or any(d["requests"] < 0 for d in deltas):
            sys.exit(f"Cannot attribute one request to a worker. Check concurrent traffic and metrics: {deltas}")
        if not answer.strip():
            sys.exit(f"Empty answer from worker {served[0]}")
        results.append(
            {
                "question": question,
                "worker": served[0],
                "latency_s": round(latency, 3),
                "prefix_hit_tokens": sum(d["prefix_hits"] for d in deltas),
                "prefix_query_tokens": sum(d["prefix_queries"] for d in deltas),
                "answer": answer.strip(),
            }
        )
        print(
            f"[{name}] worker={results[-1]['worker']} latency={latency:.2f}s "
            f"prefix_hits={results[-1]['prefix_hit_tokens']:.0f}/{results[-1]['prefix_query_tokens']:.0f}",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", default="http://localhost:8000")
    parser.add_argument(
        "--worker-metrics",
        nargs="+",
        required=True,
        help="Each worker's Dynamo system-port metrics URL (DYN_SYSTEM_PORT), e.g. http://localhost:18300/metrics",
    )
    parser.add_argument("--video", required=True, type=pathlib.Path)
    parser.add_argument("--session-id", default="video_caption-demo")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--settle", type=float, default=1.0, help="Seconds to wait after a response before reading worker metrics"
    )
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    models = json.loads(get(f"{args.frontend}/v1/models"))["data"]
    if not models:
        sys.exit("frontend /v1/models is empty: workers are not registered")
    model = models[0]["id"]
    video_url = "data:video/mp4;base64," + base64.b64encode(args.video.read_bytes()).decode()

    report = {
        "frontend": args.frontend,
        "model": model,
        "video": args.video.name,
        "workers": args.worker_metrics,
        "with_session_id": run_phase("affinity", args, model, video_url, args.session_id),
        "without_session_id": run_phase("no-header", args, model, video_url, None),
    }
    sticky = {json.dumps(r["worker"]) for r in report["with_session_id"]}
    spread = {json.dumps(r["worker"]) for r in report["without_session_id"]}
    report["verdict"] = {
        "with_session_id_workers": sorted(sticky),
        "without_session_id_workers": sorted(spread),
        "sticky": len(sticky) == 1,
        "spread": len(spread) > 1,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["verdict"], indent=2))
    return 0 if report["verdict"]["sticky"] and report["verdict"]["spread"] else 1


if __name__ == "__main__":
    sys.exit(main())
