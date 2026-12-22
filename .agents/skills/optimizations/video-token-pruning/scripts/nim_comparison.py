#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Client, diagnostic hooks and result checks for compare_packaged_nim.sh."""

import argparse
import base64
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

TRACE = "/tmp/cosmos-pruning-shapes.jsonl"
QUESTION = "Describe the scene and the movement of the dot in one sentence."


def request_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def stream_answer(url, body):
    request = Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    pieces = []
    first_ms = None
    finished = None
    start = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(chunk["error"])
            for choice in chunk.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - start) * 1000
                    pieces.append(piece)
                if choice.get("finish_reason"):
                    finished = choice["finish_reason"]
        else:
            raise ValueError("Stream ended before [DONE]")
    if first_ms is None or finished not in ("stop", "length"):
        raise ValueError(f"Incomplete content stream (finish_reason={finished!r})")
    return {
        "ttft_ms": first_ms,
        "elapsed_ms": (time.perf_counter() - start) * 1000,
        "answer": "".join(pieces),
        "finish_reason": finished,
    }


def selected_profile_id(metadata, source):
    profile = metadata.get("selectedModelProfileId") if isinstance(metadata, dict) else None
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError(f"{source}: missing nonempty selectedModelProfileId in /v1/metadata")
    return profile


def measure(args):
    meta = request_json(args.url + "/v1/metadata")
    if (meta.get("model_type"), meta.get("inference_endpoint")) != ("reasoner", "/v1/chat/completions"):
        raise ValueError("Expected a packaged Cosmos Reasoner endpoint")
    selected_profile_id(meta, args.url)
    model = request_json(args.url + "/v1/models")["data"][0]["id"]
    video = args.clip.read_bytes()
    uri = "data:video/mp4;base64," + base64.b64encode(video).decode()
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 48,
            "stream": True,
            "media_io_kwargs": {"video": {"fps": 4.0}},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "video_url", "video_url": {"url": uri}}, {"type": "text", "text": QUESTION}],
                }
            ],
        }
    ).encode()
    for _ in range(args.warmups):
        stream_answer(args.url, body)
    samples = [stream_answer(args.url, body) for _ in range(args.samples)]
    print(
        json.dumps(
            {
                "model": model,
                "metadata": meta,
                "clip_sha256": hashlib.sha256(video).hexdigest(),
                "question": QUESTION,
                "fps": 4,
                "warmups": args.warmups,
                "samples": samples,
            },
            indent=2,
        )
    )


def diagnostic_source(source):
    # Insert shape probes into the image's own module, leaving its selector and wrapper intact.
    probes = {
        "video_embeddings = self._process_video_input(multimodal_input)": [
            "if _cosmos_trace_enabled():",
            "    _cosmos_write_shape(dict(stage='encoder', rows=[int(x.shape[0]) for x in video_embeddings],",
            "                             grids=multimodal_input['video_grid_thw'].tolist(),",
            "                             pruning=bool(self.is_multimodal_pruning_enabled)))",
        ],
        "emb = emb[retention_mask]": [
            "if _cosmos_trace_enabled():",
            "    _cosmos_write_shape(dict(stage='retained', rows=int(emb.shape[0]),",
            "                             method=self.video_pruning_method, rate=self.video_pruning_rate))",
        ],
    }
    lines = source.splitlines()
    for anchor, extra in probes.items():
        matches = [i for i, line in enumerate(lines) if line.strip() == anchor]
        if len(matches) != 1:
            raise ValueError(f"Inspect this image's Qwen3-VL module: expected one site for {anchor!r}")
        i = matches[0]
        indent = lines[i][: -len(anchor)]
        lines[i + 1 : i + 1] = [indent + line for line in extra]
    lines.extend(
        [
            "",
            "def _cosmos_trace_enabled():",
            "    import os",
            f"    return os.path.isfile({TRACE!r})",
            "",
            "def _cosmos_write_shape(record):",
            "    import json",
            f"    with open({TRACE!r}, 'a') as trace:",
            r"        trace.write(json.dumps(record) + '\n')",
        ]
    )
    diagnostic = "\n".join(lines) + "\n"
    return diagnostic


def read_counts(records, method, rate):
    encoded = [r for r in records if r["stage"] == "encoder"]
    selected = [r for r in records if r["stage"] == "retained"]
    if len(encoded) != 1 or len(encoded[0]["rows"]) != 1 or len(encoded[0]["grids"]) != 1:
        raise ValueError(f"Expected one fresh video encode, got {records}")
    (before,) = encoded[0]["rows"]
    (grid,) = encoded[0]["grids"]
    if before <= 0 or encoded[0]["pruning"] != (rate > 0):
        raise ValueError(f"Unexpected encoder state: {encoded}")
    if rate == 0:
        if selected:
            raise ValueError("Baseline unexpectedly executed a selector")
        return before, before, grid
    if len(selected) != 1 or (selected[0]["method"], selected[0]["rate"]) != (method, rate):
        raise ValueError(f"Missing or mismatched selector evidence: {selected}")
    kept = selected[0]["rows"]
    if not 0 < kept < before:
        raise ValueError(f"No measured reduction: {kept}/{before}. Try a longer clip.")
    return before, kept, grid


def summarize(root):
    results = []
    identity = None
    baseline_profile = None
    for name, rate in (("baseline", 0), ("evs", 0.5), ("vidcom2", 0.5)):
        arm = root / name
        timed = json.loads((arm / "timing.json").read_text())
        audit = json.loads((arm / "audit-request.json").read_text())
        records = [json.loads(s) for s in (arm / "shapes.jsonl").read_text().splitlines()]
        before, kept, grid = read_counts(records, name, rate)
        for run_type, run in (("timing", timed), ("audit", audit)):
            source = f"{name}/{run_type}"
            profile = selected_profile_id(run.get("metadata"), source)
            if baseline_profile is None:
                baseline_profile = profile
            if profile != baseline_profile:
                raise ValueError(
                    f"{source}: selectedModelProfileId {profile!r} differs from baseline {baseline_profile!r}"
                )
            key = (run["clip_sha256"], run["model"], run["question"], run["fps"], grid, before)
            if identity is None:
                identity = key
            if key != identity:
                raise ValueError(f"Clip, model, grid or request mismatch in {name}")
        first = [s["ttft_ms"] for s in timed["samples"]]
        results.append(
            {
                "arm": name,
                "rate": rate,
                "selectedModelProfileId": baseline_profile,
                "input_visual": before,
                "kept_visual": kept,
                "actual_removal": 1 - kept / before,
                "grid_thw": grid,
                "median_warm_ttft_ms": round(statistics.median(first), 2),
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    client = subs.add_parser("measure")
    client.add_argument("url")
    client.add_argument("clip", type=Path)
    client.add_argument("--warmups", type=int, choices=range(0, 11), default=2)
    client.add_argument("--samples", type=int, choices=range(1, 101), default=5)
    subs.add_parser("instrument")
    summary = subs.add_parser("summarize")
    summary.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args)
    elif args.command == "instrument":
        sys.stdout.write(diagnostic_source(sys.stdin.read()))
    else:
        summarize(args.root)
