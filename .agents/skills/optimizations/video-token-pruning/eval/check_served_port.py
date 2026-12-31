#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Verify the served port's patch, raw chat responses and per-request worker evidence."""

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_features(root, left, right):
    if left["packed_sha256"] == right["packed_sha256"]:
        return
    buffers = []
    for row in (left, right):
        filename = "{arm}-{clip}-{mode}.f32".format(**row)
        data = (root / "tensors" / filename).read_bytes()
        require(hashlib.sha256(data).hexdigest() == row["packed_sha256"], filename)
        buffers.append(data)
    a, b = buffers
    require(
        len(a) == len(b) and len(a) > 0 and len(a) % (4 * left["packed_rows"]) == 0, "packed feature shape mismatch"
    )
    for (x,), (y,) in zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b)):
        require(
            math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 0.01 + 0.01 * abs(y),
            "packed features outside evaluation tolerance",
        )


def verify_selector_probe(root):
    fixture = json.loads(Path(__file__).with_name("selector-probe.json").read_text())
    packed = json.loads((root / "selector-probe.json").read_text())
    for method, indices in fixture["reference_indices"].items():
        expected = [fixture["pooled_rows"][i] for i in indices] + [fixture["newline"]]
        require(
            packed.get(method) == expected,
            f"{method}: adapter output must contain reference rows {indices} in order, then the newline",
        )


def verify_budget(row, arm, key):
    frames, before, kept = row["sampled_frames"], row["input_visual"], row["kept_visual"]
    require(all(type(n) is int and n > 0 for n in (frames, before, kept)), f"{key}: invalid counts")
    # LLaVA-OneVision supplies one equally sized post-pooling grid per sampled frame.
    per_frame, remainder = divmod(before, frames)
    require(per_frame > 0 and remainder == 0, f"{key}: {before} rows do not form {frames} equal grids")
    rate = 0.5 if arm in ("evs", "vidcom2") else 0
    require(row["rate"] == rate, f"{key}: expected removal rate {rate}")
    target = int(before * (1 - rate))
    if arm == "evs":
        target = max(per_frame, target)
    elif arm == "vidcom2":
        target = max(frames, target)
    require(kept == target, f"{key}: kept {kept} of {before} visual rows, expected {target}")


def verify_step_ids(arm, short_alone, long_alone, short_batch, long_batch):
    require(
        short_batch.get("batch_id") and short_batch["batch_id"] == long_batch.get("batch_id"),
        f"{arm}: mixed batch",
    )
    require(short_alone.get("batch_id") and long_alone.get("batch_id"), f"{arm}: standalone batch_id")
    require(
        len({short_alone["batch_id"], long_alone["batch_id"], short_batch["batch_id"]}) == 3,
        f"{arm}: standalone and mixed-batch step IDs must be distinct",
    )


def is_token_id_list(value):
    return isinstance(value, list) and bool(value) and all(type(token) is int for token in value)


def verify(root):
    patch = (root / "adapter.patch").read_text()
    require("llava_onevision.py" in patch and "\n@@" in patch, "missing adapter diff")
    replies = {}
    for line in (root / "responses.jsonl").read_text().splitlines():
        item = json.loads(line)
        response = item["body"]
        (choice,) = response["choices"]
        rid = response["id"]
        require(item["status"] == 200 and rid and rid not in replies, "missing or duplicate HTTP result")
        token_ids = choice.get("token_ids")
        prompt_ids = response.get("prompt_token_ids")
        require(choice["finish_reason"] in ("stop", "length") and is_token_id_list(token_ids), rid)
        require(is_token_id_list(prompt_ids), f"{rid}: missing or invalid prompt_token_ids")
        usage = response.get("usage")
        if usage is not None:
            require(
                isinstance(usage, dict)
                and type(usage.get("prompt_tokens")) is int
                and usage["prompt_tokens"] == len(prompt_ids),
                f"{rid}: usage.prompt_tokens mismatch",
            )
        require(bool(choice["message"]["content"]), f"{rid}: no answer")
        replies[rid] = (prompt_ids, token_ids)
    cases = {}
    used = set()
    for line in (root / "observations.jsonl").read_text().splitlines():
        row = json.loads(line)
        arm, clip, mode = key = row["arm"], row["clip"], row["mode"]
        rid = row["response_id"]
        require(rid in replies and rid not in used and key not in cases, f"unmatched record {key}")
        used.add(rid)
        verify_budget(row, arm, key)
        if arm in ("evs", "vidcom2"):
            require(row["kept_visual"] < row["input_visual"], f"{key}: expected actual visual token removal")
        require(row["placeholder_slots"] == row["packed_rows"] == row["kept_visual"] + 1, f"{key}: packing or newline")
        for field in ("packed_sha256", "prompt_ids_sha256", "position_ids_sha256", "retained_indices_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", row[field]), f"{key}: {field}")
        row["prompt_token_ids"], row["generated_ids"] = replies[rid]
        require(
            len(row["prompt_token_ids"]) > row["placeholder_slots"], f"{key}: prompt shorter than placeholder slots"
        )
        cases[key] = row
    arms = ("original", "zero", "evs", "vidcom2")
    clips = ("short", "long")
    modes = ("alone", "batch")
    expected = {(arm, clip, mode) for arm in arms for clip in clips for mode in modes}
    require(set(cases) == expected and used == set(replies), "need all 16 distinct served requests")
    invariant = (
        "sampled_frames",
        "input_visual",
        "kept_visual",
        "packed_rows",
        "retained_indices_sha256",
        "prompt_ids_sha256",
        "position_ids_sha256",
        "prompt_token_ids",
        "generated_ids",
    )
    for arm in arms:
        short, long = (cases[arm, clip, "batch"] for clip in clips)
        verify_step_ids(arm, cases[arm, "short", "alone"], cases[arm, "long", "alone"], short, long)
        require(short["sampled_frames"] < long["sampled_frames"], f"{arm}: equal-length features")
        for clip in clips:
            alone = cases[arm, clip, "alone"]
            reference = cases["original", clip, "alone"]
            require(
                alone["sampled_frames"] == reference["sampled_frames"]
                and alone["input_visual"] == reference["input_visual"],
                f"{arm}/{clip}: input drift",
            )
            expected_prompt_len = len(reference["prompt_token_ids"]) - (alone["input_visual"] - alone["kept_visual"])
            require(
                len(alone["prompt_token_ids"]) == expected_prompt_len,
                f"{arm}/{clip}: expected {expected_prompt_len} prompt tokens, got {len(alone['prompt_token_ids'])}",
            )
            compare_features(root, alone, cases[arm, clip, "batch"])
            if arm == "zero":
                compare_features(root, alone, reference)
            for field in invariant:
                require(alone[field] == cases[arm, clip, "batch"][field], f"{arm}/{clip}: batch {field}")
                if arm == "zero":
                    require(alone[field] == reference[field], f"{clip}: zero-rate {field}")
    verify_selector_probe(root)
    print("Verified 16 responses, native parity, exact budgets, selector indices and mixed-batch consistency.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    verify(parser.parse_args().outputs)
