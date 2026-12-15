#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Inspect the two bundled Nano layouts without importing a GPU runtime."""

import argparse
import json
import math
from pathlib import Path


def route(recipe, transfer, tokens, step):
    schedule = recipe["additional_schedules"]["transfer"] if transfer else recipe["schedule"]
    if schedule["coordinate"] != "step_index":
        raise ValueError("This inspector only supports step_index")
    small = recipe["small_request"]
    if tokens < small["below_tokens"]:
        name = small["layout"]
    else:
        name = next(p["layout"] for p in schedule["phases"] if p["until"] is None or step < p["until"])
    layout = recipe["layouts"][name]

    def preset(role, layer):
        matches = [
            rule["use"]
            for rule in layout.get("overrides", [])
            if rule["attention_role"] == role and layer in rule.get("layers", range(36))
        ]
        if len(matches) > 1:
            raise ValueError(f"Overlapping rules for {role} layer {layer}")
        return recipe["presets"][matches[0] if matches else layout["default"]]

    gen = [preset("cosmos3.gen", layer) for layer in range(36)]
    for role in ("cosmos3.und", "cosmos3.gen_multi_control"):
        for layer in range(36):
            spec = preset(role, layer)
            if spec.get("name") == "block_sparse" or spec.get("backend") != "FLASH_ATTN":
                raise ValueError(f"Expected dense Flash for {role} layer {layer}")
    sparse = [i for i, spec in enumerate(gen) if spec.get("name") == "block_sparse"]
    dense = [i for i in range(36) if i not in sparse]
    backends = {gen[i]["backend"] for i in dense}
    if len(backends) != 1:
        raise ValueError("Expected one dense generation backend")
    return {
        "mode": "transfer" if transfer else "generation",
        "tokens": tokens,
        "step": step,
        "layout": name,
        "dense_backend": backends.pop(),
        "dense_layers": dense,
        "sparse_layers": sparse,
        "sparse_count": len(sparse),
    }


def retained(blocks, target):
    # SubBlock rounds the unprotected candidate budget to groups of eight.
    requested = math.ceil((1 - target) * blocks)
    return min(blocks, 8 * ((requested + 7) // 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--target", type=float, help="Create a copy with this sparsity target")
    parser.add_argument("--copy", type=Path)
    parser.add_argument("--blocks", type=int, nargs="+", help="Unprotected KV block counts")
    parser.add_argument("--compare-target", type=float)
    args = parser.parse_args()
    if (args.blocks is None) != (args.compare_target is None):
        parser.error("Use --blocks and --compare-target together")
    if args.blocks and (args.copy or min(args.blocks) < 0 or not 0 <= args.compare_target < 1):
        parser.error("Compare nonnegative block counts and a target in [0, 1) without --copy")
    if (args.copy is None) != (args.target is None):
        parser.error("Use --copy and --target together")
    recipe = json.loads(args.recipe.read_text())
    for layout in recipe["layouts"].values():
        for rule in layout.get("overrides", []):
            if rule["attention_role"] not in {"cosmos3.gen", "cosmos3.und", "cosmos3.gen_multi_control"}:
                parser.error("Unknown Nano attention role")
            layers = rule.get("layers", range(36))
            if not layers or any(type(i) is not int or i not in range(36) for i in layers):
                parser.error("Expected layer indices from 0 to 35")
    candidates = [spec for spec in recipe["presets"].values() if spec.get("name") == "block_sparse"]
    if len(candidates) != 1:
        parser.error("Expected exactly one block_sparse preset")
    sparse = candidates[0]
    config = sparse["config"]
    if (config["selection"]["name"], config["backend"]["require"], config["block_size"]) != (
        "block_topk",
        "FLASH_ATTN",
        [256, 128],
    ):
        parser.error("Expected the Nano FA4 SubBlock preset")
    selection = config["selection"]["config"]
    if args.copy:
        selection["target_sparsity"] = args.target
    if not 0 < selection["target_sparsity"] < 1:
        parser.error("Choose a target strictly between zero and one")
    if args.blocks:
        target = selection["target_sparsity"]
        budgets = [
            {"blocks": n, "original_kept": retained(n, target), "trial_kept": retained(n, args.compare_target)}
            for n in args.blocks
        ]
        print(json.dumps({"original": target, "trial": args.compare_target, "budgets": budgets}, indent=2))
        return
    rows = [
        route(recipe, transfer, tokens, step)
        for transfer in (False, True)
        for tokens in (6143, 6144)
        for step in (9, 10)
    ]
    if args.copy:
        with args.copy.open("x") as stream:
            json.dump(recipe, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"target_sparsity": selection["target_sparsity"], "routes": rows}, indent=2))


if __name__ == "__main__":
    main()
