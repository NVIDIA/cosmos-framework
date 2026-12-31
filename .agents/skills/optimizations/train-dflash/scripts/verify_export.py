#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Validate a BF16 DFlash drafter against a local target and a sibling SHA256 manifest."""

import argparse
import json
from pathlib import Path

from preflight import TARGETS, check_precision, layers, nonempty, read_json, require, sha256, target, target_hash
from safetensors import safe_open


def shapes(text, depth):
    h, f, d = text["hidden_size"], text["intermediate_size"], text["head_dim"]
    q, kv = text["num_attention_heads"] * d, text["num_key_value_heads"] * d
    weights = {"fc.weight": [h, depth * h], "hidden_norm.weight": [h], "norm.weight": [h]}
    layer = {
        "input_layernorm": [h],
        "post_attention_layernorm": [h],
        "self_attn.q_norm": [d],
        "self_attn.k_norm": [d],
        "self_attn.q_proj": [q, h],
        "self_attn.k_proj": [kv, h],
        "self_attn.v_proj": [kv, h],
        "self_attn.o_proj": [h, q],
        "mlp.gate_proj": [f, h],
        "mlp.up_proj": [f, h],
        "mlp.down_proj": [h, f],
    }
    for i in range(depth):
        weights.update({f"layers.{i}.{key}.weight": shape for key, shape in layer.items()})
    return weights


def inspect_export(root, variant, model):
    text = target(model, variant)
    files = ["config.json", "model.safetensors"]
    require(sorted(p.name for p in root.iterdir()) == files, "Expected exactly config.json and model.safetensors")
    require(all(not (root / name).is_symlink() for name in files), "Use a self-contained export")
    cfg = read_json(root / files[0])
    check_precision(root, cfg)
    expected = dict(
        text,
        architectures=["DFlashDraftModel"],
        model_type="qwen3",
        torch_dtype="bfloat16",
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
    )
    expected["num_target_layers"] = expected.pop("num_hidden_layers")
    for key, value in expected.items():
        require(cfg.get(key) == value, f"Draft {key}: {cfg.get(key)} != {value}")
    depth, block, meta = cfg["num_hidden_layers"], cfg["block_size"], cfg["dflash_config"]
    require(type(depth) is int and block in (8, 16) and type(block) is int, "Unsupported draft depth or block")
    require(meta.get("mask_token_id") == TARGETS[variant][2], "Wrong mask ID for target")
    require(
        not meta.get("causal") and not meta.get("use_swa") and not cfg.get("rope_scaling"),
        "Expected bidirectional DFlash without SWA or RoPE scaling",
    )
    ids = meta["target_layer_ids"]
    require(ids is not None, "Missing target layer IDs")
    layers(text["num_hidden_layers"], depth, ids)
    require(cfg.get("layer_types") == ["full_attention"] * depth, "Expected full-attention layers")
    expected_shapes = shapes(text, depth)
    with safe_open(str(nonempty(root / files[1])), framework="np") as weights:
        diff = set(weights.keys()) ^ set(expected_shapes)
        require(not diff, f"Missing or unexpected tensors: {sorted(diff)}")
        for name, shape in expected_shapes.items():
            tensor = weights.get_slice(name)
            require(
                tensor.get_shape() == shape and tensor.get_dtype() == "BF16",
                f"{name}: expected BF16 {shape}, got {tensor.get_dtype()} {tensor.get_shape()}",
            )
    return {
        "variant": variant,
        "depth": depth,
        "target_layer_ids": ids,
        "block_size": block,
        "num_speculative_tokens": block - 1,
        "tensor_count": len(expected_shapes),
        "sha256": {name: sha256(root / name) for name in files},
    }


def manifest_path(root):
    return root.with_name(root.name + ".manifest.json")


def verify(root, variant, model, *, create=False, run=None, step=None, fingerprint=None):
    info = inspect_export(root, variant, model)
    info["target_sha256"] = fingerprint or target_hash(model, variant)
    path = manifest_path(root)
    if create:
        if run:
            for key in ("target_sha256", "target_layer_ids", "depth", "block_size", "variant"):
                require(run[key] == info[key], f"Run/export mismatch: {key}")
            info["training"] = {
                "global_step": step,
                "max_steps": run["max_steps"],
                "data_sha256": run["data_sha256"],
                "versions": run["versions"],
            }
        with path.open("x", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2, sort_keys=True)
            handle.write("\n")
    else:
        saved = read_json(path)
        for key, value in info.items():
            require(saved.get(key) == value, f"Manifest mismatch: {key}")
    print(f"Verified {info['tensor_count']} BF16 tensors; {info['num_speculative_tokens']} speculative tokens; {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", required=True, choices=TARGETS)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--export", required=True, type=Path)
    cli.add_argument("--create-manifest", action="store_true", help="Enroll an existing trusted export once")
    args = cli.parse_args()
    verify(args.export.resolve(strict=True), args.variant, args.model.resolve(strict=True), create=args.create_manifest)
