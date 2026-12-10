# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Write a tiny synthetic BF16 checkpoint and two calibration shard files for the Transfer-Auto CPU check.

The checkpoint has the layout ``export`` reads: two transformer layers, both towers, 14 projection weights
per layer (28 in all) and three tensors that must stay unchanged, in two safetensors shards. The two shard
files hold one activation amax per projection, chosen so that the elementwise max takes values from both.
Run it with the Python of the framework environment, as ``references/quantize-transfer-auto.md`` shows.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

DEPTH = 2
HIDDEN = 16
ATTENTION = ("to_q", "to_k", "to_v", "to_out", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
OTHERS = ("embed_tokens.weight", "proj_in.weight", "layers.0.input_layernorm.weight")


def projection_keys() -> list[str]:
    keys = []
    for layer in range(DEPTH):
        keys += [f"layers.{layer}.self_attn.{leaf}.weight" for leaf in ATTENTION]
        keys += [
            f"layers.{layer}.{mlp}.{role}_proj.weight"
            for mlp in ("mlp", "mlp_moe_gen")
            for role in ("gate", "up", "down")
        ]
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the fixture")
    root = parser.parse_args().output
    source = root / "source"
    (source / "transformer").mkdir(parents=True, exist_ok=False)

    torch.manual_seed(0)
    keys = projection_keys()
    tensors = {key: (torch.randn(HIDDEN, HIDDEN) * (1 + n % 3)).to(torch.bfloat16) for n, key in enumerate(keys)}
    tensors.update({key: torch.randn(HIDDEN, HIDDEN).to(torch.bfloat16) for key in OTHERS})
    names = sorted(tensors)
    weight_map = {}
    for n, part in enumerate((names[: len(names) // 2], names[len(names) // 2 :]), start=1):
        shard = f"diffusion_pytorch_model-0000{n}-of-00002.safetensors"
        save_file({key: tensors[key] for key in part}, source / "transformer" / shard, metadata={"format": "pt"})
        weight_map.update({key: shard for key in part})
    (source / "transformer/diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (source / "transformer/config.json").write_text(json.dumps({"num_hidden_layers": DEPTH, "hidden_size": HIDDEN}))
    (source / "model_index.json").write_text(json.dumps({"_class_name": "TransferAutoSmoke"}))

    # Shard 0 rises with the projection index and shard 1 falls, so the merged maximum uses both files.
    shards = (
        {key: float(1 + n) for n, key in enumerate(keys)},
        {key: float(len(keys) - n) for n, key in enumerate(keys)},
    )
    for n, amax in enumerate(shards):
        (root / f"amax-shard{n}.json").write_text(json.dumps({"activation_amax": amax}, indent=2))
    print(f"fixture written to {root}: {len(keys)} projection weights, {len(OTHERS)} other tensors, 2 amax shards")


if __name__ == "__main__":
    main()
