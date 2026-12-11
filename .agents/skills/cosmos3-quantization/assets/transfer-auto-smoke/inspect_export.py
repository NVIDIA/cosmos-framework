# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Print the facts of a Transfer-Auto FP8 export next to its BF16 source.

Usage: inspect_export.py <source checkpoint> <exported checkpoint>
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def read(directory: Path) -> dict[str, torch.Tensor]:
    tensors = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as handle:
            tensors.update({key: handle.get_tensor(key) for key in handle.keys()})
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()

    src, dst = read(args.source / "transformer"), read(args.export / "transformer")
    fp8 = sorted(key for key, value in dst.items() if value.dtype == torch.float8_e4m3fn)
    weight_scales = [key for key in dst if key.endswith(".weight_scale")]
    input_scales = [key for key in dst if key.endswith(".input_scale")]
    others = [key for key in src if key not in fp8]
    unchanged = [
        key for key in others if key in dst and dst[key].dtype == src[key].dtype and torch.equal(dst[key], src[key])
    ]
    config = json.loads((args.export / "transformer/config.json").read_text())["quantization_config"]
    policy = config["runtime"]["diffusion_step_policy"]
    metadata = json.loads((args.export / "quantization_metadata.json").read_text())

    print(f"fp8_weights={len(fp8)} weight_scales={len(weight_scales)} input_scales={len(input_scales)}")
    print(f"other_tensors={len(others)} unchanged={len(unchanged)}")
    print(f"quant_algo={config['quant_algo']} quantized_layers={len(config['quantized_layers'])}")
    print(
        f"policy first_steps={policy['first_steps']['count']}:{policy['first_steps']['mode']}"
        f" last_steps={policy['last_steps']['count']}:{policy['last_steps']['mode']} reasoner={policy['reasoner']}"
    )
    print(f"metadata quantized_count={metadata['quantized_count']}")
    first = fp8[0].removesuffix(".weight")
    print(
        f"{first}: input_scale={dst[first + '.input_scale'].item():.6f} amax={metadata['activation_amax'][first + '.weight']}"
    )


if __name__ == "__main__":
    main()
