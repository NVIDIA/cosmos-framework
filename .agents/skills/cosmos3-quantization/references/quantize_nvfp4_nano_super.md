<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Export Nano and Super video checkpoints to NVFP4

Complete [Setup (once)](../SKILL.md#setup-once) first. See [NVFP4 recipes](nvfp4.md#export)
for precision controls and [General quantization principles](quantization-principles.md)
for why hybrid tails and A16 boundary steps help NVFP4 quality.

Each block below is a self-contained script run with `"$COSMOS3_QUANTIZE_VENV/bin/python"`
(no shared interpreter state required). Choose a fresh `OUTPUT_ROOT` per recipe —
`quantize_nvfp4_checkpoint` raises `FileExistsError` if the target directory exists.

## Nano (default `NVFP4-H6-R8`, `fp8_last_k_layers=6`)

```python
import json
import os
from pathlib import Path

from cosmos_framework.quantization import (
    SAMPLER_VIDEO_BASE,
    SHAPE_VIDEO,
    SHAPE_VIDEO_DEMO,
    quantize_nvfp4_checkpoint,
)

output_root = Path(os.environ.get("OUTPUT_ROOT", Path.home() / "scratch/cosmos3-nvfp4")).expanduser().resolve()
output_root.mkdir(parents=True, exist_ok=True)
demo = os.environ.get("DEMO", "1") == "1"
quantize_reasoner = os.environ.get("QUANTIZE_REASONER", "1") == "1"
mixed_precision_steps = int(os.environ.get("MIXED_PRECISION_STEPS", "3"))
fp8_tail = int(os.environ.get("FP8_LAST_K_LAYERS", "6"))

output_dir = output_root / f"nano-nvfp4-h{fp8_tail}-r{8 if quantize_reasoner else 16}-steps{mixed_precision_steps}"

quantize_nvfp4_checkpoint(
    model_name_or_path=os.environ.get("C3_NANO_DIR", "nvidia/Cosmos3-Nano"),
    output_dir=output_dir,
    profile="t2v",
    sampler=SAMPLER_VIDEO_BASE,
    shape=SHAPE_VIDEO_DEMO if demo else SHAPE_VIDEO,
    num_samples=1 if demo else 8,
    seed=0,
    calibration_behavior="framework",
    fp8_last_k_layers=fp8_tail,
    quantize_language_model=quantize_reasoner,
    mixed_precision_steps=mixed_precision_steps,
)
config = json.loads((output_dir / "transformer/config.json").read_text())["quantization_config"]
print(output_dir)
print(
    "Formats:",
    {fmt: sum(v["quant_algo"] == fmt for v in config["quantized_layers"].values()) for fmt in ("NVFP4", "FP8")},
)
print("Activation policy:", config["runtime"]["diffusion_step_policy"])
```

## Super (default `NVFP4-R8`, `fp8_last_k_layers=0`)

```python
import json
import os
from pathlib import Path

from cosmos_framework.quantization import (
    SAMPLER_VIDEO_BASE,
    SHAPE_VIDEO,
    SHAPE_VIDEO_DEMO,
    quantize_nvfp4_checkpoint,
)

output_root = Path(os.environ.get("OUTPUT_ROOT", Path.home() / "scratch/cosmos3-nvfp4")).expanduser().resolve()
output_root.mkdir(parents=True, exist_ok=True)
demo = os.environ.get("DEMO", "1") == "1"
quantize_reasoner = os.environ.get("QUANTIZE_REASONER", "1") == "1"
mixed_precision_steps = int(os.environ.get("MIXED_PRECISION_STEPS", "3"))
fp8_tail = int(os.environ.get("FP8_LAST_K_LAYERS", "0"))

output_dir = output_root / f"super-nvfp4-h{fp8_tail}-r{8 if quantize_reasoner else 16}-steps{mixed_precision_steps}"

quantize_nvfp4_checkpoint(
    model_name_or_path=os.environ.get("C3_SUPER_DIR", "nvidia/Cosmos3-Super"),
    output_dir=output_dir,
    profile="t2v",
    sampler=SAMPLER_VIDEO_BASE,
    shape=SHAPE_VIDEO_DEMO if demo else SHAPE_VIDEO,
    num_samples=1 if demo else 8,
    seed=0,
    calibration_behavior="framework",
    fp8_last_k_layers=fp8_tail,
    quantize_language_model=quantize_reasoner,
    mixed_precision_steps=mixed_precision_steps,
)
config = json.loads((output_dir / "transformer/config.json").read_text())["quantization_config"]
print(output_dir)
print(
    "Formats:",
    {fmt: sum(v["quant_algo"] == fmt for v in config["quantized_layers"].values()) for fmt in ("NVFP4", "FP8")},
)
print("Activation policy:", config["runtime"]["diffusion_step_policy"])
```

For the output layout and serving command, see [Exported checkpoint](nvfp4.md#exported-checkpoint).
