# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run posttrain SFT conversations through framework Reasoner/Trainer/DCP."""

from __future__ import annotations

import json
import os

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.posttrain.utils.entry import cli_flags
from cosmos_framework.posttrain.utils.log import logger


def main() -> None:
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import run, validate_framework_recipe

    # Kept for existing runs; the embedded route owns new framework-backed SFT work.
    logger.warning(
        "entrypoints.sft_framework is deprecated and kept for existing runs; new work should use "
        "`python -m cosmos_framework.posttrain.entrypoints.sft ... rl.trainer_backend=framework`"
    )
    path, opts, flags = cli_flags(
        __doc__ or "Framework SFT",
        "cosmos_framework/posttrain/configs/sft_qwen3_vl_framework.py",
        extra_flags={"--validate-rows": "CPU-only: validate every row through the existing SFT packer and exit."},
    )
    config = load_config(path, ["--", *opts])
    if flags["validate_manifest"] or flags["validate_rows"]:
        if flags["validate_manifest"]:
            validate_framework_recipe(config)
            print("posttrain packer/source -> ReasonerPipeline + ReasonerExecutor -> framework Trainer + DCP")
        if flags["validate_rows"]:
            from cosmos_framework.posttrain.scripts.validate_sft_rows import validate_from_config
            from cosmos_framework.posttrain.utils.entry import out_dir

            world = os.environ.get("WORLD_SIZE", "")
            dp_world = int(world) if world.isdigit() and int(world) > 0 else None
            raise SystemExit(validate_from_config(config, report_dir=out_dir(config), dp_world=dp_world))
        return
    try:
        print(json.dumps(run(config)))
    finally:
        from cosmos_framework.posttrain.utils.dist import destroy_process_group_if_initialized

        destroy_process_group_if_initialized()


if __name__ == "__main__":
    main()
