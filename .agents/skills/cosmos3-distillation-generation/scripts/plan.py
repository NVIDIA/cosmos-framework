#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise a rank-zero launch plan and the native YAML builder, without starting workers."""

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

SKILL = Path(__file__).resolve().parents[1]
RECIPE = SKILL / "references" / "distill"
FRAMEWORK = SKILL.parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan(mode: str, output: Path) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"distillation_{mode}.yaml"
    transcript = output / f"launch_{mode}.txt"
    for path in [destination, transcript]:
        require(not path.exists() and not path.is_symlink(), f"Choose a fresh destination for {path.name}")
    with tempfile.TemporaryDirectory(prefix=f"dmd2-{mode}-") as folder:
        validate(mode, Path(folder), destination, transcript)


def validate(mode: str, work: Path, destination: Path, transcript: Path) -> None:
    env = dict(
        os.environ,
        DRY_RUN="1",
        EXPORT_AFTER_TRAIN="1",
        DISTILL_ROOT=str(work),
        COSMOS_FRAMEWORK_ROOT=str(FRAMEWORK),
        NNODES="8",
        NPROC_PER_NODE="4",
        NODE_RANK="0",
        MASTER_ADDR="localhost",
        MASTER_PORT="29500",
        PYTHON_BIN=sys.executable,
        TORCHRUN_BIN="torchrun",
        UVX_BIN="uvx",
        PYTHONPATH=str(FRAMEWORK),
        COSMOS_TRAINING="1",
        WAN_VAE_PATH=str(work / "checkpoints/wan22_vae/Wan2.2_VAE.pth"),
    )
    launcher = RECIPE / f"launch_distillation_{mode}.sh"
    result = subprocess.run(
        ["bash", str(launcher)], cwd=FRAMEWORK, check=True, text=True, stdout=subprocess.PIPE, env=env
    )
    commands = [shlex.split(line[2:]) for line in result.stdout.splitlines() if line.startswith("+ ")]
    phases = [c for c in commands if "--torchrun" in c]
    require(len(phases) == 2, "Expected fresh and resumed training commands")
    for phase, resume, stop in zip(phases, ["--no-resume", "--resume"], [5, 6], strict=True):
        require("--nnodes=8" in phase and "--nproc-per-node=4" in phase, "Unexpected topology")
        require(phase[-3:] == [resume, "--config-overrides", f"trainer.max_iter={stop}"], "Unexpected resume plan")
    export = commands[-1]
    require(
        "cosmos_framework.scripts.export_model" in export and "--student-only-checkpoint-metadata" in export,
        "Missing student-only export",
    )
    require(
        export[export.index("--checkpoint-path") + 1].endswith("/job/checkpoints/iter_000000006"),
        "Export does not consume the terminal checkpoint",
    )
    # Only the config builder runs. Never execute text emitted by the shell launcher.
    checkpoints = work / "checkpoints" / mode
    config = work / "configs" / destination.name
    builder = [
        sys.executable,
        str(RECIPE / "build_distillation_config.py"),
        "--recipe-toml",
        str(RECIPE / "toml" / f"distillation_{mode}.toml"),
        "--dataset-path",
        str(work / "data/BridgeData2-Subset-Synthetic-Captions/sft_dataset_bridge"),
        "--teacher-checkpoint",
        str(checkpoints / "teacher.dcp/model"),
        "--student-checkpoint",
        str(checkpoints / "student.dcp/model"),
        "--output",
        str(config),
        "--validate-only",
    ]
    require(builder in commands, "Builder arguments differ from the launch plan")
    subprocess.run(builder, cwd=FRAMEWORK, env=env, check=True)
    content = config.read_text()
    doc = yaml.safe_load(content)
    model = doc["model"]["config"]
    dataset = doc["dataloader_train"]["dataloader"]["datasets"]["video"]["dataset"]
    require(doc["job"]["name"] == f"cosmos3_super_{mode}_dmd2_smoke", "Incorrect job")
    require(doc["checkpoint"]["save_iter"] == 5 and doc["checkpoint"]["strict_resume"], "Incorrect checkpoint policy")
    require(dataset["num_video_frames"] == {"t2i": 1, "i2v": 61}[mode], "Incorrect data view")
    require(dataset["conditioning_config"] == {"t2i": None, "i2v": {1: 1.0}}[mode], "Incorrect visual conditioning")
    require(model["parallelism"]["data_parallel_shard_degree"] == 32, "Incorrect FSDP width")
    require(model["fixed_step_sampler_config"]["t_list"] == [1, 15 / 16, 5 / 6, 5 / 8], "Incorrect sampler")
    for role in ("teacher", "student"):
        require(model[f"{role}_load_from"]["load_path"] == str(checkpoints / f"{role}.dcp/model"), f"Wrong {role} path")
    with destination.open("x") as f:
        f.write(content)
    with transcript.open("x") as f:
        f.write(result.stdout)
    print(f"Validated {mode}: {destination} and {transcript}. No workers launched or checkpoints created.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("t2i", "i2v"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan(args.mode, args.output)
