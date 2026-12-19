#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise a Nano recipe for two real optimizer steps on four GPUs. Run from the Framework root."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path.cwd()
OBSERVER = Path(__file__).with_name("observe_train.py").resolve()
EXPERIMENTS = {"vision": "vision_sft_nano", "fd": "action_fd_droid_posttrain", "policy": "action_policy_droid_nano"}
NANO = "2cb71cf6eccc2a8146b1fe1de958835cdb6266d1"
QWEN = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
WAN = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(work: Path) -> tuple[Path, Path, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download

    model = snapshot_download("nvidia/Cosmos3-Nano", revision=NANO, local_dir=work / "Cosmos3-Nano", max_workers=4)
    tokenizer = snapshot_download(
        "Qwen/Qwen3-VL-8B-Instruct",
        revision=QWEN,
        local_dir=work / "tokenizer",
        allow_patterns=["*.json", "*.txt", "*.jinja"],
    )
    vae = hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", revision=WAN, local_dir=work / "wan")
    dcp = work / "dcp"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cosmos_framework.scripts.convert_model_to_dcp",
            "-o",
            str(dcp),
            "--checkpoint-path",
            model,
        ],
        check=True,
    )
    return dcp, Path(tokenizer), Path(vae)


def overrides(mode: str, tokenizer: Path, ranges: Path | None) -> list[str]:
    args = [
        "job.wandb_mode=disabled",
        "model.config.parallelism.data_parallel_shard_degree=4",
        "model.config.parallelism.data_parallel_replicate_degree=1",
        "model.config.parallelism.context_parallel_shard_degree=1",
        "model.config.activation_checkpointing.mode=full",
        "model.config.ema.enabled=false",
        "model.config.compile.enabled=false",
        f"model.config.vlm_config.tokenizer.pretrained_model_name={json.dumps(str(tokenizer))}",
        "trainer.callbacks.compile_tokenizer.enabled=false",
        "trainer.callbacks.iter_speed.every_n=1",
        "trainer.callbacks.grad_clip.error_if_nonfinite=true",
        "trainer.callbacks.skip_nan_step.max_consecutive_nan=1",
        "trainer.straggler_detection.enabled=false",
        "trainer.run_validation=false",
        "trainer.run_validation_on_start=false",
        "trainer.max_iter=2",
        "trainer.logging_iter=1",
        "trainer.grad_accum_iter=1",
        "checkpoint.hf_export.enabled=false",
        "checkpoint.save_on_train_end=false",
        "dataloader_train.max_samples_per_batch=1",
        "dataloader_train.dataloader.batch_size=1",
        "dataloader_train.dataloader.num_workers=0",
        "dataloader_train.dataloader.persistent_workers=false",
        "dataloader_train.dataloader.prefetch_factor=null",
        "dataloader_train.dataloader.pin_memory=false",
    ]
    if mode == "vision":
        # The full recipe starts its 50-step warmup at zero. Exercise a weight update on both steps.
        args.append("scheduler.warm_up_steps=[0]")
    else:
        dataset = "dataloader_train.dataloader.datasets.droid.dataset"
        args.append(f"{dataset}.resolution='256'")
        if mode == "policy":
            args.extend([f"{dataset}.use_filter_dict=true", f"{dataset}.filter_dict_path={json.dumps(str(ranges))}"])
    return args


def check_steps(work: Path) -> dict:
    records = {}
    for rank in range(4):
        path = work / "steps" / f"rank-{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require([row["step"] for row in rows] == [1, 2], f"Expected two optimizer calls on rank {rank}")
        for row in rows:
            require(row["rank"] == rank and row["world_size"] == 4, "Unexpected rank or world size")
            require(row["finite"] and row["changed_with_gradient"] > 0, f"No measured update on rank {rank}")
            metrics = [row["max_abs_grad"], row["max_abs_delta"], *row["learning_rates"]]
            require(all(math.isfinite(v) and v > 0 for v in metrics), "Invalid gradient, weight delta or learning rate")
            require(row["peak_reserved_bytes"] >= row["peak_allocated_bytes"] > 0, "Missing CUDA memory evidence")
        records[str(rank)] = rows
    updates = [row for rows in records.values() for row in rows]
    return {
        "observed_updates": len(updates),
        "min_changed_with_gradient": min(row["changed_with_gradient"] for row in updates),
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in updates),
        "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in updates),
        "steps_by_rank": records,
    }


def evidence(work: Path, mode: str, dcp: Path) -> dict:
    text = (work / "train.log").read_text(errors="replace")
    require("Done with training." in text, "Training did not finish")
    matches = re.findall(r"Iteration (\d+):[^\n]*?Loss:\s*([^\s|]+)", text)
    losses = {step: float(value) for step, value in matches}
    norms = re.findall(r"clip_grad_norm/(?:video/|image/)?global:\s*(\S+) \(iteration (\d+)\)", text)
    gradients = {step: float(value) for value, step in norms}
    require(set(losses) == set(gradients) == {"1", "2"}, "Missing loss or gradient norm")
    require(all(map(math.isfinite, losses.values())), "Nonfinite loss")
    require(all(math.isfinite(g) and g > 0 for g in gradients.values()), "Invalid gradient norm")
    outputs = work / "outputs"
    require(not any(outputs.rglob("*.distcp")), "Unexpected training checkpoint")
    configs = list(outputs.glob("*/*/*/config.yaml"))
    require(len(configs) == 1, "Expected one resolved training configuration")
    config = yaml.safe_load(configs[0].read_text())
    require(config["job"]["name"] == EXPERIMENTS[mode], "Wrong training job")
    require(config["checkpoint"]["load_path"] == str(dcp), "Wrong base checkpoint")
    require(config["dataloader_train"]["max_samples_per_batch"] == 1, "Unexpected sample cap")
    return {
        "mode": mode,
        "experiment": EXPERIMENTS[mode],
        "workers": 4,
        "training_steps": 2,
        "samples_per_rank": 1,
        "checkpoint_saved": False,
        "losses": losses,
        "global_grad_norms": gradients,
        **check_steps(work),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=EXPERIMENTS)
    parser.add_argument("work", type=Path, help="New scratch directory outside the artifact tree")
    parser.add_argument("output", type=Path, help="New JSON report path")
    parser.add_argument("--dataset", required=True, type=Path, help="Prepared motion or DROID fixture root")
    parser.add_argument("--filter", type=Path, help="DROID keep-ranges JSON for policy training")
    parser.add_argument("--dcp", type=Path, help="Existing Nano DCP root, supplied with --tokenizer and --vae")
    parser.add_argument("--tokenizer", type=Path, help="Local Qwen3-VL-8B-Instruct tokenizer directory")
    parser.add_argument("--vae", type=Path, help="Local Wan2.2_VAE.pth")
    args = parser.parse_args()
    mode, work = args.mode, args.work.absolute()
    artifacts = Path("/app/artifacts")
    output = artifacts / args.output if artifacts.is_dir() else args.output.absolute()
    dataset = args.dataset.resolve(strict=True)
    ranges = args.filter.resolve(strict=True) if args.filter else None
    local = [args.dcp, args.tokenizer, args.vae]
    require(all(local) or not any(local), "Supply --dcp, --tokenizer and --vae together, or omit all three")
    require((ranges is not None) == (mode == "policy"), "Use --filter for the DROID policy only")
    required = ["train/video_dataset_file.jsonl"] if mode == "vision" else ["success/meta/info.json"]
    if mode == "fd":
        required.append("failure/meta/info.json")
    require(all((dataset / name).is_file() for name in required), "Incomplete fixture")
    if ranges:
        require(json.loads(ranges.read_text()), "Empty keep-ranges JSON")
    require(not output.exists() and not output.is_symlink(), "Choose a new report path")
    require(not output.resolve().is_relative_to(work.resolve()), "Keep the report outside training scratch")
    require(not work.resolve().is_relative_to(artifacts), "Keep training scratch outside the artifact directory")
    skill = "generation" if mode == "vision" else "action"
    recipe = ROOT / f".agents/skills/cosmos3-post-train-{skill}/references/finetune/toml/sft_config"
    toml = recipe / f"{EXPERIMENTS[mode]}.toml"
    require(toml.is_file() and OBSERVER.is_file(), "Run from the Framework checkout containing the training skill")
    import torch

    require(torch.cuda.device_count() >= 4, "Four visible GPUs are required")
    work.mkdir(parents=True, exist_ok=False)
    if all(local):
        dcp, tokenizer, vae = (path.resolve(strict=True) for path in local)
    else:
        dcp, tokenizer, vae = prepare(work)
    require((dcp / "model/.metadata").is_file() and any((dcp / "model").glob("*.distcp")), "Incomplete Nano DCP")
    require((tokenizer / "tokenizer.json").is_file() and vae.is_file(), "Missing tokenizer or VAE")
    env = dict(
        os.environ,
        DATASET_PATH=str(dataset),
        DROID_ROOT=str(dataset),
        BASE_CHECKPOINT_PATH=str(dcp),
        WAN_VAE_PATH=str(vae),
        OUTPUT_ROOT=str(work / "outputs"),
        COSMOS_STEP_REPORT_DIR=str(work / "steps"),
        COSMOS_TRAINING="1",
        COSMOS_SMOKE="0",
        HF_HUB_OFFLINE="1",
        AWS_EC2_METADATA_DISABLED="true",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="2",
        PYTHON_BIN=sys.executable,
        TORCHRUN_BIN=str(Path(sys.executable).with_name("torchrun")),
    )
    cmd = [
        "bash",
        "examples/_sft_launcher_common.sh",
        "--torchrun",
        "--standalone",
        "--nproc_per_node=4",
        str(OBSERVER),
        f"--sft-toml={toml}",
        "--",
        *overrides(mode, tokenizer, ranges),
    ]
    log = work / "train.log"
    print(f"Training log: {log}", flush=True)
    with log.open("x") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    result = evidence(work, mode, dcp)
    result["source"] = "local_dcp" if all(local) else "pinned_hub"
    if not all(local):
        result["revisions"] = {
            "nvidia/Cosmos3-Nano": NANO,
            "Qwen/Qwen3-VL-8B-Instruct": QWEN,
            "Wan-AI/Wan2.2-TI2V-5B": WAN,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "steps_by_rank"}, allow_nan=False))


if __name__ == "__main__":
    main()
