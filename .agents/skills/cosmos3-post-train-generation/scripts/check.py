#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise a vision recipe on one captioned clip. Only the Edge route starts training."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[2]
RECIPE = SKILL / "references/finetune/toml/sft_config"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixture(work: Path) -> Path:
    from torchcodec.decoders import VideoDecoder

    folder = work / "data/train"
    folder.mkdir(parents=True)
    record = json.loads((SKILL / "assets/motion.json").read_text())
    video = folder / "motion.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x102A45:s=256x256:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=0xFF9525:s=48x48:r=24",
            "-filter_complex",
            "overlay=x=14+3*n:y=104",
            "-frames:v",
            "61",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    window = record["t2w_windows"][0]
    require(record["vision_path"] == video.name and window["caption_json"]["subjects"], "Missing structured caption")
    frames = VideoDecoder(str(video))[:]
    require(tuple(frames.shape) == (61, 3, 256, 256), "Unexpected clip shape")
    require((window["start_frame"], window["end_frame"]) == (0, len(frames) - 1), "Incorrect frame window")
    path = folder / "video_dataset_file.jsonl"
    path.write_text(json.dumps(record) + "\n")
    return path


def preflight(tier: str, toml: Path, dataset: Path) -> dict:
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml

    cfg = load_experiment_from_toml(toml)
    model = cfg.model.config
    video = cfg.dataloader_train.dataloader.datasets.video.dataset
    require(list(video.jsonl_paths) == [str(dataset)], "Training input does not match the fixture")
    require(cfg.job.name == toml.stem and cfg.trainer.max_iter == 500, "Unexpected recipe")
    parallel = model.parallelism
    cp = parallel.context_parallel_shard_degree
    require(parallel.data_parallel_shard_degree == -1 and parallel.data_parallel_replicate_degree == 1, "Check FSDP")
    keys = list(cfg.optimizer.keys_to_select)
    plan = {
        "experiment": cfg.job.name,
        "decoded_frames": 61,
        "caption": "caption_json",
        "max_iter": cfg.trainer.max_iter,
        "save_iter": cfg.checkpoint.save_iter,
        "grad_accum_iter": cfg.trainer.grad_accum_iter,
        "reference_workers": 8,
        "context_parallel": cp,
        "data_parallel": 8 // cp,
        "optimizer_keys": keys,
        "ema": model.ema.enabled,
        "compile": model.compile.enabled,
        "lora": model.lora_enabled,
        "training_steps": 0,
    }
    if tier == "super":
        require(model.lora_enabled and keys == ["lora_"], "Expected adapter-only optimization")
        require("lora_" in cfg.checkpoint.keys_to_skip_loading, "New adapters must start fresh")
        require(not model.ema.enabled and not model.compile.enabled and cp == 2, "Check Super memory settings")
        plan.update(rank=model.lora_rank, alpha=model.lora_alpha, targets=model.lora_target_modules.split(","))
    else:
        require(not model.lora_enabled and "moe_gen" in keys and cp == 1, "Expected full generation SFT")
    return plan


def train_edge(toml: Path, work: Path, workers: int) -> dict:
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    require(torch.cuda.device_count() >= workers, "Insufficient visible GPUs for Edge")
    snapshot = snapshot_download(
        "nvidia/Cosmos3-Edge",
        revision="344d602b128d1bbdacb43b08d0a3626f46343e29",
        local_dir=work / "Cosmos3-Edge",
        max_workers=4,
    )
    hf_hub_download(
        "Wan-AI/Wan2.2-TI2V-5B",
        "Wan2.2_VAE.pth",
        revision="921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
        local_dir=work / "wan",
    )
    base = Path(os.environ["BASE_CHECKPOINT_PATH"])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cosmos_framework.scripts.convert_model_to_dcp",
            "-o",
            str(base),
            "--checkpoint-path",
            snapshot,
        ],
        check=True,
    )
    require((base / "model/.metadata").is_file(), "DCP conversion incomplete")
    command = [
        "bash",
        "examples/_sft_launcher_common.sh",
        "--torchrun",
        "--standalone",
        f"--nproc_per_node={workers}",
        "-m",
        "cosmos_framework.scripts.train",
        f"--sft-toml={toml}",
        "--",
        "trainer.max_iter=2",
        "trainer.run_validation=false",
        "trainer.logging_iter=1",
        "trainer.grad_accum_iter=1",
        "checkpoint.save_iter=2",
        "checkpoint.hf_export.enabled=false",
        "dataloader_train.max_samples_per_batch=1",
        "model.config.compile.enabled=false",
    ]
    log = work / "train.log"
    print(f"Training log: {log}", flush=True)
    with log.open("x") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return evidence(work, workers)


def evidence(work: Path, workers: int) -> dict:
    text = (work / "train.log").read_text(errors="replace")
    matches = re.findall(r"Iteration (\d+):[^\n]*?Loss:\s*([^\s|]+)", text)
    losses = {step: float(value) for step, value in matches}
    require(set(losses) == {"1", "2"} and all(map(math.isfinite, losses.values())), "Missing or nonfinite loss")
    require("Done with training." in text, "Trainer incomplete")
    root = work / "outputs/cosmos3/sft/vision_sft_edge/checkpoints"
    latest = (root / "latest_checkpoint.txt").read_text().strip()
    require(latest == "iter_000000002", "Unexpected last checkpoint")
    marker = json.loads((root / latest / "checkpoint_complete.json").read_text())
    require(marker["world_size"] == workers, "Unexpected checkpoint world size")
    require(set(marker["components"]) == {"model", "optim", "scheduler", "trainer"}, "Incomplete checkpoint")
    sizes = {}
    for name in ("model", "optim", "scheduler", "trainer"):
        folder = root / latest / name
        require((folder / ".metadata").stat().st_size > 0, f"Missing {name} metadata")
        sizes[name] = sum(p.stat().st_size for p in folder.glob("*.distcp"))
        require(sizes[name] > 0, f"Empty {name} checkpoint")
    return {"workers": workers, "training_steps": 2, "losses": losses, "checkpoint": latest, "dcp_bytes": sizes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("edge", "nano", "super"))
    parser.add_argument("work", type=Path, help="New directory outside the artifacts folder")
    parser.add_argument("output", type=Path, help="Small JSON report to create")
    parser.add_argument("--workers", type=int, choices=(2, 4), default=4, help="Edge smoke only")
    args = parser.parse_args()
    work = args.work.absolute()
    artifacts = Path("/app/artifacts")
    output = (artifacts / args.output) if artifacts.is_dir() else args.output.absolute()
    if artifacts.is_dir():
        require(not work.resolve().is_relative_to(artifacts.resolve()), "Keep training data outside the report")
    require(not output.exists() and not output.is_symlink(), "Choose a new report filename")
    work.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    os.environ.update(
        DATASET_PATH=str(work / "data"),
        BASE_CHECKPOINT_PATH=str(work / "dcp"),
        WAN_VAE_PATH=str(work / "wan/Wan2.2_VAE.pth"),
        OUTPUT_ROOT=str(work / "outputs"),
        OMP_NUM_THREADS="2",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        AWS_EC2_METADATA_DISABLED="true",
    )
    toml = RECIPE / f"vision_sft_{args.tier}.toml"
    plan = preflight(args.tier, toml, fixture(work))
    if args.tier == "edge":
        plan.update(train_edge(toml, work, args.workers))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
