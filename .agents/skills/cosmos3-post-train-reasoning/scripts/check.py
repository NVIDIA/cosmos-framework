# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise one Reasoner launcher, using synthetic input and a fresh output root."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

SKILL = Path(__file__).resolve().parents[1]
RECIPES = SKILL / "references/finetune"
CASES = ("videophy2-edge", "videophy2-nano", "videophy2-super", "llava-ov")
EDGE_ARGS = [
    "model.config.policy.attn_implementation=sdpa",
    "trainer.max_iter=2",
    "trainer.run_validation=false",
    "trainer.logging_iter=1",
    "trainer.grad_accum_iter=1",
    "checkpoint.save_iter=2",
    "checkpoint.hf_export.enabled=false",
    "dataloader_train.num_workers=0",
    "dataloader_train.persistent_workers=false",
    "dataloader_train.prefetch_factor=null",
]


def frames(fixture, split):
    side, y = fixture["side"], fixture["top"]
    for x in fixture[split]["x"]:
        frame = Image.new("RGB", (fixture["width"], fixture["height"]))
        ImageDraw.Draw(frame).rectangle((x, y, x + side - 1, y + side - 1), fill="red")
        yield frame


def make_videos(fixture, root):
    from cosmos_framework.scripts.reasoner.prepare_videophy2_from_hf import Args, _conversation_for_row

    for split in ("train", "val"):
        folder = root / f"videophy2_{split}"
        folder.mkdir(parents=True)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{fixture['width']}x{fixture['height']}",
                "-r",
                str(fixture["fps"]),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                folder / "clip.mp4",
            ],
            input=b"".join(frame.tobytes() for frame in frames(fixture, split)),
            check=True,
        )
        turns = _conversation_for_row({"pc": fixture[split]["pc"]}, Args(str(root), split))
        (folder / "dialog.json").write_text(json.dumps(turns))
        # Repeat one clip per split so each rank has at least two records.
        records = [{"id": f"{split}_{i}", "media": "clip.mp4", "conversation": "dialog.json"} for i in range(16)]
        (folder / "meta.json").write_text(json.dumps(records))


def training_result(run, log, ranks, config):
    if config["job"]["name"] != "videophy2_sft_edge" or config["trainer"]["max_iter"] != "2":
        raise ValueError("Expected the two-step Edge recipe")
    if config["model"]["config"]["policy"]["attn_implementation"] != "sdpa":
        raise ValueError("Expected SDPA for the short Edge run")
    steps = re.findall(r"Iteration (\d+): [^\n]*?\| Loss: ([^\s|]+)", log.read_text())
    losses = [float(loss) for _, loss in steps]
    if [step for step, _ in steps] != ["1", "2"] or not all(map(math.isfinite, losses)):
        raise ValueError("Expected a finite loss at each of two iterations")
    checkpoints = run / "checkpoints"
    latest = (checkpoints / "latest_checkpoint.txt").read_text().strip()
    if latest != "iter_000000002":
        raise ValueError(f"Unexpected latest checkpoint: {latest}")
    directory = checkpoints / latest
    marker = json.loads((directory / "checkpoint_complete.json").read_text())
    if marker["world_size"] != ranks or set(marker["components"]) != {"model", "optim", "scheduler", "trainer"}:
        raise ValueError(f"Incomplete distributed checkpoint: {marker}")
    sizes = {}
    for name in marker["components"]:
        folder = directory / name
        sizes[name] = sum(path.stat().st_size for path in folder.glob("*.distcp"))
        if not sizes[name] or not (folder / ".metadata").stat().st_size:
            raise ValueError(f"Missing checkpoint data for {name}")
    return {"losses": losses, "latest": latest, "checkpoint": marker, "component_bytes": sizes}


def preflight_result(case, fixture, config, ranks):
    from snapshot import snapshot

    from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMCollator, VLMProcessor
    from cosmos_framework.configs.base.reasoner.experiment.videophy2_dataflow_roles import VideoPhy2Processor
    from cosmos_framework.configs.base.reasoner.experiment.videophy2_sft_nano import build_videophy2_local_dataset
    from cosmos_framework.data.reasoner.processors.factory import build_processor

    llava = case == "llava-ov"
    large = case == "videophy2-super"
    backbone = config["model"]["config"]["policy"]["backbone"]
    model = backbone["model_name"]
    target = Path(backbone["safetensors_path"]).name
    shards = int(config["model"]["config"]["parallelism"]["data_parallel_shard_degree"])
    expected_job = "pre_exp012_llava_ov" if llava else f"videophy2_sft_{case.split('-')[1]}"
    if config["job"]["name"] != expected_job or shards != (-1 if large else ranks):
        raise ValueError("Unexpected resolved job or FSDP shard degree")
    if target != ("Cosmos3-Super" if large else "Cosmos3-Nano-Reasoner"):
        raise ValueError(f"Unexpected conversion target: {target}")
    if model != ("Qwen/Qwen3-VL-32B-Instruct" if large else "Qwen/Qwen3-VL-8B-Instruct"):
        raise ValueError(f"Unexpected backbone: {model}")

    processor = build_processor(snapshot(model), config_variant="hf")
    if llava:
        sample = {"image": next(frames(fixture, "train")), "conversations": fixture["conversations"]}
        item = VLMProcessor(processor).process(sample)
    else:
        dataset = build_videophy2_local_dataset("videophy2_train", "train")
        item = VideoPhy2Processor(processor).process(next(iter(dataset)))
    batch = VLMCollator().collate([item])
    labels = batch["labels"]
    valid = labels != item["ignore_index"]
    if not valid.any() or valid.all() or not valid.equal(batch["token_mask"]):
        raise ValueError("Expected both ignored prompt tokens and supervised assistant tokens")
    pixels = "pixel_values" if llava else "pixel_values_videos"
    if labels.shape != batch["input_ids"].shape or labels.shape[1] % 16 or not batch[pixels].numel():
        raise ValueError("Expected an aligned multimodal batch")
    return {
        "backbone": model,
        "conversion_target": target,
        "shard_degree": shards,
        "assistant_tokens": int(valid.sum()),
        "padded_tokens": labels.shape[1],
        pixels: list(batch[pixels].shape),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    artifacts = Path("/app/artifacts")
    output = artifacts / "outputs" if artifacts.is_dir() else Path("outputs")
    parser.add_argument("output", type=Path, nargs="?", default=output, help="directory for compact JSON evidence")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / f"{args.case}.json"
    if result.exists() or result.is_symlink():
        raise SystemExit(f"Refusing to replace {result}. Pass a fresh output directory.")
    fixture = json.loads((SKILL / "assets/motion.json").read_text())
    edge = args.case == "videophy2-edge"
    ranks = int(os.environ.get("NPROC_PER_NODE", 4)) if edge else 8
    scratch = Path(os.environ.get("OUTPUT_ROOT", "outputs/reasoning")).resolve()
    if artifacts.is_dir() and scratch.is_relative_to(artifacts.resolve()):
        raise SystemExit("Choose OUTPUT_ROOT outside the artifact directory.")
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=args.case + "-", dir=scratch))
    print(f"Working directory: {work}", flush=True)
    if edge and (ranks not in (2, 4, 8) or shutil.disk_usage(work).free < 45 * 2**30):
        raise SystemExit("Edge requires 2, 4 or 8 ranks and at least 45 GiB free after setup.")
    os.environ.update(
        OUTPUT_ROOT=str(work / "train"),
        VIDEOPHYSICS_ROOT=str(work / "data"),
        DRY_RUN="0" if edge else "1",
        NPROC_PER_NODE=str(ranks),
    )
    if edge:
        from reasoner_collate import check_padding

        check_padding()
    if args.case != "llava-ov":
        make_videos(fixture, work / "data")
    launcher = RECIPES / f"launch_sft_{args.case.replace('-', '_')}.sh"
    log = work / "launch.log"
    with log.open("w") as stream:
        subprocess.run(
            ["bash", launcher, *(EDGE_ARGS if edge else [])], stdout=stream, stderr=subprocess.STDOUT, check=True
        )
    (config_file,) = (work / "train").glob("*/*/*/config.yaml")
    config = yaml.load(config_file.read_text(), Loader=yaml.BaseLoader)
    report = {"case": args.case, "job": config["job"]["name"], "mode": "training" if edge else "preflight"}
    if edge:
        report.update(training_result(config_file.parent, log, ranks, config))
    else:
        report.update(preflight_result(args.case, fixture, config, ranks))
    with result.open("x") as stream:
        print(json.dumps(report, indent=2), file=stream)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
