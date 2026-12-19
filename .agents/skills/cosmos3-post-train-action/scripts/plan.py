#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Validate an Action launch against a file inventory, without importing the trainer."""

import ast
import json
import os
import sys
from pathlib import Path, PurePosixPath

import tomllib

from cosmos_framework.configs.toml_config.sft_config import SFTExperimentConfig, build_hydra_overrides
from cosmos_framework.data.generator.action.utils.episode_filters import normalize_episode_filter_keys

FRAMEWORK = Path("cosmos_framework")
RECIPES = Path(__file__).resolve().parents[1] / "references/finetune"


def robocasa_tasks() -> tuple[str, ...]:
    """Read only the public default tuple. Importing the dataset would require a training install."""
    if os.environ["TASK_SET"] != "target_atomic":
        raise ValueError("Inventory planning supports target_atomic. Use the training environment for pretrain splits.")
    module = FRAMEWORK / "data/generator/action/datasets/robocasa_lerobot_dataset.py"
    for item in ast.parse(module.read_text()).body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            if item.target.id == "DEFAULT_ALL_ATOMIC_TASKS":
                return ast.literal_eval(item.value)
    raise ValueError(f"Missing DEFAULT_ALL_ATOMIC_TASKS in {module}")


def inspect_data(experiment: str, inventory: dict, overrides: dict) -> dict:
    """Match dataset markers in an inventory relative to the recipe's data directory."""

    def path(variable: str) -> str:
        return Path(os.environ[variable]).relative_to(RECIPES / "data").as_posix()

    files = {PurePosixPath(name) for name in inventory["files"]}
    markers = []
    data = {}

    def require(pattern: str) -> None:
        matches = sorted(str(p) for p in files if len(p.parts) == len(pattern.split("/")) and p.match(pattern))
        if not matches:
            raise ValueError(f"Inventory missing {pattern}")
        markers.extend(matches)

    if experiment == "action_policy_droid_nano":
        root = path("DROID_ROOT")
        if Path(root).name != "droid_plus_lerobot_640x360_20260412":
            raise ValueError("DROID_ROOT must name the registered parent, not its success split")
        require(f"{root}/success/meta/info.json")
        require(path("FILTER_PATH"))
        prefix = overrides.get("dataloader_train.dataloader.datasets.droid.dataset.filter_dict_source_prefix", "")
        data["episode_ids"] = sorted(normalize_episode_filter_keys(inventory["filter"], source_prefix=prefix))
    elif experiment == "action_fd_droid_posttrain":
        root = path("DATASET_PATH")
        for split in ("success", "failure"):
            flat = f"{root}/{split}/meta/info.json"
            require(flat if PurePosixPath(flat) in files else f"{root}/{split}/*/meta/info.json")
    elif experiment == "action_policy_libero_nano":
        root = path("LIBERO_ROOT")
        if Path(root).name != "libero_10":
            raise ValueError("LIBERO-10 needs the libero_10 suite directory")
        require(f"{root}/meta/info.json")
    elif experiment == "action_policy_libero_all_nano":
        root = path("LIBERO_ROOT")
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            require(f"{root}/{suite}/meta/info.json")
    elif experiment == "action_policy_robocasa_nano":
        root = path("ROBOCASA_ROOT")
        tasks = robocasa_tasks()
        for task in tasks:
            require(f"{root}/{task}/*/lerobot/meta/tasks.parquet")
        data["task_count"] = len(tasks)
    else:
        raise ValueError(f"Unknown Action experiment {experiment}")
    return {"root": root, "markers": markers, **data}


def main(inventory: Path, argv: list[str]) -> None:
    # Use the actual argv prepared for torchrun. Keep the CLI overrides after the
    # TOML-derived overrides, in the same order as load_experiment_from_toml.
    index = argv.index("-m")
    if argv[index + 1] != "cosmos_framework.scripts.train":
        raise ValueError("Expected the Framework training entry point")
    launch = dict(arg.split("=", 1) for arg in argv[:index])
    toml = Path(argv[index + 2].removeprefix("--sft-toml="))
    with toml.open("rb") as f:
        raw = tomllib.load(f)
    config = SFTExperimentConfig.model_validate(raw)
    experiment = config.job.experiment
    module = FRAMEWORK / "configs/base/experiment/action/posttrain_config" / f"{experiment}.py"
    if config.job.task != "vfm" or not module.is_file():
        raise ValueError(f"Expected a registered Action VFM recipe in {module}")
    raw["job"]["upload_reproducible_setup"] = config.job.upload_reproducible_setup
    overrides = build_hydra_overrides(raw)[1:] + argv[index + 4 :]
    settings = dict(arg.split("=", 1) for arg in overrides)
    if settings["experiment"] != experiment:
        raise ValueError("Select the corresponding launcher instead of replacing the experiment")
    shard = int(settings["model.config.parallelism.data_parallel_shard_degree"])
    replicas = int(settings["model.config.parallelism.data_parallel_replicate_degree"])
    nodes, workers = int(launch.get("--nnodes", "1")), int(launch["--nproc_per_node"])
    if min(nodes, workers, shard, replicas) < 1 or nodes * workers != shard * replicas:
        raise ValueError(f"{nodes} x {workers} workers must match {shard} shards x {replicas} replicas")
    if nodes > 1 and (not launch.get("--master_addr") or not 0 <= int(launch.get("--node_rank", "-1")) < nodes):
        raise ValueError("Multi-node launches require MASTER_ADDR and NODE_RANK in [0, NNODES)")
    data = inspect_data(experiment, json.loads(inventory.read_text()), settings)
    result = {
        "experiment": experiment,
        "inventory": inventory.name,
        "dataset": data,
        "world_size": nodes * workers,
        "shards": shard,
        "replicas": replicas,
        "max_iter": int(settings["trainer.max_iter"]),
        "save_iter": int(settings["checkpoint.save_iter"]),
        "torchrun_argv": ["torchrun", *argv],
        "hydra_overrides": overrides,
        "training_started": False,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
