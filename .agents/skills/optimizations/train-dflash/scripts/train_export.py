#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Launch ModelOpt DFlash training with torchrun, or independently export a saved checkpoint."""

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import preflight as pf
from preflight import read_json, require
from safetensors import safe_open
from verify_export import manifest_path, verify


def schedule(args):
    smoke = args.profile == "smoke"
    if args.steps is None:
        args.steps = 2 if smoke else 4000
    if args.save_every is None:
        args.save_every = args.steps if smoke else 1000
    require(args.steps > 0 and args.save_every > 0, "Steps and save interval must be positive")
    if args.stop_after is not None:
        require(0 < args.stop_after < args.steps, "--stop-after must precede --steps")


def overrides(args):
    smoke = args.profile == "smoke"
    config = {
        "model.model_name_or_path": str(args.model),
        "model.trust_remote_code": args.trust_remote_code,
        "data.data_path": str(args.data),
        "data.vlm_processor": str(args.model),
        "data.vlm_img_dir": "/",
        "training.output_dir": str(args.run),
        "training.seed": 42,
        "training.num_train_epochs": 25,
        "training.max_steps": args.steps,
        "training.warmup_steps": 0 if smoke else 100,
        "training.per_device_train_batch_size": 1,
        "training.gradient_accumulation_steps": 1 if smoke else 16 // args.gpus,
        "training.training_seq_len": args.seq_len,
        "training.answer_only_loss": True,
        "training.save_steps": args.save_every,
        "training.save_total_limit": 2 if smoke else 10,
        "training.logging_steps": 1 if smoke else 10,
        "training.logging_nan_inf_filter": False,
        "training.dataloader_num_workers": 0 if smoke else 2,
        "training.ddp_find_unused_parameters": False,
        "training.report_to": "none",
        "dflash.dflash_block_size": args.block_size,
        "dflash.dflash_num_anchors": 8 if smoke else 128,
        "dflash.dflash_loss_objective": "decay",
        "dflash.dflash_loss_decay_factor": 4 if args.block_size == 8 else 7,
        "dflash.dflash_mask_token_id": pf.TARGETS[args.variant][2],
    }
    if not smoke:
        config["training.dataloader_prefetch_factor"] = 2
    arch = dict(pf.TEXT[args.variant], num_hidden_layers=args.depth, target_layer_ids=args.target_layers)
    for key, value in arch.items():
        if key not in ("hidden_size", "vocab_size"):
            config[f"dflash.dflash_architecture_config.{key}"] = value
    return config


def dotlist(config):
    require(not any("${" in str(v) for v in config.values()), "OmegaConf interpolation is not allowed in paths")
    return [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in config.items()]


def checkpoint(path, variant, run=None, resume=False):
    match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", path.name)
    require(match and path.is_dir() and not path.is_symlink(), "Select a real checkpoint-N, not the run or export")
    step = int(match[1])
    text = pf.target(path, variant, checkpoint=True)
    if run:
        require(run.get("target_layer_ids") is not None, "Missing training capture order")
        pf.layers(text["num_hidden_layers"], run["depth"], run["target_layer_ids"])
    pf.nonempty(path / "modelopt_state.pth")
    pf.weight_files(path, variant, run["depth"] if run else None)
    state = read_json(path / "trainer_state.json")
    require(state["global_step"] == step, "Checkpoint name disagrees with Trainer state")
    if run:
        require(
            run["variant"] == variant and state["max_steps"] == run["max_steps"] >= step,
            "Target or scheduler horizon differs from the saved run",
        )
    if resume:
        files = ["optimizer.pt", "scheduler.pt", "tokenizer.json", "tokenizer_config.json"]
        size = run["gpus"]
        files += ["rng_state.pth"] if size == 1 else [f"rng_state_{i}.pth" for i in range(size)]
        for name in files:
            pf.nonempty(path / name)
    return step


def resume_point(args, record):
    previous = read_json(args.run / "run.json")
    require(previous == record, "Run mismatch: restore the original inputs, versions, options and --steps")
    candidates = [p for p in args.run.iterdir() if re.fullmatch(r"checkpoint-\d+", p.name)]
    require(candidates, "No checkpoint-N to resume")
    latest = max(candidates, key=lambda p: int(p.name.split("-")[1]))
    step = checkpoint(latest, args.variant, record, resume=True)
    require(step < (args.stop_after or args.steps), "Already at or beyond the requested stop; do not extend --steps")
    return latest, step


def check_draft_weights(checkpoint_dir, expected, get_tensor):
    """Check every trained tensor, including Edge's original-format attention names."""
    import torch

    remaining = set(expected)
    aliases = {"to_q": "q_proj", "to_k": "k_proj", "to_v": "v_proj", "to_out": "o_proj"}
    for shard in pf.weight_files(checkpoint_dir):
        with safe_open(str(checkpoint_dir / shard), framework="pt") as weights:
            for key in weights.keys():
                if "dflash_module." not in key or "rotary_emb" in key:
                    continue
                name = key.split("dflash_module.", 1)[1]
                for old, new in aliases.items():
                    name = name.replace(f".self_attn.{old}.", f".self_attn.{new}.")
                require(name in remaining, f"Unexpected or duplicate checkpoint tensor: {key}")
                saved = weights.get_tensor(key)
                actual = get_tensor(name).detach().cpu()
                require(saved.dtype == actual.dtype and torch.equal(saved, actual), f"Wrong draft weights: {key}")
                remaining.remove(name)
    require(expected and not remaining, f"Missing draft weights in checkpoint: {sorted(remaining)}")
    print(f"Matched {len(expected)} draft tensors to {checkpoint_dir}", flush=True)


def launch(args):
    pf.normalize(args)
    schedule(args)
    if args.resume:
        require(args.run.is_dir(), "Resume requires the same existing --run")
    else:
        require(not args.run.exists(), "Choose a new --run or use --resume for an interrupted run")
    versions, data_hash = pf.check(args)
    config = overrides(args)
    from modelopt.recipe import load_recipe

    load_recipe(str(args.modelopt / pf.RECIPE), overrides=dotlist(config))
    record = {
        "variant": args.variant,
        "versions": versions,
        "target_sha256": pf.target_hash(args.model, args.variant),
        "data_sha256": data_hash,
        "recipe_sha256": pf.sha256(args.modelopt / pf.RECIPE),
        "gpus": args.gpus,
        "max_steps": args.steps,
        "depth": args.depth,
        "block_size": args.block_size,
        "target_layer_ids": args.target_layers,
        "vlm": {key: os.environ[key] for key in pf.VLM_DEFAULTS},
        "overrides": config.copy(),
    }
    if not args.resume:
        args.run.mkdir(parents=True)
    fd = os.open(args.run, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = 0
        if args.resume:
            latest, start = resume_point(args, record)
            config["training.resume_from_checkpoint"] = str(latest)
        else:
            with (args.run / "run.json").open("x", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True)
                handle.write("\n")
        stop = args.stop_after or args.steps
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={args.gpus}",
            str(Path(__file__).resolve()),
            "_worker",
            str(start),
            str(stop),
            "--config",
            str(pf.RECIPE),
            *dotlist(config),
        ]
        subprocess.run(command, cwd=args.modelopt, check=True)
        saved = args.run / f"checkpoint-{stop}"
        checkpoint(saved, args.variant, record, resume=True)
        print(f"Saved {saved}; global_step={stop}, max_steps={args.steps}")
    finally:
        os.close(fd)


def worker():
    """Add a callback in this torchrun worker only. ModelOpt owns model, loop, optimizer and saves."""
    start, stop = map(int, sys.argv[2:4])
    sys.path[:0] = [str(Path.cwd() / pf.SPEC), str(Path.cwd())]
    sys.argv = [str(pf.SPEC / "main.py"), *sys.argv[4:]]
    import main as training
    from transformers import TrainerCallback

    class SaveThenStop(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            require(
                state.global_step == start and state.max_steps == args.max_steps, "Trainer did not restore schedule"
            )
            model = kwargs["model"]
            trainable = [name for name, p in model.named_parameters() if p.requires_grad]
            require(trainable and all("dflash_module." in k for k in trainable), "Expected draft-only training")
            if start:
                draft = model.dflash_module.state_dict()
                check_draft_weights(Path(args.output_dir) / f"checkpoint-{start}", draft.keys(), draft.__getitem__)
            if state.is_world_process_zero:
                print(f"Starting global_step={state.global_step}, max_steps={state.max_steps}", flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            for key in ("loss", "grad_norm"):
                if logs and key in logs:
                    require(math.isfinite(float(logs[key])), f"Non-finite {key} at step {state.global_step}")

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == stop:
                control.should_save = True
                control.should_log = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if state.global_step == stop:
                control.should_training_stop = True
            return control

    class Trainer(training.EagleTrainerWithAccLog):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(SaveThenStop())

    training.EagleTrainerWithAccLog = Trainer
    training.train()


def export(args):
    model = args.model.resolve(strict=True)
    repo = args.modelopt.resolve(strict=True)
    require(not args.checkpoint.is_symlink(), "Select the actual checkpoint directory")
    ckpt = args.checkpoint.resolve(strict=True)
    require(not args.export.is_symlink(), "Refusing export to symlink")
    root = args.export.resolve()
    manifest = manifest_path(root)
    require(not root.exists() and not manifest.exists() and not manifest.is_symlink(), "Export or manifest exists")
    require(not root.is_relative_to(model) and not root.is_relative_to(ckpt), "Keep export outside inputs")
    pf.target(model, args.variant)
    record = ckpt.parent / "run.json"
    require(record.exists() or args.native, "No run.json; use --native only for a trusted ModelOpt checkpoint")
    run = read_json(record) if record.exists() else None
    step = checkpoint(ckpt, args.variant, run)
    revision = pf.source(repo)
    fingerprint = pf.target_hash(model, args.variant)
    if run:
        require(run["versions"]["modelopt_revision"] == revision, "Use the ModelOpt revision from training")
        require(run["target_sha256"] == fingerprint, "Wrong frozen target for this checkpoint")
    else:
        print("Native checkpoint: checking architecture only; independently confirm frozen target identity")
    command = [
        sys.executable,
        str(repo / pf.SPEC / "scripts/export_hf_checkpoint.py"),
        "--model_path",
        str(ckpt),
        "--export_path",
        str(root),
    ]
    if args.trust_remote_code:
        command.append("--trust_remote_code")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
    root.mkdir(parents=True)
    subprocess.run(command, cwd=repo, env=env, check=True)
    with safe_open(str(root / "model.safetensors"), framework="pt") as weights:
        check_draft_weights(ckpt, weights.keys(), weights.get_tensor)
    verify(root, args.variant, model, create=True, run=run, step=step, fingerprint=fingerprint)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Single-node torchrun with automatic preflight")
    pf.train_arguments(train)
    train.add_argument("--steps", type=int, help="Total scheduler horizon (smoke 2; full 4000)")
    train.add_argument("--save-every", type=int, help="Regular checkpoint interval")
    train.add_argument("--stop-after", type=int, help="Save and stop at this absolute update, keeping --steps")
    train.add_argument("--resume", action="store_true", help="Restore latest checkpoint in the same run")
    train.set_defaults(func=launch)
    convert = commands.add_parser("export", help="Export and verify a completed ModelOpt HF checkpoint")
    pf.arguments(convert)
    convert.add_argument("--checkpoint", required=True, type=Path)
    convert.add_argument("--export", required=True, type=Path)
    convert.add_argument("--native", action="store_true", help="Allow a ModelOpt run without wrapper metadata")
    convert.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker()
    else:
        cli()
