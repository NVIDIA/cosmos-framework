# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train the DiT-ability proxy on one candidate's cached latents (single process or torchrun DDP).

    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.radar.dit_proxy.train \
        --cache <cache dir> --out <new run dir> --seed 0

Writes ``config.json`` (arguments, model size, cache manifest sha256, code commit), ``train-log.jsonl``,
``val-<step>.json`` (EMA flow loss on the test windows at fixed t) and ``ema_<step>.pt`` at every
evaluation step; ``last.pt`` (model, EMA, optimiser, step, every rank's noise-generator state) supports
``--resume`` after preemption: the resumed run continues the same data order (epoch and batch offset) and the
same noise / mask draws as an uninterrupted one, and refuses a checkpoint written under other run settings
(every argument except the operational ones in ``RESUME_MAY_CHANGE``, the world size and the cache manifest's sha256).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.data import (
    LatentWindowDataset,
    eval_windows,
    load_manifest,
    load_window,
)
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.flow import (
    alternate_mask,
    flow_loss,
    masked_flow_loss,
    sample_train_time,
)
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.model import (
    TinyDiTConfig,
    TinyRadarDiT,
    count_parameters,
)

VAL_TIMES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# Arguments a resumed run may change: paths, I/O and logging, and --steps / --eval-every (extending a run).
# The cache is identified by its manifest's sha256 instead of its path.
RESUME_MAY_CHANGE = frozenset(
    {"cache", "out", "resume", "steps", "eval_every", "log_every", "num_workers", "in_memory", "no_compile"}
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="continue from <out>/last.pt (or start fresh in <out> when it has none)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--global-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--prefix", type=int, default=4)
    parser.add_argument("--uncond-prob", type=float, default=0.1)
    parser.add_argument(
        "--task",
        choices=("forward", "infill", "mapgen"),
        default="forward",
        help="forward: clean prefix -> next scans (v1). infill [v2]: the even-index scans of the window are given, the odd ones "
        "generated (bidirectional interpolation); training also draws random known masks (--random-mask-prob)",
    )
    parser.add_argument(
        "--random-mask-prob", type=float, default=0.2, help="[infill] share of samples with a Bernoulli(0.5) mask"
    )
    parser.add_argument(
        "--control-drop",
        type=float,
        default=0.1,
        help="[mapgen, proxy-map] share of samples whose map control is zeroed. mapgen generates EVERY scan of the window (no radar "
        "prefix) from the clean per-scan HD-map latents (<cache>/map/, same tokenizer), concatenated on channels at the patch embed",
    )
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--patch", type=int, default=2)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--eval-windows-per-clip", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--in-memory", action="store_true", help="read the train split into RAM (default: mmap)")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.prefix < args.window:
        raise ValueError("--prefix must be in [0, window)")
    if args.task == "infill" and (args.window < 3 or args.window % 2 == 0):
        raise ValueError("--task infill needs an odd --window >= 3 (every generated scan between two given ones)")
    if not 0 <= args.uncond_prob + args.random_mask_prob <= 1:
        raise ValueError("--uncond-prob + --random-mask-prob must be in [0, 1]")
    if args.eval_every <= 0 or args.steps % args.eval_every:
        raise ValueError("--steps must be a multiple of --eval-every")
    return args


def learning_rate(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_commit() -> str | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        marker = parent / ".kpi_repo_commit"
        if marker.is_file():
            return marker.read_text().strip()
    try:
        return subprocess.check_output(["git", "-C", str(here.parent), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def infill_masks(b: int, frames: int, args: argparse.Namespace, generator: torch.Generator) -> torch.Tensor:
    """[v2] ``[B, T]`` known masks: unconditional (none known) with --uncond-prob, Bernoulli(0.5) with --random-mask-prob (at least
    one known and one generated frame), else the evaluation task (even indices known, odd generated)."""
    r = torch.rand(b, generator=generator)
    known = alternate_mask(frames)[None].repeat(b, 1)
    rand = torch.rand(b, frames, generator=generator) < 0.5
    rand[~rand.any(1), 0] = True  # at least one known
    rand[rand.all(1), -1] = False  # at least one generated (frames >= 3)
    pick = (r >= args.uncond_prob) & (r < args.uncond_prob + args.random_mask_prob)
    known[pick] = rand[pick]
    known[r < args.uncond_prob] = False
    return known


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.lerp_(p.detach().float(), 1 - decay)


@torch.no_grad()
def validate(model: torch.nn.Module, cache: Path, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    """EMA flow loss on the test windows at fixed t (fixed noise per window), prefix = ``args.prefix``."""
    manifest = load_manifest(cache)
    windows = eval_windows(manifest, args.window, args.eval_windows_per_clip)
    losses = {t: [] for t in VAL_TIMES}
    model.eval()
    for i, w in enumerate(windows):
        x = load_window(cache, manifest, w["record_index"], w["start"], args.window)[None].to(device)
        generator = torch.Generator().manual_seed(1_000_003 * i + 17)
        noise = torch.randn(x.shape, generator=generator).to(device)
        prefix = torch.tensor([args.prefix], device=device)
        known = alternate_mask(args.window)[None].to(device)
        if args.task == "mapgen":
            control = load_window(cache, manifest, w["record_index"], w["start"], args.window, control="map")[None].to(
                device
            )
            known = torch.zeros((1, args.window), dtype=torch.bool, device=device)
            net = lambda xt, tf: model(xt, tf, control)  # noqa: E731
        for t in VAL_TIMES:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.task == "mapgen":
                    loss = masked_flow_loss(net, x, known, torch.tensor([t], device=device), noise)
                elif args.task == "infill":
                    loss = masked_flow_loss(model, x, known, torch.tensor([t], device=device), noise)
                else:
                    loss = flow_loss(model, x, prefix, torch.tensor([t], device=device), noise)
            losses[t].append(float(loss))
    return {
        "windows": len(windows),
        "loss_by_t": {f"{t:g}": sum(v) / len(v) for t, v in losses.items()},
        "loss_mean": sum(sum(v) / len(v) for v in losses.values()) / len(VAL_TIMES),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    distributed = "RANK" in os.environ
    if distributed:
        # NCCL needs a GPU; without one (CPU jobs, CI) the process group uses gloo.
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.global_batch % world:
        raise ValueError(f"--global-batch {args.global_batch} is not divisible by world size {world}")
    out: Path = args.out
    if rank == 0:
        if out.exists() and not args.resume:
            raise FileExistsError(f"{out} exists; pass --resume to continue it")
        out.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    torch.manual_seed(args.seed)
    mapgen = args.task == "mapgen"
    dataset = LatentWindowDataset(
        args.cache, "train", args.window, in_memory=args.in_memory, control="map" if mapgen else None
    )
    channels, height, width = dataset.manifest["latent_shape"]
    config = TinyDiTConfig(
        latent_channels=channels,
        patch=args.patch,
        width=args.width,
        depth=args.depth,
        heads=args.heads,
        cond_channels=channels if mapgen else 0,
    )
    model = TinyRadarDiT(config).to(device)
    ema = copy.deepcopy(model).float().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    step = 0
    cache_sha256 = sha256_file(args.cache / "manifest.json")
    resume_contract = {
        "world_size": world,
        "settings": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in sorted(vars(args).items())
            if k not in RESUME_MAY_CHANGE
        },  # fmt: skip
        "cache_manifest_sha256": cache_sha256,
        "train_windows": len(dataset),
    }
    rng_state: torch.Tensor | None = None
    if args.resume and (out / "last.pt").is_file():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if state.get("resume_contract") != resume_contract:
            raise ValueError(
                f"{out / 'last.pt'} was written under {state.get('resume_contract')}; this run is {resume_contract}. "
                "Resume with the same settings (world size, every training argument, the same latent cache)."
            )
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        rng_state = state["rng"][rank]
    if rank == 0 and step == 0:
        record = {
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "model": config.to_dict(),
            "parameters": count_parameters(model),
            "world_size": world,
            "latent_shape": [channels, height, width],
            "tokens_per_sample": args.window * (height // args.patch) * (width // args.patch),
            "train_windows": len(dataset),
            "train_clips": len(dataset.records),
            "cache_manifest_sha256": cache_sha256,
            "code_commit": code_commit(),
            "candidate": dataset.manifest.get("candidate"),
        }
        (out / "config.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    train_model = (
        DistributedDataParallel(model, device_ids=[local] if device.type == "cuda" else None) if distributed else model
    )
    forward = train_model if args.no_compile or device.type != "cuda" else torch.compile(train_model)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(
        dataset,
        batch_size=args.global_batch // world,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    batches_per_epoch = len(loader)
    if batches_per_epoch == 0:
        raise ValueError(
            f"{len(dataset)} train windows make no full batch of --global-batch {args.global_batch} on {world} "
            "rank(s) (incomplete batches are dropped): lower --global-batch or use more data"
        )
    generator = torch.Generator().manual_seed(args.seed * 1000 + rank)
    if rng_state is not None:
        generator.set_state(rng_state)
    # The data position of `step`: whole epochs done, then batches already used in the current one.
    epoch, skip_batches = divmod(step, batches_per_epoch)
    log = (out / "train-log.jsonl").open("a") if rank == 0 else None
    tick = time.perf_counter()
    while step < args.steps:
        sampler.set_epoch(epoch)
        epoch_loader = loader
        if skip_batches:
            # Resumed mid-epoch: the rest of this epoch's (seeded) order, without loading the used batches.
            epoch_loader = DataLoader(
                dataset,
                batch_size=args.global_batch // world,
                sampler=list(sampler)[skip_batches * (args.global_batch // world) :],
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                drop_last=True,
            )
            skip_batches = 0
        for batch in epoch_loader:
            if step >= args.steps:
                break
            x, control = batch if mapgen else (batch, None)
            x = x.to(device, non_blocking=True)
            b = x.shape[0]
            t = sample_train_time(b, args.shift, generator).to(device)
            if mapgen:
                known = torch.zeros((b, x.shape[2]), dtype=torch.bool, device=device)
                keep = (torch.rand(b, generator=generator) >= args.control_drop).to(device)
                control = control.to(device, non_blocking=True) * keep[:, None, None, None, None].to(x.dtype)
            elif args.task == "infill":
                known = infill_masks(b, x.shape[2], args, generator).to(device)
            else:
                uncond = torch.rand(b, generator=generator) < args.uncond_prob
                prefix = torch.where(uncond, 0, args.prefix).to(device)
            noise = torch.randn(x.shape, generator=generator).to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, args)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if mapgen:
                    loss = masked_flow_loss(lambda xt, tf: forward(xt, tf, control), x, known, t, noise)
                elif args.task == "infill":
                    loss = masked_flow_loss(forward, x, known, t, noise)
                else:
                    loss = flow_loss(forward, x, prefix, t, noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite loss {float(loss)} / grad norm {float(grad_norm)} at step {step}")
            optimizer.step()
            update_ema(ema, model, args.ema)
            step += 1
            if log is not None and (step % args.log_every == 0 or step == 1):
                torch.cuda.synchronize() if device.type == "cuda" else None
                now = time.perf_counter()
                row = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "grad_norm": float(grad_norm),
                    "lr": learning_rate(step - 1, args),
                    "sec_per_step": (now - tick) / (args.log_every if step > 1 else 1),
                    "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
                tick = now
            if step % args.eval_every == 0:
                rng_states = [generator.get_state()]
                if distributed:
                    rng_states = [None] * world
                    dist.all_gather_object(rng_states, generator.get_state())
                if rank == 0:
                    torch.save(
                        {
                            "ema": ema.state_dict(),
                            "model_config": config.to_dict(),
                            "step": step,
                            "latent_shape": [channels, height, width],
                        },
                        out / f"ema_{step}.pt",
                    )
                    result = validate(ema, args.cache, args, device) | {"step": step}
                    (out / f"val-{step}.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(json.dumps(result), flush=True)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "ema": ema.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "rng": rng_states,
                            "resume_contract": resume_contract,
                        },
                        out / "last.pt.tmp",
                    )
                    os.replace(out / "last.pt.tmp", out / "last.pt")
                if distributed:
                    dist.barrier()
        epoch += 1
    if rank == 0:
        (out / "DONE").write_text(f"{step}\n")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
