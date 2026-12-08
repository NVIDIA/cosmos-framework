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

"""Generate latents with a trained proxy DiT (EMA) for the test windows of a latent cache.

    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.radar.dit_proxy.sample \
        --cache <cache dir> --checkpoint <run>/ema_5000.pt --out <new dir>

Outputs (float16, normalised latents, same space as the cache):
* ``windows/<i>.npy``  ``[S, C, K, H, W]``: S samples of the K = window - prefix generated scans of test
  window ``i`` (clean-prefix conditioned on the real first ``prefix`` scans);
* ``uncond/<j>.npy``   ``[C, window, H, W]``: unconditional windows (prefix 0);
* ``index.json``: windows (clip, record_index, start), sampler settings and the checkpoint sha256.
Noise is seeded per (window, sample) so results do not depend on the number of ranks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.data import (
    eval_windows,
    load_manifest,
    load_window,
)
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.flow import (
    alternate_mask,
    euler_sample,
    masked_euler_sample,
)
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.model import TinyDiTConfig, TinyRadarDiT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--prefix", type=int, default=4)
    parser.add_argument("--per-clip", type=int, default=4)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--uncond", type=int, default=64)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--task",
        choices=("forward", "infill", "mapgen"),
        default="forward",
        help="infill [v2]: even-index scans given, the odd-index scans generated; windows/<i>.npy then holds the K = window // 2 "
        "generated (odd-index) scans in order and index.json lists them as generated_frames",
    )
    return parser.parse_args(argv)


def load_model(checkpoint: Path, device: torch.device) -> tuple[TinyRadarDiT, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = TinyRadarDiT(TinyDiTConfig(**state["model_config"]))
    model.load_state_dict(state["ema"], strict=True)
    return model.to(device).eval(), state


def seeded_noise_generator(*parts: object) -> torch.Generator:
    return torch.Generator().manual_seed(zlib.crc32("|".join(map(str, parts)).encode()))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "windows").mkdir()
        (args.out / "uncond").mkdir()
    if distributed:
        dist.barrier()
    manifest = load_manifest(args.cache)
    model, state = load_model(args.checkpoint, device)
    channels, height, width = manifest["latent_shape"]
    if list(state["latent_shape"]) != [channels, height, width]:
        raise ValueError(f"checkpoint latent {state['latent_shape']} != cache latent {manifest['latent_shape']}")
    windows = eval_windows(manifest, args.window, args.per_clip)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
    known = (
        alternate_mask(args.window)
        if args.task == "infill"
        else torch.zeros(args.window, dtype=torch.bool)
        if args.task == "mapgen"
        else torch.arange(args.window) < args.prefix
    )
    generated = torch.nonzero(~known).flatten().tolist()
    for i, w in enumerate(windows):
        if i % world != rank:
            continue
        clean = load_window(args.cache, manifest, w["record_index"], w["start"], args.window)[None].to(device)
        if (
            args.task == "mapgen"
        ):  # [proxy-map] every scan generated from the clean map control (the radar window is never read)
            control = load_window(args.cache, manifest, w["record_index"], w["start"], args.window, control="map")[
                None
            ].to(device)
            net = lambda xt, tf, c=control: model(xt, tf, c)  # noqa: E731
            clean = torch.zeros_like(clean)
        samples = []
        for s in range(args.samples):
            generator = seeded_noise_generator(args.seed, w["clip"], w["start"], s)
            with autocast:
                if args.task == "mapgen":
                    x = masked_euler_sample(net, clean, known, args.steps, args.shift, generator)
                elif args.task == "infill":
                    x = masked_euler_sample(model, clean, known, args.steps, args.shift, generator)
                else:
                    x = euler_sample(model, clean, args.prefix, args.steps, args.shift, generator)
            samples.append(x[0][:, generated].float().cpu().numpy().astype(np.float16))
        np.save(args.out / "windows" / f"{i}.npy", np.stack(samples))
    zeros = torch.zeros((1, channels, args.window, height, width), device=device)
    # A mapgen model always takes a control: its unconditional draws use the zeroed (dropped) control it was
    # trained with (--control-drop).
    uncond_net = (
        (lambda xt, tf: model(xt, tf, torch.zeros_like(zeros[:, : model.config.cond_channels])))
        if args.task == "mapgen"
        else model
    )
    for j in range(args.uncond):
        if j % world != rank:
            continue
        with autocast:
            x = euler_sample(
                uncond_net, zeros, 0, args.steps, args.shift, seeded_noise_generator(args.seed, "uncond", j)
            )
        np.save(args.out / "uncond" / f"{j}.npy", x[0].float().cpu().numpy().astype(np.float16))
    if distributed:
        dist.barrier()
    if rank == 0:
        index = {
            "windows": windows,
            "window": args.window,
            "prefix": args.prefix,
            "task": args.task,
            "generated_frames": generated,
            "samples": args.samples,
            "uncond": args.uncond,
            "steps": args.steps,
            "shift": args.shift,
            "seed": args.seed,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "checkpoint_step": state.get("step"),
            "cache": str(args.cache),
            "latent_shape": manifest["latent_shape"],
        }
        (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
