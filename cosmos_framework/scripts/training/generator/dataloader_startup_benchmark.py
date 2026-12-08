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

"""Measure training-dataloader start-up for an experiment without building the model.

Every rank loads the experiment config, initializes the default process group
with ``parallelism.context.init`` (without the rest of ``train.py``'s runtime
setup, such as model-parallel state), instantiates ``dataloader_train``, applies
``--start-iteration`` (timed separately as ``resume_setup_s``), then times
``iter(dataloader_train)`` -- which runs row-index preparation, rank stagger,
worker spawn, prewarm and barriers -- and the first ``--num-batches`` fetches.
Rank 0 gathers every rank's timings and writes one JSON summary.

Launch one process per GPU, either with ``torchrun`` or directly under
``srun``; in the latter case the rendezvous variables are derived from the
Slurm task environment::

    srun ... python -m cosmos_framework.scripts.training.generator.dataloader_startup_benchmark \
        --config=cosmos_framework/configs/base/config.py \
        --experiment-module=<module> --output-json=<path> -- experiment=<name> [overrides...]

Forkserver and spawn workers import this file as ``__mp_main__``, so all
training imports stay inside :func:`main`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time


def _expand_slurm_hosts(nodelist: str) -> list[str]:
    """Expand a compact Slurm node list such as ``a[01-03,07],b-T[1-2]`` into host names."""
    hosts: list[str] = []
    for token in re.findall(r"[^,\[]+(?:\[[^\]]*\][^,\[]*)*", nodelist):
        token = token.strip(",")
        match = re.fullmatch(r"([^\[]*)\[([^\]]*)\](.*)", token)
        if match is None:
            hosts.append(token)
            continue
        prefix, ranges, suffix = match.groups()
        for part in ranges.split(","):
            low, _, high = part.partition("-")
            if not high:
                hosts.extend(_expand_slurm_hosts(f"{prefix}{low}{suffix}"))
                continue
            for value in range(int(low), int(high) + 1):
                hosts.extend(_expand_slurm_hosts(f"{prefix}{value:0{len(low)}d}{suffix}"))
    return hosts


def _set_rendezvous_from_slurm(master_port: int) -> None:
    """Fill the env:// rendezvous variables from Slurm when not launched by torchrun."""
    if "RANK" in os.environ or "SLURM_PROCID" not in os.environ:
        return
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
    nodelist = os.environ.get("SLURM_STEP_NODELIST") or os.environ["SLURM_JOB_NODELIST"]
    os.environ.setdefault("MASTER_ADDR", _expand_slurm_hosts(nodelist)[0])
    os.environ.setdefault("MASTER_PORT", str(master_port))


def _summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the Python config root.")
    parser.add_argument("--experiment-module", default=None, help="Import only this experiment module.")
    parser.add_argument("--num-batches", type=int, default=3, help="Batches to fetch after start-up.")
    parser.add_argument(
        "--start-iteration",
        type=int,
        default=0,
        help="Value passed to dataloader_train.set_start_iteration before iterating; use a resume's fetch count.",
    )
    parser.add_argument("--output-json", required=True, help="Rank 0 writes the gathered timings here.")
    parser.add_argument("--label", default="", help="Free-form label stored in the summary.")
    parser.add_argument("--master-port", type=int, default=29512)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Config overrides, e.g. experiment=<name>.")
    args = parser.parse_args()
    if args.num_batches < 1:
        raise ValueError("--num-batches must be at least 1")
    # load_config requires the "--" separator in front of the Hydra overrides.
    opts = args.opts if args.opts[:1] == ["--"] else ["--", *args.opts]

    _set_rendezvous_from_slurm(args.master_port)

    import torch

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.datasets.generator.processor_cache import share_dataloader_tokenizer_configs
    from cosmos_framework.parallelism import context as distributed
    from cosmos_framework.runtime.logging import log

    process_start = time.time()
    config = load_config(args.config, opts, enable_one_logger=False, experiment_module=args.experiment_module)
    # Match train.py, which shares the dataloader text tokenizer before instantiation.
    share_dataloader_tokenizer_configs(config.dataloader_train)
    config_loaded = time.time()
    distributed.init()
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    distributed_ready = time.time()

    dataloader = instantiate(config.dataloader_train)
    constructed = time.time()
    # The trainer always sets the start position, including zero, before iterating.
    set_start_iteration = getattr(dataloader, "set_start_iteration", None)
    if callable(set_start_iteration):
        set_start_iteration(args.start_iteration)
    # Resume reconstruction is timed separately so it is not attributed to iterator start-up.
    resume_ready = time.time()

    iterator = iter(dataloader)
    started = time.time()
    batch_s: list[float] = []
    for _ in range(args.num_batches):
        fetch_start = time.time()
        next(iterator)
        batch_s.append(time.time() - fetch_start)
    finished = time.time()

    record = {
        "rank": rank,
        "host": os.uname().nodename,
        "config_s": config_loaded - process_start,
        "distributed_init_s": distributed_ready - config_loaded,
        "construct_s": constructed - distributed_ready,
        "resume_setup_s": resume_ready - constructed,
        "iter_s": started - resume_ready,
        "batch_s": batch_s,
        "iter_start_unix": resume_ready,
        "iter_end_unix": started,
        "end_unix": finished,
    }
    log.info(f"DATALOADER_STARTUP {json.dumps(record)}", rank0_only=False)

    records: list[dict | None] = [None] * world_size
    torch.distributed.all_gather_object(records, record)
    if rank == 0:
        gathered = [r for r in records if r is not None]
        first_start = min(r["iter_start_unix"] for r in gathered)
        summary = {
            "label": args.label,
            "world_size": world_size,
            "opts": opts,
            "start_iteration": args.start_iteration,
            # Wall clock from the first rank entering iter() until every rank returned from it.
            "startup_wall_s": max(r["iter_end_unix"] for r in gathered) - first_start,
            "startup_plus_batches_wall_s": max(r["end_unix"] for r in gathered) - first_start,
            "iter_s": _summarize([r["iter_s"] for r in gathered]),
            "first_batch_s": _summarize([r["batch_s"][0] for r in gathered]),
            "construct_s": _summarize([r["construct_s"] for r in gathered]),
            "resume_setup_s": _summarize([r["resume_setup_s"] for r in gathered]),
            "ranks": gathered,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as file:
            json.dump(summary, file, indent=2)
        log.info(
            f"DATALOADER_STARTUP_SUMMARY startup_wall_s={summary['startup_wall_s']:.1f} "
            f"iter_s={summary['iter_s']} first_batch_s={summary['first_batch_s']} -> {args.output_json}"
        )
    torch.distributed.barrier()
    close = getattr(dataloader, "close", None)
    if callable(close):
        close()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
