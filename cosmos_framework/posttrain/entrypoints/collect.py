# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Collect episode packages into a campaign root.

    python -m cosmos_framework.posttrain.entrypoints.collect --config collect.yaml

One process is one worker: it builds the rollout in-process, the simulator in-process or behind
the gateway (``sim.transport``), plans the campaign from the config, and claims, runs and retires
units until none is left. More workers started with the same config share the campaign: through
the ``root`` directory (``dirlease`` + ``package``), or through an object store when ``store`` is
set (``objlease`` + ``objindex``, with ``root`` as local scratch).
"""

from __future__ import annotations

import argparse
import importlib
import json
from typing import Any, Sequence

from cosmos_framework.posttrain.campaign.plan import describe_plan
from cosmos_framework.posttrain.config.collect import CollectConfig
from cosmos_framework.posttrain.embodied.registry import build_rollout


def build_body(cfg: CollectConfig) -> Any:
    """The sim role: ``CollectorBody`` in this process, or ``SimGatewayBody`` to a simulator process."""
    kwargs = {
        "sim": cfg.sim.name,
        "sink": "package" if cfg.store is None else "objindex",
        "embodiment": cfg.sim.embodiment,
        "sim_options": dict(cfg.sim.options),
        "sink_options": cfg.sink_options(),
        "render_every": cfg.sim.render_every,
        "store": None if cfg.store is None else cfg.store.model_dump(exclude_none=True),
    }
    if cfg.sim.gateway is not None:
        from cosmos_framework.posttrain.roles.env.sim_gateway import SimGatewayBody

        # The simulator's process imports the backend; this one must not.
        return SimGatewayBody(
            **kwargs, preload=cfg.sim.preload, obs_lanes=cfg.max_lanes(), **cfg.sim.gateway.body_kwargs()
        )

    from cosmos_framework.posttrain.roles.env.collector import CollectorBody

    for module in cfg.sim.preload:
        importlib.import_module(module)
    return CollectorBody(**kwargs)


def run(cfg: CollectConfig) -> dict[str, Any]:
    """Run one worker to completion and return ``run_from_source``'s report."""
    units = cfg.units()
    print(f"[collect] root={cfg.root} {describe_plan(units, workers=1)}", flush=True)
    # The body first: in-process, building it imports the backend that registers the embodiment.
    body = build_body(cfg)
    try:
        ceiling = int(body.probe()["capabilities"]["max_lanes"])
        if cfg.max_lanes() > ceiling:
            raise ValueError(
                f"plan.num_envs asks for {cfg.max_lanes()} lanes but simulator {cfg.sim.name!r} declares "
                f"max_lanes={ceiling}"
            )
        return body.run_from_source(
            units,
            policy=build_rollout(cfg.rollout.name, **cfg.rollout.options),
            source="dirlease" if cfg.store is None else "objlease",
            source_options=cfg.source_options(),
            **cfg.run.model_dump(),
        )
    finally:
        body.close()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="collection config YAML")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args(argv)

    cfg = CollectConfig.from_yaml(args.config)
    if args.dry_run:
        units = cfg.units()
        print(describe_plan(units, workers=1))
        for unit in units:
            print(f"{unit.unit_id}  {unit.scenario['task']}  {[e.instance for e in unit.episodes]}")
        return 0

    report = run(cfg)
    summary = {k: v for k, v in report.items() if k != "results"}
    print(f"[collect] {json.dumps(summary, sort_keys=True, default=str)}", flush=True)
    return 1 if report["stopped"] == "errors" else 0


if __name__ == "__main__":
    raise SystemExit(main())
