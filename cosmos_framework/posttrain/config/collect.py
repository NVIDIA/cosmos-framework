# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Configuration for ``entrypoints/collect.py``: one YAML file per collection campaign.

Every worker of a campaign loads the same file. The ``plan`` section determines unit ids, and
:meth:`CollectConfig.content_sha` covers every other setting that changes what an episode
contains, so two workers that disagree on either refuse to share a root (``DirLeaseSource`` plan
check).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmos_framework.posttrain.campaign.plan import plan_units
from cosmos_framework.posttrain.embodied.sink import path_component
from cosmos_framework.posttrain.embodied.sinks.package import FILED
from cosmos_framework.posttrain.embodied.unit import WorkUnit


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GatewayCfg(_Strict):
    """``SimGatewayBody`` transport settings; see ``docs/howto/sim-integration.md`` §4.2.

    ``attach=False`` spawns ``sim_server`` with ``python`` on ``gpu``. ``attach=True`` uses a
    simulator that is already running: with ``rendezvous="connect"`` it owns ``socket``.
    """

    attach: bool = False
    rendezvous: Literal["listen", "connect"] = "listen"
    socket: str | None = None
    python: str | None = None
    gpu: str | None = None
    ld_library_path: str | None = None
    ipc_dir: str | None = None
    start_timeout_s: float = Field(default=600.0, gt=0)
    restart_budget: int = Field(default=0, ge=0)

    def body_kwargs(self) -> dict[str, Any]:
        return {
            "attach": self.attach,
            "rendezvous": self.rendezvous,
            "sim_socket_path": self.socket,
            "sim_python": self.python,
            "sim_gpu": self.gpu,
            "sim_ld_library_path": self.ld_library_path,
            "sim_ipc_dir": self.ipc_dir,
            "start_timeout_s": self.start_timeout_s,
            "restart_budget": self.restart_budget,
        }


class SimCfg(_Strict):
    name: str
    embodiment: str
    options: dict[str, Any] = Field(default_factory=dict)
    #: Modules the simulator's process imports before building, to register a backend.
    preload: list[str] = Field(default_factory=list)
    render_every: int = Field(default=1, ge=1)
    transport: Literal["inproc", "gateway"] = "inproc"
    gateway: GatewayCfg | None = None

    @model_validator(mode="after")
    def _gateway_settings_match_transport(self) -> SimCfg:
        if (self.transport == "gateway") != (self.gateway is not None):
            raise ValueError("sim.gateway is required with transport 'gateway' and only valid with it")
        return self


class RolloutCfg(_Strict):
    """A registered :class:`~embodied.rollout.Rollout`, built in this process with ``options``."""

    name: str
    options: dict[str, Any] = Field(default_factory=dict)


class PlanCfg(_Strict):
    """Arguments of :func:`campaign.plan.plan_units`. Changing any of them changes unit ids."""

    suite: str
    tasks: list[str] = Field(min_length=1)
    instances: list[int] | dict[str, list[int]]
    seed: int = 0
    max_steps: int | dict[str, int]
    num_envs: int | dict[str, int] = 1
    episodes_per_scene: int = Field(default=1, ge=1)
    seconds_per_step: float = Field(default=0.06, gt=0)
    scene_build_minutes: float = Field(default=1.5, ge=0)
    scenario: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _per_task_maps_cover_every_task(self) -> PlanCfg:
        for task in self.tasks:
            path_component(task, "plan.tasks entry")
            if task == FILED:
                raise ValueError(f"plan.tasks entry {task!r} is the folder reconcile files packages into")
        for name, value in (("instances", self.instances), ("max_steps", self.max_steps), ("num_envs", self.num_envs)):
            if isinstance(value, dict) and (missing := sorted(set(self.tasks) - set(value))):
                raise ValueError(f"plan.{name} has no entry for tasks {missing}")
        return self


class LeaseCfg(_Strict):
    lease_seconds: float = Field(default=1800.0, gt=0)
    max_generations: int = Field(default=8, ge=1)
    self_retry_seconds: float = Field(default=60.0, ge=0)


class RunCfg(_Strict):
    """Stop conditions of ``CollectorBody.run_from_source``."""

    wall_s: float = Field(default=0.0, ge=0)
    unit_deadline_s: float | None = Field(default=None, gt=0)
    drain_s: float = Field(default=0.0, ge=0)
    max_consecutive_errors: int = Field(default=3, ge=1)


class StoreCfg(_Strict):
    """An S3-compatible campaign store (``roles/env/campaign_store.py``).

    With it, claims and packages live in the store and workers share no filesystem. ``credentials``
    is a path the simulator's process can read; it defaults to ``utils/object_store``'s.
    """

    uri: str = Field(pattern=r"^s3://[^/]+")
    credentials: str | None = None


class PackageCfg(_Strict):
    """``PackageSink`` options. ``provenance`` is merged into every ``episode.json``."""

    fps: int = Field(default=30, ge=1)
    video_crf: int = Field(default=30, ge=0)
    video_g: int = Field(default=8, ge=1)
    encode_threads: int = Field(default=2, ge=1)
    provenance: dict[str, Any] = Field(default_factory=dict)


class CollectConfig(_Strict):
    #: The campaign root every worker shares (packages under ``<task>/``, claims under ``_work/``),
    #: or this worker's local scratch when ``store`` is set.
    root: str
    sim: SimCfg
    rollout: RolloutCfg
    plan: PlanCfg
    lease: LeaseCfg = Field(default_factory=LeaseCfg)
    run: RunCfg = Field(default_factory=RunCfg)
    package: PackageCfg = Field(default_factory=PackageCfg)
    store: StoreCfg | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> CollectConfig:
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))

    def units(self) -> list[WorkUnit]:
        return plan_units(**self.plan.model_dump())

    def content_sha(self) -> str:
        """Digest of every setting that changes what an episode contains.

        Worker-local settings are left out: the root, the simulator's transport and preloads,
        lease and run limits, and encoder threads.
        """
        content = self.model_dump(
            include={
                "sim": {"name", "embodiment", "options", "render_every"},
                "rollout": True,
                "plan": True,
                "package": {"fps", "video_crf", "video_g", "provenance"},
            }
        )
        return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()

    def max_lanes(self) -> int:
        """The widest lockstep batch the plan asks of the simulator, over the planned tasks only."""
        lanes = self.plan.num_envs
        return max(lanes[task] for task in self.plan.tasks) if isinstance(lanes, dict) else lanes

    def sink_options(self) -> dict[str, Any]:
        options = self.package.model_dump(exclude={"provenance"})
        return {"root": self.root, **options, "static_meta": dict(self.package.provenance)}

    def source_options(self) -> dict[str, Any]:
        options = {**self.lease.model_dump(), "config_sha": self.content_sha()}
        return options if self.store is not None else {"root": self.root, **options}
