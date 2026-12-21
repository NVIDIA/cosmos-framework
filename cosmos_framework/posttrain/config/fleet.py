# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Configuration for a campaign's fleet (``entrypoints/campaign.py fleet``): one YAML on the control host.

It names the workers' ``collect`` YAML rather than embedding it, because every worker loads that
file as is. Everything here is the control host's: paths are host paths, and site wiring -- the
image, the NFS root, the code repo -- falls back to the launcher's ``EVAL_*`` environment. A store
campaign's workers need no NFS root.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cosmos_framework.posttrain.campaign.startup_failure import INTEGRITY_MARKERS, SHARED_MARKERS


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LeptonCfg(_Strict):
    """``utils/launch_multinode_lepton.build_collect_argv`` placement settings."""

    image: str | None = None
    nfs_root: str | None = None
    code_repo: str | None = None
    reservation: str | None = None
    queue_priority: str | None = "high-9"
    can_preempt: bool = False
    max_failure_retry: int = Field(default=0, ge=0)
    shared_memory_mb: int = Field(default=32768, ge=64)


class FleetConfig(_Strict):
    #: Job-name prefix: workers are ``<name>-w000-a00``. Two fleets never share one.
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,26}[a-z0-9]$")
    #: The workers' ``CollectConfig`` YAML, relative to this file.
    collect: str
    #: Commit the workers run, or a ref resolved to one when the fleet starts.
    code_ref: str
    #: The admission ledger (``campaign/admission.py``), on the control host.
    ledger: str
    max_jobs: int = Field(ge=1)
    max_attempts: int = Field(default=6, ge=1)
    #: Creates per poll; platforms throttle bursts.
    batch: int = Field(default=32, ge=1)
    poll_s: float = Field(default=120.0, gt=0)
    never_created_s: float = Field(default=600.0, ge=0)
    shared_failure_jobs: int = Field(default=2, ge=1)
    max_create_errors: int = Field(default=8, ge=1)
    integrity_markers: list[str] = Field(default_factory=lambda: list(INTEGRITY_MARKERS))
    shared_markers: list[str] = Field(default_factory=lambda: list(SHARED_MARKERS))
    #: This host's path to a directory campaign's root, when it differs from the workers'.
    campaign_root: str | None = None
    #: This host's credential for a store campaign, when it differs from the workers'.
    store_credentials: str | None = None
    #: An isaac-card-probe registry; nodes holding a listed card are not used (``campaign/nodes.py``).
    badcards: str | None = None
    lepton: LeptonCfg = Field(default_factory=LeptonCfg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> FleetConfig:
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))
