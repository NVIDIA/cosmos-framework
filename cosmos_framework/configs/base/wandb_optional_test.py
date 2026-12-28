# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify inference runtime modules and training config registration work when wandb is absent."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_PROBE_SCRIPT = """
import importlib
import importlib.abc
import os
import sys


class _BlockWandb(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "wandb" or fullname.startswith("wandb."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name="wandb")
        return None


sys.meta_path.insert(0, _BlockWandb())
sys.modules["wandb"] = None

mode = sys.argv[1]
pkg = sys.argv[2]

if mode == "inference":
    for rel in (
        "inference.config.loader",
        "runtime.profiling.allocator_stats",
        "runtime.profiling.straggler",
        "runtime.logging.wandb",
        "runtime.launch.process",
    ):
        importlib.import_module(f"{pkg}.{rel}")
elif mode == "config":
    cfg_mod = importlib.import_module(f"{pkg}.configs.base.config")
    cfg = cfg_mod.make_config(f"{pkg}.configs.base.defaults.callbacks")
    assert cfg.job.project == "cosmos3_vfm"
else:
    raise ValueError(mode)
"""


def _package_prefix() -> str:
    return __name__.rsplit(".configs.base.", 1)[0]


def test_inference_runtime_imports_without_wandb() -> None:
    env = {**os.environ, "COSMOS_TRAINING": "0"}
    res = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, "inference", _package_prefix()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_register_config_groups_and_make_config_without_wandb() -> None:
    env = {**os.environ, "COSMOS_TRAINING": "1"}
    res = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, "config", _package_prefix()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
