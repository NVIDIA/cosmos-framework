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

"""Import-boundary regressions for the LiDAR checkpoint receiver module.

The shared tokenizer checkpoint and construction modules stay free of LiDAR imports,
the LiDAR checkpoint helpers keep their source's postponed (string) annotations, and
the shared SD/Flux/Wan checkpoint helpers keep their eager annotations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SHADOW_ROOT = Path(__file__).resolve().parents[2]
_LIDAR_HELPERS = (
    "remap_checkpoint_state",
    "resolve_artifact_path",
    "load_artifact",
    "_artifact_suffix",
    "_resolve_published_artifact",
    "_load_safetensors_artifact",
    "parse_latent_stats",
    "parse_lidar_stats",
    "parse_lidar_checkpoint_stats",
    "resize_azimuth_embedding",
    "_differs_only_along_azimuth",
    "warm_start_network",
    "load_model_checkpoint",
)
_SHARED_HELPERS = (
    "load_stable_diffusion_vae",
    "print_load_warning",
    "load_flux_ae_checkpoint",
    "load_wan2pt1_checkpoint",
    "load_wan2pt2_checkpoint",
)


def _fresh(code: str) -> object:
    """Run ``code`` in a fresh interpreter that sees only the shadow package; return its JSON output."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SHADOW_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=_SHADOW_ROOT, env=env
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "module",
    (
        "cosmos_framework.checkpoint.tokenizer",
        "cosmos_framework.runtime.manifests.tokenizer",
    ),
)
def test_shared_tokenizer_modules_do_not_import_lidar(module: str) -> None:
    loaded = _fresh(
        "import json, sys\n"
        "before = set(sys.modules)\n"
        f"import {module}\n"
        "print(json.dumps(sorted(set(sys.modules) - before)))\n"
    )
    assert module in loaded
    assert not [name for name in loaded if "lidar" in name], loaded


def test_lidar_checkpoint_helpers_keep_postponed_annotations() -> None:
    observed = _fresh(
        "import json\n"
        "from cosmos_framework.checkpoint import tokenizer_lidar as module\n"
        f"names = {_LIDAR_HELPERS!r}\n"
        "print(json.dumps({'future': bool(module.annotations.compiler_flag & module.load_artifact.__code__.co_flags), "
        "'kinds': {name: sorted({type(value).__name__ for value in getattr(module, name).__annotations__.values()}) "
        "for name in names}}))\n"
    )
    assert observed["future"] is True
    assert observed["kinds"] == {name: ["str"] for name in _LIDAR_HELPERS}


def test_shared_checkpoint_helpers_keep_eager_annotations() -> None:
    observed = _fresh(
        "import json\n"
        "from cosmos_framework.checkpoint import tokenizer as module\n"
        f"names = {_SHARED_HELPERS!r}\n"
        "print(json.dumps({'future': hasattr(module, 'annotations'), "
        "'kinds': {name: sorted({type(value).__name__ for value in getattr(module, name).__annotations__.values()}) "
        "for name in names}}))\n"
    )
    assert observed["future"] is False
    assert sorted(observed["kinds"]) == sorted(_SHARED_HELPERS)
    for name, kinds in observed["kinds"].items():
        assert kinds and "str" not in kinds, (name, kinds)
