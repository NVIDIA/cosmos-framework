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

"""Exercise export in the actual original configuration environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.inference.config.document import project_inference_config_document
from cosmos_framework.inference.config.loader import load_inference_config

pytestmark = pytest.mark.CPU

_EXPORTER = Path(__file__).with_name("legacy_inference_config.py")


@pytest.mark.L0
def test_cli_help_does_not_require_the_original_environment(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-S", str(_EXPORTER), "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--legacy-root" in result.stdout


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.timeout(300)  # a fresh process imports the framework's config store (torch, hydra)
@pytest.mark.skipif(not TRAINING, reason="composing a training config store requires COSMOS_TRAINING=1")
def test_cli_exports_the_loader_composition(tmp_path: Path) -> None:
    """The exported document is the inference loader's own composition, written with sorted keys."""
    repository = Path(__file__).resolve().parents[3]
    fixture = "cosmos_framework/inference/config/tests/fixtures/demo_module_config.py"
    output = tmp_path / "inference.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_EXPORTER),
            "--legacy-root",
            str(repository),
            "--config-file",
            fixture,
            "--experiment",
            "demo",
            "--override=job.width=7",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "COSMOS_TRAINING": "1",
            "PYTHONPATH": os.pathsep.join([str(repository), *filter(None, [os.environ.get("PYTHONPATH")])]),
        },
        text=True,
        capture_output=True,
        timeout=280,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    document = json.loads(output.read_text())
    assert document["_metadata"] == {"source": fixture, "experiment": "demo", "overrides": ["job.width=7"]}
    assert project_inference_config_document(document) == load_inference_config(
        fixture, "demo", overrides=["job.width=7"]
    )
