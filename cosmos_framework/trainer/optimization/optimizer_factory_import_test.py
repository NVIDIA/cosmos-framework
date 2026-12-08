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
"""Import boundary of the shared optimizer modules (RF-024T decision D-P1-3).

The Imaginaire FusedAdam lives whole in ``trainer/optimization/tokenizer/fused_adam.py``, so the
shared optimizer factory and the ``cosmos_framework.trainer.optimization`` package import without
Transformer Engine; only the two FusedAdam modules need it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SHADOW_ROOT = Path(__file__).resolve().parents[3]
_TRANSFORMER_ENGINE_MODULES = ("transformer_engine", "transformer_engine_torch")


def _import_with_transformer_engine_blocked(module: str) -> dict[str, object]:
    """Import ``module`` in a fresh interpreter in which every Transformer Engine import fails."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(_SHADOW_ROOT), env.get("PYTHONPATH"))))
    code = (
        "import importlib, json, sys\n"
        f"for name in {_TRANSFORMER_ENGINE_MODULES!r}:\n"
        "    sys.modules[name] = None\n"
        "try:\n"
        f"    importlib.import_module({module!r})\n"
        "except ImportError as error:\n"
        "    print(json.dumps({'imported': False, 'error': repr(error)}))\n"
        "else:\n"
        "    print(json.dumps({'imported': True, 'error': None}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=_SHADOW_ROOT, env=env
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "module",
    (
        "cosmos_framework.trainer.optimization",
        "cosmos_framework.trainer.optimization.optimizer_factory",
    ),
)
def test_shared_optimizer_modules_import_without_transformer_engine(module: str) -> None:
    assert _import_with_transformer_engine_blocked(module) == {"imported": True, "error": None}


def test_imaginaire_fused_adam_module_still_requires_transformer_engine() -> None:
    observed = _import_with_transformer_engine_blocked(
        "cosmos_framework.trainer.optimization.tokenizer.fused_adam"
    )
    assert observed["imported"] is False
    assert "transformer_engine" in str(observed["error"])
