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
"""The student projection with the frozen roots refused: ``export_model`` and ``prepare_student_config`` name the base model by
its serialized legacy target without locating that path (the model classes are stand-ins; locating them imports the frozen tree).

A shared lane process has usually imported frozen modules already, so the check runs in a cold interpreter whose import
system refuses the frozen roots from its first statement (``bootstrap_code``)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.testing.import_boundary import FROZEN_ROOTS, bootstrap_code

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_REPOSITORY = Path(__file__).resolve().parents[3]
_LEGACY_MODELS = "projects.cosmos3.cosmos3.models."


def test_the_student_projection_names_its_base_model_with_the_frozen_roots_forbidden() -> None:
    code = bootstrap_code(FROZEN_ROOTS) + (
        "import json, sys\n"
        "from cosmos_framework.tools.export.export_model import _coerce_to_base_model\n"
        "from cosmos_framework.tools.export.prepare_student_config import prepare_student_model\n"
        "def student(causal):\n"
        "    return {'_target_': 'historical.DistillationModel', 'config': {'_type': 'historical.DistillationConfig',"
        " 'video_temporal_causal': causal, 'teacher_load_from': {'load_path': 'private-teacher'}}}\n"
        "exported = {}\n"
        "for causal in (False, True):\n"
        "    model = student(causal)\n"
        "    _coerce_to_base_model(model)\n"
        "    prepared, _ = prepare_student_model(student(causal))\n"
        "    exported[str(causal)] = [model['_target_'], model['config']['_type'], prepared['_target_'],"
        " 'teacher_load_from' in model['config']]\n"
        "report = {\n"
        "    'exported': exported,\n"
        "    'frozen': sorted(m for m in sys.modules if m.startswith(" + repr(FROZEN_ROOTS) + ")),\n"
        "}\n"
        "print('RESULT ' + json.dumps(report))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPOSITORY,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(_REPOSITORY), *filter(None, [os.environ.get("PYTHONPATH")])]),
        },
        text=True,
        capture_output=True,
        timeout=50,
    )
    assert result.returncode == 0, result.stderr[-6000:]
    report = json.loads(
        [line for line in result.stdout.splitlines() if line.startswith("RESULT ")][-1][len("RESULT ") :]
    )
    assert report["exported"] == {
        "False": [
            f"{_LEGACY_MODELS}omni_mot_model.OmniMoTModel",
            "projects.cosmos3.cosmos3.configs.base.defaults.model_config.OmniMoTModelConfig",
            f"{_LEGACY_MODELS}omni_mot_model.OmniMoTModel",
            False,
        ],
        "True": [
            f"{_LEGACY_MODELS}omni_mot_causal_model.OmniMoTCausalModel",
            f"{_LEGACY_MODELS}omni_mot_causal_model.OmniMoTCausalModelConfig",
            f"{_LEGACY_MODELS}omni_mot_causal_model.OmniMoTCausalModel",
            False,
        ],
    }
    assert report["frozen"] == []
