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

"""RF-024A: make_config registration order and the Trainer import (EXTRACTION_MAP A4).

The mot_fsdp model-group check is in model_registration_test.py (RF-056 P5 CI fix: it imports the MoTPipeline).
"""

import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_config_import_with_training_disabled_succeeds_in_a_fresh_process() -> None:
    env = os.environ | {"COSMOS_TRAINING": "False", "COSMOS_INTERNAL": "False"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import cosmos_framework.configs.base.config as config; "
            "from cosmos_framework.trainer.trainer import Trainer; "
            "assert config.Trainer is Trainer; "
            "assert 'cosmos_framework.trainer.trainer' in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
