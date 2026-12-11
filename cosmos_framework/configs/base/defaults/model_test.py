# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
