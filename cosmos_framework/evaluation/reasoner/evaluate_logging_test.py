# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""cosmos-reasoner-evaluate configures INFO logging when it runs, not when its module is imported."""

import subprocess
import sys

import pytest

CALLER_CONFIGURES_AFTER_IMPORT = """
import logging, sys
import cosmos_framework.evaluation.reasoner.evaluate
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="CALLER %(message)s")
logging.getLogger("myapp").info("probe-stdlib")
"""
ENTRY_POINT_RUNS = """
import logging, sys
from cosmos_framework.evaluation.reasoner import evaluate
sys.argv = ["cosmos-reasoner-evaluate", "--help"]
try:
    evaluate.main()
except SystemExit:
    pass
logging.getLogger("myapp").info("probe-stdlib")
"""


def _probe_lines(code: str) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    return [line for line in result.stdout.splitlines() if "probe-stdlib" in line]


@pytest.mark.L0
@pytest.mark.CPU
def test_import_keeps_caller_logging() -> None:
    assert _probe_lines(CALLER_CONFIGURES_AFTER_IMPORT) == ["CALLER probe-stdlib"]


@pytest.mark.L0
@pytest.mark.CPU
def test_entry_point_logs_info_with_timestamped_format() -> None:
    (line,) = _probe_lines(ENTRY_POINT_RUNS)
    assert line.endswith(" - myapp - INFO - probe-stdlib")
