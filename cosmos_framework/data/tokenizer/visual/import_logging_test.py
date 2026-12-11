# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Importing a tokenizer data module leaves the importing program's logging configuration in effect."""

import subprocess
import sys

import pytest

CALLER_CONFIGURES_AFTER_IMPORT = """
import logging, sys
import MODULE
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="CALLER %(message)s")
logging.getLogger("myapp").info("probe-stdlib")
"""


def _probe_lines(module: str) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-c", CALLER_CONFIGURES_AFTER_IMPORT.replace("MODULE", module)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    return [line for line in result.stdout.splitlines() if "probe-stdlib" in line]


@pytest.fixture
def requires_torchcodec() -> None:
    """Skip when torchcodec cannot load; the video data modules import it."""
    try:
        import torchcodec.decoders  # noqa: F401
    except Exception as error:  # ImportError, or RuntimeError when FFmpeg's libraries do not load
        pytest.skip(f"torchcodec does not load here ({type(error).__name__})")


@pytest.mark.L0
@pytest.mark.CPU
def test_tokenizer_data_sources_import_keeps_caller_logging() -> None:
    assert _probe_lines("cosmos_framework.data.tokenizer.visual.tokenizer_data_sources") == ["CALLER probe-stdlib"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.usefixtures("requires_torchcodec")
@pytest.mark.parametrize(
    "module",
    ["cosmos_framework.data.tokenizer.visual.coco_retrieval", "cosmos_framework.data.tokenizer.visual.webdataset"],
)
def test_video_data_module_import_keeps_caller_logging(module: str) -> None:
    assert _probe_lines(module) == ["CALLER probe-stdlib"]
