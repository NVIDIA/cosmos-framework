# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Locked CLI archives must contain executables for the build machine."""

import os
import sys
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.runtime.install_tools import validate_binary

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_native_python_executable_has_the_host_architecture() -> None:
    validate_binary(Path(sys.executable), os.uname().machine)


def test_an_executable_of_the_other_supported_architecture_is_rejected() -> None:
    other = {"aarch64": "x86_64", "x86_64": "aarch64"}[os.uname().machine]
    with pytest.raises(ValueError, match=f"Expected a {other}"):
        validate_binary(Path(sys.executable), other)


def test_an_elf_magic_without_a_machine_header_is_rejected(tmp_path: Path) -> None:
    truncated = tmp_path / "truncated"
    truncated.write_bytes(b"\x7fELF\x02\x01")
    with pytest.raises(ValueError, match="native ELF"):
        validate_binary(truncated, os.uname().machine)
