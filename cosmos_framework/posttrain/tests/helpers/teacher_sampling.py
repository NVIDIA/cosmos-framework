# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Sampling parameters for CPU tests of teacher request handling and alignment."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def teacher_sampling_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only substitute the request container when vLLM is absent, never the scoring or HTTP path.

    Mark it so tests of the actual vLLM SamplingParams contract cannot pass against the substitute.
    """
    if "vllm" in sys.modules:
        return
    try:
        # `find_spec` RAISES rather than returning None when an import hook rejects the name or a
        # parent package is missing, so "absent" has to cover both.
        present = importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):
        present = False
    if present:
        return

    module = ModuleType("vllm")
    module.__dict__.update(SamplingParams=SimpleNamespace, __opd_stub__=True)
    monkeypatch.setitem(sys.modules, "vllm", module)
