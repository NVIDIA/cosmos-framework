# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Scope of the original UniAE callback tests placed in this package (RF-024T P1 decision D-P1-4).

``callbacks/tokenizer/conftest.py`` registers the mtv_encoder suite's autouse ``_single_threaded_torch`` for the
MTV callback tests beside it. The legacy UniAE callback tests (``projects/cosmos3/tokenizer/uniae/tests``) never
ran under that fixture, so this conftest overrides the fixture name for the tests in this package: they keep
torch's intra-op thread count, as in the legacy tree. The MTV suite's collection-time ``CUBLAS_WORKSPACE_CONFIG``
default (``:4096:8`` when unset) still applies whenever this directory is collected, while a legacy session that
collects only the UniAE tests leaves it unset. It is not scoped here: cuBLAS reads it only when it creates a handle,
these tests mock CUDA and run on the CPU, and the legacy UniAE callback tests give the same outcome node for node
with it set (task_records/RF-024T-P1.md, D-P1-4).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _single_threaded_torch() -> Iterator[None]:
    """Leave torch's intra-op thread count unchanged for the UniAE callback tests."""
    yield
