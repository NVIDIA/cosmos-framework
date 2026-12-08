# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Test selection for the UniAE original tests moved here (RF-024T P3 U2, decision D-P3-4).

The legacy ``uniae/tests/conftest.py`` keeps GPU-classified tokenizer tests behind an explicit GPU test run. Its
hook moved with RF-021B to ``data/tokenizer/visual/tests/conftest.py``; this directory registers that same hook,
so the moved originals keep their selection under a bare ``--L1`` run.
"""

from cosmos_framework.data.tokenizer.visual.tests.conftest import (
    pytest_collection_modifyitems,  # noqa: F401
)
