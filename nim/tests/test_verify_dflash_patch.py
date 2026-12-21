# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

SERVING_ROOT = Path(__file__).resolve().parents[1]
PATCH_ROOT = SERVING_ROOT / "patches" / "vllm"
VERIFIER_PATH = PATCH_ROOT / "verify_dflash_patch.py"


@pytest.fixture
def verifier(monkeypatch):
    name = "cosmos3_test_verify_dflash_patch"
    spec = importlib.util.spec_from_file_location(name, VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_missing_native_library_cannot_be_reported_as_verified(verifier, monkeypatch):
    monkeypatch.setattr(verifier.importlib.util, "find_spec", lambda _name: None)

    with pytest.raises(RuntimeError, match="native library"):
        verifier._native_library_record()
