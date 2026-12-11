# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The vLLM text guardrail worker must start without vLLM-Omni's import-time patches.

vLLM-Omni patches upstream vLLM symbols when imported. The guardrail worker runs in a
``spawn`` child that imports only the worker's module before it sets ``VLLM_PLUGINS``
and ``CUDA_VISIBLE_DEVICES``, so that module must not load vLLM or vLLM-Omni.
"""

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

TEXT_GUARD = Path(__file__).resolve().parents[3] / "cosmos3_serving/generator/runtime/guardrails/text.py"


def _module_imports(module: ast.Module) -> list[str]:
    names = []
    for node in module.body:
        if isinstance(node, ast.ImportFrom) and not node.level:
            names.append(node.module or "")
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return [name.split(".")[0] for name in names]


def test_guard_worker_module_does_not_import_vllm_at_module_load():
    module = ast.parse(TEXT_GUARD.read_text(encoding="utf-8"))
    assert not {"vllm", "vllm_omni"} & set(_module_imports(module))


def test_guard_worker_imports_vllm_locally():
    module = ast.parse(TEXT_GUARD.read_text(encoding="utf-8"))
    worker = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "_vllm_worker"
    )
    assert any(isinstance(node, ast.ImportFrom) and node.module == "vllm" for node in ast.walk(worker))


def test_guard_worker_import_does_not_patch_vllm_request():
    pytest.importorskip("vllm")
    pytest.importorskip("pytriton")
    code = """
        import os
        import sys

        os.environ.setdefault("VLLM_PLUGINS", "__cosmos3_guard_no_plugins__")
        import vllm.v1.request as request_mod

        before = request_mod.Request.__module__
        import cosmos3_serving.generator.runtime.guardrails.text  # noqa: F401
        after = request_mod.Request.__module__
        omni_loaded = any(name.startswith("vllm_omni") for name in sys.modules)
        if before != "vllm.v1.request" or after != "vllm.v1.request" or omni_loaded:
            raise SystemExit(f"guard worker import patched vLLM: {before=} {after=} {omni_loaded=}")
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], check=False, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
