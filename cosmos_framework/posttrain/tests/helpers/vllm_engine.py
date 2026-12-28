# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Runtime checks and cleanup for vLLM tests."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path


def require_routed_offload_patch() -> None:
    """Base-only images pass --check but lack the optional routing and retract hooks."""
    import pytest

    from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm

    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        pytest.skip("Requires vLLM with the routed-offload patch")
    try:
        patch_vllm._apply_patch_set(
            Path(spec.origin).parent.parent,
            Path(patch_vllm.__file__).parent,
            "vllm-0.30.0-routed-offload",
            check=True,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Requires the vLLM 0.30.0 routed-offload patch: {exc}")


def release_in_process_engines() -> None:
    """Free the model, KV cache and worker processes of engines a finished test left behind.

    An in-process EngineCore keeps its weights and KV cache in the pytest process, and reference
    cycles keep them alive after the test returns. Without this, consecutive tests exhaust the
    device before ``gpu_memory_utilization`` can be honoured. No-op when vLLM or CUDA is not in use.
    """
    try:
        import torch
        from vllm.distributed import cleanup_dist_env_and_memory
    except ImportError:
        return
    if not torch.cuda.is_initialized():
        return
    gc.collect()
    cleanup_dist_env_and_memory()
