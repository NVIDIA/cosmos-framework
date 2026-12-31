# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check TP protocol compatibility without initializing vLLM in the test runner or trainer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from textwrap import dedent

import pytest

from cosmos_framework.posttrain.comm import weight_shards

pytestmark = pytest.mark.L1


def _isolated(code: str) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    result = subprocess.run(
        [sys.executable, "-c", dedent(code)], env=env, check=True, stdout=subprocess.PIPE, text=True, timeout=120
    )
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.GPU
def test_shard_protocol_matches_installed_vllm() -> None:
    """Run in the Agentic image, where the vLLM import initializes the CUDA platform."""
    ops = _isolated(
        """
        import json
        from vllm.distributed.weight_transfer.sharded_rdt_common import ALLOWED_OPS
        print(json.dumps(sorted(ALLOWED_OPS)))
        """
    )
    assert weight_shards.ALLOWED_SHARD_OPS == frozenset(json.loads(ops))


@pytest.mark.CPU
def test_clean_trainer_projection_preserves_sdpa() -> None:
    result = _isolated(
        f"""
        import sys
        import torch

        def settings():
            b = torch.backends.cuda
            return (b.cudnn_sdp_enabled(), b.flash_sdp_enabled(), b.math_sdp_enabled(), b.mem_efficient_sdp_enabled())

        before = settings()
        from {weight_shards.__name__} import WeightShardPlan, encode
        x = torch.arange(24).view(2, 3, 4)
        ops = encode([("unbind", (0,), ()), ("__getitem__", (1,), ()), ("narrow", (1, 1, 2), ())])
        part = dict(ops=ops, shape=[3, 2])
        plan = WeightShardPlan(dict(w=dict(shape=list(x.shape), dtype=str(x.dtype), parts=[part])))
        out = x.new_empty(6)
        plan.project_into(dict(w=x), dict(w=out))
        torch.testing.assert_close(out, x[1, :, 1:3].reshape(-1), rtol=0, atol=0)
        assert not any(k == 'vllm' or k.startswith('vllm.') for k in sys.modules)
        assert settings() == before
        print("ok")
        """
    )
    assert result == "ok"
