# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""GPU cross-process determinism regression test for Action policy VAE encoding."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.GPU, pytest.mark.level(0), pytest.mark.gpus(1)]

_SUBPROCESS_SNIPPET = """
import hashlib
import json
import torch
from cosmos_framework.inference.model import _configure_inference_cudnn
from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import WanVAE_

_configure_inference_cudnn(deterministic=True)
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
vae = (
    WanVAE_(
        z_dim=48,
        dim=160,
        dec_dim=256,
        dim_mult=[1, 2, 4, 4],
        temperal_downsample=[False, True, True],
    )
    .eval()
    .to(device="cuda", dtype=torch.bfloat16)
)
g = torch.Generator(device="cuda").manual_seed(42)
# Match the single-frame DROID concat_view observation latent path after spatial padding.
obs = torch.randn(1, 3, 1, 544, 640, device="cuda", dtype=torch.bfloat16, generator=g)
scale = [
    torch.zeros(48, device="cuda", dtype=torch.bfloat16),
    torch.ones(48, device="cuda", dtype=torch.bfloat16),
]

with torch.inference_mode():
    latent = vae.encode(obs, scale)
    decoded = vae.decode(latent, scale, True)

latent_bytes = latent.float().cpu().numpy().tobytes()
decoded_bytes = decoded.float().cpu().numpy().tobytes()
print(
    json.dumps(
        {
            "latent_sha256": hashlib.sha256(latent_bytes).hexdigest(),
            "decoded_sha256": hashlib.sha256(decoded_bytes).hexdigest(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }
    )
)
"""


def test_policy_cudnn_deterministic_wan_vae_is_bit_identical_across_restarts() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env.setdefault("COSMOS_TRAINING", "0")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root

    results = []
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SNIPPET],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        results.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    assert all(r["cudnn_deterministic"] is True for r in results)
    assert all(r["cudnn_benchmark"] is False for r in results)
    assert len({r["latent_sha256"] for r in results}) == 1
    assert len({r["decoded_sha256"] for r in results}) == 1
