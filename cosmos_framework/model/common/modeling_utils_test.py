# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from cosmos_framework.model.common.modeling_utils import TimestepEmbedder

pytestmark = pytest.mark.L0


def test_timestep_frequencies_preserve_cpu_numerics_and_are_nonpersistent() -> None:
    embedder = TimestepEmbedder(hidden_size=8, frequency_embedding_size=6)
    timesteps = torch.tensor([0.25, 1.0], dtype=torch.float32)  # [N]
    expected_frequencies = torch.exp(  # [D/2]
        -math.log(10000) * torch.arange(start=0, end=3, dtype=torch.float32) / 3
    )
    expected = TimestepEmbedder.timestep_embedding(
        timesteps,
        dim=6,
        frequencies=expected_frequencies,
    )  # [N,D]

    actual = embedder.timestep_embedding(  # [N,D]
        timesteps,
        dim=6,
        frequencies=embedder._timestep_frequencies,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "_timestep_frequencies" not in embedder.state_dict()


def test_timestep_frequencies_are_initialized_on_buffer_device() -> None:
    embedder = TimestepEmbedder(hidden_size=8, frequency_embedding_size=6)
    device = torch.device("cpu")
    embedder._init_weights(buffer_device=device)
    expected_frequencies = torch.exp(  # [D/2]
        -math.log(10000) * torch.arange(start=0, end=3, dtype=torch.float32) / 3
    )

    assert embedder._timestep_frequencies.device == device
    assert dict(embedder.named_buffers())["_timestep_frequencies"] is embedder._timestep_frequencies
    assert "_timestep_frequencies" not in embedder.state_dict()
    torch.testing.assert_close(embedder._timestep_frequencies, expected_frequencies, rtol=0, atol=0)


@pytest.mark.GPU
@pytest.mark.timeout(150)
def test_compiled_timestep_embedder_reuses_precomputed_frequencies() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to exercise the compiled CUDA Graph path")

    # A fresh interpreter inherits the worker's GPU binding without its process-global precision policy.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cosmos_framework.model.common.modeling_utils_test import "
            "_check_compiled_timestep_embedder; _check_compiled_timestep_embedder()",
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_compiled_timestep_embedder() -> None:
    # Eager and compiled linear kernels may use different reduced-precision
    # algorithms when TF32 is enabled globally. Compare at full FP32 precision
    # while preserving the caller's setting.
    original_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        embedder = TimestepEmbedder(hidden_size=8, frequency_embedding_size=6).cuda()
        embedder._init_weights(buffer_device=torch.device("cuda"))
        frequency_data_ptr = embedder._timestep_frequencies.data_ptr()
        timesteps = torch.tensor([0.25, 1.0], device="cuda", dtype=torch.float32)  # [N]
        compiled_embedder = torch.compile(embedder, mode="reduce-overhead", fullgraph=True)

        compiled_outputs: list[torch.Tensor] = []
        for _ in range(2):
            torch.compiler.cudagraph_mark_step_begin()
            actual = compiled_embedder(timesteps).clone()  # [N,hidden_size]
            compiled_outputs.append(actual)
        expected = embedder(timesteps)  # [N,hidden_size]

        assert embedder._timestep_frequencies.data_ptr() == frequency_data_ptr
        torch.testing.assert_close(compiled_outputs[1], compiled_outputs[0], rtol=0, atol=0)
        torch.testing.assert_close(compiled_outputs[1], expected)
    finally:
        torch.set_float32_matmul_precision(original_precision)


@pytest.mark.CPU
def test_compiled_timestep_smoke_isolates_parent_precision_and_propagates_child_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def incompatible_precision() -> str:
        raise RuntimeError("mix of the legacy and new APIs")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", incompatible_precision)
    calls: list[list[str]] = []

    def run(
        command: list[str], *, cwd: Path, capture_output: bool, text: bool, timeout: int, check: bool
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode, "child stdout\n", "child stderr\n")

    monkeypatch.setattr(subprocess, "run", run)
    returncode = 0
    test_compiled_timestep_embedder_reuses_precomputed_frequencies()
    returncode = 7
    with pytest.raises(AssertionError, match="child stderr") as error:
        test_compiled_timestep_embedder_reuses_precomputed_frequencies()
    assert "child stdout" in str(error.value)
    assert len(calls) == 2
