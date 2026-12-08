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

from pathlib import Path

import pytest
import torch

from cosmos_framework.runtime.profiling.input_probe import (
    maybe_dump_forward_result,
    maybe_dump_gradients,
    maybe_dump_model_inputs,
    maybe_dump_post_clip,
    maybe_dump_post_optimizer,
    maybe_dump_pre_forward,
)
from cosmos_framework.tools.compare_input_probes import _cmp_tensor


@pytest.mark.L0
@pytest.mark.CPU
def test_hash_only_probe_honors_target_step_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COSMOS_PROBE_DIR", str(tmp_path))
    monkeypatch.setenv("COSMOS_PROBE_MIN_STEP", "70")
    monkeypatch.setenv("COSMOS_PROBE_MAX_STEPS", "101")
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)  # [B,T]

    maybe_dump_model_inputs({"input_ids": input_ids}, step=69, tag="test")
    maybe_dump_model_inputs({"input_ids": input_ids}, step=70, tag="test")

    assert not (tmp_path / "step00069_rank000.pt").exists()
    payload = torch.load(tmp_path / "step00070_rank000.pt", map_location="cpu", weights_only=False)
    assert payload["tensors"] == {}
    assert payload["record"]["input_ids"]["sha256"]


@pytest.mark.L0
@pytest.mark.CPU
def test_input_probe_hashes_all_tensors_and_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COSMOS_PROBE_DIR", str(tmp_path))
    monkeypatch.setenv("COSMOS_PROBE_MAX_STEPS", "1")

    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)  # [B,T]
    pixel_values = torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16)  # [N,D]
    image_grid_thw = torch.tensor([[1, 2, 3]], dtype=torch.long)  # [N,3]
    labels = torch.tensor([[-100, 2, 3]], dtype=torch.long)  # [B,T]

    maybe_dump_model_inputs(
        {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        },
        step=0,
        tag="test",
        labels=labels,
    )

    payload = torch.load(tmp_path / "step00000_rank000.pt", map_location="cpu", weights_only=False)
    assert payload["record"]["schema_version"] == 3
    assert payload["record"]["auxiliary_keys"] == ["labels"]
    assert payload["tensors"] == {}
    for key in ("input_ids", "pixel_values", "image_grid_thw", "labels"):
        assert len(payload["record"][key]["sha256"]) == 64


@pytest.mark.L0
@pytest.mark.CPU
def test_compare_tensor_requires_exact_dtype_and_values() -> None:
    reference = torch.tensor([1.0, 2.0], dtype=torch.float32)  # [N]
    same = reference.clone()  # [N]
    different_dtype = reference.to(torch.bfloat16)  # [N]
    different_value = torch.tensor([1.0, 3.0], dtype=torch.float32)  # [N]

    assert _cmp_tensor(reference, same) == "equal"
    assert _cmp_tensor(reference, different_dtype).startswith("DTYPE")
    assert "n_diff=1/2" in _cmp_tensor(reference, different_value)


@pytest.mark.L0
@pytest.mark.CPU
def test_deep_parity_probe_hashes_state_outputs_and_gradients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COSMOS_PROBE_DIR", str(tmp_path))
    monkeypatch.setenv("COSMOS_PROBE_MAX_STEPS", "1")

    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.tensor([[1.0, 2.0]], dtype=torch.float32)  # [B,D]
    maybe_dump_pre_forward(model, {"inputs": inputs}, step=0, tag="test")
    logits = model(inputs)  # [B,1]
    loss = logits.sum()  # []
    maybe_dump_forward_result(logits, {"total_loss": loss}, step=0, tag="test")
    loss.backward()
    maybe_dump_gradients(model, step=0, tag="test")
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # []
    maybe_dump_post_clip(model, total_norm, max_norm=1.0, step=0, tag="test")
    optimizer.step()
    maybe_dump_post_optimizer(model, optimizer, step=0, tag="test")

    payload = torch.load(
        tmp_path / "step00000_rank000_parity.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert set(payload["sections"]) == {
        "pre_forward",
        "forward_result",
        "gradients",
        "post_clip",
        "post_optimizer",
    }
    assert payload["sections"]["pre_forward"]["parameters"]["weight"]["requires_grad"] is True
    assert len(payload["sections"]["forward_result"]["logits"]["sha256"]) == 64
    assert len(payload["sections"]["gradients"]["weight"]["sha256"]) == 64
    assert len(payload["sections"]["post_clip"]["gradients"]["weight"]["sha256"]) == 64
    assert len(payload["sections"]["post_optimizer"]["optimizer_state"]["weight"]["exp_avg"]["sha256"]) == 64
