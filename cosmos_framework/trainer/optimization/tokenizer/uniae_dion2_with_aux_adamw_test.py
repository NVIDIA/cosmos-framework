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

"""Tokenizer-specific Dion2 checkpoint and DDP-parity tests."""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _load_tokenizer_dion2_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the tokenizer adapter without requiring Transformer Engine."""
    # Declared test adaptation (SPEC MR-O Q-50, RF-024T P3 D-P3-1): the adapter is located beside this file, where
    # D-P1-1 moved it; the legacy anchor names uniae/utils/ inside the migration source root.
    module_path = Path(__file__).resolve().parents[0] / "uniae_dion2_with_aux_adamw.py"
    spec = importlib.util.spec_from_file_location("_test_tokenizer_dion2_with_aux_adamw", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load tokenizer Dion2 adapter from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as context:
        for module_name in ("transformer_engine", "transformer_engine_torch"):
            if importlib.util.find_spec(module_name) is None:
                context.setitem(sys.modules, module_name, ModuleType(module_name))
        spec.loader.exec_module(module)
    return module


def test_full_matrix_selection_preserves_muon_compiled_dtype_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full-matrix Dion2 must pass Muon's FP32 pre-NS value through unchanged."""
    module = _load_tokenizer_dion2_module(monkeypatch)
    optimizer = module.Dion2WithAuxAdamW.__new__(module.Dion2WithAuxAdamW)
    optimizer.fraction = 1.0
    pre_ns = torch.randn(4, 8, dtype=torch.float32)  # [M,N]

    submatrix, indices = optimizer._select_submatrix(pre_ns, {}, shard_dim=1)  # [M,N], None

    assert submatrix is pre_ns
    assert submatrix.dtype is torch.float32
    assert indices is None


def test_sharded_dtensor_rejects_disabled_distributed_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disabling collectives must not silently run incorrect NS on a local shard."""
    module = _load_tokenizer_dion2_module(monkeypatch)
    monkeypatch.setattr(module, "DTensor", nn.Parameter)
    parameter = nn.Parameter(torch.ones(2, 2))  # local [M,N] shard
    optimizer = module.Dion2WithAuxAdamW.__new__(module.Dion2WithAuxAdamW)
    optimizer._world_size = 4
    optimizer.use_distributed = False

    with pytest.raises(RuntimeError, match="sharded DTensor parameters with use_distributed=False"):
        optimizer._process_dion2_batch([parameter])


def test_direct_load_rebinds_group_cache_and_uses_restored_hyperparameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legacy/direct resume must use restored LR/WD on the following Dion2 step."""
    module = _load_tokenizer_dion2_module(monkeypatch)
    parameter = torch.nn.Parameter(torch.ones(2, 2))  # [2,2]
    optimizer = module.Dion2WithAuxAdamW.__new__(module.Dion2WithAuxAdamW)
    torch.optim.Optimizer.__init__(
        optimizer,
        [{"params": [parameter], "lr": 2.0e-3, "weight_decay": 0.2}],
        {"lr": 2.0e-3, "weight_decay": 0.2, "betas": (0.9, 0.95), "eps": 1.0e-8},
    )
    optimizer.capturable = False
    optimizer.master_weights = False
    optimizer._masters_initialized = False
    optimizer.param_groups_master = None
    optimizer._param_group_map = {id(parameter): optimizer.param_groups[0]}
    optimizer._adamw_param_ids = set()
    optimizer._param_to_master = {}
    optimizer._dion2_masters = []
    optimizer._adamw_masters = []
    optimizer.dion2_params = [parameter]
    optimizer.stacked_dion2_params = []
    optimizer.adamw_params = []
    optimizer.param_to_name = {parameter: "weight"}
    optimizer._dion2_batches = [[parameter]]
    optimizer._shared_expert_gate_up_param_ids = set()
    optimizer._dense_row_splits = {}
    optimizer._dense_batch_row_splits = {}
    optimizer.muon_momentum = 0.0
    optimizer.muon_lr_scale = 1.0
    optimizer.ns_steps = 1
    optimizer.nesterov = False
    optimizer.fraction = 1.0
    optimizer.ef_decay = 0.95
    optimizer._adjusted_lr_ratios = {}
    optimizer._world_size = 1
    optimizer._process_group = None
    optimizer.state[parameter]["momentum_buffer"] = torch.zeros_like(parameter)  # [2,2]

    restored_lr = 1.25e-3
    restored_weight_decay = 0.01
    checkpoint_state = copy.deepcopy(optimizer.state_dict())
    checkpoint_state["param_groups"][0]["lr"] = restored_lr
    checkpoint_state["param_groups"][0]["weight_decay"] = restored_weight_decay
    optimizer.load_state_dict(checkpoint_state)

    assert optimizer._param_group_map[id(parameter)] is optimizer.param_groups[0]
    assert optimizer._base_lr_for(parameter) == pytest.approx(restored_lr)
    assert optimizer._wd_for(parameter) == pytest.approx(restored_weight_decay)

    def identity_pre_ns(
        gradient: torch.Tensor,
        _momentum_buffer: torch.Tensor,
        **_kwargs: Any,
    ) -> torch.Tensor:  # gradient: [M,N], returns [M,N]
        return gradient

    def identity_newton_schulz(
        update: torch.Tensor,
        *,
        steps: int,
    ) -> torch.Tensor:  # update: [M,N], returns [M,N]
        assert steps == 1
        return update

    monkeypatch.setattr(
        sys.modules[module.SharedDion2WithAuxAdamW.__module__], "compute_pre_ns_update", identity_pre_ns
    )
    monkeypatch.setattr(
        sys.modules[module.SharedDion2WithAuxAdamW.__module__],
        "zeropower_via_newtonschulz5",
        identity_newton_schulz,
    )
    parameter.grad = torch.ones_like(parameter)  # [2,2]
    optimizer.step()

    expected = torch.ones_like(parameter)  # [2,2]
    expected.mul_(1.0 - restored_lr * restored_weight_decay)  # [2,2]
    expected.add_(torch.ones_like(expected), alpha=-(restored_lr * math.sqrt(2.0)))  # [2,2]
    torch.testing.assert_close(parameter, expected, rtol=0.0, atol=1.0e-7)


@pytest.mark.L0
@pytest.mark.GPU
def test_full_matrix_single_device_update_matches_muon_with_fp32_tolerance() -> None:
    """DDP-style full-matrix Dion2 should remain the numerical Muon control."""
    pytest.importorskip("transformer_engine")
    if not torch.cuda.is_available():
        pytest.skip("Dion2 parity requires CUDA")

    from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW
    from cosmos_framework.trainer.optimization.tokenizer.uniae_dion2_with_aux_adamw import (
        Dion2WithAuxAdamW,
    )

    optimizer_steps = 3
    base_lr = 1.0e-2
    muon_lr_scale = 0.2
    torch.manual_seed(2718)
    # FP32 parameters match training, where the parameter is its own master copy and only
    # the forward/backward compute is reduced precision.
    initial = torch.randn(8, 16, device="cuda", dtype=torch.float32)  # [M,N]
    dion2_parameter = nn.Parameter(initial.clone())  # [M,N]
    muon_parameter = nn.Parameter(initial.clone())  # [M,N]
    dion2_optimizer = Dion2WithAuxAdamW(
        [dion2_parameter],
        lr=base_lr,
        muon_momentum=0.9,
        muon_lr_scale=muon_lr_scale,
        ns_steps=3,
        nesterov=True,
        fraction=1.0,
        weight_decay=0.1,
        use_distributed=False,
    )
    dion2_optimizer.dion2_params = [dion2_parameter]
    dion2_optimizer.param_to_name = {dion2_parameter: "weight"}
    dion2_optimizer._param_group_map = {id(dion2_parameter): dion2_optimizer.param_groups[0]}
    dion2_optimizer._create_dion2_batches()
    muon_optimizer = MuonWithAuxAdamW(
        [muon_parameter],
        lr=base_lr,
        muon_momentum=0.9,
        muon_lr_scale=muon_lr_scale,
        ns_steps=3,
        nesterov=True,
        weight_decay=0.1,
        use_distributed=False,
    )
    muon_optimizer.muon_params = [muon_parameter]
    muon_optimizer._param_group_map = {id(muon_parameter): muon_optimizer.param_groups[0]}

    for step in range(optimizer_steps):
        generator = torch.Generator(device="cuda").manual_seed(314 + step)
        gradient = torch.randn(initial.shape, generator=generator, device="cuda", dtype=torch.float32)  # [M,N]
        dion2_parameter.grad = gradient.clone()  # [M,N]
        muon_parameter.grad = gradient.clone()  # [M,N]
        dion2_optimizer.step()
        muon_optimizer.step()

    # The shared paths place the scalar LR multiply on opposite sides of the
    # BF16-NS-output to FP32-parameter cast, leaving one update-rounding boundary
    # visible now that FP32 parameters no longer truncate it away. The quintic
    # Newton--Schulz approximation bounds singular values by 1.5, so this covers
    # one BF16 rounding unit per optimizer step without masking algorithm drift.
    update_rounding_atol = (
        optimizer_steps
        * torch.finfo(torch.bfloat16).eps
        * base_lr
        * muon_lr_scale
        * math.sqrt(float(max(initial.shape)))
        * 1.5
    )
    torch.testing.assert_close(dion2_parameter, muon_parameter, rtol=0.0, atol=update_rounding_atol)
    torch.testing.assert_close(
        dion2_optimizer.state[dion2_parameter]["momentum_buffer"],
        muon_optimizer.state[muon_parameter]["momentum_buffer"],
        rtol=0.0,
        atol=0.0,
    )
