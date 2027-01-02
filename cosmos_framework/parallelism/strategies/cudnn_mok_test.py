# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU checks of autograd, padding and checkpoint ownership; GPU parity lives in ep_backends_test."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.checkpoint import checkpoint

from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts
from cosmos_framework.parallelism.strategies import cudnn_mok
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    expert_parallel_backend_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_parallelism_config_passes_communication_sm_count() -> None:
    config = ParallelismConfig(
        expert_parallel_backend="cudnn_mok", expert_parallel_max_tokens_per_rank=512, expert_parallel_num_sms=32
    )
    assert expert_parallel_backend_config(config).num_sms == 32
    assert expert_parallel_backend_config(SimpleNamespace()).num_sms is None


@dataclass
class _Schedule:
    ids: torch.Tensor  # [T,K]


@dataclass
class _Saved:
    activation: torch.Tensor  # [T,H]
    optional: torch.Tensor | None = None


def _reference(
    x: torch.Tensor, scores: torch.Tensor, ids: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:  # [T,H], [T,K], [T,K], [E,2I,H], [E,H,I] -> [T,H]
    output = torch.zeros_like(x, dtype=torch.float32)  # [T,H]
    for expert in range(gate_up.shape[0]):
        gate, up = (x.float() @ gate_up[expert].float().T).chunk(2, dim=-1)  # [T,I] each
        y = (torch.nn.functional.silu(gate) * up) @ down[expert].float().T  # [T,H]
        weight = scores.masked_fill(ids != expert, 0).sum(-1, keepdim=True)  # [T,1]
        output = output + weight * y  # [T,H]
    return output.to(x.dtype)  # [T,H]


class _API:
    calls: int = 0

    @staticmethod
    def cutemok_forward(
        x: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        shared_gate: None,
        shared_up: None,
        shared_down: None,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert gate is up  # canonical combined FC1, no repacking
        assert x.shape[0] == 512 and ids.dtype == torch.int32
        assert torch.isfinite(x).all() and torch.isfinite(scores).all()
        _API.calls += 1
        return dict(
            output=_reference(x, scores, ids, gate, down),  # [T,H]
            schedule=_Schedule(ids),
            forward_context=_Saved(x.square()),
        )

    @staticmethod
    def cutemok_backward(
        dy: torch.Tensor,
        x: torch.Tensor,
        scores: torch.Tensor,
        shared_gate: None,
        shared_up: None,
        shared_down: None,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        schedule: _Schedule,
        saved: _Saved,
        **kwargs: Any,
    ) -> dict[str, Any]:
        torch.testing.assert_close(saved.activation, x.square())
        with torch.enable_grad():
            values = [v.detach().requires_grad_(True) for v in (x, scores, gate, down)]  # original shapes
            y = _reference(values[0], values[1], schedule.ids, values[2], values[3])  # [T,H]
            dx, ds, dg, dd = torch.autograd.grad(y, values, dy)  # shapes of x, scores, gate, down
        gate_grad, up_grad = dg.chunk(2, dim=1)  # [E,I,H] each
        return dict(d_x=dx, d_router_weights=ds, d_w_routed_gate=gate_grad, d_w_routed_up=up_grad, d_w_routed_down=dd)


@pytest.mark.parametrize(
    ("checkpointed", "frozen", "num_sms"),
    [(False, False, None), (True, False, 16), (True, True, 32)],
    ids=["eager", "checkpointed", "checkpointed_frozen_experts"],
)
def test_autograd_padding_and_recompute(
    monkeypatch: pytest.MonkeyPatch, checkpointed: bool, frozen: bool, num_sms: int | None
) -> None:
    """Two outstanding forwards must keep independent saved state and all gradients, including scores."""
    prepare = Mock(return_value=(_API, None, None))
    monkeypatch.setattr(cudnn_mok, "_plan", prepare)
    _API.calls = 0
    transport = cudnn_mok.CuDNNMoKTransport(
        cast(DeviceMesh, SimpleNamespace(size=lambda: 4, get_group=lambda: None)),
        ExpertParallelBackendConfig(backend="cudnn_mok", max_tokens_per_rank=512, num_sms=num_sms),
    )
    torch.manual_seed(4)
    x = torch.randn(13, 4, dtype=torch.bfloat16)  # [T,H]
    x[-3:] = float("nan")
    scores = torch.rand(13, 2, dtype=torch.float32)  # [T,K]
    scores[-3:] = float("nan")
    w1 = torch.randn(2, 8, 4, dtype=torch.bfloat16) / 8  # [E,2I,H]
    w2 = torch.randn(2, 4, 4, dtype=torch.bfloat16) / 8  # [E,H,I]
    ids = torch.tensor([[0, 1]]).expand(13, -1)  # [T,K]
    mask = torch.arange(13) < 10  # [T]
    actual = [v.clone().requires_grad_(not frozen or i < 2) for i, v in enumerate((x, scores, w1, w2))]
    reference = [v.detach().clone().requires_grad_(v.requires_grad) for v in actual]

    def run(x: torch.Tensor, scores: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        experts = cast(NativeMoEExperts, SimpleNamespace(gate_up_proj=w1, down_proj=w2))
        return transport.forward(experts, x, scores, ids, torch.empty(2), mask)  # [T,H]

    def ref(x: torch.Tensor, scores: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        x = x.masked_fill(~mask[:, None], 0)  # [T,H]
        scores = scores.masked_fill(~mask[:, None], 0)  # [T,K]
        return _reference(x, scores, ids, w1, w2)  # [T,H]

    outputs: list[torch.Tensor] = []
    expected: list[torch.Tensor] = []
    for scale in (1.0, 0.5):
        inputs = (actual[0] * scale, *actual[1:])  # [T,H], [T,K], [E,2I,H], [E,H,I]
        output = checkpoint(run, *inputs, use_reentrant=False) if checkpointed else run(*inputs)  # [T,H]
        target = ref(reference[0] * scale, *reference[1:])  # [T,H]
        outputs.append(output)
        expected.append(target)
        torch.testing.assert_close(output, target)
        assert (output[~mask] == 0).all()
    sum(output.float().square().sum() for output in outputs).backward()
    sum(output.float().square().sum() for output in expected).backward()
    for a, b in zip(actual, reference, strict=True):
        if a.requires_grad:
            torch.testing.assert_close(a.grad, b.grad)
        else:
            assert a.grad is None
    assert _API.calls == (4 if checkpointed else 2)
    assert all(call.args[-1] == (24 if num_sms is None else num_sms) for call in prepare.call_args_list)


def test_plan_cache_separates_communication_sm_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = Mock(side_effect=[object(), object()])
    api = SimpleNamespace(CuteMoKConfig=SimpleNamespace, cutemok_prepare=prepare)
    monkeypatch.setitem(sys.modules, "cudnn.moe_ep.cutemok", api)
    monkeypatch.setattr(cudnn_mok, "_PLANS", {})
    monkeypatch.setattr(cudnn_mok.distributed, "register_pre_destroy_hook", Mock())
    group = cast(torch.distributed.ProcessGroup, SimpleNamespace(group_name="test", size=lambda: 4))
    original = cudnn_mok._plan(group, torch.device("cpu"), 512, 1024, 512, 2, 4, 24)
    repeated = cudnn_mok._plan(group, torch.device("cpu"), 512, 1024, 512, 2, 4, 24)
    changed = cudnn_mok._plan(group, torch.device("cpu"), 512, 1024, 512, 2, 4, 32)
    assert original[1] is repeated[1]
    assert original[1] is not changed[1]
    assert prepare.call_count == 2
    for call, num_sms in zip(prepare.call_args_list, (24, 32), strict=True):
        config = call.args[0]
        assert (config.fwd_num_comm_sms, config.bwd_num_comm_sms, config.bwd_recompute_num_comm_sms) == (num_sms,) * 3
