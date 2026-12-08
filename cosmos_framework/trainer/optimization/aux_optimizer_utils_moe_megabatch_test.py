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

"""CPU-only L0 tests for MoE expert NS megabatching helpers in aux_optimizer_utils.

All tests use plain CPU nn.Parameters with .grad set manually and a plain dict
as the optimizer_state. No DTensor, CUDA, or distributed operations are used.
"""

import contextlib
import math
import unittest.mock
from collections.abc import Generator

import pytest
import torch
import torch._dynamo
import torch.nn as nn

from cosmos_framework.trainer.optimization.aux_optimizer_utils import (
    _StackedExpertStepContext,
    _step_one_stacked_expert_param,
    _step_split_stacked_expert_pair,
    _step_stacked_moe_megabatch,
    compute_pre_ns_update_moe_expert,
    compute_pre_ns_updates_moe_expert,
    create_moe_megabatches,
    pair_moe_gate_up_down_params,
    step_stacked_expert_params,
)

# Budget only: one test of this module takes 37.1-38.5 s on the x86 GPU runner, a different one in each of jobs
# 539865663 and 540009959 (junit), and one outlasted the lanes' 60 s on a loaded x86 pod (job 534064015).
pytestmark = pytest.mark.timeout(180)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _grad_disabled() -> Generator[None, None, None]:
    """Run every test under ``torch.no_grad()``.

    These tests call optimizer internals directly. In production those helpers
    only ever run inside ``Optimizer.step``, which is decorated with
    ``@torch.no_grad()``; without that context their in-place parameter updates
    trip autograd's "leaf Variable that requires grad" guard.
    """
    with torch.no_grad():
        yield


@pytest.fixture(autouse=True)
def _relaxed_recompile_limit() -> Generator[None, None, None]:
    """Raise dynamo's recompile limit for this module.

    Training calls the batched pre-NS helper once per role (gate, up, then down) and
    sees two compiled layouts, but this module drives many expert shapes and megabatch
    sizes through it in a single process. Hitting the default limit here reflects the
    breadth of the test matrix, not optimizer behaviour.
    """
    # Renamed from cache_size_limit in newer torch; the container and the local venv
    # are not always on the same version.
    key = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
    with torch._dynamo.config.patch(**{key: 64}):
        yield


def _make_context(
    optimizer_state: dict,
    *,
    ns_steps: int = 5,
    momentum: float = 0.95,
    nesterov: bool = True,
    batch_split_expert_ns: bool = False,
    profile_phases: bool = False,
    master_weights: bool = False,
    lr: float = 1e-3,
    wd: float = 0.1,
) -> _StackedExpertStepContext:
    """Build a minimal _StackedExpertStepContext for CPU tests."""

    def base_lr_for(p: nn.Parameter) -> float:
        return lr

    def weight_decay_for(p: nn.Parameter) -> float:
        return wd

    def adjusted_lr_for(shape: tuple, base_lr: float) -> float:
        return base_lr * 0.2 * math.sqrt(max(shape[:2]))

    return _StackedExpertStepContext(
        optimizer_state=optimizer_state,
        param_to_name={},
        param_to_master={},
        master_weights=master_weights,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        batch_split_expert_ns=batch_split_expert_ns,
        profile_phases=profile_phases,
        base_lr_for=base_lr_for,
        weight_decay_for=weight_decay_for,
        adjusted_lr_for=adjusted_lr_for,
    )


def _make_pair(E: int, H: int, I: int, *, seed: int = 0) -> tuple[nn.Parameter, nn.Parameter]:
    """Create a (gate_up [E,2I,H], down [E,H,I]) parameter pair with random data and grads."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    gate_up = nn.Parameter(torch.randn(E, 2 * I, H, generator=gen))
    gate_up.grad = torch.randn(E, 2 * I, H, generator=gen)
    down = nn.Parameter(torch.randn(E, H, I, generator=gen))
    down.grad = torch.randn(E, H, I, generator=gen)
    return gate_up, down


def _clone_pair(
    pair: tuple[nn.Parameter, nn.Parameter],
) -> tuple[nn.Parameter, nn.Parameter]:
    """Deep-clone a (gate_up, down) pair including grads."""
    gate_up, down = pair
    gate_up2 = nn.Parameter(gate_up.data.clone())
    gate_up2.grad = gate_up.grad.clone() if gate_up.grad is not None else None
    down2 = nn.Parameter(down.data.clone())
    down2.grad = down.grad.clone() if down.grad is not None else None
    return gate_up2, down2


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_matches_sequential_k1() -> None:
    """For K=1, _step_stacked_moe_megabatch must give IDENTICAL results to
    _step_split_stacked_expert_pair with batch_split_expert_ns=True."""
    E, H, I = 2, 8, 4

    pair_seq = _make_pair(E, H, I, seed=1)
    pair_mb = _clone_pair(pair_seq)

    state_seq: dict = {}
    state_mb: dict = {}

    ctx_seq = _make_context(state_seq, batch_split_expert_ns=True)
    ctx_mb = _make_context(state_mb, batch_split_expert_ns=True)

    # Sequential single-pair path
    _step_split_stacked_expert_pair(pair_seq[0], pair_seq[1], ctx_seq)

    # Megabatch K=1 (single pair in batch)
    _step_stacked_moe_megabatch([pair_mb], ctx_mb)

    torch.testing.assert_close(pair_seq[0].data, pair_mb[0].data)
    torch.testing.assert_close(pair_seq[1].data, pair_mb[1].data)


@pytest.mark.L0
@pytest.mark.CPU
def test_batched_pre_ns_momentum_persists_across_steps() -> None:
    """Momentum buffers mutated inside the COMPILED batched pre-NS must persist.

    compute_pre_ns_updates_moe_expert updates momentum_buffers in place from within a
    torch.compile'd graph. If those mutations did not escape the compiled region, the
    optimizer's momentum state would silently reset every step. This asserts both that
    the buffers change, and that the batched path leaves them bit-identical to the
    per-matrix path over two consecutive steps.
    """
    E, H, I = 2, 8, 4
    torch.manual_seed(7)
    grads = [torch.randn(E, H, I) for _ in range(3)]

    buf_batched = [torch.zeros(E, H, I) for _ in range(3)]
    buf_single = [torch.zeros(E, H, I) for _ in range(3)]

    for _ in range(2):  # two steps: momentum must accumulate, not reset
        compute_pre_ns_updates_moe_expert(grads, buf_batched, momentum=0.95, nesterov=True)
        for grad, buf in zip(grads, buf_single):
            compute_pre_ns_update_moe_expert(grad, buf, momentum=0.95, nesterov=True)

    # Buffers actually moved (mutation escaped the compiled graph)...
    assert all(b.abs().sum() > 0 for b in buf_batched)
    # ...and match the per-matrix reference exactly after two accumulation steps.
    for batched, single in zip(buf_batched, buf_single):
        torch.testing.assert_close(batched, single)


@pytest.mark.L0
@pytest.mark.CPU
def test_role_split_pre_ns_matches_combined_math() -> None:
    """Partitioning independent pre-NS recurrences by role is bit-identical."""
    E, H, I = 2, 8, 4
    torch.manual_seed(17)
    gate_grads = [torch.randn(E, H, I) for _ in range(2)]  # [E,H,I] each
    up_grads = [torch.randn(E, H, I) for _ in range(2)]  # [E,H,I] each
    combined_moms = [torch.randn(E, H, I) for _ in range(4)]  # [E,H,I] each
    split_gate_moms = [buffer.clone() for buffer in combined_moms[:2]]  # [E,H,I] each
    split_up_moms = [buffer.clone() for buffer in combined_moms[2:]]  # [E,H,I] each

    eager_pre_ns = compute_pre_ns_updates_moe_expert._torchdynamo_orig_callable
    combined_pre, combined_active = eager_pre_ns(
        gate_grads + up_grads,
        combined_moms,
        momentum=0.95,
        nesterov=True,
    )
    gate_pre, gate_active = eager_pre_ns(gate_grads, split_gate_moms, momentum=0.95, nesterov=True)
    up_pre, up_active = eager_pre_ns(up_grads, split_up_moms, momentum=0.95, nesterov=True)

    for combined, split in zip(combined_pre, gate_pre + up_pre):
        torch.testing.assert_close(combined, split, rtol=0, atol=0)
    for combined, split in zip(combined_active, gate_active + up_active):
        torch.testing.assert_close(combined, split, rtol=0, atol=0)
    for combined, split in zip(combined_moms, split_gate_moms + split_up_moms):
        torch.testing.assert_close(combined, split, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_matches_sequential_k2() -> None:
    """For K=2, megabatch of 2 pairs should give IDENTICAL results to processing
    each pair sequentially (both paths must produce the same NS result because NS
    is linear in the packed dimension)."""
    E, H, I = 2, 8, 4

    pairs_seq = [_make_pair(E, H, I, seed=i) for i in range(2)]
    pairs_mb = [_clone_pair(p) for p in pairs_seq]

    state_seq: dict = {}
    state_mb: dict = {}

    ctx_seq = _make_context(state_seq, batch_split_expert_ns=True)
    ctx_mb = _make_context(state_mb, batch_split_expert_ns=True)

    # Sequential: process each pair independently
    for gate_up, down in pairs_seq:
        _step_split_stacked_expert_pair(gate_up, down, ctx_seq)

    # Megabatch K=2: all pairs in one NS call
    _step_stacked_moe_megabatch(pairs_mb, ctx_mb)

    for (seq_gu, seq_d), (mb_gu, mb_d) in zip(pairs_seq, pairs_mb):
        torch.testing.assert_close(seq_gu.data, mb_gu.data)
        torch.testing.assert_close(seq_d.data, mb_d.data)


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_k4_tail_batch() -> None:
    """K=4 but only 3 pairs: the tail batch of 3 should be processed without error
    and parameters should be updated (not left at their initial values)."""
    E, H, I = 2, 6, 3

    pairs = [_make_pair(E, H, I, seed=i * 7) for i in range(3)]
    state: dict = {}
    ctx = _make_context(state, batch_split_expert_ns=True)

    initial_gu_data = [p[0].data.clone() for p in pairs]

    # Process as a single batch of 3 (tail)
    _step_stacked_moe_megabatch(pairs, ctx)

    # Parameters must have changed (NS update applied)
    for i, (gate_up, _) in enumerate(pairs):
        assert not torch.allclose(gate_up.data, initial_gu_data[i]), f"pair {i} gate_up unchanged after megabatch step"


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_active_mask_preserved() -> None:
    """Experts with zero gradient (inactive) must remain completely unchanged after
    a megabatch step -- weight should not be decayed or updated."""
    E, H, I = 4, 8, 4  # 4 experts; we'll zero out experts 1 and 3

    torch.manual_seed(99)
    gate_up = nn.Parameter(torch.randn(E, 2 * I, H))
    down = nn.Parameter(torch.randn(E, H, I))

    # Construct gradients with experts 1 and 3 completely zeroed (inactive)
    gate_up_grad = torch.randn(E, 2 * I, H)
    gate_up_grad[1] = 0.0
    gate_up_grad[3] = 0.0
    gate_up.grad = gate_up_grad.clone()

    down_grad = torch.randn(E, H, I)
    down_grad[1] = 0.0
    down_grad[3] = 0.0
    down.grad = down_grad.clone()

    # Save initial weights for inactive experts
    gate_up_init = gate_up.data.clone()
    down_init = down.data.clone()

    state: dict = {}
    ctx = _make_context(state, batch_split_expert_ns=True)

    _step_stacked_moe_megabatch([(gate_up, down)], ctx)

    # Inactive experts (1 and 3) must be unchanged
    for e in [1, 3]:
        torch.testing.assert_close(gate_up.data[e], gate_up_init[e])
        torch.testing.assert_close(down.data[e], down_init[e])

    # Active experts (0 and 2) must have changed
    for e in [0, 2]:
        assert not torch.allclose(gate_up.data[e], gate_up_init[e]), f"Active expert {e} gate_up unchanged"


@pytest.mark.L0
@pytest.mark.CPU
def test_step_stacked_expert_params_dispatch_megabatch() -> None:
    """step_stacked_expert_params with moe_megabatches=[[pair0, pair1]] (K=2)
    must produce the same result as calling _step_stacked_moe_megabatch directly."""
    E, H, I = 2, 8, 4

    pairs_direct = [_make_pair(E, H, I, seed=i + 10) for i in range(2)]
    pairs_dispatch = [_clone_pair(p) for p in pairs_direct]

    state_direct: dict = {}
    state_dispatch: dict = {}

    ctx_direct = _make_context(state_direct, batch_split_expert_ns=True)

    # Direct megabatch call
    _step_stacked_moe_megabatch(pairs_direct, ctx_direct)

    # Via step_stacked_expert_params with moe_megabatches
    step_stacked_expert_params(
        stacked_params=list({p for pair in pairs_dispatch for p in pair}),
        split_expert_pairs=[],
        split_expert_param_ids={id(p) for pair in pairs_dispatch for p in pair},
        optimizer_state=state_dispatch,
        param_to_name={},
        param_to_master={},
        master_weights=False,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        batch_split_expert_ns=True,
        base_lr_for=lambda p: 1e-3,
        weight_decay_for=lambda p: 0.1,
        adjusted_lr_for=lambda shape, lr: lr * 0.2 * math.sqrt(max(shape[:2])),
        moe_megabatches=[pairs_dispatch],  # one batch of K=2
    )

    for (d_gu, d_down), (dp_gu, dp_down) in zip(pairs_direct, pairs_dispatch):
        torch.testing.assert_close(d_gu.data, dp_gu.data)
        torch.testing.assert_close(d_down.data, dp_down.data)


@pytest.mark.L0
@pytest.mark.CPU
def test_create_moe_megabatches_groups_by_shape() -> None:
    """Pairs are grouped by shape, K follows the budget formula, and nothing is lost.

    Setup: Two shape groups, max_moe_expert_ns_matrices=12, world_size=2.
      Shape A (gate_up [4,8,8], down [4,4,8]): 4 pairs -> E_local=2, K=2 -> 2 batches
      Shape B (gate_up [4,16,16], down [4,8,16]): 2 pairs -> E_local=2, K=2 -> 1 batch
    Total: 3 megabatches.
    """
    E, H_A, I_A = 4, 8, 4
    E_B, H_B, I_B = 4, 16, 8

    pairs_A = [_make_pair(E, H_A, I_A, seed=i) for i in range(4)]
    pairs_B = [_make_pair(E_B, H_B, I_B, seed=i + 100) for i in range(2)]
    all_pairs = pairs_A + pairs_B

    megabatches = create_moe_megabatches(all_pairs, world_size=2, max_moe_expert_ns_matrices=12)

    # E_local = ceil(4/2) = 2, so K = 12 // (3*2) = 2 for both shapes.
    # Shape A: 4 pairs / K=2 = 2 batches; Shape B: 2 pairs / K=2 = 1 batch.
    assert len(megabatches) == 3, f"Expected 3 total megabatches, got {len(megabatches)}"
    for batch in megabatches:
        assert len(batch) <= 2, f"Expected batch size <= K=2, got {len(batch)}"

    # Every batch must be shape-homogeneous, which is what makes the torch.cat legal.
    for batch in megabatches:
        assert len({tuple(gate_up.shape) for gate_up, _ in batch}) == 1
        assert len({tuple(down.shape) for _, down in batch}) == 1

    # No pair may be dropped or duplicated by the grouping.
    assert sum(len(b) for b in megabatches) == len(all_pairs)

    # K=0 (the default) must degrade to one pair per NS round.
    assert len(create_moe_megabatches(all_pairs, world_size=2, max_moe_expert_ns_matrices=0)) == len(all_pairs)


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_survives_grad_alias_topology_change() -> None:
    """Expert updates must survive both supported FSDP gradient alias topologies.

    Gate and up always alias as halves of the fused gate_up gradient. Depending on
    how FSDP materializes gradients, ``down`` can use separate storage or share one
    flat per-layer buffer with gate_up. Shapes and strides are identical across the
    two cases. Role-separated compiled calls handle both without requiring
    AOTAutograd to reconstruct aliasing inputs from synthetic bases.
    """
    E, H, I = 2, 8, 4
    pairs = [_make_pair(E, H, I, seed=i) for i in range(2)]
    ctx = _make_context({}, batch_split_expert_ns=True)

    # Step 1: gate/up alias the fused gate_up gradient; down has separate storage.
    for gate_up, down in pairs:
        assert gate_up.grad.untyped_storage().data_ptr() != down.grad.untyped_storage().data_ptr()
    _step_stacked_moe_megabatch(pairs, ctx)

    # Step 2: gate, up and down all become views of one flat per-layer buffer, with
    # the same shapes and strides as step 1.
    for gate_up, down in pairs:
        split = gate_up.numel()
        flat = torch.randn(split + down.numel())
        gate_up.grad = flat[:split].view(E, 2 * I, H)
        down.grad = flat[split:].view(E, H, I)
        assert gate_up.grad.untyped_storage().data_ptr() == down.grad.untyped_storage().data_ptr()
    _step_stacked_moe_megabatch(pairs, ctx)

    for gate_up, down in pairs:
        assert torch.isfinite(gate_up.data).all()
        assert torch.isfinite(down.data).all()


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_pre_ns_calls_are_storage_disjoint_by_role() -> None:
    """Each compiled pre-NS call must contain one role and no aliased inputs."""
    E, H, I = 2, 8, 4
    pairs = [_make_pair(E, H, I, seed=i) for i in range(2)]
    ctx = _make_context({}, batch_split_expert_ns=True)
    call_shapes: list[list[tuple[int, ...]]] = []

    def fake_pre_ns(
        grads: list[torch.Tensor],
        momentum_buffers: list[torch.Tensor],
        momentum: float,
        nesterov: bool,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        del momentum, nesterov
        grad_storages = [grad.untyped_storage().data_ptr() for grad in grads]
        momentum_storages = [buffer.untyped_storage().data_ptr() for buffer in momentum_buffers]
        assert len(set(grad_storages)) == len(grad_storages)
        assert len(set(momentum_storages)) == len(momentum_storages)
        call_shapes.append([tuple(grad.shape) for grad in grads])
        active = [torch.ones(grad.shape[0], dtype=torch.bool) for grad in grads]
        return [grad.clone() for grad in grads], active

    with unittest.mock.patch(
        "cosmos_framework.trainer.optimization.aux_optimizer_utils.compute_pre_ns_updates_moe_expert",
        side_effect=fake_pre_ns,
    ):
        _step_stacked_moe_megabatch(pairs, ctx)

    assert call_shapes == [
        [(E, I, H), (E, I, H)],
        [(E, I, H), (E, I, H)],
        [(E, H, I), (E, H, I)],
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_apply_calls_are_storage_disjoint_by_role() -> None:
    """Each compiled apply call must contain one role and no aliased inputs."""
    E, H, I = 2, 8, 4
    pairs = [_make_pair(E, H, I, seed=i) for i in range(2)]
    ctx = _make_context({}, batch_split_expert_ns=True)
    call_shapes: list[list[tuple[int, ...]]] = []

    def fake_apply(
        local_params: list[torch.Tensor],  # [E,M,N] each
        orthos: list[torch.Tensor],  # [E,M,N] each
        actives: list[torch.Tensor],  # [E] each
        base_lrs: list[float | torch.Tensor],
        weight_decays: list[float],
        adjusted_lrs: list[float | torch.Tensor],
        masters: list[torch.Tensor | None],  # [E,M,N] each or None
    ) -> None:
        del orthos, actives, base_lrs, weight_decays, adjusted_lrs, masters
        param_storages = [param.untyped_storage().data_ptr() for param in local_params]
        assert len(set(param_storages)) == len(param_storages)
        call_shapes.append([tuple(param.shape) for param in local_params])

    with unittest.mock.patch(
        "cosmos_framework.trainer.optimization.aux_optimizer_utils.apply_stacked_expert_updates_batched",
        side_effect=fake_apply,
    ):
        _step_stacked_moe_megabatch(pairs, ctx)

    assert call_shapes == [
        [(E, I, H), (E, I, H)],
        [(E, I, H), (E, I, H)],
        [(E, H, I), (E, H, I)],
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_none_grad_pairs_excluded() -> None:
    """A pair where gate_up.grad and down.grad are both None should be skipped
    entirely: no error, and params remain unchanged."""
    E, H, I = 2, 8, 4

    torch.manual_seed(42)
    pair_no_grad = _make_pair(E, H, I, seed=0)
    pair_with_grad = _make_pair(E, H, I, seed=1)

    # Clear grads for the first pair
    pair_no_grad[0].grad = None
    pair_no_grad[1].grad = None

    init_gu_no_grad = pair_no_grad[0].data.clone()
    init_d_no_grad = pair_no_grad[1].data.clone()

    state: dict = {}
    ctx = _make_context(state, batch_split_expert_ns=True)

    # Run megabatch with both pairs; the None-grad pair should be a no-op
    _step_stacked_moe_megabatch([pair_no_grad, pair_with_grad], ctx)

    # None-grad pair must be completely unchanged
    torch.testing.assert_close(pair_no_grad[0].data, init_gu_no_grad)
    torch.testing.assert_close(pair_no_grad[1].data, init_d_no_grad)

    # The pair with grad must have changed (NS update applied)
    assert not torch.allclose(pair_with_grad[0].data, _make_pair(E, H, I, seed=1)[0].data), (
        "pair_with_grad gate_up was not updated"
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_pair_moe_gate_up_down_params_basic() -> None:
    """pair_moe_gate_up_down_params should correctly match gate_up_proj to down_proj."""
    E, H, I = 4, 8, 4

    gate_up = nn.Parameter(torch.randn(E, 2 * I, H))
    down = nn.Parameter(torch.randn(E, H, I))
    unrelated = nn.Parameter(torch.randn(E, H, H))  # some other expert param

    param_to_name: dict = {
        gate_up: "model.layers.0.mlp.experts.gate_up_proj",
        down: "model.layers.0.mlp.experts.down_proj",
        unrelated: "model.layers.0.mlp.experts.other_proj",
    }

    pairs = pair_moe_gate_up_down_params([gate_up, down, unrelated], param_to_name)

    assert len(pairs) == 1
    assert pairs[0][0] is gate_up
    assert pairs[0][1] is down


@pytest.mark.L0
@pytest.mark.CPU
def test_pair_moe_gate_up_down_params_shape_error() -> None:
    """pair_moe_gate_up_down_params must raise ValueError if shapes are inconsistent."""
    E, H, I = 4, 8, 4
    # Correct gate_up but wrong down (H mismatch)
    gate_up = nn.Parameter(torch.randn(E, 2 * I, H))
    down_wrong = nn.Parameter(torch.randn(E, H + 1, I))  # H+1 instead of H

    param_to_name: dict = {
        gate_up: "model.mlp.experts.gate_up_proj",
        down_wrong: "model.mlp.experts.down_proj",
    }

    with pytest.raises(ValueError, match="Shape mismatch"):
        pair_moe_gate_up_down_params([gate_up, down_wrong], param_to_name)


@pytest.mark.L0
@pytest.mark.CPU
def test_step_stacked_expert_params_backward_compat() -> None:
    """With moe_megabatches=None and split_expert_pairs=[], step_stacked_expert_params
    should behave identically to _step_one_stacked_expert_param called in a loop."""
    E, H = 3, 8

    torch.manual_seed(77)
    # Whole-param (not split) stacked expert: shape [E, H, H]
    p1 = nn.Parameter(torch.randn(E, H, H))
    p1.grad = torch.randn(E, H, H)
    p2 = nn.Parameter(p1.data.clone())
    p2.grad = p1.grad.clone()

    state_loop: dict = {}
    state_dispatch: dict = {}

    ctx_loop = _make_context(state_loop)

    # Reference: direct loop over _step_one_stacked_expert_param
    _step_one_stacked_expert_param(p1, ctx_loop)

    # Under test: via step_stacked_expert_params with no pairs and no megabatches
    step_stacked_expert_params(
        stacked_params=[p2],
        split_expert_pairs=[],
        split_expert_param_ids=set(),
        optimizer_state=state_dispatch,
        param_to_name={},
        param_to_master={},
        master_weights=False,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        batch_split_expert_ns=False,
        base_lr_for=lambda p: 1e-3,
        weight_decay_for=lambda p: 0.1,
        adjusted_lr_for=lambda shape, lr: lr * 0.2 * math.sqrt(max(shape[:2])),
        moe_megabatches=None,
    )

    torch.testing.assert_close(p1.data, p2.data)


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_profile_phases_annotated() -> None:
    """profile_phases=True must emit matching record_function and NVTX phase names."""
    E, H, I = 2, 6, 3
    pair = _make_pair(E, H, I, seed=55)
    state: dict = {}

    with (
        unittest.mock.patch("torch.profiler.record_function") as mock_rf,
        unittest.mock.patch("torch.cuda.nvtx.range") as mock_nvtx,
    ):
        mock_rf.side_effect = lambda name: contextlib.nullcontext()
        mock_nvtx.side_effect = lambda name: contextlib.nullcontext()

        ctx = _make_context(state, batch_split_expert_ns=True, profile_phases=True)
        _step_stacked_moe_megabatch([pair], ctx)

    expected_names = {"moe.megabatch.pre_ns", "moe.megabatch.ns", "moe.megabatch.apply"}
    rf_names = {call.args[0] for call in mock_rf.call_args_list}
    assert rf_names == expected_names, f"record_function names must match the megabatch phases; got {rf_names}"
    nvtx_names = {call.args[0] for call in mock_nvtx.call_args_list}
    assert nvtx_names == expected_names, "NVTX names must match the megabatch phases"
    assert rf_names == nvtx_names, "NVTX and record_function names must match"


@pytest.mark.L0
@pytest.mark.CPU
def test_megabatch_shape_assertion_fires() -> None:
    """_step_stacked_moe_megabatch must raise AssertionError when pairs have different
    [H, I] shapes (i.e. the shape-grouping invariant was violated by the caller)."""
    E, H1, I1 = 2, 8, 4
    E, H2, I2 = 2, 6, 3  # different H, I

    pair_a = _make_pair(E, H1, I1, seed=1)
    pair_b = _make_pair(E, H2, I2, seed=2)

    state: dict = {}
    ctx = _make_context(state, batch_split_expert_ns=True)

    with pytest.raises(AssertionError, match="Shape mismatch"):
        _step_stacked_moe_megabatch([pair_a, pair_b], ctx)
