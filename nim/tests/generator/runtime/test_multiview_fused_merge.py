# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The multiview fused indexed-merge kernel on a GPU, in the engine image."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
attention = pytest.importorskip("vllm_omni.diffusion.models.cosmos3.multiview_maskless_attention")


def test_fused_indexed_merge_matches_compiled_recurrence_and_fp64_oracle() -> None:
    for dtype in (torch.float16, torch.bfloat16):
        _check_fused_indexed_merge(dtype)


def _check_fused_indexed_merge(dtype: torch.dtype) -> None:
    # Cross both the baseline's 8192-row chunk boundary and the Triton tile.
    generator = torch.Generator(device="cuda").manual_seed(613)
    rows, total_rows, heads, head_dim = 8195, 8231, 32, 128
    indices = torch.randperm(total_rows, generator=generator, device="cuda")[:rows]
    out = torch.randn(
        rows,
        heads,
        head_dim,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    # FlashAttention returns head-major LSE; production passes its transposed,
    # noncontiguous [rows, heads] view directly to the fused kernel.
    lse = (
        torch.randn(
            heads,
            rows,
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        * 4
    ).T
    lse[0], lse[1] = -10000, 10000

    initialized = torch.full(
        (total_rows, heads, head_dim), -17.0, device="cuda", dtype=torch.float32
    )
    initialized_lse = torch.full(
        (total_rows, heads), -19.0, device="cuda", dtype=torch.float32
    )
    assert attention.try_fused_indexed_merge_(
        initialized,
        initialized_lse,
        out,
        lse,
        indices,
        initialize=True,
        identity=False,
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        initialized.index_select(0, indices),
        out.float(),
        atol=0,
        rtol=0,
        equal_nan=True,
    )
    torch.testing.assert_close(
        initialized_lse.index_select(0, indices), lse, atol=0, rtol=0
    )
    untouched = torch.ones(total_rows, device="cuda", dtype=torch.bool)
    untouched[indices] = False
    assert torch.equal(
        initialized[untouched], torch.full_like(initialized[untouched], -17.0)
    )
    assert torch.equal(
        initialized_lse[untouched],
        torch.full_like(initialized_lse[untouched], -19.0),
    )

    acc = torch.randn(
        total_rows,
        heads,
        head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    )
    acc_lse = (
        torch.randn(
            total_rows,
            heads,
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        * 4
    )
    old_out = acc.index_select(0, indices)
    old_lse = acc_lse.index_select(0, indices)
    expected_acc, expected_lse = acc.clone(), acc_lse.clone()
    selected_acc, selected_lse = attention._merge_step_for(acc.device)(
        old_out, old_lse, out, lse
    )
    expected_acc.index_copy_(0, indices, selected_acc)
    expected_lse.index_copy_(0, indices, selected_lse)

    assert attention.try_fused_indexed_merge_(
        acc,
        acc_lse,
        out,
        lse,
        indices,
        initialize=False,
        identity=False,
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(acc, expected_acc, atol=0, rtol=0)
    torch.testing.assert_close(acc_lse, expected_lse, atol=0, rtol=0)
    assert torch.equal(acc[untouched], expected_acc[untouched])
    assert torch.equal(acc_lse[untouched], expected_lse[untouched])

    oracle_lse = torch.logaddexp(old_lse.double(), lse.double())
    oracle_weight = torch.exp(lse.double() - oracle_lse).unsqueeze(-1)
    oracle_out = old_out.double() + oracle_weight * (
        out.double() - old_out.double()
    )
    torch.testing.assert_close(
        selected_acc.double(), oracle_out, atol=2e-6, rtol=2e-6
    )
    torch.testing.assert_close(
        selected_lse.double(), oracle_lse, atol=2e-6, rtol=2e-6
    )

    # Production all-view plans use indexed passes, so cover the native
    # identity launch explicitly as a separate geometry within this case.
    identity_rows = 259
    identity_acc = old_out[:identity_rows].clone()
    identity_lse = old_lse[:identity_rows].clone()
    identity_out = out[:identity_rows]
    identity_branch_lse = lse[:identity_rows]
    identity_expected, identity_expected_lse = attention._merge_step_for(
        acc.device
    )(
        identity_acc.clone(),
        identity_lse.clone(),
        identity_out,
        identity_branch_lse,
    )
    identity_indices = torch.arange(
        identity_rows, device="cuda", dtype=torch.int32
    )
    assert attention.try_fused_indexed_merge_(
        identity_acc,
        identity_lse,
        identity_out,
        identity_branch_lse,
        identity_indices,
        initialize=False,
        identity=True,
    )
    torch.testing.assert_close(identity_acc, identity_expected, atol=0, rtol=0)
    torch.testing.assert_close(
        identity_lse, identity_expected_lse, atol=0, rtol=0
    )


def test_fused_indexed_merge_preserves_absent_branch() -> None:
    # An empty later branch has LSE=-inf and may carry undefined backend output.
    acc = torch.randn(3, 2, 8, device="cuda")
    acc_lse = torch.randn(3, 2, device="cuda")
    expected_acc, expected_lse = acc.clone(), acc_lse.clone()
    out = torch.full(
        (1, 2, 8), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    lse = torch.full((1, 2), -float("inf"), device="cuda")
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)

    assert attention.try_fused_indexed_merge_(
        acc,
        acc_lse,
        out,
        lse,
        indices,
        initialize=False,
        identity=False,
    )
    torch.testing.assert_close(acc, expected_acc, atol=0, rtol=0)
    torch.testing.assert_close(acc_lse, expected_lse, atol=0, rtol=0)

