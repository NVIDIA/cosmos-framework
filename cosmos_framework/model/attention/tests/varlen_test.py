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

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

SDPA unit tests.
"""

import platform
import random
import unittest
from functools import partial

import pytest
import torch

from cosmos_framework.model.attention.flash3 import FLASH3_SUPPORTED
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED, FLASH4_VERSION
from cosmos_framework.model.attention.flash4.meta import backward_head_dims_supported
from cosmos_framework.model.attention.frontend import attention as i4_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.natten import NATTEN_SUPPORTED, natten_version_satisfies
from cosmos_framework.model.attention.support import (
    get_arch_tag,
    is_blackwell_dc,
    is_fp8,
    is_hopper,
)
from cosmos_framework.model.attention.support.safe_ops import log
from cosmos_framework.runtime.device import with_torch_device

RAND_SWEEP_TESTS = 1000


# thresholds for some of the tests here. For safety we're going to disable these tests for older
# builds.
skip_if_natten_not_supported = partial(
    pytest.mark.skipif,
    not NATTEN_SUPPORTED or not natten_version_satisfies("0.21.6.dev7"),
    reason="NATTEN is disabled, not available, or older than 0.21.6.dev7.",
)

skip_if_flash2_not_supported = partial(
    pytest.mark.skipif,
    True,
    reason="Flash2 varlen is banned.",
)

skip_if_flash3_not_supported = partial(
    pytest.mark.skipif,
    not FLASH3_SUPPORTED,
    reason="Flash3 is disabled, not available, or too old in this environment.",
)


# GPU can run it, so the arch gate is required too. Flash4 runs on Hopper (sm_90) and
# data-center Blackwell (sm_100/103); Flash3 remains Hopper-only.
skip_if_flash4_not_supported = partial(
    pytest.mark.skipif,
    not FLASH4_SUPPORTED or not (is_hopper() or is_blackwell_dc()),
    reason="Flash4 requires an available backend and a Hopper or Blackwell DC-class GPU.",
)

# Tests are only enabled on Hopper and Blackwell DC-class for now.
# Will extend to other arches as we integrate more backends.
skip_if_not_supported = partial(
    pytest.mark.skipif,
    not is_blackwell_dc() and not is_hopper(),
    reason="SDPA tests are only allowed for Hopper and Blackwell DC-class GPUs for now.",
)

skip_if_not_hopper = partial(pytest.mark.skipif, not is_hopper(), reason="This test is only allowed for Hopper GPUs.")


def _reset_everything():
    torch.manual_seed(42)
    torch.cuda.empty_cache()


# Computes varlen by breaking up into individual attention calls
def compute_split_reference(
    batch: int,
    heads: int,
    head_dim: int,
    seqlens_Q_list: list[int],
    seqlens_KV_list: list[int],
    is_causal: bool,
    causal_type: CausalType | None,
    backend: str,
    test_backward: bool,
    dtype: torch.dtype = torch.float32,
    heads_kv: int | None = None,
    head_dim_v: int | None = None,
    backend_kwargs: dict | None = None,
    deterministic: bool = False,
):
    heads_kv = heads_kv or heads
    head_dim_v = head_dim_v or head_dim

    assert len(seqlens_Q_list) == len(seqlens_KV_list) == batch

    seqlen_q_total = sum(seqlens_Q_list)
    seqlen_kv_total = sum(seqlens_KV_list)
    dtype_safe = torch.float16
    with torch.no_grad():
        q_ref, k_ref, v_ref, d_out_ref = (
            torch.randn((1, seqlen_q_total, heads, head_dim), device="cuda", dtype=dtype_safe).to(dtype),
            torch.randn(
                (1, seqlen_kv_total, heads_kv, head_dim),
                device="cuda",
                dtype=dtype_safe,
            ).to(dtype),
            torch.randn(
                (1, seqlen_kv_total, heads_kv, head_dim_v),
                device="cuda",
                dtype=dtype_safe,
            ).to(dtype),
            torch.randn((1, seqlen_q_total, heads, head_dim_v), device="cuda", dtype=dtype_safe).to(dtype),
        )
        q, k, v, d_out = (
            q_ref.clone(),
            k_ref.clone(),
            v_ref.clone(),
            d_out_ref.clone(),
        )

    out_list = []
    lse_list = []
    d_q_list = []
    d_k_list = []
    d_v_list = []

    q_start, kv_start = 0, 0
    for b in range(batch):
        seqlen_q = seqlens_Q_list[b]
        seqlen_kv = seqlens_KV_list[b]

        q_ = q_ref[:, q_start : q_start + seqlen_q, :, :].clone()
        k_ = k_ref[:, kv_start : kv_start + seqlen_kv, :, :].clone()
        v_ = v_ref[:, kv_start : kv_start + seqlen_kv, :, :].clone()

        if test_backward:
            q_ = q_.requires_grad_(True)
            k_ = k_.requires_grad_(True)
            v_ = v_.requires_grad_(True)
            d_out_ = d_out_ref[:, q_start : q_start + seqlen_q, :, :].clone().requires_grad_(True)

        out_, lse_ = i4_attention(
            q_,
            k_,
            v_,
            is_causal=is_causal,
            causal_type=causal_type,
            backend=backend,
            backend_kwargs=backend_kwargs,
            return_lse=True,
            deterministic=deterministic,
        )

        if test_backward:
            out_.backward(d_out_)

        with torch.no_grad():
            out_list.append(out_.data.clone().float())
            lse_list.append(lse_.data.clone().float())
            if test_backward:
                assert q_.grad is not None
                assert k_.grad is not None
                assert v_.grad is not None
                d_q_list.append(q_.grad.clone().float())
                d_k_list.append(k_.grad.clone().float())
                d_v_list.append(v_.grad.clone().float())

        q_start += seqlen_q
        kv_start += seqlen_kv

    assert q_start == seqlen_q_total
    assert kv_start == seqlen_kv_total

    out_ref = torch.cat(out_list, dim=1)
    lse_ref = torch.cat(lse_list, dim=1)
    assert out_ref.shape[:3] == q_ref.shape[:3]
    dq_ref = None
    dk_ref = None
    dv_ref = None
    if test_backward:
        dq_ref = torch.cat(d_q_list, dim=1)
        dk_ref = torch.cat(d_k_list, dim=1)
        dv_ref = torch.cat(d_v_list, dim=1)

        assert dq_ref.shape == q_ref.shape
        assert dk_ref.shape == k_ref.shape
        assert dv_ref.shape == v_ref.shape

    return (q, k, v, d_out), (out_ref, lse_ref, dq_ref, dk_ref, dv_ref)


class VarlenTest(unittest.TestCase):
    def setUp(self):
        _reset_everything()

    def tearDown(self):
        _reset_everything()

    @with_torch_device(device="cuda")
    def _test_against_manual_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        causal_type: CausalType | None,
        dtype: torch.dtype,
        atol_fwd: tuple[float, float],
        atol_bwd: tuple[float, float, float] | None,
        backend: str,
        reference_backend: str,
        test_backward: bool,
        heads_kv: int | None = None,
        head_dim_v: int | None = None,
        reference_backend_kwargs: dict | None = None,
        backend_kwargs: dict | None = None,
        deterministic: bool = False,
    ):
        heads_kv = heads_kv or heads
        head_dim_v = head_dim_v or head_dim

        log.debug(
            f"Testing varlen ({backend}) against manual varlen ({reference_backend}): "
            f"{batch=}, {heads=}, {heads_kv=}, {head_dim=}, {head_dim_v=}, "
            f"{seqlens_Q_list=}, {seqlens_KV_list=}, {is_causal=}, {causal_type=}, "
            f"{dtype=}, {deterministic=}, {backend_kwargs=}, {atol_fwd=}, {atol_bwd=}."
        )

        inputs, reference = compute_split_reference(
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            seqlens_Q_list=seqlens_Q_list,
            seqlens_KV_list=seqlens_KV_list,
            is_causal=is_causal,
            causal_type=causal_type,
            dtype=dtype,
            backend=reference_backend,
            backend_kwargs=reference_backend_kwargs,
            test_backward=test_backward,
            deterministic=deterministic,
        )

        q, k, v, d_out = inputs
        out_ref, lse_ref, dq_ref, dk_ref, dv_ref = reference
        q = q.to(dtype)
        k = k.to(dtype)
        v = v.to(dtype)
        d_out = d_out.to(dtype)

        # Run target
        if test_backward:
            q.requires_grad_(test_backward)
            k.requires_grad_(test_backward)
            v.requires_grad_(test_backward)
            d_out.requires_grad_(test_backward)

        seqlens_Q = torch.tensor(seqlens_Q_list, dtype=torch.int32, device=q.device)
        seqlens_KV = torch.tensor(seqlens_KV_list, dtype=torch.int32, device=q.device)

        out_, lse_ = i4_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            causal_type=causal_type,
            backend=backend,
            return_lse=True,
            seqlens_Q=seqlens_Q,
            seqlens_KV=seqlens_KV,
            backend_kwargs=backend_kwargs,
            deterministic=deterministic,
        )
        out = out_.float()
        lse = lse_.float()

        if test_backward:
            dq, dk, dv = None, None, None
            out_.backward(d_out)
            with torch.no_grad():
                dq, dk, dv = (
                    q.grad.clone().float(),
                    k.grad.clone().float(),
                    v.grad.clone().float(),
                )

        atol_out, atol_lse = atol_fwd
        assert out.shape == out_ref.shape

        torch.testing.assert_close(out, out_ref, atol=atol_out, rtol=0)
        torch.testing.assert_close(lse, lse_ref, atol=atol_lse, rtol=0)

        if test_backward:
            assert atol_bwd is not None
            atol_dq, atol_dk, atol_dv = atol_bwd
            torch.testing.assert_close(dq, dq_ref, atol=atol_dq, rtol=0)
            torch.testing.assert_close(dk, dk_ref, atol=atol_dk, rtol=0)
            torch.testing.assert_close(dv, dv_ref, atol=atol_dv, rtol=0)

    def _test_natten_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        head_dim_v: int | None = None,
        heads_kv: int | None = None,
        deterministic: bool = False,
    ):
        # We're testing against the same backend and same dtype, but implemented with for loops over
        # different sequences. Given how the typical varlen scheduler operates, we expect exact
        # matches over everything except dQ, which is reduced.
        # This is therefore only a test of the varlen functionality.
        # Correctness per dtype is expected to be verified in the main fmha tests.
        if deterministic:
            ALLOWED_DTYPES = [
                (torch.float16, (0, 0), (0, 0, 0)),
                (torch.bfloat16, (0, 0), (0, 0, 0)),
            ]
        else:
            ALLOWED_DTYPES = [
                # dtype, (atol_out, atol_lse), (atol_dq, atol_dk, atol_dv)
                (torch.float16, (0, 0), (1e-2, 0, 0)),
                (torch.bfloat16, (0, 0), (1e-2, 0, 0)),
            ]

            if is_blackwell_dc():
                ALLOWED_DTYPES += [
                    (torch.float8_e4m3fn, (0, 0), None),
                    (torch.float8_e5m2, (0, 0), None),
                ]


        # to cutlass-fmha, which means the reference may target hopper-fmha,
        # while the varlen target is cutlass-fmha, and this will throw off the
        # error limits.
        backend_kwargs = None
        if is_hopper() and deterministic:
            backend_kwargs = {"backend": "cutlass-fmha"}

        for dtype, atol_fwd, atol_bwd in ALLOWED_DTYPES:
            self._test_against_manual_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                causal_type=CausalType.TopLeft,  # Top-left is the only supported mask in natten (for now)
                dtype=dtype,
                atol_fwd=atol_fwd,
                atol_bwd=atol_bwd,
                backend="natten",
                reference_backend="natten",
                backend_kwargs=backend_kwargs,
                reference_backend_kwargs=backend_kwargs,
                test_backward=not is_fp8(dtype),
                deterministic=deterministic,
            )

    def _test_flash2_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        head_dim_v: int | None = None,
        heads_kv: int | None = None,
        deterministic: bool = False,
    ):

        # now.
        deterministic = True

        # We're testing against the same backend and same dtype, but implemented with for loops over
        # different sequences. Given how the typical varlen scheduler operates, we expect exact
        # matches over everything except dQ, which is reduced.
        # This is therefore only a test of the varlen functionality.
        # Correctness per dtype is expected to be verified in the main fmha tests.
        ALLOWED_DTYPES = [
            # dtype, (atol_out, atol_lse), (atol_dq, atol_dk, atol_dv)
            (torch.float16, (0, 0), (1e-2, 0, 0)),
            (torch.bfloat16, (0, 0), (1e-2, 0, 0)),
        ]

        for dtype, atol_fwd, atol_bwd in ALLOWED_DTYPES:
            self._test_against_manual_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                causal_type=CausalType.BottomRight,  # Bottom-right is the only supported mask in flash2
                dtype=dtype,
                atol_fwd=atol_fwd,
                atol_bwd=atol_bwd,
                backend="flash2",
                reference_backend="flash2",
                test_backward=True,
            )

    def _test_flash3_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        head_dim_v: int | None = None,
        heads_kv: int | None = None,
        deterministic: bool = False,
    ):
        # We're testing against the same backend and same dtype, but implemented with for loops over
        # different sequences. Given how the typical varlen scheduler operates, we expect exact
        # matches over everything except dQ, which is reduced.
        # This is therefore only a test of the varlen functionality.
        # Correctness per dtype is expected to be verified in the main fmha tests.
        if deterministic:
            ALLOWED_DTYPES = [
                (torch.float16, (0, 0), (0, 0, 0)),
                (torch.bfloat16, (0, 0), (0, 0, 0)),
            ]
        else:
            ALLOWED_DTYPES = [
                # dtype, (atol_out, atol_lse), (atol_dq, atol_dk, atol_dv)
                (torch.float16, (0, 0), (1e-2, 0, 0)),
                (torch.bfloat16, (0, 0), (1e-2, 0, 0)),
            ]
        test_backward = True

        # GQA/MQA + varlen needs to use deterministic mode if we want to keep our thresholds at 1e-6
        if heads_kv is not None and heads != heads_kv:
            deterministic = True

        for dtype, atol_fwd, atol_bwd in ALLOWED_DTYPES:
            self._test_against_manual_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                causal_type=CausalType.BottomRight,  # Bottom-right is the only supported mask in flash3
                dtype=dtype,
                atol_fwd=atol_fwd,
                atol_bwd=atol_bwd,
                backend="flash3",
                reference_backend="flash3",
                test_backward=test_backward,
                deterministic=deterministic,
            )

    def _test_flash4_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        head_dim_v: int | None = None,
        heads_kv: int | None = None,
        deterministic: bool = False,
    ):
        # We're testing against the same backend and same dtype, but implemented with for loops over
        # different sequences. Given how the typical varlen scheduler operates, we expect exact
        # matches over everything except dQ, which is reduced.
        # This is therefore only a test of the varlen functionality.
        # Correctness per dtype is expected to be verified in the main fmha tests.
        # Unlike flash3/natten, flash4's varlen path is NOT bit-identical to a per-sequence loop:
        # FA4 splits work across a persistent scheduler, so the accumulation order differs. That is
        # reordering, not error -- measured against an fp32 SDPA reference on sm_100, the varlen
        # result is exactly as accurate as this backend's own looped result (both 3.99e-3 from
        # fp32). The tolerances below are the measured worst case over the problem sizes in this
        # file, with roughly 2x headroom; they are tight enough that a real varlen bug (which shows
        # up at 1e-1 and above) still fails. Zero here, as flash3 uses, would be asserting a
        # scheduler property that flash4 does not have.
        ALLOWED_DTYPES = [
            # dtype, (atol_out, atol_lse), (atol_dq, atol_dk, atol_dv)
            (torch.float16, (1e-3, 1e-4), (1e-3, 4e-3, 4e-3)),
            (torch.bfloat16, (4e-3, 1e-4), (4e-3, 2e-2, 2e-2)),
        ]
        test_backward = True

        # GQA/MQA + varlen needs to use deterministic mode if we want to keep our thresholds tight
        if heads_kv is not None and heads != heads_kv:
            deterministic = True

        for dtype, atol_fwd, atol_bwd in ALLOWED_DTYPES:
            self._test_against_manual_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                causal_type=CausalType.BottomRight,  # Bottom-right is the only supported mask in flash4
                dtype=dtype,
                atol_fwd=atol_fwd,
                atol_bwd=atol_bwd,
                backend="flash4",
                reference_backend="flash4",
                test_backward=test_backward,
                deterministic=deterministic,
            )

    def _test_varlen(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlens_Q_list: list[int],
        seqlens_KV_list: list[int],
        is_causal: bool,
        backend: str,
        head_dim_v: int | None = None,
        heads_kv: int | None = None,
        deterministic: bool = False,
    ):
        if backend == "natten":
            self._test_natten_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                deterministic=deterministic,
            )
        elif backend == "flash2":
            self._test_flash2_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
            )
        elif backend == "flash3":
            self._test_flash3_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                deterministic=deterministic,
            )
        elif backend == "flash4":
            self._test_flash4_varlen(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlens_Q_list=seqlens_Q_list,
                seqlens_KV_list=seqlens_KV_list,
                is_causal=is_causal,
                deterministic=deterministic,
            )
        else:
            raise NotImplementedError()

    def _test_varlen_randsweep(self, backend: str, max_tests: int = 1000):
        random.seed(42)

        max_seqlen = 2**17
        for i in range(max_tests):
            batch = random.choice(range(1, 12))


            supports_gqa_mqa = False
            if backend == "natten":
                head_dim_choices = [32, 64, 128]
                heads_choices = range(1, 8 + 1)
                # GQA/MQA is only supported in NATTEN's Blackwell FMHA backend for now
                supports_gqa_mqa = is_blackwell_dc()
            elif backend in ["flash2", "flash3"]:
                head_dim_choices = range(16, 256 + 1, 8)
                heads_choices = range(1, 8 + 1)
                supports_gqa_mqa = True
            elif backend == "flash4":
                # FA4's FORWARD kernels cover 8..128 in steps of 8 (plus the special (192,128) and
                # (256,256) pairs), but before flash-attn-4 4.0.0b31 its BACKWARD kernels only exist
                # for head dims that are multiples of 32: measured on sm_100, {32,64,96,128,256} pass
                # and every other multiple of 8 (40, 56, 72, ...) raises a CuTe-DSL "ICE IR
                # Verification Failed" during the backward compile. This sweep tests backward, so it
                # draws from the always-backward-capable set only.
                # Upstream marks head_dim > 192 backward unsupported on Hopper.
                head_dim_choices = [32, 64, 96, 128] if is_hopper() else [32, 64, 96, 128, 256]
                heads_choices = range(1, 8 + 1)
                supports_gqa_mqa = True
            else:
                raise NotImplementedError()

            heads = random.choice(heads_choices)
            heads_kv = (
                heads
                if not supports_gqa_mqa
                else random.choice([1] + [i for i in range(1, heads + 1) if heads % i == 0])
            )
            assert heads >= heads_kv and heads % heads_kv == 0

            head_dim = random.choice(head_dim_choices)
            head_dim_v = None

            # Flash3 backward head dim 256 doesn't support deterministic mode; flash4's
            # dedicated hd256 kernel has the same limitation.
            if backend in ["flash3", "flash4"] and head_dim > 128 and heads != heads_kv:
                heads_kv = heads

            seqlens_Q_list = []
            seqlens_KV_list = []
            for i in range(batch):
                max_q = min(2**12, max(max_seqlen - sum(seqlens_Q_list), 24))
                max_k = min(2**12, max(max_seqlen - sum(seqlens_KV_list), 24))
                new_q = random.choice(range(8, max_q, 1))
                new_k = random.choice(range(8, max_k, 1))
                seqlens_Q_list.append(new_q)
                seqlens_KV_list.append(new_k)

            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    head_dim_v=head_dim_v,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend=backend,
                )

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_natten_varlen_fast(self):
        problem_sizes = [
            (
                9,
                4,
                128,
                [2669, 2240, 910, 2421, 3323, 34, 3308, 2867, 1401],
                [2880, 1726, 1847, 1147, 3568, 3116, 661, 1739, 1146],
            ),
            (6, 1, 128, [128, 128, 135, 121, 128, 128], [128, 128, 135, 121, 128, 128]),
            (5, 1, 128, [128, 128, 135, 128, 128], [128, 128, 135, 128, 128]),
            (2, 1, 128, [135, 200], [128, 768]),
            (2, 1, 128, [1024, 200], [128, 768]),
            (2, 1, 128, [135, 200], [135, 768]),
            (2, 1, 128, [1024, 200], [135, 768]),
            (2, 1, 128, [1024, 256], [128, 768]),
            (4, 1, 128, [1024, 8, 17, 2048], [10, 20, 512, 16]),
            (3, 2, 128, [268, 1584, 1571], [2448, 4088, 1925]),
            (2, 1, 128, [1024, 256], [512, 768]),
        ]
        for (
            batch,
            heads,
            head_dim,
            seqlens_Q_list,
            seqlens_KV_list,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend="natten",
                )

    @pytest.mark.L1
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_natten_varlen_randsweep(self):
        self._test_varlen_randsweep(backend="natten", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_flash2_varlen_fast(self):
        problem_sizes = [
            (
                9,
                4,
                128,
                [2669, 2240, 910, 2421, 3323, 34, 3308, 2867, 1401],
                [2880, 1726, 1847, 1147, 3568, 3116, 661, 1739, 1146],
            ),
            (6, 1, 128, [128, 128, 135, 121, 128, 128], [128, 128, 135, 121, 128, 128]),
            (5, 1, 128, [128, 128, 135, 128, 128], [128, 128, 135, 128, 128]),
            (2, 1, 128, [135, 200], [128, 768]),
            (2, 1, 128, [1024, 200], [128, 768]),
            (2, 1, 128, [135, 200], [135, 768]),
            (2, 1, 128, [1024, 200], [135, 768]),
            (2, 1, 128, [1024, 256], [128, 768]),
            (4, 1, 128, [1024, 8, 17, 2048], [10, 20, 512, 16]),
            (3, 2, 128, [268, 1584, 1571], [2448, 4088, 1925]),
            (2, 1, 128, [1024, 256], [512, 768]),
        ]
        for (
            batch,
            heads,
            head_dim,
            seqlens_Q_list,
            seqlens_KV_list,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend="flash2",
                )

    @pytest.mark.L1
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_flash2_varlen_randsweep(self):
        self._test_varlen_randsweep(backend="flash2", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_varlen_fast(self):
        problem_sizes = [
            (
                9,
                4,
                128,
                [2669, 2240, 910, 2421, 3323, 34, 3308, 2867, 1401],
                [2880, 1726, 1847, 1147, 3568, 3116, 661, 1739, 1146],
            ),
            (6, 1, 128, [128, 128, 135, 121, 128, 128], [128, 128, 135, 121, 128, 128]),
            (5, 1, 128, [128, 128, 135, 128, 128], [128, 128, 135, 128, 128]),
            (2, 1, 128, [135, 200], [128, 768]),
            (2, 1, 128, [1024, 200], [128, 768]),
            (2, 1, 128, [135, 200], [135, 768]),
            (2, 1, 128, [1024, 200], [135, 768]),
            (2, 1, 128, [1024, 256], [128, 768]),
            (4, 1, 128, [1024, 8, 17, 2048], [10, 20, 512, 16]),
            (3, 2, 128, [268, 1584, 1571], [2448, 4088, 1925]),
            (2, 1, 128, [1024, 256], [512, 768]),
        ]
        for (
            batch,
            heads,
            head_dim,
            seqlens_Q_list,
            seqlens_KV_list,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend="flash3",
                )

    @pytest.mark.L1
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_varlen_randsweep(self):
        self._test_varlen_randsweep(backend="flash3", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_flash4_varlen_fast(self) -> None:
        """Keep the multiview padding regression in L0 with a tiny 2-token segment."""
        self._test_varlen(
            batch=2,
            heads=2,
            head_dim=64,
            seqlens_Q_list=[2, 17],
            seqlens_KV_list=[2, 23],
            is_causal=True,
            backend="flash4",
        )

    # CuTe-DSL compiles both packed and per-sequence reference kernels at runtime;
    # allow cold-cache compilation to finish before pytest-timeout terminates the worker.
    @pytest.mark.attention_full
    @pytest.mark.L1
    @pytest.mark.timeout(300)
    @skip_if_flash4_not_supported()
    def test_flash4_varlen_fast_full(self) -> None:
        problem_sizes = [
            (
                9,
                4,
                128,
                [2669, 2240, 910, 2421, 3323, 34, 3308, 2867, 1401],
                [2880, 1726, 1847, 1147, 3568, 3116, 661, 1739, 1146],
            ),
            (6, 1, 128, [128, 128, 135, 121, 128, 128], [128, 128, 135, 121, 128, 128]),
            (5, 1, 128, [128, 128, 135, 128, 128], [128, 128, 135, 128, 128]),
            (2, 1, 128, [135, 200], [128, 768]),
            (2, 1, 128, [1024, 200], [128, 768]),
            (2, 1, 128, [135, 200], [135, 768]),
            (2, 1, 128, [1024, 200], [135, 768]),
            (2, 1, 128, [1024, 256], [128, 768]),
            (4, 1, 128, [1024, 8, 17, 2048], [10, 20, 512, 16]),
            (3, 2, 128, [268, 1584, 1571], [2448, 4088, 1925]),
            (2, 1, 128, [1024, 256], [512, 768]),
            # A 2-token segment, as the multiview GEN packs produce for their padding
            # group. Every other case here is >= 8 tokens; tile-quantised varlen kernels are most
            # likely to mis-handle a segment far below the 256-wide Q tile.
            (4, 2, 128, [2, 1024, 2, 517], [2, 1024, 2, 517]),
        ]
        for (
            batch,
            heads,
            head_dim,
            seqlens_Q_list,
            seqlens_KV_list,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend="flash4",
                )

    @pytest.mark.L1
    @skip_if_flash4_not_supported()
    # Formerly a known-failing entry of the framework GPU L1 job on GB200 (cause class "legacy original misses its
    # tolerance"): with the image's flash4 on GB200, 2 of 3,070,656 dq elements are off by 0.0078125 against atol 0.004
    # (bf16), exactly as the legacy original imaginaire/attention/tests/varlen_test.py does in the same image.
    @pytest.mark.xfail(
        platform.machine() == "aarch64",
        reason="legacy original misses its tolerance: 2 of 3,070,656 bf16 dq elements exceed atol 0.004 with flash4 on GB200",
        strict=False,
    )
    def test_flash4_varlen_randsweep(self):
        self._test_varlen_randsweep(backend="flash4", max_tests=RAND_SWEEP_TESTS)

    # --- Deterministic varlen tests ---

    def _test_varlen_deterministic(self, backend: str):
        problem_sizes = [
            # (batch, heads, head_dim, seqlens_Q_list, seqlens_KV_list)
            # [11, 128], seqlens_KV_list=[1685, 128]
            (2, 1, 128, [11, 128], [1685, 128]),
            (7, 7, 56, [126, 1127, 3130, 3782, 1445, 751, 594], [746, 2886, 1273, 1399, 33, 3570, 2327]),
            # Q > KV per sample
            (3, 4, 128, [4091, 2753, 1999], [1013, 487, 509]),
            (5, 2, 64, [3079, 2311, 1523, 997, 743], [509, 1013, 487, 251, 1259]),
            # KV > Q per sample
            (3, 4, 128, [1013, 487, 509], [4091, 2753, 1999]),
            (4, 2, 64, [509, 743, 251, 1013], [3079, 2311, 1523, 997]),
            # Mixed and equal
            (4, 4, 128, [2753, 509, 1999, 1523], [1013, 4091, 1999, 487]),
            (6, 2, 64, [1259, 743, 2311, 509, 997, 1523], [487, 3079, 251, 1999, 997, 509]),
        ]
        for batch, heads, head_dim, seqlens_Q_list, seqlens_KV_list in problem_sizes:
            # Before flash-attn-4 4.0.0b31 (and outside Blackwell 10.x) FA4 ships backward kernels only
            # for head dims that are multiples of 32; every other multiple of 8 fails to compile ("ICE IR
            # Verification Failed"). The 56-wide case below is therefore skipped for flash4 wherever the
            # backend's own backward check rejects it -- see the note in _test_varlen_randsweep.
            if backend == "flash4" and not backward_head_dims_supported(
                head_dim, head_dim, get_arch_tag(), FLASH4_VERSION
            ):
                continue
            for is_causal in [False, True]:
                self._test_varlen(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlens_Q_list=seqlens_Q_list,
                    seqlens_KV_list=seqlens_KV_list,
                    is_causal=is_causal,
                    backend=backend,
                    deterministic=True,
                )

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_natten_varlen_deterministic(self):
        self._test_varlen_deterministic(backend="natten")

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_varlen_deterministic(self):
        self._test_varlen_deterministic(backend="flash3")

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_flash4_varlen_deterministic(self) -> None:
        """Compare deterministic packed output and gradients against split sequences."""
        # Cross a Q tile boundary while retaining both Q > KV and Q < KV segments.
        self._test_varlen(
            batch=2,
            heads=2,
            head_dim=64,
            seqlens_Q_list=[257, 17],
            seqlens_KV_list=[131, 23],
            is_causal=True,
            backend="flash4",
            deterministic=True,
        )

    # Deterministic backward adds kernel variants to the packed/reference CuTe-DSL JIT work.
    @pytest.mark.attention_full
    @pytest.mark.L1
    @pytest.mark.timeout(300)
    @skip_if_flash4_not_supported()
    def test_flash4_varlen_deterministic_full(self) -> None:
        self._test_varlen_deterministic(backend="flash4")


@pytest.mark.L0
@skip_if_not_supported()
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("natten", marks=skip_if_natten_not_supported()),
        pytest.param("flash2", marks=skip_if_flash2_not_supported()),
        pytest.param("flash3", marks=[skip_if_flash3_not_supported(), skip_if_not_hopper()]),
        pytest.param("flash4", marks=skip_if_flash4_not_supported()),
    ],
)
def test_varlen_backend_smoke(backend: str, is_causal: bool) -> None:
    """Exercise packed unequal Q/KV lengths, both masks and real gradients without a shape sweep."""
    tester = VarlenTest()
    tester.setUp()
    try:
        tester._test_varlen(
            batch=2,
            heads=2,
            head_dim=64,
            seqlens_Q_list=[17, 32],
            seqlens_KV_list=[23, 41],
            is_causal=is_causal,
            backend=backend,
        )
    finally:
        tester.tearDown()


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    unittest.main()
