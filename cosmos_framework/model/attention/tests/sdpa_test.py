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

Running
-------
Run the whole suite (``--all`` selects both the L0 and L1 marker tiers; ``-v`` is
verbose, ``-s`` shows prints/logs)::

    pytest -v -s --all cosmos_framework/model/attention/tests/sdpa_test.py

Only the fast (L0) tests::

    pytest -v -s --L0 cosmos_framework/model/attention/tests/sdpa_test.py

Show the skip reason for each skipped test (useful to tell an arch gate from a
missing-backend gate)::

    pytest -rs -v cosmos_framework/model/attention/tests/sdpa_test.py

Arch gating: tests run on Hopper and any Blackwell GPU -- both data-center (sm_100/103)
and workstation/consumer (sm_120/121, e.g. RTX PRO 6000). Flash3 tests are Hopper-only;
Flash4 tests run on Hopper and data-center Blackwell (sm_100/103).
Individual backend tests still skip when that backend's ``*_SUPPORTED`` flag is False on
the current device.
"""

import platform
import random
import sys
import unittest
from collections.abc import Iterator
from functools import partial
from typing import Callable
from unittest.mock import Mock, patch

import pytest
import torch
from torch import Tensor

from cosmos_framework.model.attention.backends import BACKEND_CHECK_MAP, choose_backend
from cosmos_framework.model.attention.cudnn import CUDNN_SUPPORTED
from cosmos_framework.model.attention.flash2 import FLASH2_SUPPORTED
from cosmos_framework.model.attention.flash3 import FLASH3_SUPPORTED
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED
from cosmos_framework.model.attention.flash4.checks import flash4_attention_check
from cosmos_framework.model.attention.frontend import attention as i4_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.natten import (
    NATTEN_BLACKWELL_DETERMINISTIC_VERSION,
    NATTEN_BLACKWELL_PARTIAL_HEAD_DIM_VERSION,
    NATTEN_SUPPORTED,
    natten_version_satisfies,
)
from cosmos_framework.model.attention.support import (
    get_arch_tag,
    is_blackwell,
    is_blackwell_dc,
    is_fp8,
    is_hopper,
)
from cosmos_framework.model.attention.support.safe_ops import log
from cosmos_framework.runtime.device import with_torch_device

RAND_SWEEP_TESTS = 1000

skip_if_cudnn_not_supported = partial(
    pytest.mark.skipif,
    not CUDNN_SUPPORTED,
    reason="cuDNN is disabled, not available, or too old in this environment.",
)

skip_if_natten_not_supported = partial(
    pytest.mark.skipif,
    not NATTEN_SUPPORTED,
    reason="NATTEN is disabled, not available, or too old in this environment.",
)

skip_if_flash2_not_supported = partial(
    pytest.mark.skipif,
    not FLASH2_SUPPORTED,
    reason="Flash2 is disabled, not available, or too old in this environment.",
)

skip_if_flash3_not_supported = partial(
    pytest.mark.skipif,
    not FLASH3_SUPPORTED,
    reason="Flash3 is disabled, not available, or too old in this environment.",
)

# FLASH4_SUPPORTED only reports whether `flash_attn.cute` imports, not whether this GPU can run it.
# Flash4 runs on Hopper (sm_90) and data-center Blackwell (sm_100/103). The broader
# is_blackwell() also covers consumer sm_120/121, which is not enabled for Flash4 here.
skip_if_flash4_not_supported = partial(
    pytest.mark.skipif,
    not FLASH4_SUPPORTED or not (is_hopper() or is_blackwell_dc()),
    reason="Flash4 requires an available backend and a Hopper or Blackwell DC-class GPU.",
)

# Tests are enabled on Hopper and any Blackwell GPU (data-center sm_100/103 and
# workstation/consumer sm_120/121). Will extend to other arches as we integrate more
# backends. The per-backend *_SUPPORTED guards below still skip any backend that isn't
# actually available on this device.
skip_if_not_supported = partial(
    pytest.mark.skipif,
    not is_blackwell() and not is_hopper(),
    reason="SDPA tests are only allowed for Hopper and Blackwell GPUs for now.",
)

skip_if_not_blackwell = partial(
    pytest.mark.skipif, not is_blackwell(), reason="This test is only allowed for Blackwell GPUs."
)

skip_if_not_hopper = partial(pytest.mark.skipif, not is_hopper(), reason="This test is only allowed for Hopper GPUs.")


def _reset_everything():
    torch.manual_seed(42)
    torch.cuda.empty_cache()


class SdpaTester:
    def __init__(
        self,
        reference_fn: Callable,
        batch: int,
        heads: int,
        seqlen_q: int,
        seqlen_kv: int,
        head_dim: int,
        test_backward: bool = True,
        scale: float | None = None,
        is_causal: bool = False,
        causal_type: CausalType | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        heads_kv: int | None = None,
        head_dim_v: int | None = None,
    ):
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv or heads
        self.seqlen_q = seqlen_q
        self.seqlen_kv = seqlen_kv
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v or head_dim
        self.test_backward = test_backward
        self.scale = scale if scale is not None else head_dim**-0.5
        self.is_causal = is_causal
        self.causal_type = causal_type
        self.dtype = dtype
        self.device = device

        # Initialize input tensors
        self.q = torch.randn(
            self.batch,
            self.seqlen_q,
            self.heads,
            self.head_dim,
            dtype=dtype,
            device=device,
            requires_grad=test_backward,
        )
        self.k = torch.randn(
            self.batch,
            self.seqlen_kv,
            self.heads_kv,
            self.head_dim,
            dtype=dtype,
            device=device,
            requires_grad=test_backward,
        )
        self.v = torch.randn(
            self.batch,
            self.seqlen_kv,
            self.heads_kv,
            self.head_dim_v,
            dtype=dtype,
            device=device,
            requires_grad=test_backward,
        )
        self.d_output = (
            torch.randn(self.batch, self.seqlen_q, self.heads, self.head_dim_v, dtype=dtype, device=device)
            if test_backward
            else None
        )

        self.reference_fn = reference_fn
        self.run_reference(dtype)

    def run_reference(self, dtype: torch.dtype):
        q_ref = self.q.clone().to(dtype).detach().requires_grad_(self.test_backward)
        k_ref = self.k.clone().to(dtype).detach().requires_grad_(self.test_backward)
        v_ref = self.v.clone().to(dtype).detach().requires_grad_(self.test_backward)

        output_ref = self.reference_fn(
            query=q_ref,
            key=k_ref,
            value=v_ref,
            scale=self.scale,
            is_causal=self.is_causal,
            causal_type=self.causal_type,
        )

        self.output_ref = output_ref.detach().to(torch.float32)

        # Reference backward pass
        if self.test_backward:
            d_output = self.d_output.clone().detach()
            output_ref.backward(d_output)
            self.dq_ref = q_ref.grad.detach().to(torch.float32)
            self.dk_ref = k_ref.grad.detach().to(torch.float32)
            self.dv_ref = v_ref.grad.detach().to(torch.float32)

    def test(
        self,
        target_fn: Callable,
        dtype: torch.dtype,
        atol_fwd: float,
        atol_bwd: tuple[float, float, float] | None = None,
        rtol_fwd: float = 0.0,
        rtol_bwd: float = 0.0,
        test_backward: bool | None = None,
    ):
        test_backward = self.test_backward if test_backward is None else test_backward

        q = self.q.clone().detach().to(dtype).requires_grad_(test_backward)
        k = self.k.clone().detach().to(dtype).requires_grad_(test_backward)
        v = self.v.clone().detach().to(dtype).requires_grad_(test_backward)

        output = target_fn(
            query=q, key=k, value=v, scale=self.scale, is_causal=self.is_causal, causal_type=self.causal_type
        )

        torch.testing.assert_close(output.to(torch.float32), self.output_ref, atol=atol_fwd, rtol=rtol_fwd)

        # Backward pass
        if test_backward:
            assert atol_bwd is not None
            assert rtol_bwd is not None
            atol_dq, atol_dk, atol_dv = atol_bwd

            d_output = self.d_output.clone().detach().to(dtype)
            output.backward(d_output)

            dq = q.grad.detach().to(torch.float32)
            dk = k.grad.detach().to(torch.float32)
            dv = v.grad.detach().to(torch.float32)

            torch.testing.assert_close(dq, self.dq_ref, atol=atol_dq, rtol=rtol_bwd)
            torch.testing.assert_close(dk, self.dk_ref, atol=atol_dk, rtol=rtol_bwd)
            torch.testing.assert_close(dv, self.dv_ref, atol=atol_dv, rtol=rtol_bwd)


def torch_sdpa_reference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float,
    is_causal: bool,
    causal_type: CausalType,
):
    heads = query.shape[2]
    heads_kv = key.shape[2]
    assert heads % heads_kv == 0
    h_k = heads // heads_kv

    assert not is_causal or causal_type == CausalType.TopLeft, "Torch SDPA only supports top-left causal mask."

    # Torch requires heads-first layout
    query = query.permute(0, 2, 1, 3).contiguous()
    key = key.permute(0, 2, 1, 3).contiguous()
    value = value.permute(0, 2, 1, 3).contiguous()

    k_final, v_final = key, value
    # Decomposed GQA/MQA implementation for torch SDPA via explicit repeats
    if h_k > 1:
        k_final = torch.repeat_interleave(key, repeats=h_k, dim=1, output_size=heads)
        v_final = torch.repeat_interleave(value, repeats=h_k, dim=1, output_size=heads)

        assert k_final.shape[:2] == query.shape[:2]
        assert v_final.shape[:2] == query.shape[:2]
        assert k_final.shape[-1] == query.shape[-1]
        assert v_final.shape[-1] == query.shape[-1]

    with torch.nn.attention.sdpa_kernel(backends=[torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
        out = torch.nn.functional.scaled_dot_product_attention(
            query, k_final, v_final, is_causal=is_causal, scale=scale
        )

    out = out.permute(0, 2, 1, 3).contiguous()
    return out



# Supports MLA and bottom-right causal mask, unlike SDPA
def bmm_sdpa_reference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float,
    is_causal: bool,
    causal_type: CausalType,
    MAX_QK: int = 16384**2,
):
    B, S_q, H, D = query.shape
    _, S_kv, H_kv, _ = key.shape

    assert H % H_kv == 0
    h_k = H // H_kv

    if S_q * S_kv > MAX_QK:
        raise ValueError(f"Query-key matmul too large: {S_q}*{S_kv} > MAX_QK={MAX_QK}")

    query_t = query.transpose(1, 2)
    key_t = key.transpose(1, 2)
    value_t = value.transpose(1, 2)

    # Decomposed GQA/MQA implementation
    if h_k > 1:
        key_t = torch.repeat_interleave(key_t, repeats=h_k, dim=1, output_size=H)
        value_t = torch.repeat_interleave(value_t, repeats=h_k, dim=1, output_size=H)

    attn_scores = torch.matmul(query_t, key_t.transpose(-2, -1)) * scale

    if is_causal:
        if causal_type == CausalType.TopLeft:
            diagonal_offset = 1
        elif causal_type == CausalType.BottomRight:
            diagonal_offset = S_kv - S_q + 1
        else:
            raise NotImplementedError()
        mask = torch.triu(torch.ones(S_q, S_kv, device=query.device, dtype=torch.bool), diagonal=diagonal_offset)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

    attn_weights = attn_scores.softmax(dim=-1)

    # We can have entirely masked rows (queries) with this mask
    if causal_type == CausalType.BottomRight:
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

    out = torch.matmul(attn_weights, value_t)

    out = out.transpose(1, 2)

    return out


class SdpaTest(unittest.TestCase):
    def setUp(self):
        _reset_everything()

    def tearDown(self):
        _reset_everything()

    @with_torch_device(device="cuda")
    def _test_against_torch_sdpa(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlen_q: int,
        seqlen_kv: int,
        is_causal: bool,
        causal_type: CausalType,
        test_backward: bool,
        backend: str,
        scale: float | None = None,
        heads_kv: int | None = None,
        head_dim_v: int | None = None,
        deterministic: bool = False,
    ) -> None:
        reference_dtype = torch.float16
        device = "cuda"
        attention_fn = partial(i4_attention, backend=backend, deterministic=deterministic)

        if deterministic:
            # Reference is the same backend run with deterministic=True; tolerances are zero.
            reference_fn = partial(i4_attention, backend=backend, deterministic=True)
        elif (is_causal and causal_type == CausalType.BottomRight) or (
            head_dim_v is not None and head_dim_v != head_dim
        ):
            reference_fn = bmm_sdpa_reference
        else:
            reference_fn = torch_sdpa_reference

        tester = SdpaTester(
            reference_fn=reference_fn,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            dtype=reference_dtype,
            test_backward=test_backward,
            scale=scale,
            is_causal=is_causal,
            causal_type=causal_type,
            device=device,
        )

        if deterministic:
            ALLOWED_DTYPES = [
                # dtype, atol_out, (atol_dq, atol_dk, atol_dv), rtol_fwd, rtol_bwd
                (torch.float16, 0, (0, 0, 0), 0, 0),
                (torch.bfloat16, 0, (0, 0, 0), 0, 0),
            ]
        else:

            ALLOWED_DTYPES = [
                # dtype, atol_out, (atol_dq, atol_dk, atol_dv), rtol_fwd, rtol_bwd
                (torch.float16, 1e-2, (4e-2, 4e-2, 4e-2), 0, 0),
                (torch.bfloat16, 1e-1, (2e-1, 2e-1, 2e-1), 0, 0),
            ]
            # fp8 FMHA is only supported by NATTEN on data-center Blackwell (sm_100/103);
            # workstation/consumer Blackwell (sm_120/121) supports only fp16/bf16 here, so gate
            # fp8 on is_blackwell_dc() specifically (the arch skip gates stay is_blackwell()).
            if backend == "natten" and is_blackwell_dc() and head_dim % 16 == 0:
                ALLOWED_DTYPES += [
                    (torch.float8_e4m3fn, 4e-1, None, 1e-1, 0),
                    (torch.float8_e5m2, 8e-1, None, 5e-1, 0),
                ]

        for dtype, atol_fwd, atol_bwd, rtol_fwd, rtol_bwd in ALLOWED_DTYPES:
            test_backward_ = test_backward and not is_fp8(dtype)
            log.debug(
                f"Testing SDPA ({backend}{', deterministic' if deterministic else ''}) "
                f"vs {'self' if deterministic else 'torch SDPA'}: "
                f"{batch=}, {heads=}, {heads_kv=}, {head_dim=}, {head_dim_v=}, "
                f"{seqlen_q=}, {seqlen_kv=}, {is_causal=}, {causal_type=}, {dtype=}, {test_backward_=}"
            )
            # Deterministic tests require exact match, therefore must be run with identical configurations
            if deterministic and dtype != reference_dtype:
                tester.run_reference(dtype)
                reference_dtype = dtype

            tester.test(
                target_fn=attention_fn,
                dtype=dtype,
                atol_fwd=atol_fwd,
                atol_bwd=atol_bwd,
                rtol_fwd=rtol_fwd,
                rtol_bwd=rtol_bwd,
                test_backward=test_backward_,
            )

    def _test_backend_against_torch_sdpa(
        self,
        batch: int,
        heads: int,
        head_dim: int,
        seqlen_q: int,
        seqlen_kv: int,
        is_causal: bool,
        backend: str,
        scale: float | None = None,
        heads_kv: int | None = None,
        head_dim_v: int | None = None,
        deterministic: bool = False,
    ):
        assert backend in [
            "natten",
            "flash2",
            "flash3",
            "flash4",
            "cudnn",
        ]
        test_backward = True
        self._test_against_torch_sdpa(
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            is_causal=is_causal,
            causal_type=CausalType.TopLeft if backend not in ["flash2", "flash3", "flash4"] else CausalType.BottomRight,
            scale=scale,
            test_backward=test_backward,
            backend=backend,
            deterministic=deterministic,
        )

    def _test_randsweep_against_torch_sdpa(self, backend: str, max_tests: int = 1000) -> None:
        random.seed(42)

        max_qk = 2**21
        for i in range(max_tests):
            batch = random.choice(range(1, 4))

            supports_mla = False
            supports_gqa_mqa = False
            if backend == "natten":
                head_dim_choices = [32, 64, 128]
                heads_choices = range(1, 8 + 1)
                # GQA/MQA is only supported in NATTEN's Blackwell FMHA backend for now
                supports_gqa_mqa = is_blackwell()

                # Enable MLA when supported in hopper or blackwell
                head_dim = random.choice(head_dim_choices)
                head_dim_v = None
                # head_dim_v = random.choice(head_dim_choices)

            elif backend in ["flash2", "flash3", "flash4"]:
                if backend == "flash4":
                    # FA4's forward kernels cover head dims 8..128 in steps of 8 (plus the special
                    # (192,128) and (256,256) pairs), but its BACKWARD kernels only exist for multiples
                    # of 32: measured on sm_100, {32,64,96,128,256} compile and every other multiple of
                    # 8 raises a CuTe-DSL "ICE IR Verification Failed". This sweep tests backward.
                    # Upstream marks head_dim > 192 backward unsupported on Hopper.
                    head_dim_choices = [32, 64, 96, 128] if is_hopper() else [32, 64, 96, 128, 256]
                else:
                    head_dim_choices = range(16, 256 + 1, 8)
                heads_choices = range(1, 8 + 1)
                supports_gqa_mqa = True


                ## Flash 3 supports MLA, but with some extra constraints
                # if backend == "flash3" and random.choice([True, False]):
                #    # Either head_dim_qk <= 64 and head_dim_v <= 512, or
                #    # 128 <= head_dim_qk <= 192 and 96 <= head_dim_v <= 128
                #    if random.choice([True, False]):
                #        head_dim = random.choice(range(16, 64 + 1, 8))
                #        head_dim_v = random.choice(head_dim_choices)
                #    else:
                #        head_dim = random.choice(range(128, 192 + 1, 8))
                #        head_dim_v = random.choice(range(96, 128 + 1, 8))

                # else:
                head_dim = random.choice(head_dim_choices)
                head_dim_v = None

            elif backend == "cudnn":
                head_dim_choices = [32, 64, 128]
                heads_choices = range(1, 4)
                supports_gqa_mqa = True

                # Enable MLA when verified
                head_dim = random.choice(head_dim_choices)
                head_dim_v = None
                # head_dim_v = random.choice(head_dim_choices)

            else:
                raise NotImplementedError()

            heads = random.choice(heads_choices)
            heads_kv = (
                heads
                if not supports_gqa_mqa
                else random.choice([1] + [i for i in range(1, heads + 1) if heads % i == 0])
            )
            assert heads >= heads_kv and heads % heads_kv == 0

            seqlen_q = random.choice(range(16, 2**14, 1))
            seqlen_kv = random.choice(range(16, 2**14, 1))

            is_causal = random.choice([True, False])

            while seqlen_q * seqlen_kv > max_qk:
                cut_kv = random.choice([True, False])
                if cut_kv:
                    seqlen_kv = int(seqlen_kv * 0.75)
                else:
                    seqlen_q = int(seqlen_q * 0.75)

            self._test_backend_against_torch_sdpa(
                batch=batch,
                heads=heads,
                heads_kv=heads_kv,
                head_dim=head_dim,
                head_dim_v=head_dim_v,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                is_causal=is_causal,
                backend=backend,
            )

    # These problem sizes take 50-55s of the global 60-second L0 timeout on GB200 CI, so any
    # shift in xdist co-scheduling pushes the case over it and the worker is hard-exited.
    @pytest.mark.attention_full
    @pytest.mark.L0
    @pytest.mark.timeout(300)
    @skip_if_cudnn_not_supported()
    @skip_if_not_blackwell()
    def test_cudnn_fast(self):
        problem_sizes = [
            #### fp16 NaN??!!
            #### batch=1, heads=13, head_dim=128, seqlen_q=7688, seqlen_kv=256, is_causal=False, dtype=torch.float16
            (1, 8, 128, 16384, 16384),
            (1, 13, 128, 7688, 256),
            #### illegal mem access -- seems intermittent
            ## batch=6, heads=2, head_dim=128, seqlen_q=12244, seqlen_kv=123, is_causal=False, dtype=torch.float16
            (6, 2, 128, 12244, 123),
            #####
            (2, 1, 128, 2048, 2048),
            (2, 1, 64, 2048, 2048),
            (4, 1, 64, 2048, 2048),
            ### Failing FP16 case:
            ### batch=2, heads=1, head_dim=64, seqlen_q=1411, seqlen_kv=1375, is_causal=False, dtype=torch.float16
            (1, 1, 64, 1411, 1375),
            (2, 1, 64, 1536, 1280),
            (2, 1, 64, 1536, 1536),
            (2, 1, 64, 1536, 1376),
            (2, 1, 64, 1416, 1376),
            (2, 1, 64, 1411, 1375),
            ### NaN case
            ### batch=3, heads=3, head_dim=64, seqlen_q=9197, seqlen_kv=166,
            (1, 1, 64, 10240, 512),
            (2, 1, 64, 10240, 512),
            (4, 1, 64, 10240, 512),
            (8, 1, 64, 10240, 512),
            #####
            (3, 1, 64, 10240, 512),
            (5, 1, 64, 10240, 512),
            (6, 1, 64, 10240, 512),
            (7, 1, 64, 10240, 512),
            (3, 3, 64, 10240, 512),
            (3, 3, 64, 9216, 512),
            (3, 3, 64, 9200, 512),
            (3, 3, 64, 9198, 512),
            (3, 3, 64, 9197, 512),
            #
            (3, 1, 64, 10240, 256),
            (4, 1, 64, 10240, 256),
            (5, 1, 64, 10240, 256),
            (6, 1, 64, 10240, 256),
            (7, 1, 64, 10240, 256),
            (8, 1, 64, 10240, 256),
            (3, 3, 64, 10240, 256),
            (3, 3, 64, 9216, 256),
            (3, 3, 64, 9200, 256),
            (3, 3, 64, 9200, 192),
            (3, 3, 64, 9200, 168),
            (3, 3, 64, 9200, 166),
            (3, 3, 64, 9198, 166),
            (3, 3, 64, 9197, 166),
            # Passing:
            (4, 1, 64, 10240, 10240),
            (4, 1, 64, 10240, 1024),
            (1, 1, 64, 9197, 166),
            (3, 3, 64, 2560, 256),
            #
            (1, 1, 128, 128, 128),
            (2, 1, 128, 128, 128),
            (1, 2, 128, 128, 128),
            (2, 2, 128, 128, 128),
            (2, 2, 64, 128, 128),
            (1, 1, 32, 32, 32),
            (1, 1, 32, 128, 128),
            (1, 1, 128, 128, 64),
            (1, 1, 32, 128, 258),
            (1, 2, 64, 128, 15),
            (1, 1, 32, 8, 17),
            (1, 1, 64, 17, 49),
            (2, 4, 32, 128, 237),
            (4, 3, 64, 256, 33),
            (1, 1, 128, 128, 75),
            (1, 1, 32, 125, 444),
            (1, 2, 64, 125, 231),
            (1, 1, 128, 256, 10240),
            (1, 1, 32, 128, 4096),
            (1, 1, 128, 3584, 381),
            (1, 1, 128, 12072, 1680),
        ]
        for (
            batch,
            heads,
            head_dim,
            seqlen_q,
            seqlen_kv,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend="cudnn",
                )

    @pytest.mark.L1
    @skip_if_cudnn_not_supported()
    @skip_if_not_blackwell()
    def test_cudnn_randsweep(self):
        self._test_randsweep_against_torch_sdpa(backend="cudnn", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_blackwell()
    def test_natten_blackwell_fast(self):
        problem_sizes = [
            (1, 8, 8, 128, 16384, 16384),
            (1, 8, 4, 128, 16384, 16384),
            (1, 8, 2, 128, 16384, 16384),
            (1, 8, 1, 128, 16384, 16384),
            (1, 12, 12, 128, 7688, 256),
            (1, 12, 6, 128, 7688, 256),
            (1, 12, 4, 128, 7688, 256),
            (1, 12, 3, 128, 7688, 256),
            (1, 12, 2, 128, 7688, 256),
            (1, 12, 1, 128, 7688, 256),
            (6, 2, 2, 128, 12244, 123),
            (6, 2, 1, 128, 12244, 123),
            (2, 1, 1, 128, 2048, 2048),
            (2, 1, 1, 64, 2048, 2048),
            (4, 1, 1, 64, 2048, 2048),
            (1, 1, 1, 64, 1411, 1375),
            (2, 1, 1, 64, 1536, 1280),
            (2, 1, 1, 64, 1536, 1536),
            (2, 1, 1, 64, 1536, 1376),
            (2, 1, 1, 64, 1416, 1376),
            (2, 1, 1, 64, 1411, 1375),
            (1, 1, 1, 64, 10240, 512),
            (2, 1, 1, 64, 10240, 512),
            (4, 1, 1, 64, 10240, 512),
            (8, 1, 1, 64, 10240, 512),
            (3, 1, 1, 64, 10240, 512),
            (5, 1, 1, 64, 10240, 512),
            (6, 1, 1, 64, 10240, 512),
            (7, 1, 1, 64, 10240, 512),
            (3, 3, 3, 64, 9197, 512),
            (3, 3, 1, 64, 9197, 512),
            (7, 1, 1, 64, 10240, 256),
            (3, 3, 3, 64, 10240, 256),
            (3, 3, 3, 64, 9216, 256),
            (3, 3, 3, 64, 9200, 256),
            (3, 3, 3, 64, 9200, 192),
            (3, 3, 3, 64, 9200, 168),
            (3, 3, 3, 64, 9200, 166),
            (3, 3, 3, 64, 9198, 166),
            (3, 3, 3, 64, 9197, 166),
            (4, 1, 1, 64, 10240, 10240),
            (4, 1, 1, 64, 10240, 1024),
            (1, 1, 1, 64, 9197, 166),
            (3, 3, 3, 64, 2560, 256),
            (1, 1, 1, 128, 128, 128),
            (2, 1, 1, 128, 128, 128),
            (1, 2, 2, 128, 128, 128),
            (2, 2, 2, 128, 128, 128),
            (2, 2, 2, 64, 128, 128),
            (1, 1, 1, 32, 32, 32),
            (1, 1, 1, 32, 128, 128),
            (1, 1, 1, 128, 128, 64),
            (1, 1, 1, 32, 128, 258),
            (1, 2, 2, 64, 128, 15),
            (1, 1, 1, 32, 8, 17),
            (1, 1, 1, 64, 17, 49),
            (2, 4, 4, 32, 128, 237),
            (2, 4, 2, 32, 128, 237),
            (2, 4, 1, 32, 128, 237),
            (4, 3, 3, 64, 256, 33),
            (4, 3, 1, 64, 256, 33),
            (1, 1, 1, 128, 128, 75),
            (1, 1, 1, 32, 125, 444),
            (1, 2, 2, 64, 125, 231),
            (1, 2, 1, 64, 125, 231),
            (1, 1, 1, 128, 256, 10240),
            (1, 1, 1, 32, 128, 4096),
            (1, 1, 1, 128, 3584, 381),
            (1, 1, 1, 128, 12072, 1680),
        ]

        if natten_version_satisfies(NATTEN_BLACKWELL_PARTIAL_HEAD_DIM_VERSION):
            problem_sizes += [
                (3, 2, 1, 72, 326, 4865),
                (1, 8, 4, 96, 4193, 249),
            ]

        for (
            batch,
            heads,
            heads_kv,
            head_dim,
            seqlen_q,
            seqlen_kv,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend="natten",
                )

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_hopper()
    def test_natten_hopper_fast(self):
        # No GQA/MQA
        # No MLA (except when using Ampere kernels)
        problem_sizes = [
            (1, 8, 8, 128, 16384, 16384),
            (1, 12, 12, 128, 7688, 256),
            (6, 2, 2, 128, 12244, 123),
            (2, 1, 1, 128, 2048, 2048),
            (2, 1, 1, 64, 2048, 2048),
            (4, 1, 1, 64, 2048, 2048),
            (1, 1, 1, 64, 1411, 1375),
            (2, 1, 1, 64, 1536, 1280),
            (2, 1, 1, 64, 1536, 1536),
            (2, 1, 1, 64, 1536, 1376),
            (2, 1, 1, 64, 1416, 1376),
            (2, 1, 1, 64, 1411, 1375),
            (1, 1, 1, 64, 10240, 512),
            (2, 1, 1, 64, 10240, 512),
            (4, 1, 1, 64, 10240, 512),
            (8, 1, 1, 64, 10240, 512),
            (3, 1, 1, 64, 10240, 512),
            (5, 1, 1, 64, 10240, 512),
            (6, 1, 1, 64, 10240, 512),
            (7, 1, 1, 64, 10240, 512),
            (3, 3, 3, 64, 9197, 512),
            (7, 1, 1, 64, 10240, 256),
            (3, 3, 3, 64, 10240, 256),
            (3, 3, 3, 64, 9216, 256),
            (3, 3, 3, 64, 9200, 256),
            (3, 3, 3, 64, 9200, 192),
            (3, 3, 3, 64, 9200, 168),
            (3, 3, 3, 64, 9200, 166),
            (3, 3, 3, 64, 9198, 166),
            (3, 3, 3, 64, 9197, 166),
            (4, 1, 1, 64, 10240, 10240),
            (4, 1, 1, 64, 10240, 1024),
            (1, 1, 1, 64, 9197, 166),
            (3, 3, 3, 64, 2560, 256),
            (1, 1, 1, 128, 128, 128),
            (2, 1, 1, 128, 128, 128),
            (1, 2, 2, 128, 128, 128),
            (2, 2, 2, 128, 128, 128),
            (2, 2, 2, 64, 128, 128),
            (1, 1, 1, 32, 32, 32),
            (1, 1, 1, 32, 128, 128),
            (1, 1, 1, 128, 128, 64),
            (1, 1, 1, 32, 128, 258),
            (1, 2, 2, 64, 128, 15),
            (1, 1, 1, 32, 8, 17),
            (1, 1, 1, 64, 17, 49),
            (2, 4, 4, 32, 128, 237),
            (4, 3, 3, 64, 256, 33),
            (1, 1, 1, 128, 128, 75),
            (1, 1, 1, 32, 125, 444),
            (1, 2, 2, 64, 125, 231),
            (1, 1, 1, 128, 256, 10240),
            (1, 1, 1, 32, 128, 4096),
            (1, 1, 1, 128, 3584, 381),
            (1, 1, 1, 128, 12072, 1680),
        ]
        for (
            batch,
            heads,
            heads_kv,
            head_dim,
            seqlen_q,
            seqlen_kv,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend="natten",
                )

    @pytest.mark.L1
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_natten_randsweep(self):
        self._test_randsweep_against_torch_sdpa(backend="natten", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_flash2_fast(self):
        problem_sizes = [
            (1, 8, 8, 128, 16384, 16384),
            (1, 8, 4, 128, 16384, 16384),
            (1, 8, 2, 128, 16384, 16384),
            (1, 8, 1, 128, 16384, 16384),
            (1, 12, 12, 128, 7688, 256),
            (1, 12, 6, 128, 7688, 256),
            (1, 12, 4, 128, 7688, 256),
            (1, 12, 3, 128, 7688, 256),
            (1, 12, 2, 128, 7688, 256),
            (1, 12, 1, 128, 7688, 256),
            (6, 2, 2, 128, 12244, 123),
            (6, 2, 1, 128, 12244, 123),
            (2, 1, 1, 128, 2048, 2048),
            (2, 1, 1, 64, 2048, 2048),
            (4, 1, 1, 64, 2048, 2048),
            (1, 1, 1, 64, 1411, 1375),
            (2, 1, 1, 64, 1536, 1280),
            (2, 1, 1, 64, 1536, 1536),
            (2, 1, 1, 64, 1536, 1376),
            (2, 1, 1, 64, 1416, 1376),
            (2, 1, 1, 64, 1411, 1375),
            (1, 1, 1, 64, 10240, 512),
            (2, 1, 1, 64, 10240, 512),
            (4, 1, 1, 64, 10240, 512),
            (8, 1, 1, 64, 10240, 512),
            (3, 1, 1, 64, 10240, 512),
            (5, 1, 1, 64, 10240, 512),
            (6, 1, 1, 64, 10240, 512),
            (7, 1, 1, 64, 10240, 512),
            (3, 3, 3, 64, 9197, 512),
            (3, 3, 1, 64, 9197, 512),
            (7, 1, 1, 64, 10240, 256),
            (3, 3, 3, 64, 10240, 256),
            (3, 3, 3, 64, 9216, 256),
            (3, 3, 3, 64, 9200, 256),
            (3, 3, 3, 64, 9200, 192),
            (3, 3, 3, 64, 9200, 168),
            (3, 3, 3, 64, 9200, 166),
            (3, 3, 3, 64, 9198, 166),
            (3, 3, 3, 64, 9197, 166),
            (4, 1, 1, 64, 10240, 10240),
            (4, 1, 1, 64, 10240, 1024),
            (1, 1, 1, 64, 9197, 166),
            (3, 3, 3, 64, 2560, 256),
            (1, 1, 1, 128, 128, 128),
            (2, 1, 1, 128, 128, 128),
            (1, 2, 2, 128, 128, 128),
            (2, 2, 2, 128, 128, 128),
            (2, 2, 2, 64, 128, 128),
            (1, 1, 1, 32, 32, 32),
            (1, 1, 1, 32, 128, 128),
            (1, 1, 1, 128, 128, 64),
            (1, 1, 1, 32, 128, 258),
            (1, 2, 2, 64, 128, 15),
            (1, 1, 1, 32, 8, 17),
            (1, 1, 1, 64, 17, 49),
            (2, 4, 4, 32, 128, 237),
            (2, 4, 2, 32, 128, 237),
            (2, 4, 1, 32, 128, 237),
            (4, 3, 3, 64, 256, 33),
            (4, 3, 1, 64, 256, 33),
            (1, 1, 1, 128, 128, 75),
            (1, 1, 1, 32, 125, 444),
            (1, 2, 2, 64, 125, 231),
            (1, 2, 1, 64, 125, 231),
            (1, 1, 1, 128, 256, 10240),
            (1, 1, 1, 32, 128, 4096),
            (1, 1, 1, 128, 3584, 381),
            (1, 1, 1, 128, 12072, 1680),
        ]
        for (
            batch,
            heads,
            heads_kv,
            head_dim,
            seqlen_q,
            seqlen_kv,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend="flash2",
                )

    @pytest.mark.L1
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_flash2_randsweep(self):
        self._test_randsweep_against_torch_sdpa(backend="flash2", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_fast(self):
        problem_sizes = [
            (1, 8, 8, 128, 16384, 16384),
            (1, 8, 4, 128, 16384, 16384),
            (1, 8, 2, 128, 16384, 16384),
            (1, 8, 1, 128, 16384, 16384),
            (1, 12, 12, 128, 7688, 256),
            (1, 12, 6, 128, 7688, 256),
            (1, 12, 4, 128, 7688, 256),
            (1, 12, 3, 128, 7688, 256),
            (1, 12, 2, 128, 7688, 256),
            (1, 12, 1, 128, 7688, 256),
            (6, 2, 2, 128, 12244, 123),
            (6, 2, 1, 128, 12244, 123),
            (2, 1, 1, 128, 2048, 2048),
            (2, 1, 1, 64, 2048, 2048),
            (4, 1, 1, 64, 2048, 2048),
            (1, 1, 1, 64, 1411, 1375),
            (2, 1, 1, 64, 1536, 1280),
            (2, 1, 1, 64, 1536, 1536),
            (2, 1, 1, 64, 1536, 1376),
            (2, 1, 1, 64, 1416, 1376),
            (2, 1, 1, 64, 1411, 1375),
            (1, 1, 1, 64, 10240, 512),
            (2, 1, 1, 64, 10240, 512),
            (4, 1, 1, 64, 10240, 512),
            (8, 1, 1, 64, 10240, 512),
            (3, 1, 1, 64, 10240, 512),
            (5, 1, 1, 64, 10240, 512),
            (6, 1, 1, 64, 10240, 512),
            (7, 1, 1, 64, 10240, 512),
            (3, 3, 3, 64, 9197, 512),
            (3, 3, 1, 64, 9197, 512),
            (7, 1, 1, 64, 10240, 256),
            (3, 3, 3, 64, 10240, 256),
            (3, 3, 3, 64, 9216, 256),
            (3, 3, 3, 64, 9200, 256),
            (3, 3, 3, 64, 9200, 192),
            (3, 3, 3, 64, 9200, 168),
            (3, 3, 3, 64, 9200, 166),
            (3, 3, 3, 64, 9198, 166),
            (3, 3, 3, 64, 9197, 166),
            (4, 1, 1, 64, 10240, 10240),
            (4, 1, 1, 64, 10240, 1024),
            (1, 1, 1, 64, 9197, 166),
            (3, 3, 3, 64, 2560, 256),
            (1, 1, 1, 128, 128, 128),
            (2, 1, 1, 128, 128, 128),
            (1, 2, 2, 128, 128, 128),
            (2, 2, 2, 128, 128, 128),
            (2, 2, 2, 64, 128, 128),
            (1, 1, 1, 32, 32, 32),
            (1, 1, 1, 32, 128, 128),
            (1, 1, 1, 128, 128, 64),
            (1, 1, 1, 32, 128, 258),
            (1, 2, 2, 64, 128, 15),
            (1, 1, 1, 32, 8, 17),
            (1, 1, 1, 64, 17, 49),
            (2, 4, 4, 32, 128, 237),
            (2, 4, 2, 32, 128, 237),
            (2, 4, 1, 32, 128, 237),
            (4, 3, 3, 64, 256, 33),
            (4, 3, 1, 64, 256, 33),
            (1, 1, 1, 128, 128, 75),
            (1, 1, 1, 32, 125, 444),
            (1, 2, 2, 64, 125, 231),
            (1, 2, 1, 64, 125, 231),
            (1, 1, 1, 128, 256, 10240),
            (1, 1, 1, 32, 128, 4096),
            (1, 1, 1, 128, 3584, 381),
            (1, 1, 1, 128, 12072, 1680),
        ]
        for (
            batch,
            heads,
            heads_kv,
            head_dim,
            seqlen_q,
            seqlen_kv,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend="flash3",
                )

    @pytest.mark.L1
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_randsweep(self):
        self._test_randsweep_against_torch_sdpa(backend="flash3", max_tests=RAND_SWEEP_TESTS)

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_flash4_refuses_top_left_causal(self):
        """flash4 implements bottom-right causal masking only, and must refuse top-left.

        Every other flash4 test in this suite hard-codes ``CausalType.BottomRight``, so none of
        them can notice if the refusal in ``flash4/checks.py`` disappears -- verified by deleting
        it: all thirteen flash4 tests across the backend test files still passed. Without this
        assertion the dispatcher would start handing top-left requests to flash4 and silently
        applying bottom-right masking instead.
        """
        batch, seqlen_q, seqlen_kv, heads, head_dim = 1, 128, 256, 8, 128
        shape_q = torch.Size([batch, seqlen_q, heads, head_dim])
        shape_kv = torch.Size([batch, seqlen_kv, heads, head_dim])

        assert flash4_attention_check(
            query_shape=shape_q,
            key_shape=shape_kv,
            value_shape=shape_kv,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=False,
            is_causal=True,
            causal_type=CausalType.BottomRight,
            is_varlen=False,
        )
        with pytest.raises(ValueError):
            flash4_attention_check(
                query_shape=shape_q,
                key_shape=shape_kv,
                value_shape=shape_kv,
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                requires_grad=False,
                is_causal=True,
                causal_type=CausalType.TopLeft,
                is_varlen=False,
                raise_error=True,
            )

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_flash4_varlen_dispatch_priority(self) -> None:
        """Prefer Flash3 on Hopper and NATTEN on Blackwell, with Flash4 as the varlen fallback.

        Every other flash4 test pins ``backend="flash4"``, which takes the early return in
        ``choose_backend`` and never consults ``get_backend_list``. This case exercises
        ``requires_grad=False``, i.e. the inference path, and checks the fallback when the
        preferred backend rejects a request or is unavailable.
        """
        shape_q = torch.Size([1, 4096, 16, 128])
        shape_kv = torch.Size([1, 4096, 4, 128])
        assert get_arch_tag(torch.device("cuda")) in (90, 100, 103)
        choose_varlen_backend = partial(
            choose_backend,
            query_shape=shape_q,
            key_shape=shape_kv,
            value_shape=shape_kv,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=False,
            is_causal=False,
            causal_type=None,
            is_varlen=True,
        )
        try:
            with patch.dict("os.environ", {"COSMOS_ATTN_BACKENDS": ""}):
                choose_backend.cache_clear()
                preferred_backend = "flash3" if is_hopper() else "natten"
                preferred_available = FLASH3_SUPPORTED if is_hopper() else NATTEN_SUPPORTED
                expected = preferred_backend if preferred_available else "flash4"
                assert choose_varlen_backend() == expected

                with patch.dict(BACKEND_CHECK_MAP, {preferred_backend: Mock(return_value=False)}):
                    choose_backend.cache_clear()
                    assert choose_varlen_backend() == "flash4"
        finally:
            choose_backend.cache_clear()

    @pytest.mark.L1
    @skip_if_flash4_not_supported()
    # Formerly a known-failing entry of the framework GPU L1 job on GB200 (cause class "legacy original over the L1
    # budget"): the moved original (AST-identical to imaginaire/attention/tests/sdpa_test.py) runs its flash4 random
    # sweep past the 600 s L1 timeout on GB200, as the legacy original does alone on one GB200 GPU in the same image.
    @pytest.mark.xfail(
        platform.machine() == "aarch64",
        reason="legacy original over the L1 budget: the flash4 random sweep exceeds the 600 s L1 timeout on GB200",
        strict=False,
    )
    def test_flash4_randsweep(self):
        self._test_randsweep_against_torch_sdpa(backend="flash4", max_tests=RAND_SWEEP_TESTS)

    # --- Deterministic backward tests ---

    def _test_deterministic(self, backend: str):
        problem_sizes = [
            # (batch, heads, heads_kv, head_dim, seqlen_q, seqlen_kv)
            # Q > KV
            (1, 8, 8, 128, 7691, 1999),
            (2, 4, 2, 64, 4093, 1013),
            (1, 4, 1, 128, 5501, 487),
            # KV > Q
            (1, 8, 8, 64, 1997, 7687),
            (2, 4, 4, 128, 1009, 4091),
            (1, 4, 2, 64, 509, 6143),
            # Q == KV
            (1, 8, 8, 128, 4099, 4099),
            (2, 4, 4, 64, 7919, 7919),
            (1, 8, 1, 128, 2053, 2053),
        ]
        for batch, heads, heads_kv, head_dim, seqlen_q, seqlen_kv in problem_sizes:
            for is_causal in [False, True]:
                self._test_backend_against_torch_sdpa(
                    batch=batch,
                    heads=heads,
                    heads_kv=heads_kv,
                    head_dim=head_dim,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    is_causal=is_causal,
                    backend=backend,
                    deterministic=True,
                )

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_natten_deterministic(self):
        if is_blackwell() and not natten_version_satisfies(NATTEN_BLACKWELL_DETERMINISTIC_VERSION):
            pytest.skip(f"NATTEN adds deterministic fmha backward in version {NATTEN_BLACKWELL_DETERMINISTIC_VERSION}.")
            return

        self._test_deterministic(backend="natten")

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_flash2_deterministic(self):
        self._test_deterministic(backend="flash2")

    @pytest.mark.attention_full
    @pytest.mark.L0
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_flash3_deterministic(self):
        self._test_deterministic(backend="flash3")

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_flash4_deterministic(self) -> None:
        """Keep exact output and gradient repeatability without the long-shape sweep."""
        # Cross a Q tile boundary so backward reductions are not a single-tile check.
        for is_causal in [False, True]:
            self._test_backend_against_torch_sdpa(
                batch=1,
                heads=2,
                head_dim=64,
                seqlen_q=257,
                seqlen_kv=131,
                is_causal=is_causal,
                backend="flash4",
                deterministic=True,
            )

    # Deterministic backward uses additional CuTe-DSL kernels that need cold-cache JIT time.
    @pytest.mark.attention_full
    @pytest.mark.L1
    @pytest.mark.timeout(300)
    @skip_if_flash4_not_supported()
    def test_flash4_deterministic_full(self) -> None:
        self._test_deterministic(backend="flash4")


_FLASH4_FAST_PROBLEM_SIZES: list[tuple[int, int, int, int, int, int]] = [
    (1, 8, 8, 128, 16384, 16384),
    (1, 8, 4, 128, 16384, 16384),
    (1, 8, 2, 128, 16384, 16384),
    (1, 8, 1, 128, 16384, 16384),
    (1, 12, 12, 128, 7688, 256),
    (1, 12, 6, 128, 7688, 256),
    (1, 12, 4, 128, 7688, 256),
    (1, 12, 3, 128, 7688, 256),
    (1, 12, 2, 128, 7688, 256),
    (1, 12, 1, 128, 7688, 256),
    (6, 2, 2, 128, 12244, 123),
    (6, 2, 1, 128, 12244, 123),
    (2, 1, 1, 128, 2048, 2048),
    (2, 1, 1, 64, 2048, 2048),
    (4, 1, 1, 64, 2048, 2048),
    (1, 1, 1, 64, 1411, 1375),
    (2, 1, 1, 64, 1536, 1280),
    (2, 1, 1, 64, 1536, 1536),
    (2, 1, 1, 64, 1536, 1376),
    (2, 1, 1, 64, 1416, 1376),
    (2, 1, 1, 64, 1411, 1375),
    (1, 1, 1, 64, 10240, 512),
    (2, 1, 1, 64, 10240, 512),
    (4, 1, 1, 64, 10240, 512),
    (8, 1, 1, 64, 10240, 512),
    (3, 1, 1, 64, 10240, 512),
    (5, 1, 1, 64, 10240, 512),
    (6, 1, 1, 64, 10240, 512),
    (7, 1, 1, 64, 10240, 512),
    (3, 3, 3, 64, 9197, 512),
    (3, 3, 1, 64, 9197, 512),
    (7, 1, 1, 64, 10240, 256),
    (3, 3, 3, 64, 10240, 256),
    (3, 3, 3, 64, 9216, 256),
    (3, 3, 3, 64, 9200, 256),
    (3, 3, 3, 64, 9200, 192),
    (3, 3, 3, 64, 9200, 168),
    (3, 3, 3, 64, 9200, 166),
    (3, 3, 3, 64, 9198, 166),
    (3, 3, 3, 64, 9197, 166),
    (4, 1, 1, 64, 10240, 10240),
    (4, 1, 1, 64, 10240, 1024),
    (1, 1, 1, 64, 9197, 166),
    (3, 3, 3, 64, 2560, 256),
    (1, 1, 1, 128, 128, 128),
    (2, 1, 1, 128, 128, 128),
    (1, 2, 2, 128, 128, 128),
    (2, 2, 2, 128, 128, 128),
    (2, 2, 2, 64, 128, 128),
    (1, 1, 1, 32, 32, 32),
    (1, 1, 1, 32, 128, 128),
    (1, 1, 1, 128, 128, 64),
    (1, 1, 1, 32, 128, 258),
    (1, 2, 2, 64, 128, 15),
    (1, 1, 1, 32, 8, 17),
    (1, 1, 1, 64, 17, 49),
    (2, 4, 4, 32, 128, 237),
    (2, 4, 2, 32, 128, 237),
    (2, 4, 1, 32, 128, 237),
    (4, 3, 3, 64, 256, 33),
    (4, 3, 1, 64, 256, 33),
    (1, 1, 1, 128, 128, 75),
    (1, 1, 1, 32, 125, 444),
    (1, 2, 2, 64, 125, 231),
    (1, 2, 1, 64, 125, 231),
    (1, 1, 1, 128, 256, 10240),
    (1, 1, 1, 32, 128, 4096),
    (1, 1, 1, 128, 3584, 381),
    (1, 1, 1, 128, 12072, 1680),
]


@pytest.fixture
def sdpa_tester() -> Iterator[SdpaTest]:
    tester = SdpaTest()
    tester.setUp()
    try:
        yield tester
    finally:
        tester.tearDown()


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
        pytest.param("cudnn", marks=[skip_if_cudnn_not_supported(), skip_if_not_blackwell()]),
    ],
)
def test_sdpa_backend_smoke(sdpa_tester: SdpaTest, backend: str, is_causal: bool) -> None:
    """Keep real forward/backward comparisons on both masking paths in ordinary MR jobs."""
    sdpa_tester._test_backend_against_torch_sdpa(
        batch=2, heads=2, head_dim=64, seqlen_q=17, seqlen_kv=49, is_causal=is_causal, backend=backend
    )


# CuTe-DSL compiles kernels at runtime; a cold cache can exceed the default
# 60-second CI timeout and cause pytest-timeout to terminate the worker. Each
# shape and causal mode gets its own timeout instead of sharing one across the sweep.
@pytest.mark.attention_full
@pytest.mark.L0
@pytest.mark.timeout(300)
@skip_if_flash4_not_supported()
@pytest.mark.parametrize("is_causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize(
    "batch,heads,heads_kv,head_dim,seqlen_q,seqlen_kv",
    _FLASH4_FAST_PROBLEM_SIZES,
    ids=[
        f"b{batch}-h{heads}-hkv{heads_kv}-d{head_dim}-q{seqlen_q}-kv{seqlen_kv}"
        for batch, heads, heads_kv, head_dim, seqlen_q, seqlen_kv in _FLASH4_FAST_PROBLEM_SIZES
    ],
)
def test_flash4_fast(
    sdpa_tester: SdpaTest,
    batch: int,
    heads: int,
    heads_kv: int,
    head_dim: int,
    seqlen_q: int,
    seqlen_kv: int,
    is_causal: bool,
) -> None:
    sdpa_tester._test_backend_against_torch_sdpa(
        batch=batch,
        heads=heads,
        heads_kv=heads_kv,
        head_dim=head_dim,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        is_causal=is_causal,
        backend="flash4",
    )


# Hopper supports head_dim 256 for forward but not backward; keep inference coverage
# on both architectures without adding an unsupported case to the backward sweep.
@pytest.mark.L0
@pytest.mark.timeout(300)
@skip_if_flash4_not_supported()
@pytest.mark.parametrize("is_causal", [False, True], ids=["noncausal", "causal"])
def test_flash4_fast_head_dim_256_forward(sdpa_tester: SdpaTest, is_causal: bool) -> None:
    sdpa_tester._test_against_torch_sdpa(
        batch=1,
        heads=2,
        head_dim=256,
        seqlen_q=257,
        seqlen_kv=131,
        is_causal=is_causal,
        causal_type=CausalType.BottomRight,
        test_backward=False,
        backend="flash4",
    )


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
