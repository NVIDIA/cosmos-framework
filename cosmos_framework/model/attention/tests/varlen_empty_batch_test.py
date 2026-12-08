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

import re
import unittest
from functools import partial

import pytest
import torch
from torch.profiler import ProfilerActivity
from torch.profiler import profile as torch_profile

# from cosmos_framework.model.attention.flash3 import FLASH3_SUPPORTED
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED
from cosmos_framework.model.attention.frontend import attention as i4_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.natten import NATTEN_SUPPORTED, natten_version_satisfies
from cosmos_framework.model.attention.support import is_blackwell_dc, is_hopper
from cosmos_framework.model.attention.support.safe_ops import log
from cosmos_framework.model.attention.varlen import generate_varlen_parameters

DEVICE = "cuda"
DTYPE = torch.float16
HEADS = 8
HEAD_DIM = 64
SEQLEN_PAD_MULTIPLE = 64

# Normal batches: odd/prime sequence lengths, non-power-of-two, different batch sizes
NORMAL_SEQLENS_A = [131, 67, 257, 89, 53]  # 5 sequences, sum=597
NORMAL_SEQLENS_B = [173, 41, 311]  # 3 sequences, sum=525

# Empty batches: different batch sizes, all zeros
EMPTY_SEQLENS_A = [0, 0, 0, 0, 0, 0, 0]  # 7 sequences
EMPTY_SEQLENS_B = [0, 0]  # 2 sequences

TOTAL_SEQLEN = (
    (max(sum(NORMAL_SEQLENS_A), sum(NORMAL_SEQLENS_B)) + SEQLEN_PAD_MULTIPLE - 1)
    // SEQLEN_PAD_MULTIPLE
    * SEQLEN_PAD_MULTIPLE
)

KERNEL_PATTERN = re.compile(r"fmha|flash|sdpa", re.IGNORECASE)

skip_if_natten_not_supported = partial(
    pytest.mark.skipif,
    not NATTEN_SUPPORTED or not natten_version_satisfies("0.21.6.dev7"),
    reason="NATTEN is disabled, not available, or older than 0.21.6.dev7.",
)


# arguments, both tensors and non-tensors. This behavior introduces recompiles even when tensor
# shapes are static, but we try different seqlens in varlen. It also doesn't construct output tensors
# in one place which means we need to add even more branches to support empty-batch varlen, and
# that's only after we fix the other issue.
skip_if_flash3_not_supported = partial(
    pytest.mark.skipif,
    True,
    # FLASH3_SUPPORTED,
    reason="Flash3 has issues with recompiles / empty-batch varlen.",
)


# than here, and both reproduced on a GB200 (sm_100):
#   1. FA4 launches its forward kernel and all three backward kernels even for an all-zero pack
#      (max_seqlen_Q == max_seqlen_KV == 0). The output values were already correct -- all-zero
#      out and all-zero LSE, matching what NATTEN returns -- but the launches themselves are what
#      this test forbids. NATTEN elides them inside its own library (>= 0.21.6.dev7); FA4 has no
#      equivalent, so flash4/custom_ops.py short-circuits inside the custom op. Doing it there,
#      rather than in flash4_attention, keeps the branch opaque to Dynamo so it costs no recompile.
#   2. flash4 did not survive torch.compile at all: FA4 registers no torch.library op, so
#      AOTAutograd traced past its DLPack kernel launch and the compiled graph returned an
#      uninitialised buffer (silent NaN in inference). flash4 now goes through
#      cosmos3_flash4::fmha_fwd, which has a registered fake kernel and autograd formula.
skip_if_flash4_not_supported = partial(
    pytest.mark.skipif,
    not FLASH4_SUPPORTED or not (is_hopper() or is_blackwell_dc()),
    reason="Flash4 requires an available backend and a Hopper or Blackwell DC-class GPU.",
)

skip_if_not_supported = partial(
    pytest.mark.skipif,
    not is_blackwell_dc() and not is_hopper(),
    reason="Attention tests are only allowed for Hopper and Blackwell DC-class GPUs for now.",
)


def _make_qkv(total_seqlen):
    shape = (1, total_seqlen, HEADS, HEAD_DIM)
    q = torch.randn(shape, device=DEVICE, dtype=DTYPE, requires_grad=True)
    k = torch.randn(shape, device=DEVICE, dtype=DTYPE, requires_grad=True)
    v = torch.randn(shape, device=DEVICE, dtype=DTYPE, requires_grad=True)
    return q, k, v


def _attention_fn(q, k, v, cumseq_q, cumseq_kv, max_q, max_kv, backend, is_causal=False):
    return i4_attention(
        q,
        k,
        v,
        cumulative_seqlen_Q=cumseq_q,
        cumulative_seqlen_KV=cumseq_kv,
        max_seqlen_Q=max_q,
        max_seqlen_KV=max_kv,
        backend=backend,
        is_causal=is_causal,
        causal_type=(CausalType.TopLeft if backend not in ["flash2", "flash3", "flash4"] else CausalType.BottomRight)
        if is_causal
        else None,
    )


def _run_fwd_bwd(fn, q, k, v, cumseq_q, cumseq_kv, max_q, max_kv):
    out = fn(q, k, v, cumseq_q, cumseq_kv, max_q, max_kv)
    out.sum().backward()


def _profile_case(label, fn, q, k, v, cumseq_q, cumseq_kv, max_q, max_kv):
    with torch.no_grad():
        qq = q.clone().requires_grad_(True)
        kk = k.clone().requires_grad_(True)
        vv = v.clone().requires_grad_(True)

    torch.cuda.synchronize()
    log.debug(f"Profiling [{label}]: capturing CUDA trace")
    with torch_profile(activities=[ProfilerActivity.CUDA]) as prof:
        _run_fwd_bwd(fn, qq, kk, vv, cumseq_q, cumseq_kv, max_q, max_kv)
        torch.cuda.synchronize()

    log.debug(
        f"Profiling [{label}]: CUDA events:\n{prof.key_averages().table(sort_by='cuda_time_total', row_limit=20)}"
    )
    return prof


def _find_attention_kernels(prof):
    return {evt.key for evt in prof.key_averages() if KERNEL_PATTERN.search(evt.key)}


def _reset(max_recompiles=1):
    torch.manual_seed(42)
    torch.compiler.reset()
    torch._dynamo.config.accumulated_recompile_limit = max_recompiles
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    torch.cuda.empty_cache()


def _make_fn(backend, use_compile, is_causal):
    fn = partial(_attention_fn, backend=backend, is_causal=is_causal)
    if use_compile:
        fn = torch.compile(fn, fullgraph=True, dynamic=True)
    return fn


def _prepare_case(seqlens_list):
    q, k, v = _make_qkv(TOTAL_SEQLEN)
    seqlens = torch.tensor(seqlens_list, dtype=torch.int32, device=DEVICE)
    cumseq_q, cumseq_kv, max_q, max_kv = generate_varlen_parameters(q, k, v, seqlens, seqlens)
    return q, k, v, cumseq_q, cumseq_kv, max_q, max_kv


def _run_empty_batch_kernel_check(backend, use_compile, test_causal=False):
    _reset(max_recompiles=2 if test_causal else 1)
    mode = "compiled" if use_compile else "eager"
    causal_tag = "test_causal" if test_causal else "noncausal"
    log.debug(f"=== Testing backend={backend}, mode={mode}, {causal_tag} ===")
    log.debug(f"TOTAL_SEQLEN={TOTAL_SEQLEN} (padded to multiple of {SEQLEN_PAD_MULTIPLE})")

    # Prepare all cases
    normal_a = _prepare_case(NORMAL_SEQLENS_A)
    normal_b = _prepare_case(NORMAL_SEQLENS_B)
    empty_a = _prepare_case(EMPTY_SEQLENS_A)
    empty_b = _prepare_case(EMPTY_SEQLENS_B)

    log.debug(f"Normal A: seqlens={NORMAL_SEQLENS_A}, max_q={normal_a[5]}, max_kv={normal_a[6]}")
    log.debug(f"Normal B: seqlens={NORMAL_SEQLENS_B}, max_q={normal_b[5]}, max_kv={normal_b[6]}")
    log.debug(f"Empty A: seqlens={EMPTY_SEQLENS_A}, max_q={empty_a[5]}, max_kv={empty_a[6]}")
    log.debug(f"Empty B: seqlens={EMPTY_SEQLENS_B}, max_q={empty_b[5]}, max_kv={empty_b[6]}")

    def _build_cases():
        if test_causal:
            fn_causal = _make_fn(backend, use_compile, is_causal=True)
            fn_noncausal = _make_fn(backend, use_compile, is_causal=False)
            return [
                ("normal_a/causal", fn_causal, normal_a),
                ("empty_a/noncausal", fn_noncausal, empty_a),
                ("normal_b/noncausal", fn_noncausal, normal_b),
                ("empty_b/causal", fn_causal, empty_b),
            ]
        else:
            fn = _make_fn(backend, use_compile, is_causal=False)
            return [
                ("normal_a/noncausal", fn, normal_a),
                ("empty_a/noncausal", fn, empty_a),
                ("normal_b/noncausal", fn, normal_b),
                ("empty_b/noncausal", fn, empty_b),
            ]

    cases = _build_cases()

    if use_compile:
        log.debug("Running interleaved compile check: normal_a -> empty_a -> normal_b -> empty_b")
        for label, fn, args in cases:
            log.debug(f"RUNNING: {label}")
            fn(*args)
            log.debug(f"PASS: {label} (no recompile)")
        # Reset compiler before profiling
        torch.compiler.reset()
        cases = _build_cases()

    # Profile normal batches: must contain attention kernels
    all_normal_kernels = set()
    for label, fn, args in cases:
        if not label.startswith("normal"):
            continue
        full_label = f"{backend}/{mode}/{label}"
        prof = _profile_case(full_label, fn, *args)
        kernels = _find_attention_kernels(prof)
        log.debug(f"[{full_label}] attention kernels: {kernels}")
        assert kernels, (
            f"[{full_label}] must invoke attention kernels, "
            f"but none matched pattern {KERNEL_PATTERN.pattern}. "
            f"CUDA events: {[evt.key for evt in prof.key_averages()]}"
        )
        all_normal_kernels |= kernels

    log.debug(f"Combined normal attention kernels: {all_normal_kernels}")

    # Profile empty batches: must NOT contain any of the kernels found in normal
    failures = []
    for label, fn, args in cases:
        if not label.startswith("empty"):
            continue
        full_label = f"{backend}/{mode}/{label}"
        prof = _profile_case(full_label, fn, *args)
        empty_kernels = _find_attention_kernels(prof)
        leaked = all_normal_kernels & empty_kernels
        log.debug(f"[{full_label}] attention kernels found: {empty_kernels}, leaked from normal: {leaked}")
        if leaked:
            failures.append(f"[{full_label}] should skip attention kernels but found: {leaked}")

    assert not failures, "\n".join(failures)

    log.debug(f"=== PASSED backend={backend}, mode={mode}, {causal_tag} ===")


@skip_if_not_supported()
@pytest.mark.GPU
@pytest.mark.L0
class VarlenEmptyBatchTest(unittest.TestCase):
    _original_accumulated_recompile_limit: int
    _original_fail_on_recompile_limit_hit: bool

    def setUp(self) -> None:
        self._original_accumulated_recompile_limit = torch._dynamo.config.accumulated_recompile_limit
        self._original_fail_on_recompile_limit_hit = torch._dynamo.config.fail_on_recompile_limit_hit

    def tearDown(self) -> None:
        torch.compiler.reset()
        torch._dynamo.config.accumulated_recompile_limit = self._original_accumulated_recompile_limit
        torch._dynamo.config.fail_on_recompile_limit_hit = self._original_fail_on_recompile_limit_hit
        torch.cuda.empty_cache()

    @skip_if_natten_not_supported()
    def test_natten_eager(self):
        _run_empty_batch_kernel_check("natten", use_compile=False)

    @skip_if_natten_not_supported()
    def test_natten_compiled(self):
        _run_empty_batch_kernel_check("natten", use_compile=True)

    @skip_if_natten_not_supported()
    def test_natten_eager_test_causal(self):
        _run_empty_batch_kernel_check("natten", use_compile=False, test_causal=True)

    @skip_if_natten_not_supported()
    def test_natten_compiled_test_causal(self):
        _run_empty_batch_kernel_check("natten", use_compile=True, test_causal=True)

    @skip_if_flash3_not_supported()
    def test_flash3_eager(self):
        _run_empty_batch_kernel_check("flash3", use_compile=False)

    @skip_if_flash3_not_supported()
    def test_flash3_compiled(self):
        _run_empty_batch_kernel_check("flash3", use_compile=True)

    @skip_if_flash3_not_supported()
    def test_flash3_eager_test_causal(self):
        _run_empty_batch_kernel_check("flash3", use_compile=False, test_causal=True)

    @skip_if_flash3_not_supported()
    def test_flash3_compiled_test_causal(self):
        _run_empty_batch_kernel_check("flash3", use_compile=True, test_causal=True)

    @skip_if_flash4_not_supported()
    def test_flash4_eager(self):
        _run_empty_batch_kernel_check("flash4", use_compile=False)

    @skip_if_flash4_not_supported()
    def test_flash4_compiled(self):
        _run_empty_batch_kernel_check("flash4", use_compile=True)

    @skip_if_flash4_not_supported()
    def test_flash4_eager_test_causal(self):
        _run_empty_batch_kernel_check("flash4", use_compile=False, test_causal=True)

    @skip_if_flash4_not_supported()
    def test_flash4_compiled_test_causal(self):
        _run_empty_batch_kernel_check("flash4", use_compile=True, test_causal=True)
