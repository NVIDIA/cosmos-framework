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

torch.compile unit tests: verify each backend compiles (fullgraph, inductor) and matches
eager on forward + backward. The backend module cases exercise dense attention;
the NATTEN varlen regression also covers shared offsets, differing Q/KV sequence lengths,
and activation checkpointing.
Dense compilation uses representative geometries; sdpa_test.py owns the broader numerical sweep.
NATTEN keeps one dense compile smoke in L0 and the full geometry sweep in L1.

Running
-------
Run the whole suite (``-v`` is verbose, ``-s`` shows prints/logs)::

    pytest -v -s --all cosmos_framework/model/attention/tests/torch_compile_test.py

Run just the L0 tier::

    pytest -v -s --L0 cosmos_framework/model/attention/tests/torch_compile_test.py

Show the skip reason for each skipped test (useful to tell an arch gate from a
missing-backend gate)::

    pytest -rs -v cosmos_framework/model/attention/tests/torch_compile_test.py

Arch gating: NATTEN/Flash2 run on Hopper and any Blackwell GPU (data-center sm_100/103
and workstation/consumer sm_120/121); Flash3 is Hopper-only; cuDNN is Blackwell-only;
Flash4 runs on Hopper and data-center Blackwell (sm_100/103). Each test additionally requires its
backend's ``*_SUPPORTED`` flag to be True on the current device.

Note that ``FLASH4_SUPPORTED`` only reports whether ``flash_attn.cute`` imports, not
whether the current GPU can run it, so Flash4 tests also require ``is_hopper()`` or
``is_blackwell_dc()``.
"""

import unittest
from functools import partial

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.attention.cudnn import CUDNN_SUPPORTED
from cosmos_framework.model.attention.flash2 import FLASH2_SUPPORTED
from cosmos_framework.model.attention.flash3 import FLASH3_SUPPORTED
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED
from cosmos_framework.model.attention.frontend import attention as i4_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.natten import NATTEN_SUPPORTED
from cosmos_framework.model.attention.support import is_blackwell, is_blackwell_dc, is_hopper
from cosmos_framework.model.attention.support.safe_ops import log
from cosmos_framework.model.attention.varlen import generate_varlen_parameters
from cosmos_framework.runtime.device import with_torch_device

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

skip_if_flash4_not_supported = partial(
    pytest.mark.skipif,
    not FLASH4_SUPPORTED or not (is_hopper() or is_blackwell_dc()),
    reason="Flash4 requires an available backend and a Hopper or Blackwell DC-class GPU.",
)

skip_if_cudnn_not_supported = partial(
    pytest.mark.skipif,
    not CUDNN_SUPPORTED,
    reason="cuDNN is disabled, not available, or too old in this environment.",
)

# Tests are enabled on Hopper and any Blackwell GPU (data-center sm_100/103 and
# workstation/consumer sm_120/121). Will extend to other arches as we integrate more
# backends.
skip_if_not_supported = partial(
    pytest.mark.skipif,
    not is_blackwell() and not is_hopper(),
    reason="Attention tests are only allowed for Hopper and Blackwell GPUs for now.",
)

skip_if_not_blackwell = partial(
    pytest.mark.skipif, not is_blackwell(), reason="This test is only allowed for Blackwell GPUs."
)

skip_if_not_hopper = partial(pytest.mark.skipif, not is_hopper(), reason="This test is only allowed for Hopper GPUs.")



def reset_torch_compile(cache_size_limit):
    # Torch compile reset and sensible settings for unit testing
    log.debug(f"Resetting torch compile cache. New cache size limit: {cache_size_limit}")
    torch.compiler.reset()
    torch._dynamo.config.cache_size_limit = cache_size_limit
    torch._dynamo.config.accumulated_recompile_limit = cache_size_limit * 4
    torch._dynamo.config.fail_on_recompile_limit_hit = True


def _reset_everything():
    torch.manual_seed(42)
    reset_torch_compile(1024)
    torch.cuda.empty_cache()


class Block(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: int,
        qkv_bias: bool = True,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.mlp_dim = int(self.embed_dim * self.mlp_ratio)
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=qkv_bias)
        self.kv = nn.Linear(self.embed_dim, self.embed_dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.mlp_dim),
            nn.GELU(),
            nn.Linear(self.mlp_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, *args, **kwargs):
        B, sQ, D = x.shape
        B, sK, D = c.shape
        q = self.q(x).reshape(B, sQ, self.num_heads, self.head_dim)
        k, v = self.kv(c).reshape(B, sK, 2, self.num_heads, self.head_dim).permute(2, 0, 1, 3, 4)

        x0 = i4_attention(q, k, v, *args, **kwargs)
        assert isinstance(x0, torch.Tensor)
        x0 = x0.reshape(B, sQ, D)

        return self.mlp(x0)


@pytest.mark.L0
@skip_if_natten_not_supported()
@skip_if_not_blackwell()
@pytest.mark.parametrize("offset_layout", ["shared", "distinct", "view", "different_lengths"])
@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_compiled_natten_varlen_shared_offsets(offset_layout: str, activation_checkpointing: bool) -> None:
    """Compile causal varlen attention with shared or differing offsets and an empty tail segment."""
    _reset_everything()
    offsets = torch.tensor([0, 17, 49, 49], dtype=torch.int32, device="cuda")  # [B+1]
    if offset_layout == "shared":
        kv_offsets = offsets  # [B+1]
    elif offset_layout == "view":
        kv_offsets = offsets.view_as(offsets)  # [B+1]
        assert kv_offsets is not offsets and kv_offsets.data_ptr() == offsets.data_ptr()
    elif offset_layout == "different_lengths":
        kv_offsets = torch.tensor([0, 32, 49, 49], dtype=torch.int32, device="cuda")  # [B+1]
    else:
        kv_offsets = offsets.clone()  # [B+1]

    def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # query/key/value and output: [1,49,4,128]
        output = i4_attention(
            query,
            key,
            value,
            cumulative_seqlen_Q=offsets,
            cumulative_seqlen_KV=kv_offsets,
            max_seqlen_Q=32,
            max_seqlen_KV=32,
            is_causal=True,
            causal_type=CausalType.DontCare if offset_layout == "shared" else CausalType.TopLeft,
            backend="natten",
        )  # [1,49,4,128]
        assert isinstance(output, torch.Tensor)
        return output

    def run(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # query/key/value and output: [1,49,4,128]
        if activation_checkpointing:
            return checkpoint(attend, query, key, value, use_reentrant=False)  # [1,49,4,128]
        return attend(query, key, value)  # [1,49,4,128]

    inputs = [torch.randn((1, 49, 4, 128), dtype=torch.bfloat16, device="cuda") for _ in range(3)]  # 3x[1,49,4,128]
    reference_inputs = [value.clone().requires_grad_(True) for value in inputs]  # 3x[1,49,4,128]
    output_gradient = torch.randn_like(inputs[0]) * 0.1  # [1,49,4,128]
    reference = attend(*reference_inputs)  # [1,49,4,128]
    reference_gradients = torch.autograd.grad(reference, reference_inputs, output_gradient)  # 3x[1,49,4,128]
    compiled = torch.compile(run, fullgraph=True, dynamic=True, backend="inductor")
    for _ in range(2):
        actual_inputs = [value.clone().requires_grad_(True) for value in inputs]  # 3x[1,49,4,128]
        actual = compiled(*actual_inputs)  # [1,49,4,128]
        gradients = torch.autograd.grad(actual, actual_inputs, output_gradient)  # 3x[1,49,4,128]
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-2)
        for gradient, reference_gradient in zip(gradients, reference_gradients, strict=True):
            torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=1e-2)
    _reset_everything()


# Compile smoke coverage is not another backend shape sweep. Keep square and cross
# attention, aligned and ragged lengths, batch > 1, and 32/64/128-wide heads. Each
# case still checks causal/noncausal forward + backward and a second compiled run.
_DENSE_COMPILE_PROBLEM_SIZES: tuple[tuple[int, int, int, list[int], list[int]], ...] = (
    (1, 4, 128, [128], [128]),
    (1, 1, 128, [128], [13568]),
    (3, 1, 32, [77], [8504]),
    (1, 2, 64, [40], [12296]),
)


class TorchCompileTests(unittest.TestCase):
    def setUp(self):
        _reset_everything()

    def tearDown(self):
        _reset_everything()

    @with_torch_device(device="cuda")
    def _test_module(
        self,
        batch: int,
        seqlens_Q: list[int],
        seqlens_KV: list[int],
        num_heads: int,
        head_dim: int,
        is_causal: bool,
        causal_type: CausalType,
        atol: float,
        backend: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        embed_dim = num_heads * head_dim

        assert len(seqlens_Q) == len(seqlens_KV)
        assert len(seqlens_Q) >= 1
        assert len(seqlens_Q) == 1 or batch == len(seqlens_Q)

        seqlen_q = sum(seqlens_Q)
        seqlen_kv = sum(seqlens_KV)
        is_varlen = len(seqlens_Q) > 1

        batch_ = 1 if is_varlen else batch
        seqlens_Q_ = torch.tensor(seqlens_Q, device=device, dtype=torch.int32) if is_varlen else None
        seqlens_KV_ = torch.tensor(seqlens_KV, device=device, dtype=torch.int32) if is_varlen else None

        dummy_q = torch.randn(
            (batch_, seqlen_q, num_heads, head_dim),
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        dummy_kv = torch.randn(
            (batch_, seqlen_kv, num_heads, head_dim),
            dtype=dtype,
            device=device,
            requires_grad=True,
        )

        # seq maxes MUST be computed ahead of time when using torch compile
        # because need to be copied to host
        (
            cumulative_seqlen_Q,
            cumulative_seqlen_KV,
            max_seqlen_Q,
            max_seqlen_KV,
        ) = generate_varlen_parameters(
            query=dummy_q,
            key=dummy_kv,
            value=dummy_kv,
            seqlens_Q=seqlens_Q_,
            seqlens_KV=seqlens_KV_,
        )

        _reset_everything()

        log.debug(
            f"Testing torch compile on Attention module with input shapes: "
            f"{batch=}, {num_heads=}, {head_dim=}, {seqlens_Q=}, {seqlens_KV=}, "
            f"{is_causal=}, {causal_type=}, {dtype=}, {device=}, {backend=}."
        )

        model_eager = (
            Block(
                embed_dim=embed_dim,
                mlp_ratio=2,
                num_heads=num_heads,
            )
            .to(dtype)
            .to(device)
        )

        model_compiled = torch.compile(model_eager, fullgraph=True, backend="inductor")

        x = torch.randn((batch_, seqlen_q, embed_dim), dtype=dtype, device=device)
        c = torch.randn((batch_, seqlen_kv, embed_dim), dtype=dtype, device=device)
        dy = torch.randn((batch_, seqlen_q, embed_dim), dtype=dtype, device=device) * 0.1

        x_ref = x.clone().requires_grad_(True)
        c_ref = c.clone().requires_grad_(True)
        dy_ref = dy.clone()

        # eager
        y_ref = model_eager(
            x_ref,
            c_ref,
            is_causal=is_causal,
            causal_type=causal_type,
            cumulative_seqlen_Q=cumulative_seqlen_Q,
            cumulative_seqlen_KV=cumulative_seqlen_KV,
            max_seqlen_Q=max_seqlen_Q,
            max_seqlen_KV=max_seqlen_KV,
            backend=backend,
        )
        y_ref.backward(dy_ref)
        dx_ref = x_ref.grad
        dc_ref = c_ref.grad

        # compile on first attempt
        x = x.requires_grad_(True)
        c = c.requires_grad_(True)
        y = model_compiled(
            x,
            c,
            is_causal=is_causal,
            causal_type=causal_type,
            cumulative_seqlen_Q=cumulative_seqlen_Q,
            cumulative_seqlen_KV=cumulative_seqlen_KV,
            max_seqlen_Q=max_seqlen_Q,
            max_seqlen_KV=max_seqlen_KV,
            backend=backend,
        )
        y.backward(dy)
        dx = x.grad
        dc = c.grad

        torch.testing.assert_close(y, y_ref, atol=atol, rtol=0)
        torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=0)
        torch.testing.assert_close(dc, dc_ref, atol=atol, rtol=0)

        # Second run, just to make sure it doesn't crash
        y = model_compiled(
            x,
            c,
            is_causal=is_causal,
            causal_type=causal_type,
            cumulative_seqlen_Q=cumulative_seqlen_Q,
            cumulative_seqlen_KV=cumulative_seqlen_KV,
            max_seqlen_Q=max_seqlen_Q,
            max_seqlen_KV=max_seqlen_KV,
            backend=backend,
        )
        y.backward(dy)
        dx = x.grad
        dc = c.grad

    @pytest.mark.L0
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_compiled_natten(self) -> None:
        """Keep one small causal forward/backward compile smoke in the MR tier."""
        self._test_module(
            batch=1,
            seqlens_Q=[16],
            seqlens_KV=[16],
            num_heads=1,
            head_dim=32,
            is_causal=True,
            causal_type=CausalType.TopLeft,
            atol=1e-3,
            backend="natten",
        )

    @pytest.mark.L1
    @pytest.mark.timeout(60)
    @skip_if_natten_not_supported()
    @skip_if_not_supported()
    def test_compiled_natten_geometry_regression(self) -> None:
        """Retain the full geometry and masking sweep outside the MR smoke budget."""
        problem_sizes = _DENSE_COMPILE_PROBLEM_SIZES
        for (
            batch,
            num_heads,
            head_dim,
            seqlens_Q,
            seqlens_KV,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_module(
                    batch=batch,
                    seqlens_Q=seqlens_Q,
                    seqlens_KV=seqlens_KV,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    is_causal=is_causal,
                    causal_type=CausalType.TopLeft,
                    atol=1e-3,
                    backend="natten",
                )

    @pytest.mark.L0
    @skip_if_flash2_not_supported()
    @skip_if_not_supported()
    def test_compiled_flash2(self):
        problem_sizes = _DENSE_COMPILE_PROBLEM_SIZES
        for (
            batch,
            num_heads,
            head_dim,
            seqlens_Q,
            seqlens_KV,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_module(
                    batch=batch,
                    seqlens_Q=seqlens_Q,
                    seqlens_KV=seqlens_KV,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    is_causal=is_causal,
                    causal_type=CausalType.BottomRight,
                    atol=1e-3,
                    backend="flash2",
                )

    @pytest.mark.L0
    @skip_if_flash3_not_supported()
    @skip_if_not_hopper()
    def test_compiled_flash3(self):
        problem_sizes = _DENSE_COMPILE_PROBLEM_SIZES
        for (
            batch,
            num_heads,
            head_dim,
            seqlens_Q,
            seqlens_KV,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_module(
                    batch=batch,
                    seqlens_Q=seqlens_Q,
                    seqlens_KV=seqlens_KV,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    is_causal=is_causal,
                    causal_type=CausalType.BottomRight,
                    atol=1e-3,
                    backend="flash3",
                )

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_compiled_flash4(self):
        # flash4 reaches its kernels through the cosmos3_flash4::fmha_fwd custom op rather than
        # calling flash_attn.cute directly. That is what makes it traceable: FA4 registers no
        # torch.library op of its own, so before the wrapper AOTAutograd traced straight past the
        # DLPack kernel launch and the compiled graph returned an uninitialised buffer (all-NaN in
        # inference). See imaginaire/attention/flash4/custom_ops.py.
        #
        # Every head dim below is a multiple of 32, which FA4's backward kernels require.
        problem_sizes = _DENSE_COMPILE_PROBLEM_SIZES
        for (
            batch,
            num_heads,
            head_dim,
            seqlens_Q,
            seqlens_KV,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_module(
                    batch=batch,
                    seqlens_Q=seqlens_Q,
                    seqlens_KV=seqlens_KV,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    is_causal=is_causal,
                    causal_type=CausalType.BottomRight,
                    atol=1e-3,
                    backend="flash4",
                )

    @pytest.mark.L0
    @skip_if_flash4_not_supported()
    def test_compiled_flash4_inference_is_bit_exact(self):
        """Compiled flash4 inference must equal eager exactly.

        ``test_compiled_flash4`` above compiles the *training* graph. Inference is a separate
        risk: FA4 registers no torch.library op, so before flash4 routed through the
        cosmos3_flash4::fmha_fwd custom op, AOTAutograd traced past its DLPack kernel launch
        and a no-grad compiled graph returned the uninitialised ``torch.empty`` output -- all NaN,
        with no error raised. The failure was silent, so it needs an explicit guard.
        """
        query = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16)

        for is_causal in (False, True):
            kwargs = dict(
                backend="flash4",
                is_causal=is_causal,
                causal_type=CausalType.BottomRight if is_causal else None,
            )
            torch._dynamo.reset()
            eager = i4_attention(query, query, query, **kwargs)
            compiled = torch.compile(lambda q: i4_attention(q, q, q, **kwargs), fullgraph=True)(query)
            torch.cuda.synchronize()
            assert not torch.isnan(compiled).any(), f"compiled flash4 returned NaN ({is_causal=})"
            torch.testing.assert_close(compiled, eager, atol=0, rtol=0)

    @pytest.mark.L0
    @skip_if_cudnn_not_supported()
    @skip_if_not_blackwell()
    def test_compiled_cudnn(self):
        # Non-varlen only: every problem size uses single-segment seqlens, so is_varlen
        # is False (see _test_module). cuDNN uses top-left causal masking, like NATTEN.
        problem_sizes = _DENSE_COMPILE_PROBLEM_SIZES
        for (
            batch,
            num_heads,
            head_dim,
            seqlens_Q,
            seqlens_KV,
        ) in problem_sizes:
            for is_causal in [False, True]:
                self._test_module(
                    batch=batch,
                    seqlens_Q=seqlens_Q,
                    seqlens_KV=seqlens_KV,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    is_causal=is_causal,
                    causal_type=CausalType.TopLeft,
                    atol=1e-3,
                    backend="cudnn",
                )


if __name__ == "__main__":
    torch.manual_seed(42)
    unittest.main()
