# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

SDPA backend unit tests.
"""

import pytest
import torch
from torch import Tensor

from cosmos_framework.model.attention.backends import choose_backend
from cosmos_framework.model.attention.cudnn import CUDNN_SUPPORTED
from cosmos_framework.model.attention.frontend import attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.sdpa.checks import sdpa_attention_check
from cosmos_framework.model.attention.support.environment import is_torch_exporting

pytestmark = pytest.mark.L0


def _reference_attention(query: Tensor, key: Tensor, value: Tensor, *, scale: float, is_causal: bool) -> Tensor:
    """Hand-written dense attention reference: softmax(q k^T * scale) v with explicit GQA
    expansion and a top-left causal mask."""
    q = query.transpose(1, 2)  # [B,H,S_q,D]
    k = key.transpose(1, 2)  # [B,H_kv,S_kv,D]
    v = value.transpose(1, 2)  # [B,H_kv,S_kv,D_v]
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1, output_size=q.shape[1])  # [B,H,S_kv,D]
        v = v.repeat_interleave(group, dim=1, output_size=q.shape[1])  # [B,H,S_kv,D_v]
    scores = q @ k.transpose(-2, -1) * scale  # [B,H,S_q,S_kv]
    if is_causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    return (scores.softmax(dim=-1) @ v).transpose(1, 2)  # [B,S_q,H,D_v]


def _check_kwargs(**overrides) -> dict:
    kwargs = {
        "query_shape": torch.Size([1, 8, 4, 32]),
        "key_shape": torch.Size([1, 8, 4, 32]),
        "value_shape": torch.Size([1, 8, 4, 32]),
        "dtype": torch.float32,
        "device": torch.device("cpu"),
        "requires_grad": False,
        "is_causal": False,
        "causal_type": None,
        "is_varlen": False,
        "raise_error": False,
    }
    kwargs.update(overrides)
    return kwargs


def _choose(**overrides) -> str | None:
    kwargs = {
        "query_shape": torch.Size([1, 8, 4, 32]),
        "key_shape": torch.Size([1, 8, 4, 32]),
        "value_shape": torch.Size([1, 8, 4, 32]),
        "dtype": torch.float32,
        "device": torch.device("cpu"),
        "requires_grad": False,
        "is_causal": False,
        "causal_type": None,
        "is_varlen": False,
        "raise_error": False,
    }
    kwargs.update(overrides)
    return choose_backend(**kwargs)


@pytest.fixture(autouse=True)
def _clean_backend_state(monkeypatch):
    """choose_backend is lru_cached and COSMOS_ATTN_BACKENDS filters the defaults."""
    monkeypatch.delenv("COSMOS_ATTN_BACKENDS", raising=False)
    choose_backend.cache_clear()
    yield
    choose_backend.cache_clear()


@pytest.mark.CPU
@pytest.mark.parametrize(
    "heads,heads_kv,seqlen_q,seqlen_kv,scale,is_causal,causal_type",
    [
        (4, 4, 8, 8, None, False, None),  # MHA
        (8, 2, 8, 16, None, False, None),  # GQA
        (4, 4, 8, 8, 0.25, False, None),  # custom scale
        (4, 4, 8, 8, -0.25, False, None),  # negative scale (folded via -q for ONNX export)
        (4, 2, 4, 8, None, True, CausalType.TopLeft),  # causal, seqlen_q < seqlen_kv
        (8, 8, 8, 8, None, True, CausalType.DontCare),  # causal, seqlen_q == seqlen_kv
    ],
)
def test_sdpa_cpu_parity(heads, heads_kv, seqlen_q, seqlen_kv, scale, is_causal, causal_type):
    torch.manual_seed(0)
    head_dim = 32
    q = torch.randn(2, seqlen_q, heads, head_dim)
    k = torch.randn(2, seqlen_kv, heads_kv, head_dim)
    v = torch.randn(2, seqlen_kv, heads_kv, head_dim)

    out = attention(q, k, v, is_causal=is_causal, causal_type=causal_type, scale=scale, backend="sdpa")
    ref = _reference_attention(q, k, v, scale=scale if scale is not None else head_dim**-0.5, is_causal=is_causal)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.CPU
def test_sdpa_check_accepts_dense():
    assert sdpa_attention_check(**_check_kwargs())


@pytest.mark.CPU
@pytest.mark.parametrize(
    "overrides",
    [
        {"is_varlen": True},
        {"return_lse": True},
        {"deterministic": True},
        {"is_causal": True, "causal_type": CausalType.BottomRight},
    ],
)
def test_sdpa_check_rejects(overrides):
    assert sdpa_attention_check(**_check_kwargs(**overrides)) is False


@pytest.mark.CPU
def test_choose_backend_prefers_sdpa_when_exporting():
    assert _choose(is_exporting=True) == "sdpa"


@pytest.mark.CPU
def test_choose_backend_exporting_varlen_not_sdpa():
    # SDPA is dense-only, so exporting must not bypass its compatibility check.
    assert _choose(is_exporting=True, is_varlen=True) != "sdpa"


@pytest.mark.CPU
@pytest.mark.parametrize(
    "env_value,expected",
    [
        ("-sdpa", None),  # banned: export must not pick it
        ("sdpa", "sdpa"),  # allow-list with the opt-in name: picked
    ],
)
def test_choose_backend_export_respects_env_filter(monkeypatch, env_value, expected):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", env_value)
    assert _choose(is_exporting=True) == expected


@pytest.mark.CPU
def test_choose_backend_export_respects_env_filter_cudnn(monkeypatch):
    # "cudnn" is only a valid allow-list name on an arch whose default list contains it.
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "cudnn")
    monkeypatch.setattr("cosmos_framework.model.attention.backends.get_arch_tag", lambda device: 90)
    assert _choose(is_exporting=True) != "sdpa"


@pytest.mark.CPU
@pytest.mark.parametrize("env_value", ["cudnn", "flash4"])
@pytest.mark.parametrize("is_exporting", [False, True])
def test_choose_backend_cpu_unavailable_allow_list(monkeypatch, env_value, is_exporting):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", env_value)
    assert _choose(is_exporting=is_exporting) is None


@pytest.mark.CPU
def test_frontend_attention_eager_cpu_unavailable_backend_raises(monkeypatch):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "cudnn")
    q, k, v = torch.randn(3, 1, 4, 2, 32).unbind()
    with pytest.raises(ValueError, match=r"^Could not find a compatible Attention backend"):
        attention(q, k, v)


@pytest.mark.CPU
def test_choose_backend_export_mixed_filter_raises(monkeypatch):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "-sdpa,cudnn")
    with pytest.raises(ValueError, match="Cannot mix ban-list"):
        _choose(is_exporting=True)


@pytest.mark.CPU
@pytest.mark.parametrize("is_exporting", [False, True])
def test_choose_backend_rejects_unknown_allow_list_name(monkeypatch, is_exporting):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "sdpa,definitely_a_typo")
    with pytest.raises(ValueError, match=r"Invalid backend.*definitely_a_typo"):
        _choose(is_exporting=is_exporting)


@pytest.mark.CPU
def test_frontend_attention_eager_cpu_sdpa_opt_in(monkeypatch):
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "sdpa")
    q, k, v = torch.randn(3, 1, 4, 2, 32).unbind()
    torch.testing.assert_close(attention(q, k, v), attention(q, k, v, backend="sdpa"))


@pytest.mark.CPU
def test_frontend_attention_exports_to_sdpa():
    """torch.export of a dense call to frontend.attention must emit the public SDPA op,
    not a fused-backend op with no ONNX translation."""

    class _Attention(torch.nn.Module):
        def forward(self, query, key, value):
            return attention(query, key, value)

    torch.manual_seed(0)
    q = torch.randn(1, 4, 8, 32)  # [B,S_q,H,D]
    k = torch.randn(1, 8, 2, 32)  # [B,S_kv,H_kv,D]
    v = torch.randn(1, 8, 2, 32)  # [B,S_kv,H_kv,D_v]
    kv_len = torch.export.Dim("kv_len", min=2, max=128)

    exported = torch.export.export(
        _Attention(),
        (q, k, v),
        dynamic_shapes={"query": None, "key": {1: kv_len}, "value": {1: kv_len}},
    )

    targets = [str(node.target) for node in exported.graph.nodes]
    assert any("scaled_dot_product_attention" in target for target in targets)
    assert not any("cudnn" in target for target in targets)

    # The exported program must still produce the right numbers on a different KV length.
    q2 = torch.randn(1, 4, 8, 32)
    k2 = torch.randn(1, 16, 2, 32)
    v2 = torch.randn(1, 16, 2, 32)
    torch.testing.assert_close(
        exported.module()(q2, k2, v2),
        _reference_attention(q2, k2, v2, scale=32**-0.5, is_causal=False),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.CPU
def test_is_torch_exporting_false_under_torch_compile():
    """Torch 2.10's Dynamo replaces torch.compiler.is_exporting() with True under torch.compile."""

    def probe(x):
        return x + 1 if is_torch_exporting() else x - 1

    x = torch.zeros(2)
    torch._dynamo.reset()
    assert torch.equal(torch.compile(probe, fullgraph=True)(x), x - 1)


@pytest.mark.CPU
def test_compiled_attention_does_not_prefer_sdpa():
    """CPU has no backend without COSMOS_ATTN_BACKENDS, so compiled attention must fail like eager
    attention instead of picking SDPA as if it were exporting."""
    q, k, v = torch.randn(3, 1, 8, 4, 32).unbind()
    torch._dynamo.reset()
    with pytest.raises(Exception, match="Could not find a compatible Attention backend"):
        torch.compile(attention, fullgraph=True)(q, k, v)


@pytest.mark.CPU
@pytest.mark.parametrize("scale", [None, -0.25])
@pytest.mark.parametrize(
    "is_causal,causal_type",
    [
        (False, None),
        (True, CausalType.TopLeft),
    ],
)
def test_frontend_attention_onnx_parity(scale, is_causal, causal_type):
    """A dense frontend.attention call exported through torch.onnx must match the eager
    backend on every dynamic K/V length -- including a negative scale, which the exporter
    folds through sqrt(scale) and would otherwise emit as NaN."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from onnx.reference import ReferenceEvaluator

    class _Attention(torch.nn.Module):
        def forward(self, query, key, value):
            return attention(query, key, value, is_causal=is_causal, causal_type=causal_type, scale=scale)

    torch.manual_seed(0)
    q = torch.randn(1, 4, 8, 32)  # [B,S_q,H,D]
    k = torch.randn(1, 8, 2, 32)  # [B,S_kv,H_kv,D]
    v = torch.randn(1, 8, 2, 32)  # [B,S_kv,H_kv,D_v]
    kv_len = torch.export.Dim("kv_len", min=2, max=128)

    onnx_prog = torch.onnx.export(
        _Attention(),
        (q, k, v),
        dynamo=True,
        dynamic_shapes={"query": None, "key": {1: kv_len}, "value": {1: kv_len}},
    )
    evaluator = ReferenceEvaluator(onnx_prog.model_proto)

    for seqlen_kv in (8, 16):
        k_i = torch.randn(1, seqlen_kv, 2, 32)
        v_i = torch.randn(1, seqlen_kv, 2, 32)
        inputs = {"query": q.numpy(), "key": k_i.numpy(), "value": v_i.numpy()}
        out_onnx = torch.from_numpy(evaluator.run(None, inputs)[0])
        out_eager = attention(q, k_i, v_i, is_causal=is_causal, causal_type=causal_type, scale=scale, backend="sdpa")
        assert not torch.isnan(out_onnx).any()
        torch.testing.assert_close(out_onnx, out_eager, rtol=1e-4, atol=1e-5)


@pytest.mark.GPU
@pytest.mark.skipif(
    not torch.cuda.is_available() or not CUDNN_SUPPORTED,
    reason="Requires CUDA and a supported cuDNN runtime.",
)
@pytest.mark.parametrize(
    "is_causal,causal_type",
    [
        (False, None),
        (True, CausalType.TopLeft),
    ],
)
def test_sdpa_matches_cudnn_cuda(is_causal, causal_type):
    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.randn(2, 64, 8, 64, device=device, dtype=torch.bfloat16)  # [B,S_q,H,D]
    k = torch.randn(2, 128, 2, 64, device=device, dtype=torch.bfloat16)  # [B,S_kv,H_kv,D]
    v = torch.randn(2, 128, 2, 64, device=device, dtype=torch.bfloat16)  # [B,S_kv,H_kv,D_v]

    out_sdpa = attention(q, k, v, is_causal=is_causal, causal_type=causal_type, backend="sdpa")
    out_cudnn = attention(q, k, v, is_causal=is_causal, causal_type=causal_type, backend="cudnn")

    torch.testing.assert_close(out_sdpa, out_cudnn, rtol=2e-2, atol=2e-2)


@pytest.mark.GPU
@pytest.mark.skipif(
    not torch.cuda.is_available() or not CUDNN_SUPPORTED,
    reason="Requires CUDA and a supported cuDNN runtime.",
)
def test_sdpa_cuda_export_dynamic_kv_matches_cudnn():
    class _Attention(torch.nn.Module):
        def forward(self, query, key, value):
            return attention(query, key, value)

    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.randn(2, 64, 8, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 128, 2, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 128, 2, 64, device=device, dtype=torch.bfloat16)
    kv_len = torch.export.Dim("kv_len", min=2, max=256)

    exported = torch.export.export(
        _Attention(),
        (q, k, v),
        dynamic_shapes={"query": None, "key": {1: kv_len}, "value": {1: kv_len}},
    )

    targets = [str(node.target) for node in exported.graph.nodes]
    assert any("scaled_dot_product_attention" in target for target in targets)
    assert not any("cudnn" in target for target in targets)

    for seqlen_kv in (64, 192):
        k_i = torch.randn(2, seqlen_kv, 2, 64, device=device, dtype=torch.bfloat16)
        v_i = torch.randn(2, seqlen_kv, 2, 64, device=device, dtype=torch.bfloat16)
        exported_out = exported.module()(q, k_i, v_i)
        cudnn_out = attention(q, k_i, v_i, backend="cudnn")
        torch.testing.assert_close(exported_out, cudnn_out, rtol=2e-2, atol=2e-2)
