# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _skip_without_quack() -> None:
    # require_sm100: the op runs only on compute capability 10.x.
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Requires an SM100 GPU")
    pytest.importorskip("quack.gemm_interface")


def _problem(k: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # Skewed 16-aligned groups, two of them empty, plus 48 trailing padding rows past the last group.
    sizes = torch.tensor([0, 48, 512, 16, 0, 1024, 208, 96], dtype=torch.int32)
    rows = int(sizes.sum())
    padded = rows + 48
    torch.manual_seed(0)
    a = torch.randn(padded, k, device="cuda", dtype=torch.bfloat16)  # [P,K]
    # Expert weights in the experts' output-first storage; the GEMMs take their ``.mT`` [E,K,N] views.
    w = torch.randn(len(sizes), n, k, device="cuda", dtype=torch.bfloat16) * 0.05  # [E,N,K]
    offs = sizes.cumsum(0, dtype=torch.int32).cuda()  # [E]
    return a, w, offs, rows


@pytest.mark.parametrize("k,n", [(256, 384), (192, 256)])
def test_quack_grouped_mm_matches_torch_grouped_mm(k: int, n: int) -> None:
    _skip_without_quack()
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    a, w, offs, rows = _problem(k, n)
    a_ref, w_ref = a.clone().requires_grad_(True), w.clone().requires_grad_(True)  # [P,K], [E,N,K]
    a_q, w_q = a.clone().requires_grad_(True), w.clone().requires_grad_(True)  # [P,K], [E,N,K]
    dout = torch.randn(a.shape[0], n, device="cuda", dtype=torch.bfloat16)  # [P,N]
    dout[rows:] = 0  # nothing downstream reads the padding rows

    expected = torch._grouped_mm(a_ref, w_ref.mT, offs=offs)  # [P,N]
    expected.backward(dout)
    actual = quack_grouped_mm(a_q, w_q.mT, offs)  # [P,N]
    actual.backward(dout)

    assert _relative_error(actual[:rows], expected[:rows]) < 1e-2
    assert _relative_error(a_q.grad[:rows], a_ref.grad[:rows]) < 1e-2
    assert _relative_error(w_q.grad, w_ref.grad) < 1e-2
    # Experts without rows get an exact zero weight gradient.
    assert w_q.grad[0].eq(0).all() and w_q.grad[4].eq(0).all()


def test_quack_grouped_mm_compiles_with_backward() -> None:
    _skip_without_quack()
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    a, w1, offs, rows = _problem(256, 384)

    def two_layer(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        h = quack_grouped_mm(x, w1.mT, offs)  # [P,N]
        return quack_grouped_mm(torch.nn.functional.silu(h), w2.mT, offs)  # [P,K]

    w2 = torch.randn(w1.shape[0], 256, 384, device="cuda", dtype=torch.bfloat16) * 0.05  # [E,K,N], output-first
    inputs = [t.clone().requires_grad_(True) for t in (a, w1, w2)]
    eager_inputs = [t.clone().detach().requires_grad_(True) for t in (a, w1, w2)]
    compiled = torch.compile(two_layer, fullgraph=True)
    compiled(*inputs)[:rows].float().square().sum().backward()
    two_layer(*eager_inputs)[:rows].float().square().sum().backward()
    # Rows past the last group are never written (as with torch._grouped_mm), so compare real rows only.
    assert _relative_error(inputs[0].grad[:rows], eager_inputs[0].grad[:rows]) < 1e-2
    for got, want in zip(inputs[1:], eager_inputs[1:], strict=True):
        assert _relative_error(got.grad, want.grad) < 1e-2


def test_quack_grouped_mm_weight_grad_keeps_output_first_layout() -> None:
    """Expert weights are stored output-first ([E,N,K]) and used as ``.mT``; their gradient must
    come back with the same strides, or AccumulateGrad copies the whole gradient once more."""
    _skip_without_quack()
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    a, w, offs, rows = _problem(256, 384)
    stored = w.clone().requires_grad_(True)  # [E,N,K] leaf, as in MoEExperts
    reference = w.clone().requires_grad_(True)
    dout = torch.randn(a.shape[0], 384, device="cuda", dtype=torch.bfloat16)  # [P,N]
    quack_grouped_mm(a, stored.mT, offs).backward(dout)
    torch._grouped_mm(a, reference.mT, offs=offs).backward(dout)
    assert stored.grad.stride() == stored.stride()
    assert _relative_error(stored.grad, reference.grad) < 1e-2


def test_quack_grouped_mm_never_autotunes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed batches change the routed row count every step; quack's shape-keyed autotuner must
    never run inside training, for any row count."""
    _skip_without_quack()
    from quack.gemm_interface import gemm_tuned

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    def refuse(*args, **kwargs):
        raise AssertionError("quack autotuner invoked")

    monkeypatch.setattr(type(gemm_tuned), "__call__", refuse)
    a, w_stored, offs, rows = _problem(256, 384)
    for trailing in (48, 16, 160):  # three different routed row counts
        x = a.new_zeros(rows + trailing, a.shape[1])
        x[:rows] = a[:rows]
        x.requires_grad_(True)
        w = w_stored.clone().requires_grad_(True)  # [E,N,K]
        quack_grouped_mm(x, w.mT, offs)[:rows].float().square().sum().backward()


def test_one_setting_per_gemm_kind() -> None:
    _skip_without_quack()
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        _SETTINGS,
    )

    assert set(_SETTINGS) == {"varlen_m", "varlen_k"}
    assert not _SETTINGS["varlen_m"].swap_ab  # quack rejects swap_ab with varlen M


def test_quack_sm100_gemms_build_without_pdl() -> None:
    """Every quack SM100 GEMM the op builds has PDL off (quack issue #206: an intermittent illegal
    instruction from reading cu_seqlens before the previous kernel's writes are visible)."""
    _skip_without_quack()
    import cutlass
    from quack.gemm_default_epi import GemmDefaultSm100

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    a, w, offs, _ = _problem(256, 384)
    quack_grouped_mm(a, w.mT, offs)  # the first GEMM turns PDL off
    gemm = GemmDefaultSm100(cutlass.Float32, cutlass.BFloat16, (256, 256), (2, 1, 1), use_pdl=True)
    assert gemm.use_pdl is False


# The exporter shortens the package prefix. Each dot is one directory above this test's sibling module.
_QUACK_MODULE = "cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm"
_QUACK_IMPORT_ROOT = Path(__file__).resolve().parents[_QUACK_MODULE.count(".")]


def test_quack_subprocess_import_root() -> None:
    source = _QUACK_IMPORT_ROOT.joinpath(*_QUACK_MODULE.split(".")).with_suffix(".py")
    assert source.samefile(Path(__file__).with_name("quack_grouped_mm.py"))


def test_quack_grouped_mm_writes_no_kernel_to_disk(tmp_path: Path) -> None:
    """quack's on-disk kernel cache stays off: a fresh process compiles in memory and writes nothing to
    ``QUACK_CACHE_DIR``, even with ``QUACK_CACHE_ENABLED=1``."""
    _skip_without_quack()
    script = (
        "import torch, quack.cache\n"
        f"from {_QUACK_MODULE} import quack_grouped_mm\n"
        "a = torch.randn(256, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)\n"
        "w = torch.randn(2, 256, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)\n"
        "offs = torch.tensor([128, 256], device='cuda', dtype=torch.int32)\n"
        "quack_grouped_mm(a, w.mT, offs).float().sum().backward()\n"
        "torch.cuda.synchronize()\n"
        "assert quack.cache.CACHE_ENABLED is False\n"
    )
    cache_dir = tmp_path / "quack_cache"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_QUACK_IMPORT_ROOT), os.environ.get("PYTHONPATH")])),
        "QUACK_CACHE_ENABLED": "1",
        "QUACK_CACHE_DIR": str(cache_dir),
        "QUACK_HOME": str(cache_dir),
    }
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, timeout=600)
    assert not cache_dir.exists() or not any(cache_dir.rglob("*.o"))


def test_disable_pdl_fails_loudly_if_quack_drops_use_pdl(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a quack release renames or removes use_pdl, the patch must fail rather than run with PDL."""
    pytest.importorskip("quack.gemm_sm100")
    import quack.gemm_sm100

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        _disable_pdl,
    )

    class GemmWithoutPdl:
        def __init__(self, acc_dtype, a_dtype, mma_tiler_mnk, cluster_shape_mnk):
            pass

    monkeypatch.setattr(quack.gemm_sm100, "GemmSm100", GemmWithoutPdl)
    _disable_pdl.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="no longer takes use_pdl"):
            _disable_pdl()
    finally:
        _disable_pdl.cache_clear()


def test_require_sm100_rejects_other_architectures(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        require_sm100,
    )

    for capability in ((10, 0), (10, 3)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        require_sm100(torch.device("cuda", 0))
    for capability in ((9, 0), (12, 0), (8, 0), (11, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        with pytest.raises(RuntimeError, match=f"SM{capability[0]}{capability[1]}. Use moe.grouped_gemm='torch'"):
            require_sm100(torch.device("cuda", 0))
    with pytest.raises(RuntimeError, match="needs a CUDA device"):
        require_sm100(torch.device("cpu"))


def test_quack_grouped_mm_fails_fast_off_sm100(monkeypatch: pytest.MonkeyPatch) -> None:
    """The op itself refuses a non-SM100 GPU before reaching quack's compiler."""
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device")
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
        quack_grouped_mm,
    )

    a, w, offs, _ = _problem(256, 384)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    with pytest.raises(RuntimeError, match="tested only on SM100"):
        quack_grouped_mm(a, w.mT, offs)
