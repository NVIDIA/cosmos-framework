# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Qualify an exported runtime image: the training images (core, cosmos-rl-compat) for CUDA imports, Transformer Engine
fused-Adam updates and offline MoE kernels; the agentic image for its fused-Adam updates (the native seat's optimizer)
and its causal-conv1d (the Qwen3.5 GatedDeltaNet short convolution)."""

import importlib
import importlib.metadata as metadata
import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

RUNTIME_GROUP = os.environ.get("POSTTRAIN_RUNTIME_GROUP")
TRAINING_IMAGES = ("core", "cosmos-rl-compat")
pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(
        RUNTIME_GROUP not in (*TRAINING_IMAGES, "agentic"),
        reason="requires a posttrain runtime container image with Transformer Engine",
    ),
]
# NATTEN, the pinned training versions and the offline MoE kernel test are the training images' own.
requires_training_image = pytest.mark.skipif(RUNTIME_GROUP not in TRAINING_IMAGES, reason="core or cosmos-rl-compat")
# FlashAttention, TensorDict, LeRobot, Cosmos-RL and the baseline utilities exist only in the compat image.
requires_compat = pytest.mark.skipif(RUNTIME_GROUP != "cosmos-rl-compat", reason="cosmos-rl-compat package")
requires_agentic = pytest.mark.skipif(RUNTIME_GROUP != "agentic", reason="agentic image")


def test_vllm_level_two_buffer_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.worker.gpu_worker import _copy_sleep_buffer

    monkeypatch.delenv("POSTTRAIN_PINNED_HANDOFF", raising=False)
    source = torch.arange(2048**2, dtype=torch.int32, device="cuda").view(2048, 2048).T  # [W,H]
    expected = source.cpu()  # [W,H]
    backup = _copy_sleep_buffer(source)  # [W,H]
    assert backup.device.type == "cpu"
    assert backup.is_pinned()
    source.zero_()  # [W,H]
    torch.testing.assert_close(backup, expected, rtol=0, atol=0)

    small = torch.arange(1024, dtype=torch.int32, device="cuda")  # [1024]
    small_backup = _copy_sleep_buffer(small)  # [1024]
    assert not small_backup.is_pinned()
    torch.testing.assert_close(small_backup, small.cpu(), rtol=0, atol=0)

    monkeypatch.setenv("POSTTRAIN_PINNED_HANDOFF", "0")
    source.copy_(expected)  # [W,H]
    pageable_backup = _copy_sleep_buffer(source)  # [W,H]
    assert not pageable_backup.is_pinned()
    source.zero_()  # [W,H]
    torch.testing.assert_close(pageable_backup, expected, rtol=0, atol=0)


@requires_training_image
def test_grpo_runtime_imports() -> None:
    assert sys.prefix == "/opt/venv/posttrain"
    assert metadata.version("vllm") == "0.30.0"
    assert metadata.version("transformers") == "5.17.0"
    assert metadata.version("xgrammar") == "0.2.7"
    assert metadata.version("flashinfer-python") == "0.6.18.post1"
    assert torch.__version__ == "2.13.0+cu130"
    assert torch.cuda.is_available()
    value = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)  # [M,K]
    result = value @ value  # [M,M]
    assert bool((result == 32).all().item())
    modules = [
        "vllm._C_stable_libtorch",
        "vllm._moe_C_stable_libtorch",
        "flashinfer",
        "nixl",
        "cupy",
        "torchvision",
        "cv2",
        "natten",
        "torchaudio",
        "cosmos_framework.posttrain.entrypoints.grpo",
        "cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe",
    ]
    if RUNTIME_GROUP == "cosmos-rl-compat":
        modules += [
            "kornia",
            "psycopg2",
            "pycocotools.mask",
            "zarr",
            "peft",
            "lerobot.datasets.lerobot_dataset",
            "cosmos_rl",
            "flash_attn",
            "tensordict",
            "torchao",
        ]
    for name in modules:
        importlib.import_module(name)
    versions = {
        name: metadata.version(name)
        for name in (
            "vllm",
            "torch",
            "transformers",
            "ray",
            "flashinfer-python",
            "apex",
            "transformer_engine",
            "nixl-cu13",
        )
    }
    print(json.dumps({"versions": versions, "gpu": torch.cuda.get_device_name()}, indent=2), flush=True)


def test_grpo_apex_updates() -> None:
    """The deprecated explicit `impl="apex"` route (posttrain's wrapper) still has its kernel in every image."""
    from cosmos_framework.posttrain.utils.fused_adam import FusedAdam

    initial = torch.linspace(-1, 1, 128, device="cuda", dtype=torch.bfloat16)  # [128]
    parameter = torch.nn.Parameter(initial.clone())  # [128]
    reference = torch.nn.Parameter(initial.float())  # [128]
    options = dict(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    actual_optimizer = FusedAdam([parameter], **options)
    reference_optimizer = torch.optim.AdamW([reference], **options)
    for step in range(3):
        gradient = torch.full_like(parameter, 0.25 * (step + 1))  # [128]
        parameter.grad = gradient  # [128]
        reference.grad = gradient.float()  # [128]
        actual_optimizer.step()
        reference_optimizer.step()
        assert actual_optimizer.param_groups_master is not None
        master = actual_optimizer.param_groups_master[0]["params"][0]  # [128]
        torch.testing.assert_close(master, reference, atol=2e-6, rtol=2e-6)
        expected = reference.bfloat16()  # [128]
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
    torch.cuda.synchronize()
    print("APEX_GPU_SMOKE_PASS: three updates match FP32 AdamW and BF16 parameters exactly")


def test_grpo_te_fused_adam_updates() -> None:
    """`fusedadam` (the framework's Transformer Engine FusedAdam, fp32 masters in the optimizer state) against fp32
    AdamW on the same gradients: the masters agree to fp32 rounding and the bf16 parameters are their rounded view."""
    from cosmos_framework.trainer.optimization.fused_adam import MASTER_KEY, FusedAdam

    initial = torch.linspace(-1, 1, 128, device="cuda", dtype=torch.bfloat16)  # [128]
    parameter = torch.nn.Parameter(initial.clone())  # [128]
    reference = torch.nn.Parameter(initial.float())  # [128]
    options = dict(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    actual_optimizer = FusedAdam([parameter], capturable=True, master_weights=True, masters_in_state=True, **options)
    reference_optimizer = torch.optim.AdamW([reference], **options)
    for step in range(3):
        gradient = torch.full_like(parameter, 0.25 * (step + 1))  # [128]
        parameter.grad = gradient  # [128]
        reference.grad = gradient.float()  # [128]
        actual_optimizer.step()
        reference_optimizer.step()
        master = actual_optimizer.state[parameter][MASTER_KEY]  # [128]
        torch.testing.assert_close(master, reference, atol=2e-6, rtol=2e-6)
        expected = reference.bfloat16()  # [128]
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
    torch.cuda.synchronize()
    print("TE_FUSED_ADAM_GPU_SMOKE_PASS: three updates match FP32 AdamW and BF16 parameters exactly")


@requires_agentic
def test_agentic_qwen35_short_convolution_runs_causal_conv1d() -> None:
    """Transformers' Qwen3.5 GatedDeltaNet short convolution dispatches to causal-conv1d, not its reference PyTorch
    fallback, and matches that reference forward and backward on a Qwen3.5-35B-A3B-sized layer."""
    from causal_conv1d import causal_conv1d_fn as kernel
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as modeling

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            fallbacks.append(record.getMessage())

    fallbacks: list[str] = []
    recorder = Recorder()
    hub_logger = logging.getLogger("transformers.integrations.hub_kernels")
    hub_logger.addHandler(recorder)
    torch.manual_seed(0)
    channels, length, width = 8192, 4096, 4
    # The layer's qkv projection, transposed to [B, C, L] with channels contiguous, as GatedDeltaNet passes it.
    source = torch.randn(1, length, channels, device="cuda", dtype=torch.bfloat16).transpose(1, 2)  # [1, C, L]
    source.requires_grad_(True)
    weight = (0.5 * torch.randn(channels, width, device="cuda", dtype=torch.bfloat16)).requires_grad_(True)  # [C, W]
    try:
        output = modeling.causal_conv1d_fn(source, weight, None, activation="silu")  # [1, C, L]
    finally:
        hub_logger.removeHandler(recorder)
    assert not [message for message in fallbacks if "falling back" in message], fallbacks
    torch.testing.assert_close(output, kernel(source, weight, None, activation="silu"), rtol=0, atol=0)
    reference_source = source.detach().float().requires_grad_(True)  # [1, C, L]
    reference_weight = weight.detach().float().requires_grad_(True)  # [C, W]
    convolved = torch.nn.functional.conv1d(
        reference_source, reference_weight.unsqueeze(1), padding=width - 1, groups=channels
    )  # [1, C, L + W - 1]
    reference = torch.nn.functional.silu(convolved[..., :length])  # [1, C, L]
    upstream = torch.randn_like(reference)  # [1, C, L]
    output.backward(upstream.bfloat16())
    reference.backward(upstream)

    def relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
        return ((actual.float() - expected).norm() / expected.norm()).item()

    errors = {
        "output": relative(output, reference),
        "source_grad": relative(source.grad, reference_source.grad),
        "weight_grad": relative(weight.grad, reference_weight.grad),
    }
    # BF16 inputs and outputs against an FP32 reference: errors of a few BF16 ulps (2**-8 ~ 0.0039).
    assert all(error < 1e-2 for error in errors.values()), errors
    print(json.dumps({"causal_conv1d": metadata.version("causal-conv1d"), "relative_errors": errors}))


@requires_training_image
def test_grpo_offline_moe_kernel() -> None:
    fused_moe = importlib.import_module("flashinfer.jit.fused_moe")

    versions = {
        package: metadata.version(package)
        for package in ("vllm", "torch", "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache")
    }
    assert versions["vllm"] == "0.30.0"
    assert versions["torch"] == "2.13.0+cu130"
    assert all(
        version.split("+")[0] == "0.6.18.post1" for key, version in versions.items() if key.startswith("flashinfer")
    )
    with patch("flashinfer.jit.cubin_loader.download_file", side_effect=AssertionError("unexpected kernel download")):
        spec = fused_moe.gen_trtllm_gen_fused_moe_sm100_module()
        assert spec.is_aot, f"MoE kernel not precompiled: {spec.aot_path}"
        spec.build_and_load()
    print(json.dumps({"versions": versions, "moe_library": str(spec.get_library_path()), "is_aot": spec.is_aot}))


@requires_training_image
def test_grpo_triton_compiler() -> None:
    """Compile for the allocated GPU using the image-selected CUDA compiler."""

    @torch.compile(fullgraph=True)
    def add_one(source: torch.Tensor) -> torch.Tensor:  # source/return: [128]
        return source + 1  # [128]

    source = torch.arange(128, dtype=torch.float32, device="cuda")  # [128]
    destination = add_one(source)  # [128]
    torch.testing.assert_close(destination, source + 1, rtol=0, atol=0)  # [128]


@requires_training_image
def test_grpo_natten_forward_backward() -> None:
    """Exercise the rebuilt native extension, including its training backward pass."""
    from natten.functional import na1d

    query = torch.randn((1, 128, 2, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [B,L,H,D]
    key = torch.randn_like(query, requires_grad=True)  # [B,L,H,D]
    value = torch.ones_like(query, requires_grad=True)  # [B,L,H,D]
    # A local window forces neighborhood attention instead of the full-attention fallback.
    result = na1d(query, key, value, kernel_size=3, backend="blackwell-fna")  # [B,L,H,D]
    torch.testing.assert_close(result, value, atol=0.01, rtol=0.01)
    result.sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert bool(torch.isfinite(tensor.grad).all())
    torch.cuda.synchronize()


@pytest.mark.parametrize("force_flash4", [False, True], ids=["default_backend", "flash4"])
def test_grpo_packed_attention_forward_backward(monkeypatch: pytest.MonkeyPatch, force_flash4: bool) -> None:
    """The default packed policy path and installed FA4 preserve independent causal sequences and gradients."""
    from cosmos_framework.model.attention.backends import choose_backend
    from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos

    assert metadata.version("flash-attn-4") == "4.0.0b37"
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("packed Blackwell runtime qualification")
    if force_flash4:
        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    else:
        monkeypatch.delenv("COSMOS_ATTN_BACKENDS", raising=False)
    # The dispatcher caches by tensor properties, so changing the environment alone cannot switch it.
    choose_backend.cache_clear()
    torch.manual_seed(42)
    lengths = (17, 129, 67)
    total = sum(lengths)
    query = torch.randn((1, 32, total, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [1,H,T,D]
    key = torch.randn((1, 4, total, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [1,Hkv,T,D]
    value = torch.randn_like(key, requires_grad=True)  # [1,Hkv,T,D]
    inputs = (query, key, value)
    references = tuple(t.detach().float().requires_grad_() for t in inputs)  # three [1,H/Hkv,T,D]
    boundaries = torch.tensor([0, 17, 146, total], device="cuda", dtype=torch.int32)  # [N+1]

    class CausalAttention(torch.nn.Module):
        is_causal: bool = True

    module = CausalAttention()
    actual, _ = hf_attention_cosmos(
        module,
        query,
        key,
        value,
        None,
        cu_seq_lens_q=boundaries,
        cu_seq_lens_k=boundaries,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
    )  # [1,T,H,D]
    choose_backend.cache_clear()
    pieces = []
    start = 0
    for length in lengths:
        q, k, v = (t[:, :, start : start + length] for t in references)  # three [1,H/Hkv,L,D]
        pieces.append(
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        )  # [1,H,L,D]
        start += length
    expected = torch.cat(pieces, dim=2).transpose(1, 2)  # [1,T,H,D]
    upstream = torch.randn_like(actual)  # [1,T,H,D]
    actual.backward(upstream)
    expected.backward(upstream.float())
    for tensor, reference in zip(
        (actual, *(t.grad for t in inputs)), (expected, *(t.grad for t in references)), strict=True
    ):
        assert tensor is not None and reference is not None
        error = torch.linalg.vector_norm(tensor.float() - reference) / torch.linalg.vector_norm(reference)  # scalar
        assert torch.isfinite(error) and error.item() < 0.02
    torch.cuda.synchronize()


@requires_compat
def test_grpo_flash_attention_forward_backward() -> None:
    from flash_attn import flash_attn_func

    query = torch.randn((1, 128, 2, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [B,L,H,D]
    key = torch.randn_like(query, requires_grad=True)  # [B,L,H,D]
    value = torch.randn_like(query, requires_grad=True)  # [B,L,H,D]
    result = flash_attn_func(query, key, value)  # [B,L,H,D]
    reference = torch.nn.functional.scaled_dot_product_attention(
        query.float().transpose(1, 2),  # [B,H,L,D]
        key.float().transpose(1, 2),  # [B,H,L,D]
        value.float().transpose(1, 2),  # [B,H,L,D]
    ).transpose(1, 2)  # [B,L,H,D]
    torch.testing.assert_close(result.float(), reference, atol=0.01, rtol=0.01)
    result.sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert bool(torch.isfinite(tensor.grad).all())


@requires_compat
def test_grpo_lerobot_dataset_roundtrip(tmp_path: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        repo_id="example/runtime-check",
        fps=10,
        root=root,
        features={
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
            "observation.images.camera": {
                "dtype": "video",
                "shape": (64, 64, 3),
                "names": ["height", "width", "channels"],
            },
        },
        use_videos=True,
    )
    state = torch.tensor([1.0, 2.0])  # [2]
    image = np.full((64, 64, 3), 128, dtype=np.uint8)  # [H,W,C]
    for _ in range(2):
        dataset.add_frame(
            {"observation.state": state.clone(), "observation.images.camera": image.copy(), "task": "runtime check"}
        )  # state: [2], image: [H,W,C]
    dataset.save_episode()
    dataset.finalize()
    restored = LeRobotDataset("example/runtime-check", root=root)
    assert len(restored) == 2
    torch.testing.assert_close(restored[0]["observation.state"], state)
    decoded = restored[0]["observation.images.camera"]  # [C,H,W]
    torch.testing.assert_close(decoded, torch.full((3, 64, 64), 128 / 255), atol=0.02, rtol=0)  # [C,H,W]
