# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Opt-in B200 checks against Cosmos 3.5 expert dimensions and production routing.

Set COSMOS_MOE_GPU_TEST=1 with the pinned DeepGEMM / FlashInfer environments.
These tests use synthetic weights; no checkpoint or generation-quality claim.
"""

import gc
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    Qwen3VLMoeTextSparseMoeBlock,
    _weighted_expert_counts,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    BackendUnavailable,
    MoEBackendConfig,
    MoEExperts,
    configure_moe,
    prepare_moe,
)

pytestmark = [
    pytest.mark.GPU,
    pytest.mark.L1,
    pytest.mark.skipif(os.environ.get("COSMOS_MOE_GPU_TEST") != "1", reason="Opt-in pinned B200 environment required"),
]
BACKENDS = [
    MoEBackendConfig("deep_gemm"),
    MoEBackendConfig("flash_infer_cutedsl"),
    MoEBackendConfig("flash_infer_cutlass"),
]


@pytest.fixture(autouse=True)
def _clean_gpu() -> Iterator[None]:
    yield
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.compiler.reset()


def _config(model: str, top_k: int = 8) -> Qwen3VLMoeTextConfig:
    hidden, intermediate = (2048, 768) if model == "super" else (4096, 1536)
    return Qwen3VLMoeTextConfig(
        hidden_size=hidden, moe_intermediate_size=intermediate, num_experts=128, num_experts_per_tok=top_k
    )


def _module(config: Qwen3VLMoeTextConfig, backend: MoEBackendConfig) -> MoEExperts:
    module = MoEExperts(
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts,
        config.num_experts_per_tok,
        backend_config=backend,
    )
    module = module.to(device="cuda", dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cuda"))
    return module


def _inputs(
    config: Qwen3VLMoeTextConfig, tokens: int, skewed: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)  # [T,D]
    logits = torch.randn(tokens, config.num_experts, device="cuda")  # [T,E]
    if skewed:
        logits[:, : config.num_experts_per_tok].add_(8)  # [T,K]
    ids = logits.topk(config.num_experts_per_tok, dim=-1).indices  # [T,K]
    scores = torch.rand(tokens, config.num_experts_per_tok, device="cuda")  # [T,K]
    scores = (scores / scores.sum(dim=-1, keepdim=True)).bfloat16()  # [T,K]
    counts = _weighted_expert_counts(ids, config.num_experts, None)  # [E]
    return x, scores, ids, counts


def _assert_output(actual: torch.Tensor, expected: torch.Tensor) -> None:  # both [T,D]
    assert torch.isfinite(actual).all()
    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)  # scalar
    assert relative_l2.item() < 0.02, relative_l2.item()
    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.03)


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
@pytest.mark.parametrize("model", ["super", "ultra"])
@pytest.mark.parametrize("tokens", [1, 127, 540, 3510, 8280])
@torch.no_grad()
def test_cosmos35_shapes(backend: MoEBackendConfig, model: str, tokens: int) -> None:
    torch.manual_seed(1234)
    config = _config(model)
    module = _module(config, backend)
    reference = Qwen3VLMoeTextExpertsGroupedMm(config).to(device="cuda", dtype=torch.bfloat16).eval()
    reference.load_state_dict(module.state_dict(), strict=True)
    try:
        module.prepare(tokens)
        assert module.selected_backend.startswith(backend.backend)
        for skewed in (False, True):
            x, scores, ids, counts = _inputs(config, tokens, skewed)  # [T,D], 2x[T,K], [E]
            _assert_output(module(x, scores, ids, counts), reference(x, scores, ids, counts, None))
    finally:
        module.close()


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
@pytest.mark.parametrize("top_k", [1, 7, 8])
@torch.no_grad()
def test_masks_fullgraph_replay_and_weight_reload(backend: MoEBackendConfig, top_k: int) -> None:
    config = _config("super", top_k)
    module = _module(config, backend)
    native = _module(config, MoEBackendConfig())
    native.load_state_dict(module.state_dict(), strict=True)
    x, scores, ids, counts = _inputs(config, 128)  # [T,D], 2x[T,K], [E]
    mask = torch.arange(128, device="cuda") < 91  # [T]
    x[91:].fill_(float("nan"))  # [37,D]
    scores[91:].fill_(float("nan"))  # [37,K]
    counts = _weighted_expert_counts(ids, config.num_experts, mask.float())  # [E]
    ids[91:].fill_(-1)  # [37,K]; padding IDs must not reach a kernel's routing logic
    try:
        module.prepare(128)
        compiled = torch.compile(module, fullgraph=True, dynamic=False)
        expected = native(x, scores, ids, counts, mask)  # [T,D]
        output = compiled(x, scores, ids, counts, mask)  # [T,D]
        _assert_output(output, expected)
        assert torch.count_nonzero(output[91:]) == 0
        saved = output.clone()  # [T,D]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compiled(x, scores, ids, counts, mask)  # [T,D]
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = compiled(x, scores, ids, counts, mask)  # [T,D]
        for _ in range(2):
            new_x, new_scores, new_ids, _ = _inputs(config, 128, True)  # [T,D], 2x[T,K], [E]
            x.copy_(new_x)  # [T,D]
            scores.copy_(new_scores)  # [T,K]
            ids.copy_(new_ids)  # [T,K]
            counts.copy_(_weighted_expert_counts(ids, config.num_experts, mask.float()))  # [E]
            graph.replay()
            _assert_output(replayed, native(x, scores, ids, counts, mask))
        torch.testing.assert_close(output, saved)
        del graph, compiled, replayed
        # Check all-padding and eager parameter-version invalidation independently.
        mask.zero_()  # [T]
        counts.zero_()  # [E]
        assert torch.count_nonzero(module(x, scores, ids, counts, mask)) == 0
        module.gate_up_proj.mul_(0.5)  # [E,2I,D]
        native.load_state_dict(module.state_dict(), strict=True)
        mask.fill_(True)  # [T]
        counts.copy_(_weighted_expert_counts(ids, config.num_experts, None))  # [E]
        _assert_output(module(x, scores, ids, counts, mask), native(x, scores, ids, counts, mask))
        module.load_state_dict(native.state_dict(), strict=True)
        assert module._prepared is None
        _assert_output(module(x, scores, ids, counts), native(x, scores, ids, counts))
    finally:
        module.close()


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
def test_production_block_training_fallback(backend: MoEBackendConfig) -> None:
    config = Qwen3VLMoeTextConfig(hidden_size=512, moe_intermediate_size=256, num_experts=8, num_experts_per_tok=2)
    block = Qwen3VLMoeTextSparseMoeBlock(config, enable_shared_expert=True).to(device="cuda", dtype=torch.bfloat16)
    block.init_weights(torch.device("cuda"))
    configure_moe(block, backend)
    reference = Qwen3VLMoeTextSparseMoeBlock(config, enable_shared_expert=True).to(device="cuda", dtype=torch.bfloat16)
    reference.load_state_dict(block.state_dict())
    optimizer = torch.optim.AdamW(block.parameters(), lr=0.001)
    for _ in range(2):
        x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [T,D]
        mask = torch.arange(64, device="cuda") < 50  # [T]
        output, _ = checkpoint(block, x, mask, use_reentrant=False)  # [T,D], metadata
        expected, _ = reference(x, mask)  # [T,D], metadata
        torch.testing.assert_close(output, expected)
        output.float().sum().backward()
        expected.float().sum().backward()
        for (name, p), (_, q) in zip(block.named_parameters(), reference.named_parameters(), strict=True):
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, q.grad, atol=0.02, rtol=0.02)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        reference.load_state_dict(block.state_dict())
    assert isinstance(block.experts, MoEExperts)
    assert block.experts.selected_backend == "native"


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
@pytest.mark.parametrize("variant", ["super", "ultra"])
@torch.no_grad()
def test_cosmos35_mot_model_both_towers(backend: MoEBackendConfig, variant: str) -> None:
    """Actual MoT attention/packing/router/shared-expert path, at one-layer depth."""
    from cosmos_framework.runtime.manifests.mot import build_packed_sequence  # noqa: I001
    from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextModel
    from cosmos_framework.model.mot.sequence_pack import get_gen_seq, get_und_seq

    filename = "Qwen3-VL-30B-A3B-Instruct.json" if variant == "super" else "Qwen3-VL-235B-A22B-Instruct.json"
    config_path = Path(__file__).parents[1] / "configs" / filename
    data = json.loads(config_path.read_text())["text_config"]
    data.update(num_hidden_layers=1, vocab_size=256)
    config = Qwen3VLMoeTextConfig(**data)
    with torch.device("cuda"):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Qwen3VLMoeTextModel(
                config,
                qk_norm_for_text=True,
                qk_norm_for_diffusion=True,
                use_und_k_norm_for_gen=False,
                gen_moe_shared_expert=True,
            )
        finally:
            torch.set_default_dtype(previous_dtype)
    model.init_weights(buffer_device=torch.device("cuda"))
    model.eval()
    x = torch.randn(256, config.hidden_size, dtype=torch.bfloat16, device="cuda")  # [T,D]
    positions = torch.arange(256, device="cuda")  # [T]
    pack, attention, _ = build_packed_sequence(
        "two_way",
        packed_sequence=x,
        attn_modes=["causal", "full"],
        split_lens=[128, 128],
        sample_lens=[256],
        packed_und_token_indexes=torch.arange(128, device="cuda"),  # [T_und]
        packed_gen_token_indexes=torch.arange(128, 256, device="cuda"),  # [T_gen]
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        num_layers=1,
        is_image_batch=True,
    )
    expected, expected_lbl = model(pack=pack, attention_mask=attention, position_ids=positions)
    expected_und = get_und_seq(expected).clone()  # [T_und,D]
    expected_gen = get_gen_seq(expected).clone()  # [T_gen,D]
    try:
        configure_moe(model, backend)
        selected = prepare_moe(model, 128)
        assert len(selected) == 2 and all(name.startswith(backend.backend) for name in selected.values())
        actual, actual_lbl = model(pack=pack, attention_mask=attention, position_ids=positions)
        _assert_output(get_und_seq(actual), expected_und)
        _assert_output(get_gen_seq(actual), expected_gen)
        assert actual_lbl.keys() == expected_lbl.keys()
        for name in actual_lbl:
            torch.testing.assert_close(actual_lbl[name].num_tokens_per_expert, expected_lbl[name].num_tokens_per_expert)
    finally:
        configure_moe(model, MoEBackendConfig())


@torch.no_grad()
def test_explicit_nvfp4_runtime_and_replay() -> None:
    """NVFP4 execution compatibility only; BF16/model quality is a separate qualification."""
    config = _config("super")
    module = _module(config, MoEBackendConfig("flash_infer_cutlass", precision="nvfp4"))
    inputs = _inputs(config, 128)  # [T,D], 2x[T,K], [E]
    try:
        module.prepare(128)
        compiled = torch.compile(module, fullgraph=True, dynamic=False)
        output = compiled(*inputs)  # [T,D]
        assert output.shape == inputs[0].shape and torch.isfinite(output).all()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = compiled(*inputs)  # [T,D]
        inputs[0].normal_()  # [T,D]
        expected = compiled(*inputs)  # [T,D]
        graph.replay()
        torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
        del graph, compiled, replayed
    finally:
        module.close()


def test_native_fallback_with_fsdp_and_optimizer(tmp_path: Path) -> None:
    """One-rank FSDP2 lifecycle; this does not qualify multi-rank communication."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        config = Qwen3VLMoeTextConfig(hidden_size=512, moe_intermediate_size=256, num_experts=8, num_experts_per_tok=2)
        module = _module(config, MoEBackendConfig("auto")).train()
        fully_shard(module, mesh=init_device_mesh("cuda", (1,)))
        optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
        for _ in range(2):
            inputs = _inputs(config, 64)  # [T,D], 2x[T,K], [E]
            inputs[0].requires_grad_(True)
            module(*inputs).float().square().sum().backward()
            assert all(p.grad is not None for p in module.parameters())
            assert torch.isfinite(inputs[0].grad).all()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        module.eval()
        module.close()
        assert module.prepare(64) == "native"
        assert "DTensors" in (module.fallback_reason or "")
        with torch.no_grad():
            assert torch.isfinite(module(*inputs)).all()
        assert module.selected_backend == "native"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("restore", ["load_state_dict", "replace_parameters"])
@torch.no_grad()
def test_auto_recovers_after_dtensor_weights_are_replaced(tmp_path: Path, restore: str) -> None:
    """One rank exercises parameter-layout changes without retaining FSDP module hooks."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    config = _config("super")
    module = _module(config, MoEBackendConfig("auto"))
    reference = _module(config, MoEBackendConfig())
    reference.load_state_dict(module.state_dict())
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        for name, parameter in list(module.named_parameters()):
            distributed = distribute_tensor(parameter.detach(), mesh, [Shard(0)])  # [E,2I,D] or [E,D,I]
            setattr(module, name, torch.nn.Parameter(distributed))  # [E,2I,D] or [E,D,I]
        assert all(isinstance(parameter, DTensor) for parameter in module.parameters())
        assert module.prepare(64) == "native"
        assert module._requires_native
        assert "DTensors" in (module.fallback_reason or "")

        if restore == "load_state_dict":
            module.load_state_dict(reference.state_dict(), assign=True)
        else:
            for name, parameter in reference.named_parameters():
                local = torch.nn.Parameter(parameter.detach().clone())  # [E,2I,D] or [E,D,I]
                setattr(module, name, local)  # [E,2I,D] or [E,D,I]
            module.close()
        assert not any(isinstance(parameter, DTensor) for parameter in module.parameters())
        # Eager execution must reconsider the backend without another explicit prepare().
        inputs = _inputs(config, 64)  # [T,D], 2x[T,K], [E]
        output = module(*inputs)  # [T,D]
        assert module.selected_backend == "deep_gemm"
        assert not module._requires_native
        _assert_output(output, reference(*inputs))
    finally:
        module.close()
        dist.destroy_process_group()


@torch.no_grad()
def test_cutlass_custom_op_contract() -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer import (
        CutlassExperts,
        flashinfer_cutlass_moe,
    )

    config = _config("super")
    module = _module(config, MoEBackendConfig("flash_infer_cutlass"))
    x, scores, ids, _ = _inputs(config, 128)  # [T,D], 2x[T,K], [E]
    try:
        module.prepare(128)
        prepared = module._prepared
        assert isinstance(prepared, CutlassExperts)
        checks = torch.library.opcheck(
            flashinfer_cutlass_moe, (x, ids.int(), scores.float(), prepared.weights, prepared.handle)
        )
        assert all(value == "SUCCESS" for value in checks.values())
    finally:
        module.close()


@torch.no_grad()
def test_auto_selection_and_native_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import deep_gemm, flash_infer

    config = _config("super")
    module = _module(config, MoEBackendConfig("auto"))
    reference = _module(config, MoEBackendConfig())
    reference.load_state_dict(module.state_dict())
    inputs = _inputs(config, 64)  # [T,D], 2x[T,K], [E]
    expected = reference(*inputs)  # [T,D]

    def unavailable(*args: object, **kwargs: object) -> None:
        raise BackendUnavailable("Backend disabled for fallback validation")

    def execution_failure(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Kernel execution failure must remain visible")

    try:
        assert module.prepare(64) == "deep_gemm"
        _assert_output(module(*inputs), expected)
        monkeypatch.setattr(deep_gemm, "pack_weights", unavailable)
        module.close()
        assert module.prepare(64) == "flash_infer_cutedsl"
        _assert_output(module(*inputs), expected)
        monkeypatch.setenv("MEGA_NO_DIST", "0")
        module.close()
        assert module.prepare(64) == "flash_infer_cutlass"
        _assert_output(module(*inputs), expected)
        monkeypatch.setattr(flash_infer, "pack_weights", unavailable)
        module.close()
        assert module.prepare(64) == "native"
        _assert_output(module(*inputs), expected)
        assert "Backend disabled" in (module.fallback_reason or "")
        monkeypatch.setattr(deep_gemm, "pack_weights", execution_failure)
        module.close()
        with pytest.raises(RuntimeError, match="must remain visible"):
            module.prepare(64)
    finally:
        module.close()


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
def test_inference_mode_shape_change_and_train_transition(backend: MoEBackendConfig) -> None:
    config = _config("super")
    module = _module(config, backend)
    native = _module(config, MoEBackendConfig())
    native.load_state_dict(module.state_dict())
    try:
        with torch.inference_mode():
            for tokens in (64, 32):
                x, scores, ids, counts = _inputs(config, tokens)  # [T,D], 2x[T,K], [E]
                x = x.T.contiguous().T  # [T,D], noncontiguous
                scores = scores.T.contiguous().T  # [T,K], noncontiguous
                ids = ids.T.contiguous().T  # [T,K], noncontiguous
                _assert_output(module(x, scores, ids, counts), native(x, scores, ids, counts))
                compiled = torch.compile(module, fullgraph=True, dynamic=False)
                _assert_output(compiled(x, scores, ids, counts), native(x, scores, ids, counts))
                del compiled
        # Reuse preparation across both common inference contexts.
        with torch.no_grad():
            inputs = _inputs(config, 32)  # [T,D], 2x[T,K], [E]
            _assert_output(module(*inputs), native(*inputs))
        module.train()
        assert module._prepared is None
        x, scores, ids, counts = _inputs(config, 32)  # [T,D], 2x[T,K], [E]
        x.requires_grad_(True)
        scores.requires_grad_(True)
        module(x, scores, ids, counts).float().sum().backward()
        assert x.grad is not None and scores.grad is not None
        assert module.gate_up_proj.grad is not None and module.down_proj.grad is not None
        assert module.selected_backend == "native"
    finally:
        module.close()


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
@torch.no_grad()
def test_packed_weights_survive_shape_changes_and_invalidate_on_updates(
    backend: MoEBackendConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import deep_gemm, flash_infer

    config = _config("super")
    module = _module(config, backend)
    reference = _module(config, MoEBackendConfig())
    reference.load_state_dict(module.state_dict())
    implementation = deep_gemm if backend.backend == "deep_gemm" else flash_infer
    original_pack = implementation.pack_weights
    pack_calls: list[int] = []

    def pack(*args: object, **kwargs: object) -> object:
        pack_calls.append(1)
        return original_pack(*args, **kwargs)

    monkeypatch.setattr(implementation, "pack_weights", pack)
    try:
        module.prepare(64)
        packed = module._packed
        assert packed is not None
        for tokens in (64, 127, 32, 64):
            previous = module._prepared
            previous_tokens = module._prepared_tokens
            # Explicit preparation and automatic eager resizing must both retain weights.
            if tokens == 127:
                module.prepare(tokens)
            with torch.inference_mode():
                inputs = _inputs(config, tokens)  # [T,D], 2x[T,K], [E]
                _assert_output(module(*inputs), reference(*inputs))
            assert module._packed is packed
            assert len(pack_calls) == 1
            if tokens != previous_tokens:
                assert module._prepared is not previous
            del previous
        assert set(module.state_dict()) == {"gate_up_proj", "down_proj"}
        module.gate_up_proj.mul_(0.5)  # [E,2I,D]
        reference.load_state_dict(module.state_dict())
        _assert_output(module(*inputs), reference(*inputs))
        assert len(pack_calls) == 2 and module._packed is not packed
        # Replacing a parameter must invalidate even when its version counter matches.
        replacement = torch.nn.Parameter(torch.empty_like(module.down_proj))  # [E,D,I]
        replacement.copy_(module.down_proj * 0.5)  # [E,D,I]
        assert replacement._version == module.down_proj._version
        module.down_proj = replacement  # [E,D,I]
        reference.load_state_dict(module.state_dict())
        _assert_output(module(*inputs), reference(*inputs))
        assert len(pack_calls) == 3
        module.load_state_dict(reference.state_dict())
        assert module._packed is None and module._prepared is None
        _assert_output(module(*inputs), reference(*inputs))
        assert len(pack_calls) == 4
        module.to(dtype=torch.float32)  # canonical weights: same shapes
        assert module._packed is None and module._prepared is None
        module.to(dtype=torch.bfloat16)  # canonical weights: same shapes
        _assert_output(module(*inputs), reference(*inputs))
        assert len(pack_calls) == 5
        configure_moe(module, MoEBackendConfig())
        assert module._packed is None and module._prepared is None
        _assert_output(module(*inputs), reference(*inputs))
        assert len(pack_calls) == 5
    finally:
        module.close()


@pytest.mark.parametrize("backend", BACKENDS, ids=["deep_gemm", "cutedsl", "cutlass"])
def test_unversioned_weights_reuse_shapes_but_explicit_prepare_refreshes(backend: MoEBackendConfig) -> None:
    config = _config("super")
    with torch.inference_mode():
        module = _module(config, backend)
        reference = _module(config, MoEBackendConfig())
        reference.load_state_dict(module.state_dict())
        try:
            inputs = _inputs(config, 64)  # [T,D], 2x[T,K], [E]
            _assert_output(module(*inputs), reference(*inputs))
            packed = module._packed
            inputs = _inputs(config, 32)  # [T,D], 2x[T,K], [E]
            _assert_output(module(*inputs), reference(*inputs))
            assert module._packed is packed
            module.gate_up_proj.mul_(0.5)  # [E,2I,D]; inference tensors have no version counter
            reference.load_state_dict(module.state_dict())
            module.prepare(32)
            assert module._packed is not packed
            _assert_output(module(*inputs), reference(*inputs))
        finally:
            module.close()
