# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for unified MoT context parallelism, EP/FSDP, and compilation.

EP/FSDP regressions, including CUDA/NCCL distributed gradient parity.

Run the distributed test with two or four local processes:
    torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 --GPU \
        cosmos_framework/parallelism/strategies/mot_expert_parallel_test.py -q

The CUDA tests exercise the native expert GEMMs and Triton index kernel together with
production dispatch/combine, DTensor sharding and FP32 FSDP reduction, using different
token counts on each rank. Lightweight configuration and compilation tests remain on CPU.
"""

import copy
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.callbacks.grad_clip import (
    _clip_grads_with_global_norm,
    _group_params_by_mesh,
    _total_norm_by_mesh,
)
from cosmos_framework.checkpoint.formats.huggingface import (
    convert_weight_from_qwen3_hf,
    load_vfm_model,
)
from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    CosineRouterConfig,
    Qwen3VLMoeTextSparseMoeBlock,
    run_shared_expert,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.parallelism.context import ddp_sync_grad
from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    close_ep_backends,
)
from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallel
from cosmos_framework.parallelism.strategies.mot import (
    apply_ac,
    apply_compile,
    apply_ep,
    apply_fsdp,
    parallelize_unified_mot,
)
from cosmos_framework.trainer.optimization.aux_optimizer_utils import split_orthogonalizable_params
from cosmos_framework.trainer.optimization.optimizer_factory import (
    _build_params_with_metadata,
    build_optimizer,
)


class _DecoderBlock(nn.Module):
    dense: nn.Linear
    mlp: Qwen3VLMoeTextSparseMoeBlock
    mlp_moe_gen: Qwen3VLMoeTextSparseMoeBlock

    def __init__(self) -> None:
        super().__init__()
        config = Qwen3VLMoeTextConfig(hidden_size=8, moe_intermediate_size=8, num_experts=4, num_experts_per_tok=1)
        self.dense = nn.Linear(8, 8)
        self.mlp = Qwen3VLMoeTextSparseMoeBlock(config)
        self.mlp_moe_gen = Qwen3VLMoeTextSparseMoeBlock(config)
        # Exercise the native grouped GEMMs on CUDA without hardware substitutes.
        # Both the full-expert reference and the sharded block use the public routing interface.
        self.mlp.experts = native.NativeMoEExperts(8, 8, 4, 1)
        self.mlp_moe_gen.experts = native.NativeMoEExperts(8, 8, 4, 1)
        self.mlp.init_weights()
        self.mlp_moe_gen.init_weights()

    def forward(
        self,
        inputs: torch.Tensor,  # [N,H], synthetic routes in expert order
        counts: torch.Tensor,  # [E]
    ) -> torch.Tensor:  # [N,H]
        hidden = self.dense(inputs)  # [N,H]
        indices = torch.repeat_interleave(torch.arange(4, device=counts.device), counts).unsqueeze(1)  # [N,1]
        scores = torch.ones(hidden.shape[0], 1, device=hidden.device)  # [N,1] fp32, as the routers produce them
        und = self.mlp.experts(hidden, scores, indices, counts)  # [N,H]
        gen = self.mlp_moe_gen.experts(
            hidden_states=hidden,
            topk_scores=scores,
            expert_indices=indices,
            num_tokens_per_expert=counts,
        )  # [N,H]
        return hidden + und + gen  # [N,H]

    def reasoner_forward(self, inputs: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:  # [N,H], [E] -> [N,H]
        return self.forward(inputs, counts)  # [N,H]


@pytest.fixture(scope="module")
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("Native expert kernels require CUDA")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.L1
@pytest.mark.GPU
def test_ep_compile_options_are_local_to_each_model(monkeypatch: pytest.MonkeyPatch, cuda_device: torch.device) -> None:
    monkeypatch.setattr(torch._dynamo.config, "capture_scalar_outputs", False)
    calls: list[dict[str, object]] = []

    def record_compile(
        fn: Callable[..., torch.Tensor] | nn.Module, **options: object
    ) -> Callable[..., torch.Tensor] | nn.Module:
        if isinstance(fn, nn.Module):
            return fn

        def compiled(*args: object, **kwargs: object) -> torch.Tensor:
            calls.append(options)
            return fn(*args, **kwargs)  # [P,H]

        return compiled

    monkeypatch.setattr(torch, "compile", record_compile)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_DecoderBlock()])
    model.to(device=cuda_device, dtype=torch.bfloat16)
    other_model = copy.deepcopy(model)
    eager_model = copy.deepcopy(model)
    inputs = torch.randn(4, 8, device=cuda_device, dtype=torch.bfloat16)  # [N,H]

    def run_moe_blocks(candidate: nn.Module) -> torch.Tensor:  # [2N,H]
        # Both MoE blocks' training forwards, which route through their ``_route_fn`` and then record
        # their routing statistics through ``_record_stats_fn``: two compiled calls per block.
        layer = candidate.model.layers[0]
        block = cast(nn.Module, getattr(layer, "_checkpoint_wrapped_module", layer))
        return torch.cat([block.get_submodule("mlp")(inputs)[0], block.get_submodule("mlp_moe_gen")(inputs)[0]])

    expected = run_moe_blocks(eager_model)  # [2N,H]
    dims = ParallelDims(world_size=2, ep=2)

    # Production wraps blocks in CheckpointWrapper before compiling their MoE submodules.
    apply_ac(model, ActivationCheckpointingConfig(mode="full"))
    apply_ac(other_model, ActivationCheckpointingConfig(mode="full"))
    apply_compile(model, CompileConfig(compile_dynamic=False), parallel_dims=dims)
    apply_compile(other_model, CompileConfig(compile_dynamic=True, max_autotune_pointwise=True), parallel_dims=dims)
    assert not torch._dynamo.config.capture_scalar_outputs
    # A static model compiles its EP regions with automatic dynamic shapes, so token counts can vary.
    static_options = dict(fullgraph=True, dynamic=None, options=None)
    dynamic_options = dict(fullgraph=True, dynamic=True, options={"max_autotune_pointwise": True})

    for candidate, expected_calls in (
        (model, [static_options] * 4),
        (other_model, [dynamic_options] * 4),
        (eager_model, []),
    ):
        calls.clear()
        actual = run_moe_blocks(candidate)  # [2N,H]
        torch.testing.assert_close(actual, expected)
        assert calls == expected_calls

    # Reapplying different options must replace the callable, without nesting compiles.
    apply_compile(model, CompileConfig(compile_dynamic=True, max_autotune_pointwise=True), parallel_dims=dims)
    calls.clear()
    actual = run_moe_blocks(model)  # [2N,H]
    torch.testing.assert_close(actual, expected)
    assert calls == [dynamic_options] * 4
    assert not torch._dynamo.config.capture_scalar_outputs


@pytest.fixture(scope="module")
def cuda_parallel_dims(cuda_device: torch.device) -> Iterator[ParallelDims]:
    if int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4):
        pytest.skip("Requires torchrun with 2 or 4 processes")
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=cuda_device)
    try:
        dims = ParallelDims(world_size=dist.get_world_size(), ep=2)
        dims.build_meshes(device_type="cuda")
        yield dims
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def cuda_hsdp_parallel_dims(cuda_parallel_dims: ParallelDims) -> ParallelDims:
    """EP 2 with the experts replicated (HSDP) over 2 expert replicas, on the same process group."""
    if cuda_parallel_dims.world_size != 4:
        pytest.skip("The expert replicate axis needs 4 processes")
    dims = ParallelDims(world_size=4, ep=2, dp_replicate_with_ep=2)
    dims.build_meshes(device_type="cuda")
    return dims


def _expert_layout_dims(request: pytest.FixtureRequest, expert_layout: str) -> ParallelDims:
    """The EP fixture for ``expert_layout``: experts FSDP-sharded only, or HSDP across expert replicas."""
    return request.getfixturevalue("cuda_hsdp_parallel_dims" if expert_layout == "hsdp" else "cuda_parallel_dims")


_EXPERT_LAYOUTS = pytest.mark.parametrize("expert_layout", ["fsdp", "hsdp"])


@pytest.mark.parametrize(
    ("empty_rank", "storage_dtype"),
    [(False, torch.float32), (True, torch.float32), (False, torch.bfloat16)],
    ids=["fp32-storage", "empty-rank", "bf16-storage"],
)
@_EXPERT_LAYOUTS
@pytest.mark.L1
@pytest.mark.GPU
def test_ep_fsdp_matches_global_average(
    request: pytest.FixtureRequest,
    cuda_device: torch.device,
    empty_rank: bool,
    storage_dtype: torch.dtype,
    expert_layout: str,
) -> None:
    cuda_parallel_dims = _expert_layout_dims(request, expert_layout)
    torch.manual_seed(0)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_DecoderBlock()])
    model.to(device=cuda_device, dtype=storage_dtype)
    reference = copy.deepcopy(model.model.layers[0])
    compute_dtype = torch.bfloat16
    reference.to(dtype=compute_dtype)
    tolerances = {"rtol": 0.03, "atol": 0.001}
    # Production keeps router inputs outside FSDP's automatic input casting.
    mp_policy = MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)

    apply_ep(model, cuda_parallel_dims)
    apply_ac(model, ActivationCheckpointingConfig(mode="full"))
    apply_fsdp(model, cuda_parallel_dims, mp_policy=mp_policy)
    block = model.model.layers[0]

    rank = dist.get_rank()
    torch.manual_seed(100 + rank)
    counts = (torch.arange(4, device=cuda_device, dtype=torch.int32) + rank) % 3  # [E]
    if empty_rank and rank == 0:
        counts.zero_()  # [E]
    inputs = torch.randn(int(counts.sum()), 8, device=cuda_device, dtype=compute_dtype, requires_grad=True)  # [N,H]
    ref_inputs = inputs.detach().clone().requires_grad_()  # [N,H]
    output = block(inputs, counts)  # [N,H]
    expected = reference(ref_inputs, counts)  # [N,H]
    torch.testing.assert_close(output, expected, **tolerances)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(inputs.grad, ref_inputs.grad, **tolerances)

    for name, ref_param in reference.named_parameters():
        param = block.get_parameter(name)
        if ref_param.grad is None:
            continue
        averaged_grad = ref_param.grad.float().clone()  # [*param_shape]
        dist.all_reduce(averaged_grad)
        averaged_grad /= dist.get_world_size()  # [*param_shape]
        assert isinstance(param.grad, DTensor)
        actual_grad = param.grad.full_tensor().float()  # [*param_shape]
        # Relative norm error detects a wrong divide factor even for small expert gradients.
        error = torch.linalg.vector_norm(actual_grad - averaged_grad)  # []
        expected_norm = torch.linalg.vector_norm(averaged_grad)  # []
        assert error <= 0.03 * expected_norm, f"{name}: gradient error {error} exceeds 3% of {expected_norm}"


class _SavingDecoderBlock(_DecoderBlock):
    """``_DecoderBlock`` whose expert outputs feed an op that saves a tensor for backward.

    In production, ops after the experts save tensors, so the backward recomputes the
    block before the gradient reaches the experts' outputs and fires their FSDP
    pre-backward unshard. Plain adds save nothing and would hide that ordering.
    """

    def forward(
        self,
        inputs: torch.Tensor,  # [N,H]
        counts: torch.Tensor,  # [E]
    ) -> torch.Tensor:  # [N,H]
        hidden = self.dense(inputs)  # [N,H]
        indices = torch.repeat_interleave(torch.arange(4, device=counts.device), counts).unsqueeze(1)  # [N,1]
        scores = torch.ones(hidden.shape[0], 1, device=hidden.device)  # [N,1] fp32, as the routers produce them
        und = self.mlp.experts(hidden, scores, indices, counts)  # [N,H]
        gen = self.mlp_moe_gen.experts(
            hidden_states=hidden,
            topk_scores=scores,
            expert_indices=indices,
            num_tokens_per_expert=counts,
        )  # [N,H]
        return hidden + torch.tanh(und + gen)  # [N,H]


class _DecoderStack(nn.Module):
    """MoE decoder blocks and a head behind one root forward, so FSDP prefetches as in production.

    Nothing after the last block prefetches its experts in backward, which is where the
    unfixed recompute gathers them inside the checkpointed region.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_SavingDecoderBlock(), _SavingDecoderBlock()])
        self.head = nn.Linear(8, 8)

    def forward(self, inputs: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:  # [N,H], [E] -> [N,H]
        hidden = inputs  # [N,H]
        for layer in self.model.layers:
            hidden = layer(hidden, counts)  # [N,H]
        return self.head(hidden)  # [N,H]


def _ep_fsdp_stack(parallel_dims: ParallelDims, device: torch.device, ac_mode: str) -> _DecoderStack:
    """The production EP -> AC -> FSDP stack over ``_DecoderStack``."""
    torch.manual_seed(0)
    model = _DecoderStack().to(device=device, dtype=torch.float32)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    apply_ep(model, parallel_dims)
    apply_ac(model, ActivationCheckpointingConfig(mode=ac_mode))
    apply_fsdp(model, parallel_dims, mp_policy=mp_policy)
    # A unit after the blocks, then the root unit parallelize_vfm_network adds over them.
    fully_shard(model.head, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)
    fully_shard(model, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)
    return model


def _ep_fsdp_step(
    parallel_dims: ParallelDims, device: torch.device, ac_mode: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One training micro-step of the production stack; returns input and parameter grads."""
    model = _ep_fsdp_stack(parallel_dims, device, ac_mode)
    rank = dist.get_rank()
    torch.manual_seed(100 + rank)
    counts = (torch.arange(4, device=device, dtype=torch.int32) + rank) % 3 + 1  # [E]
    inputs = torch.randn(int(counts.sum()), 8, device=device, dtype=torch.bfloat16, requires_grad=True)  # [N,H]
    # As ImaginaireTrainer.training_step wraps every micro-step (here the last of the accumulation).
    with ddp_sync_grad(model, True):
        model(inputs, counts).float().square().sum().backward()
    grads = {
        name.replace("_checkpoint_wrapped_module.", ""): param.grad.full_tensor()  # [*param_shape]
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return inputs.grad, grads


@pytest.mark.L1
@pytest.mark.GPU
def test_ep_selective_ac_matches_no_ac(cuda_parallel_dims: ParallelDims, cuda_device: torch.device) -> None:
    """Selective AC must recompute MoE blocks under EP and match training without AC.

    With the experts as FSDP units nested inside each block's checkpoint wrapper, the
    forward prefetched the last block's experts outside its checkpointed region, but in
    backward nothing prefetched them before its recompute, which gathered them inside the
    region; the backward failed with ``aten.split_with_sizes.default encountered during
    backward but not found in storage``. The block's own unit now holds the experts, so
    every gather happens outside the region in both passes.
    """
    if cuda_parallel_dims.dp_shard_with_ep < 2:
        pytest.skip("An expert FSDP group of one rank issues the same ops in both passes; run with 4 processes")
    expected_input_grad, expected_grads = _ep_fsdp_step(cuda_parallel_dims, cuda_device, ac_mode="none")
    input_grad, grads = _ep_fsdp_step(cuda_parallel_dims, cuda_device, ac_mode="selective")

    # The recompute replays the same BF16 kernels on the same inputs.
    torch.testing.assert_close(input_grad, expected_input_grad, rtol=0, atol=0)
    assert grads.keys() == expected_grads.keys()
    assert any(".experts." in name for name in grads)
    for name, expected in expected_grads.items():
        torch.testing.assert_close(grads[name], expected, rtol=0, atol=0, msg=name)


_ROUTED_HIDDEN = 256


class _RoutedDecoderBlock(nn.Module):
    """A MoE decoder block whose und and gen MoE blocks route their own token streams.

    Unlike ``_DecoderBlock``, the routing (router, top-k, counts, routing statistics) runs in
    the block, so the compiled routing region covers it as in production. The gen block is
    configured like v1p6's (sigmoid router, aux-loss-free bias selection, shared expert), and
    both streams end in padding rows, as packed streams do.
    """

    def __init__(self) -> None:
        super().__init__()
        config = Qwen3VLMoeTextConfig(
            hidden_size=_ROUTED_HIDDEN,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            hidden_act="silu",
        )
        self.dense = nn.Linear(_ROUTED_HIDDEN, _ROUTED_HIDDEN)
        self.mlp = Qwen3VLMoeTextSparseMoeBlock(config)
        self.mlp_moe_gen = Qwen3VLMoeTextSparseMoeBlock(
            config,
            cosine_router_config=CosineRouterConfig(activation="sigmoid"),
            aux_loss_free_load_balancing_config=AuxLossFreeLoadBalancingConfig(enabled=True),
            enable_shared_expert=True,
        )
        self.mlp.init_weights()
        self.mlp_moe_gen.init_weights()
        with torch.no_grad():
            # A non-zero output projection and selection bias, so the shared expert contributes and
            # the dispatch differs from the gate-natural top-k that the LBL counts use.
            shared_expert = cast(nn.Module, self.mlp_moe_gen.shared_expert)
            nn.init.normal_(shared_expert.get_parameter("down_proj.weight"), std=0.02)
            cast(torch.Tensor, self.mlp_moe_gen.expert_bias).copy_(torch.tensor([0.05, -0.05, 0.02, -0.02]))

    def forward(
        self,
        inputs: torch.Tensor,  # [N,H], und rows then gen rows
        num_und: int,
    ) -> torch.Tensor:  # [N,H]
        hidden = self.dense(inputs)  # [N,H]
        und_mask = torch.arange(num_und, device=inputs.device) < num_und - 3  # [N_und], 3 padding rows
        gen_mask = torch.arange(inputs.shape[0] - num_und, device=inputs.device) < inputs.shape[0] - num_und - 5
        und, _ = self.mlp(hidden[:num_und], token_mask=und_mask)  # [N_und,H]
        gen, _ = self.mlp_moe_gen(hidden[num_und:], token_mask=gen_mask)  # [N_gen,H]
        # tanh saves its output, so the backward recomputes the block before the experts' gradients.
        return hidden + torch.tanh(torch.cat([und, gen]))  # [N,H]

    def reasoner_forward(self, inputs: torch.Tensor, num_und: int) -> torch.Tensor:  # [N,H] -> [N,H]
        return self.forward(inputs, num_und)  # [N,H]


class _RoutedLayers(nn.Module):
    """Holds the blocks as ``model.layers``, where ``apply_ep`` and ``apply_compile`` find them."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_RoutedDecoderBlock(), _RoutedDecoderBlock()])

    def forward(self, hidden: torch.Tensor, num_und: int) -> torch.Tensor:  # [N,H] -> [N,H]
        for layer in self.layers:
            hidden = layer(hidden, num_und)  # [N,H]
        return hidden


class _RoutedDecoderStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _RoutedLayers()
        self.head = nn.Linear(_ROUTED_HIDDEN, _ROUTED_HIDDEN)

    def forward(self, inputs: torch.Tensor, num_und: int) -> torch.Tensor:  # [N,H] -> [N,H]
        return self.head(self.model(inputs, num_und))  # [N,H]


def _routed_ep_steps(
    parallel_dims: ParallelDims,
    device: torch.device,
    compile_blocks: bool,
    backend_config: ExpertParallelBackendConfig | None = None,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    """Two training micro-steps of the production EP -> AC -> compile -> FSDP stack.

    The steps differ in token counts (and so in received rows), as consecutive batches do.
    Returns each step's input gradient and the accumulated parameter gradients.
    """
    torch.manual_seed(0)
    model = _RoutedDecoderStack().to(device=device, dtype=torch.float32)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    apply_ep(model, parallel_dims, backend_config)
    apply_ac(model, ActivationCheckpointingConfig(mode="selective"))
    if compile_blocks:
        apply_compile(model, CompileConfig(enabled=True), parallel_dims=parallel_dims)
    apply_fsdp(model, parallel_dims, mp_policy=mp_policy)
    fully_shard(model.head, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)
    fully_shard(model, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)

    rank = dist.get_rank()
    input_grads = []
    for step, (num_und, num_gen) in enumerate(((48 + 8 * rank, 96 - 16 * rank), (40 + 4 * rank, 120 - 8 * rank))):
        torch.manual_seed(100 * step + rank)
        inputs = torch.randn(
            num_und + num_gen, _ROUTED_HIDDEN, device=device, dtype=torch.bfloat16, requires_grad=True
        )  # [N,H]
        with ddp_sync_grad(model, step == 1):
            model(inputs, num_und).float().square().sum().backward()
        assert inputs.grad is not None
        input_grads.append(inputs.grad)
    grads = {
        name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", ""): cast(
            DTensor, param.grad
        ).full_tensor()
        for name, param in model.named_parameters()
        if param.grad is not None
    }  # name -> [*param_shape]
    return input_grads, grads


@pytest.mark.L0
@pytest.mark.CPU
def test_compiled_ep_refuses_selective_checkpointing() -> None:
    """Compiled EP blocks inside a selective checkpoint can corrupt saved outputs; refused before EP is applied."""
    parallel_dims = cast(ParallelDims, SimpleNamespace(ep_enabled=True, cp_enabled=False, dp_enabled=False))
    with patch("cosmos_framework.parallelism.strategies.mot.apply_ep") as ep:
        with pytest.raises(ValueError, match="does not support selective activation checkpointing"):
            parallelize_unified_mot(
                nn.Module(),
                parallel_dims,
                CompileConfig(enabled=True),
                ActivationCheckpointingConfig(mode="selective"),
                sequence_cp_installer=lambda *_: None,
                replicated_cp_installer=lambda *_: None,
            )
    ep.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_ep_compile_keeps_parameter_names() -> None:
    """Compiling decoder blocks under EP leaves every parameter name as it is.

    The MoE routing, local experts and shared expert compile as functions and the other block
    modules compile in place, so no ``_orig_mod`` enters a name. DION2 recognizes the shared
    expert's fused gate/up weight by ``...shared_expert.gate_up_proj.weight`` and splits it in two,
    and recipes keep routers off DION2 and weight decay by ``\\.gate\\.weight$``.
    """
    model = _RoutedDecoderStack()
    names_before = [name for name, _ in model.named_parameters()]
    apply_ac(model, ActivationCheckpointingConfig(mode="selective"))
    apply_compile(model, CompileConfig(enabled=True), parallel_dims=ParallelDims(world_size=2, ep=2))

    names = [name.replace("_checkpoint_wrapped_module.", "") for name, _ in model.named_parameters()]
    assert names == names_before
    shared_gate_up = [name for name in names if name.endswith("shared_expert.gate_up_proj.weight")]
    assert len(shared_gate_up) == len(model.model.layers)
    for layer in model.model.layers:
        block = cast(nn.Module, getattr(layer, "_checkpoint_wrapped_module", layer))
        moe = cast(Qwen3VLMoeTextSparseMoeBlock, block.get_submodule("mlp_moe_gen"))
        assert moe._shared_expert_fn is not run_shared_expert  # compiled


@pytest.mark.L0
@pytest.mark.CPU
def test_ep_compiled_forward_uses_the_parameters_of_a_deep_copy() -> None:
    """A deep copy of a module whose forward EP compiled in place computes with its own parameters.

    ``apply_compile`` compiles the attention and RMSNorm forwards in place (``dense`` stands in for
    them here). A copy made afterwards, such as an EMA or reference model, must not keep calling the
    original module.
    """
    model = _RoutedDecoderStack()
    apply_compile(model, CompileConfig(enabled=True), parallel_dims=ParallelDims(world_size=2, ep=2))
    original = cast(nn.Linear, model.model.layers[0].get_submodule("dense"))
    copied = copy.deepcopy(original)
    with torch.no_grad():
        copied.weight.mul_(2.0)
        copied.bias.add_(1.0)
    inputs = torch.randn(4, _ROUTED_HIDDEN)  # [N,H]
    for module in (original, copied):
        expected = inputs @ module.weight.detach().T + module.bias.detach()  # [N,H]
        torch.testing.assert_close(module(inputs), expected)  # [N,H]


@pytest.mark.L0
@pytest.mark.CPU
def test_ep_compile_keeps_the_optimizer_grouping() -> None:
    """The name-based optimizer policy selects the same parameters with and without EP compilation.

    Router gates stay on the auxiliary AdamW and keep zero weight decay, as v1p6-style recipes
    configure with ``\\.gate\\.weight$``, whether a block compiles whole (no EP) or by region (EP).
    """
    gate_pattern = r"\.gate\.weight$"

    def grouping(ep: int) -> tuple[list[int], list[float]]:
        torch.manual_seed(0)
        model = _RoutedDecoderStack()
        apply_ac(model, ActivationCheckpointingConfig(mode="selective"))
        apply_compile(
            model, CompileConfig(enabled=True), parallel_dims=ParallelDims(world_size=2, ep=2) if ep > 1 else None
        )
        params = list(model.parameters())
        index = {id(param): i for i, param in enumerate(params)}
        orthogonalizable, _, _ = split_orthogonalizable_params(
            model,
            set(index),
            expert_param_keywords=("gate_up_proj", "down_proj"),
            orthogonalize_skip_patterns=(gate_pattern,),
        )
        holder = nn.Module()
        holder.net = model
        tagged = _build_params_with_metadata(
            holder,
            keys_to_select=[],
            lr_multipliers={},
            base_lr=1.0,
            base_weight_decay=0.05,
            disable_weight_decay_for_1d_params=True,
            weight_decay_skip_patterns=(gate_pattern,),
        )
        weight_decay = [0.0] * len(params)
        for param, metadata in tagged:
            weight_decay[index[id(param)]] = metadata.weight_decay
        return sorted(index[id(param)] for param in orthogonalizable), weight_decay

    orthogonalizable, weight_decay = grouping(ep=2)
    assert (orthogonalizable, weight_decay) == grouping(ep=1)
    gate_indices = [
        i for i, (name, _) in enumerate(_RoutedDecoderStack().named_parameters()) if name.endswith(".gate.weight")
    ]
    assert gate_indices
    assert not set(gate_indices) & set(orthogonalizable)
    assert all(weight_decay[i] == 0.0 for i in gate_indices)


@pytest.mark.parametrize(
    ("backend", "sync_free"),
    [("all_to_all", False), ("hybrid_ep", False), ("hybrid_ep", True)],
    ids=["all_to_all", "hybrid_ep-host_synced", "hybrid_ep-sync_free"],
)
@pytest.mark.L1
@pytest.mark.GPU
def test_ep_compile_matches_eager_under_selective_ac(
    cuda_parallel_dims: ParallelDims,
    cuda_device: torch.device,
    backend: str,
    sync_free: bool,
) -> None:
    """Compiled MoE decoder layers under EP and selective AC reproduce the eager training step.

    Both runs recompute every block under selective AC, which requires the recompute to issue the
    forward's ops: HybridEP's dispatch and combine are communication the recompute always repeats,
    so they run with the dispatch modes popped and stay invisible to the SAC mode, in both
    host-synced and sync-free dispatch.
    """
    if backend == "hybrid_ep":
        deep_ep = pytest.importorskip("deep_ep")
        if not hasattr(deep_ep, "HybridEPBuffer"):
            pytest.skip("deep_ep without HybridEPBuffer (build DeepEP's hybrid-ep branch)")
    backend_config = ExpertParallelBackendConfig(backend=backend, max_tokens_per_rank=256, sync_free=sync_free)
    try:
        expected_input_grads, expected_grads = _routed_ep_steps(
            cuda_parallel_dims, cuda_device, compile_blocks=False, backend_config=backend_config
        )
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        input_grads, grads = _routed_ep_steps(
            cuda_parallel_dims, cuda_device, compile_blocks=True, backend_config=backend_config
        )
        unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    finally:
        torch._dynamo.reset()
        close_ep_backends()

    # Compiled kernels round differently in bf16; the norm error bounds that noise without
    # failing on the odd element, and still catches a missing or doubled contribution.
    def assert_close_in_norm(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
        error = torch.linalg.vector_norm(actual.float() - expected.float())  # []
        expected_norm = torch.linalg.vector_norm(expected.float())  # []
        assert error <= 0.03 * expected_norm, f"{what}: error {error} exceeds 3% of {expected_norm}"

    for step, (actual, expected) in enumerate(zip(input_grads, expected_input_grads, strict=True)):
        assert_close_in_norm(actual, expected, f"input grad, step {step}")
    assert grads.keys() == expected_grads.keys()
    assert any(".experts." in name for name in grads)
    for name, expected in expected_grads.items():
        assert_close_in_norm(grads[name], expected, name)
    assert unique_graphs > 0


@_EXPERT_LAYOUTS
@pytest.mark.L1
@pytest.mark.GPU
def test_ep_block_unit_holds_experts_on_the_expert_fsdp_mesh(
    request: pytest.FixtureRequest, cuda_device: torch.device, expert_layout: str
) -> None:
    """Each MoE block is one FSDP unit with a dense and an expert param group, as in torchtitan.

    The experts keep the layout DION2's row-shard step and the checkpoint loader expect:
    EP on dim 0 and FSDP on the input-feature dim 2 over the ``moe_mesh`` axes, replicated across
    expert replicas under HSDP.
    """
    cuda_parallel_dims = _expert_layout_dims(request, expert_layout)
    hsdp = expert_layout == "hsdp"
    expert_mesh_names = ("dp_replicate", "dp_shard", "ep") if hsdp else ("dp_shard", "ep")
    expert_placements = (Replicate(), Shard(2), Shard(0)) if hsdp else (Shard(2), Shard(0))
    model = _ep_fsdp_stack(cuda_parallel_dims, cuda_device, ac_mode="selective")
    for layer in model.model.layers:
        assert isinstance(layer, FSDPModule)
        assert len(layer._get_fsdp_state()._fsdp_param_groups) == 2
        for experts in (layer.mlp.experts, layer.mlp_moe_gen.experts):
            assert not isinstance(experts, FSDPModule)
            for param in experts.parameters():
                assert isinstance(param, DTensor)
                assert param.device_mesh.mesh_dim_names == expert_mesh_names
                assert param.placements == expert_placements
        assert all(
            not isinstance(param, DTensor) or param.device_mesh.mesh_dim_names != expert_mesh_names
            for name, param in layer.named_parameters()
            if ".experts." not in name
        )

    # Gradient accumulation toggles the HSDP all-reduce on every param group and restores it.
    groups = [
        group
        for module in model.modules()
        if isinstance(module, FSDPModule)
        for group in module._get_fsdp_state()._fsdp_param_groups
    ]
    before = [group.all_reduce_grads for group in groups]
    with ddp_sync_grad(model, False):
        assert not any(group.all_reduce_grads for group in groups)
    assert [group.all_reduce_grads for group in groups] == before


@pytest.mark.L1
@pytest.mark.GPU
def test_ep_preserves_frozen_experts(cuda_parallel_dims: ParallelDims, cuda_device: torch.device) -> None:
    block = _DecoderBlock().to(cuda_device)
    block.mlp.experts.requires_grad_(False)
    ExpertParallel()._apply(block.mlp.experts, cuda_parallel_dims.moe_mesh["ep"])
    assert all(not param.requires_grad for param in block.mlp.experts.parameters())


@pytest.mark.L1
@pytest.mark.GPU
def test_ep_rejects_uneven_expert_shards(cuda_parallel_dims: ParallelDims, cuda_device: torch.device) -> None:
    experts = nn.Linear(8, 3, bias=False, device=cuda_device)
    with pytest.raises(ValueError, match="divisible"):
        ExpertParallel()._apply(experts, cuda_parallel_dims.moe_mesh["ep"])


@pytest.mark.parametrize("reduce_dtype", [torch.float16, torch.bfloat16, torch.float32], ids=["fp16", "bf16", "fp32"])
@pytest.mark.L1
@pytest.mark.GPU
def test_ep_rejects_fp16_reduction_on_one_rank_shard_groups(
    cuda_parallel_dims: ParallelDims, cuda_device: torch.device, reduce_dtype: torch.dtype
) -> None:
    """With ep == world_size each expert shard group has one rank, where FSDP would divide an fp16 gradient twice."""
    del cuda_parallel_dims  # Only initializes the process group.
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), ep=dist.get_world_size())
    parallel_dims.build_meshes(device_type="cuda")
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_DecoderBlock()])
    model.to(cuda_device)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype, cast_forward_inputs=False)
    apply_ep(model, parallel_dims)
    if reduce_dtype == torch.float16:
        with pytest.raises(ValueError, match="one-rank shard groups"):
            apply_fsdp(model, parallel_dims, mp_policy=mp_policy)
    else:
        apply_fsdp(model, parallel_dims, mp_policy=mp_policy)


@pytest.mark.parametrize(
    ("inference", "dp_replicate_with_ep"), [(False, 1), (True, 1), (False, 2)], ids=["training", "inference", "hsdp"]
)
@pytest.mark.L1
@pytest.mark.GPU
def test_checkpoint_expert_shards_match_parameters(
    cuda_parallel_dims: ParallelDims,
    cuda_device: torch.device,
    inference: bool,
    dp_replicate_with_ep: int,
    tmp_path: Path,
) -> None:
    if dp_replicate_with_ep > 1 and cuda_parallel_dims.world_size != 4:
        pytest.skip("The expert replicate axis needs 4 processes")
    dims = ParallelDims(
        world_size=cuda_parallel_dims.world_size,
        ep=2,
        dp_replicate_with_ep=dp_replicate_with_ep,
        dp_shard=1 if inference else -1,
        cp=2 if inference else 1,
        enable_inference_mode=inference,
    )
    dims.build_meshes(device_type="cuda")
    torch.manual_seed(0)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_DecoderBlock()])
    model.to(cuda_device)
    checkpoint = copy.deepcopy(model.state_dict())
    apply_ep(model, dims)
    if dims.dp_enabled:
        apply_fsdp(model, dims)
    for param_name in ("gate_up_proj", "down_proj"):
        name = f"model.layers.0.mlp.experts.{param_name}"
        # HF checkpoints hold the input-first [E,D,2I] / [E,I,D] layout, transposed on conversion. The test
        # experts' down_proj is square in inference (no FSDP slicing), which a shape check could not detect.
        hf_tensor = checkpoint[name].mT.contiguous()  # [E,D,2I] or [E,I,D]
        dest_name, shard = convert_weight_from_qwen3_hf(hf_tensor, name, dims)  # [E_local,N,K_local]
        assert dest_name == name
        expected = model.get_parameter(name).to_local()  # [E_local,N,K_local], output-first
        torch.testing.assert_close(shard, expected, rtol=0, atol=0)

    # Native VFM checkpoints include both expert towers and the dense parameters.
    save_file(checkpoint, str(tmp_path / "model.safetensors"))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()  # [*param_shape], possibly sharded
    loaded = load_vfm_model(model, str(tmp_path), credential_path=None, parallel_dims=dims)
    assert loaded == set(checkpoint)
    for name, param in model.named_parameters():
        restored = param.full_tensor() if isinstance(param, DTensor) else param  # [*global_param_shape]
        torch.testing.assert_close(restored, checkpoint[name], rtol=0, atol=0)


# The optimizer arguments of the v1p10 midtrain recipe (470bm235b_v1p10_midtrain_32nodes_ep16_a2a), with
# ``keys_to_select`` narrowed to the gen path that ``_RoutedDecoderStack`` has and ``lr_multipliers`` and the
# orthogonalization skips to the patterns that can match it.
_RECIPE_DION2_KWARGS: dict[str, object] = {
    "lr": 1e-4,
    "weight_decay": 0.05,
    "fused": True,
    "adam_betas": [0.9, 0.99],
    "eps": 1e-11,
    "ef_decay": 0.95,
    "fraction": 1,
    "muon_lr_scale": 0.2,
    "muon_momentum": 0.95,
    "nesterov": True,
    "ns_steps": 5,
    "use_distributed": True,
    "batch_split_expert_ns": True,
    "split_expert_gate_up": True,
    "expert_param_keywords": ["gate_up_proj", "down_proj"],
    "max_moe_expert_ns_matrices": 36,
    "max_dion2_megabatch_width": 25,
    "dion2_allgather_intra_group_size": 64,
    "dion2_allgather_redistribute": True,
    "dion2_hyperball": False,
    "dion2_hyperball_exact_lr_conversion": False,
    "dion2_hyperball_skip_patterns": [],
    "dion2_profile_phases": False,
    "hyperball_eps": 1e-8,
    "disable_weight_decay_for_1d_params": False,
    "keys_to_select": ["moe_gen"],
    "lr_multipliers": {},
    "orthogonalize_skip_patterns": [r"\.gate\.weight$"],
}


class _Network(nn.Module):
    """Holds the trained stack as ``net``, where ``build_optimizer`` selects the trainable parameters."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net


@dataclass
class _RecipeStep:
    trainable: list[str]  # names of the parameters the optimizer trains
    grads: dict[str, torch.Tensor]  # name -> full [*param_shape] gradient, before clipping
    updates: dict[str, torch.Tensor]  # name -> full [*param_shape] change made by the optimizer step
    mesh_norms: dict[str, float]  # GradClip's per-mesh gradient norms, before clipping


def _parameter_name(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")


def _full(tensor: torch.Tensor) -> torch.Tensor:  # [*shape] -> [*shape]
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _recipe_training_step(parallel_dims: ParallelDims, device: torch.device, compile_blocks: bool) -> _RecipeStep:
    """One optimizer step of the v1p10 midtrain recipe's training stack on ``_RoutedDecoderStack``.

    As in training: EP, full AC, compile and FSDP with FP32 storage and BF16 reduction, the head
    and root FSDP units, then ``build_optimizer``,
    whose ``keys_to_select`` freezes everything outside the gen path, then backward, GradClip's per-mesh
    norm and clip, and the optimizer step.
    """
    torch.manual_seed(0)
    stack = _RoutedDecoderStack().to(device=device, dtype=torch.float32)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, cast_forward_inputs=False)
    apply_ep(stack, parallel_dims)
    apply_ac(stack, ActivationCheckpointingConfig(mode="full"))
    if compile_blocks:
        apply_compile(stack, CompileConfig(enabled=True, compile_dynamic=True), parallel_dims=parallel_dims)
    apply_fsdp(stack, parallel_dims, mp_policy=mp_policy)
    fully_shard(stack.head, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)
    fully_shard(stack, mesh=fsdp_mesh(parallel_dims), mp_policy=mp_policy)
    optimizer = build_optimizer(_Network(stack), "Dion2WithAuxAdamW", **copy.deepcopy(_RECIPE_DION2_KWARGS))
    params = {_parameter_name(name): param for name, param in stack.named_parameters()}
    before = {name: _full(param.detach()).float().clone() for name, param in params.items()}  # name -> [*shape]

    rank = dist.get_rank()
    num_und, num_gen = 48 + 8 * rank, 96 - 16 * rank
    torch.manual_seed(100 + rank)
    inputs = torch.randn(num_und + num_gen, _ROUTED_HIDDEN, device=device, dtype=torch.bfloat16)  # [N,H]
    with ddp_sync_grad(stack, True):
        stack(inputs, num_und).float().square().mean().backward()

    grads = {name: _full(param.grad).float() for name, param in params.items() if param.grad is not None}
    grouped = _group_params_by_mesh([param for param in params.values() if param.grad is not None])
    global_norm, mesh_norms = _total_norm_by_mesh(grouped, foreach=True)
    _clip_grads_with_global_norm(grouped, 1.0, global_norm, foreach=True)
    optimizer.step()
    updates = {name: _full(param.detach()).float() - before[name] for name, param in params.items()}
    return _RecipeStep(
        trainable=sorted(name for name, param in params.items() if param.requires_grad),
        grads=grads,
        updates=updates,
        mesh_norms={mesh: float(norm) for mesh, norm in mesh_norms.items()},
    )


@_EXPERT_LAYOUTS
@pytest.mark.parametrize("compile_blocks", [False, True], ids=["eager", "compiled"])
@pytest.mark.L1
@pytest.mark.GPU
def test_ep_recipe_training_step_trains_the_experts(
    request: pytest.FixtureRequest, cuda_device: torch.device, compile_blocks: bool, expert_layout: str
) -> None:
    """Under EP, one step of the recipe's training stack must train the gen experts as without EP.

    470bm235b_v1p10_midtrain_32nodes_ep16_a2a kept its gen experts bit-for-bit at the resumed weights
    for 4,480 iterations, and GradClip logged a zero ``dp_shard-ep`` (expert) gradient norm, while the
    router, shared expert and attention trained. The checks run in pipeline order -- gradient present,
    gradient equal to the EP-free reference, expert mesh norm, optimizer update -- so the first failure
    names the stage that loses the experts' training.
    """
    cuda_parallel_dims = _expert_layout_dims(request, expert_layout)
    reference_dims = ParallelDims(world_size=cuda_parallel_dims.world_size)
    reference_dims.build_meshes(device_type="cuda")
    expected = _recipe_training_step(reference_dims, cuda_device, compile_blocks)
    actual = _recipe_training_step(cuda_parallel_dims, cuda_device, compile_blocks)

    expert_names = [name for name in expected.trainable if ".mlp_moe_gen.experts." in name]
    assert expert_names, expected.trainable
    assert actual.trainable == expected.trainable

    missing = [name for name in expert_names if name not in actual.grads]
    assert not missing, f"Gen experts without a gradient under EP: {missing}"
    for name in expert_names:
        reference = expected.grads[name]  # [*param_shape]
        error = torch.linalg.vector_norm(actual.grads[name] - reference)  # []
        assert torch.linalg.vector_norm(reference) > 0, f"{name}: zero reference gradient"
        assert error <= 0.03 * torch.linalg.vector_norm(reference), (
            f"{name}: EP gradient differs from the reference by {error} "
            f"(reference norm {torch.linalg.vector_norm(reference)}, EP norm {torch.linalg.vector_norm(actual.grads[name])})"
        )
    expert_mesh = "-".join(cuda_parallel_dims.moe_mesh.mesh_dim_names or ())
    assert actual.mesh_norms.get(expert_mesh, 0.0) > 0, f"GradClip expert mesh norm: {actual.mesh_norms}"
    for name in expert_names:
        assert torch.linalg.vector_norm(expected.updates[name]) > 0, f"{name}: the reference step left it unchanged"
        assert torch.linalg.vector_norm(actual.updates[name]) > 0, f"{name}: the EP step left it unchanged"
