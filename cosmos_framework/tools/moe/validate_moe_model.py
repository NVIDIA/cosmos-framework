# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Full-depth Cosmos 3.5 Super compatibility checks with random weights.

Run inference on one B200 (about 117 GiB peak allocated):
    python -m cosmos_framework.tools.moe.validate_moe_model --mode inference

Run production FSDP2, activation checkpointing, backward, AdamW, and checkpoint loading:
    torchrun --standalone --nproc_per_node=2 -m \
        cosmos_framework.tools.moe.validate_moe_model --mode training
Add --compile to exercise the production compiler configuration as well.

Requires the same pinned Mega MoE dependencies as adapter_gpu_test.py, MEGA_NO_DIST=1,
and the repository's NATTEN attention dependency for packed batches/training.
Uses all 48 transformer layers, 128 experts per tower, and the full vocabulary.
The understanding tower is frozen for diffusion training. Inputs start at synthetic
VAE latents/text IDs; this does not exercise a pretrained tokenizer/VAE or assess
sample quality. Packed expert buffers are released after each inference layer,
so elapsed times include preparation and reference checks and are not benchmarks.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.tensor import DTensor

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import (
    PackedSequence,
    build_sequence_plans_from_data_batch,
    pack_input_sequence,
)
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.parallelize import parallelize_vfm_network
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.unified_mot import Qwen3VLMoeMoTConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    CosineRouterConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEBackendConfig,
    MoEExperts,
    configure_moe,
    prepare_moe,
)
from cosmos_framework.parallelism.mesh import ParallelDims

BACKENDS = ("native", "deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass")


def emit(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, "rank": int(os.environ.get("RANK", "0")), **values}), flush=True)


def make_model() -> Cosmos3VFMNetwork:
    filename = "Qwen3-VL-30B-A3B-Instruct.json"
    config_path = Path("cosmos_framework/model/reasoner/qwen3_vl_moe/configs") / filename
    config_dict = json.loads(config_path.read_text())
    mot_config = Qwen3VLMoeMoTConfig(
        config_dict=config_dict,
        include_visual=True,
        gen_moe_shared_expert=True,
        gen_moe_top_k=8,
        gen_cosine_router_config=CosineRouterConfig(
            use_cosine_similarity=False, activation="sigmoid", input_centering="none"
        ),
        gen_aux_loss_free_load_balancing_config=AuxLossFreeLoadBalancingConfig(
            enabled=True, update_speed=0.0002, max_bias=0.05
        ),
    )
    with torch.device("meta"):
        language_model = Qwen3VLMoeTextForCausalLM(mot_config)
        config = Cosmos3VFMNetworkConfig(
            vlm_config=mot_config,
            latent_channel_size=16,
            latent_patch_size=2,
            latent_downsample_factor=8,
            max_latent_h=256,
            max_latent_w=256,
            max_latent_t=32,
            enable_input_bias=False,
            vision_gen=True,
            joint_attn_implementation="two_way",
        )
        model = Cosmos3VFMNetwork(language_model, config).to(dtype=torch.bfloat16)
    assert len(model.language_model.model.layers) == 48
    assert sum(isinstance(module, MoEExperts) for module in model.modules()) == 96
    emit(
        "architecture",
        variant="super",
        layers=len(model.language_model.model.layers),
        parameters=sum(p.numel() for p in model.parameters()),
        experts=sum(isinstance(m, MoEExperts) for m in model.modules()),
    )
    return model


def make_input(batch: int = 1, side: int = 16) -> PackedSequence:
    # The production packer consumes pre-encoded VAE latents; no tokenizer/checkpoint is needed.
    images = [torch.randn(3, 1, side * 8, side * 8, dtype=torch.bfloat16) for _ in range(batch)]  # Bx[3,1,H,W]
    plans = build_sequence_plans_from_data_batch(
        data_batch={"images": images}, input_video_key="video", input_image_key="images"
    )
    data = GenerationDataClean(
        batch_size=batch,
        is_image_batch=True,
        raw_state_vision=images,  # Bx[3,1,H,W]
        x0_tokens_vision=[
            torch.randn(1, 16, 1, side, side, dtype=torch.bfloat16) for _ in range(batch)
        ],  # Bx[1,C,1,h,w]
        raw_state_action=None,
    )
    packed = pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[list(range(100, 130 + i)) for i in range(batch)],
        gen_data_clean=data,
        input_timesteps=torch.linspace(0.2, 0.8, batch),  # [B]
        special_tokens={"eos_token_id": 151645, "start_of_generation": 151652, "end_of_generation": 151653},
        latent_patch_size=2,
    )
    packed.to_cuda()
    return packed


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:  # both [...]
    delta = actual.float() - expected.float()  # [...]
    return (delta.norm() / expected.float().norm().clamp_min(1e-12)).item()  # scalar


class ExpertAudit:
    calls: int
    max_relative_error: float
    selected: set[str]
    use_legacy_output: bool

    def __init__(self, use_legacy_output: bool = False) -> None:
        self.calls = 0
        self.max_relative_error = 0.0
        self.selected = set()
        self.use_legacy_output = use_legacy_output

    def __call__(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: torch.Tensor
    ) -> torch.Tensor:  # args: x[T,D], scores/ids[T,K], counts[E], mask[T]; output: [T,D]
        assert isinstance(module, MoEExperts)
        self.calls += 1
        self.selected.add(module.selected_backend)
        expected = Qwen3VLMoeTextExpertsGroupedMm.forward(module, *args, **kwargs)  # [T,D]
        error = relative_error(output, expected)
        self.max_relative_error = max(self.max_relative_error, error)
        assert torch.isfinite(output).all(), self.calls
        assert error < 0.02, (self.calls, error)
        torch.testing.assert_close(output, expected, atol=0.03125, rtol=0.03)
        # Canonical weights remain resident. Release packed copies after this layer to bound memory.
        module.close()
        return expected if self.use_legacy_output else output  # [T,D]


@torch.no_grad()
def run_inference(model: Cosmos3VFMNetwork, reasoner_only: bool = False) -> None:
    model.to_empty(device="cuda")
    model.init_weights(buffer_device=torch.device("cuda"))
    model.eval()
    experts = [m for m in model.modules() if isinstance(m, MoEExperts)]
    assert all(m.backend_config.backend == "native" for m in experts)
    emit("initialized", allocated_gib=torch.cuda.memory_allocated() / 2**30)
    for batch, side in () if reasoner_only else ((1, 16), (2, 20)):
        packed = make_input(batch, side)
        baseline: dict[str, Any] | None = None
        for backend in ("legacy", *BACKENDS):
            configure_moe(model, MoEBackendConfig("native" if backend == "legacy" else backend))
            audit = ExpertAudit(use_legacy_output=backend == "legacy")
            handles = [m.register_forward_hook(audit, with_kwargs=True) for m in experts]
            start = time.monotonic()
            try:
                output = model(packed_seq=packed)
            finally:
                for handle in handles:
                    handle.remove()
            torch.cuda.synchronize()
            assert audit.calls == len(experts), (audit.calls, len(experts))
            assert audit.selected == {"native" if backend == "legacy" else backend}, audit.selected
            assert torch.isfinite(output["last_hidden_state"]).all()
            assert len(output["preds_vision"]) == batch
            assert all(torch.isfinite(pred).all() for pred in output["preds_vision"])
            if baseline is None:
                baseline = output
            elif backend == "native":
                torch.testing.assert_close(output["last_hidden_state"], baseline["last_hidden_state"], rtol=0, atol=0)
                for actual, expected in zip(output["preds_vision"], baseline["preds_vision"], strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            errors = [
                relative_error(a, b) for a, b in zip(output["preds_vision"], baseline["preds_vision"], strict=True)
            ]
            emit(
                "inference_pass",
                backend=backend,
                batch=batch,
                latent_side=side,
                expert_calls=audit.calls,
                selected=sorted(audit.selected),
                expert_max_relative_l2=audit.max_relative_error,
                prediction_relative_l2=errors,
                seconds=time.monotonic() - start,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
    tokens = torch.tensor([[100, 101, 102, 103]], device="cuda")  # [1,4]
    for backend in BACKENDS:
        configure_moe(model, MoEBackendConfig(backend))
        audit = ExpertAudit()
        handles = [module.register_forward_hook(audit, with_kwargs=True) for module in experts]
        try:
            generated = model.generate_reasoner_text(tokens, max_new_tokens=2, do_sample=False)  # [1,6]
        finally:
            for handle in handles:
                handle.remove()
        assert generated.shape == (1, 6), generated.shape
        assert audit.calls == 96  # 48 understanding layers, for prefill and one cached decode.
        assert audit.selected == {backend}, audit.selected
        emit(
            "reasoner_generation_pass",
            backend=backend,
            shape=list(generated.shape),
            expert_calls=audit.calls,
            expert_max_relative_l2=audit.max_relative_error,
        )
    configure_moe(model, MoEBackendConfig())


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:  # input/output [...]
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor  # [...]


def run_training(model: Cosmos3VFMNetwork, compile_enabled: bool, checkpoint_dir: Path) -> None:
    dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=-1)
    dims.build_meshes("cuda")
    # Cosmos diffusion training freezes the pretrained understanding tower.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("moe_gen" in name or not name.startswith("language_model."))
    keys_before = set(get_model_state_dict(model))
    model = parallelize_vfm_network(
        model,
        parallel_dims=dims,
        compile_config=CompileConfig(enabled=compile_enabled, compiled_region="all"),
        ac_config=ActivationCheckpointingConfig(mode="full"),
    )
    # Production DCP strips compile-wrapper prefixes through these helpers.
    assert set(get_model_state_dict(model)) == keys_before
    model.to_empty(device="cuda")
    model.init_weights(buffer_device=torch.device("cuda"))
    model.train()
    experts = [m for m in model.modules() if isinstance(m, MoEExperts)]
    assert all(isinstance(m.gate_up_proj, DTensor) for m in experts)
    assert all(m.backend_config.backend == "native" for m in experts)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, fused=True)
    for step, backend in enumerate(BACKENDS):
        configure_moe(model, MoEBackendConfig(backend))
        packed = make_input(side=16)
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        output = model(packed_seq=packed)
        loss = sum(pred.float().square().mean() for pred in output["preds_vision"])  # scalar
        assert torch.isfinite(loss)
        loss.backward()
        trained = 0
        for module in experts:
            assert module.selected_backend == "native" and module._prepared is None
            for parameter in module.parameters():
                if parameter.requires_grad:
                    assert parameter.grad is not None
                    gradient = local_tensor(parameter.grad)  # [E/world,2I,D] or [E/world,D,I], output-first storage
                    assert torch.isfinite(gradient).all()
                    trained += 1
        assert trained == 96  # Two trainable routed-expert parameter tensors per generation layer.
        probe = next(p for n, p in model.named_parameters() if "moe_gen.experts.down_proj" in n)
        before = local_tensor(probe).flatten()[::1024].clone()  # [sampled_parameters]
        optimizer.step()
        after = local_tensor(probe).flatten()[::1024]  # [sampled_parameters]
        assert not torch.equal(before, after)
        torch.cuda.synchronize()
        emit(
            "training_pass",
            step=step,
            requested_backend=backend,
            compiled=compile_enabled,
            selected="native",
            expert_parameters_with_grad=trained,
            loss=loss.item(),
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    # Exercise the same distributed checkpoint machinery on one complete FSDP decoder unit.
    layer = model.language_model.model.layers[0]
    state = {"model": get_model_state_dict(layer)}
    checkpoint_path = str(checkpoint_dir.resolve())
    dcp.save(state, checkpoint_id=checkpoint_path)
    parameter = next(p for n, p in layer.named_parameters() if "moe_gen.experts.down_proj" in n)
    saved = local_tensor(parameter).detach().clone()  # [E/world,D,I]
    with torch.no_grad():
        local_tensor(parameter).zero_()  # [E/world,D,I]
    dcp.load(state, checkpoint_id=checkpoint_path)
    set_model_state_dict(layer, model_state_dict=state["model"])
    torch.testing.assert_close(local_tensor(parameter), saved, rtol=0, atol=0)
    del saved, state
    emit("fsdp_checkpoint_roundtrip_pass", checkpoint_unit="complete_decoder_layer")
    configure_moe(model, MoEBackendConfig())
    model.eval()
    with torch.no_grad():
        output = model(packed_seq=make_input())
        assert torch.isfinite(output["last_hidden_state"]).all()
    emit("fsdp_inference_after_training_pass")
    configure_moe(model, MoEBackendConfig("auto"))
    selected = prepare_moe(model, 64)
    assert set(selected.values()) == {"native"}
    with torch.no_grad():
        output = model(packed_seq=make_input())
        assert torch.isfinite(output["last_hidden_state"]).all()
    emit("fsdp_auto_fallback_inference_pass", experts=len(selected))
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inference", "training"), default="inference")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--reasoner-only", action="store_true", help="Only run autoregressive inference cases")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("build/moe_full_model/checkpoint"))
    args = parser.parse_args()
    if args.mode == "inference":
        # Both old and new native paths use scatter_add: BF16 atomic reduction order varies.
        # Deterministic reductions let the legacy/default compatibility check demand bitwise equality.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if args.mode == "training":
        dist.init_process_group("nccl")
    torch.manual_seed(20261005)
    model = make_model()
    if args.mode == "inference":
        run_inference(model, reasoner_only=args.reasoner_only)
    else:
        run_training(model, args.compile, args.checkpoint_dir)
        dist.destroy_process_group()
    emit("complete", mode=args.mode, variant="super")


if __name__ == "__main__":
    main()
