# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""In-process vLLM rollout for OPD, language NFT and opt-in GRPO."""

from typing import Any

from cosmos_framework.posttrain.control.checkpointing import CheckpointLifecycle
from cosmos_framework.posttrain.control.loop.offload import configured_offload_cycle, sleep_rollout
from cosmos_framework.posttrain.utils.log import info0
from cosmos_framework.posttrain.utils.profile import ProfileRecord


def park_inprocess_for_resume(config: Any, rl: Any, rollout: Any) -> bool:
    """Sleep a just-built engine whose colocated trainer is about to restore a checkpoint.

    Bind sets up the experience roles before the policy, so an awake engine would still hold
    ``rollout.gpu_memory_utilization`` of each shared card while the trainer loads its optimizer
    state there. The parked engine's base weights are never sampled: the loop's first hand-off
    wakes it and publishes the restored policy. Returns whether the engine was parked.
    """
    checkpoint = CheckpointLifecycle.worker_resume_checkpoint(rl)
    if checkpoint is None or not configured_offload_cycle(config, rl):
        return False
    sleep_rollout(rollout)
    info0(f"rollout engine parked while the trainer restores {checkpoint}")
    return True


def build_inprocess_rollout(config: Any) -> Any:
    """Build the vLLM engine inside its established tensor-parallel group."""
    import torch

    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.config.build import (
        build_vllm_rollout,
        policy_data_packer_build_spec,
        rollout_records_routing,
        rollout_topk_logprobs,
    )
    from cosmos_framework.posttrain.config.model import DataPackerConfig
    from cosmos_framework.posttrain.utils.dist import run_rank_converged

    def prepare() -> tuple[Any, Any, bool, bool, bool, int]:
        rollout_cfg = instantiate(config.rollout)
        algorithm = getattr(config, "algorithm", None)
        if algorithm not in {"opd", "language_nft"} and not (
            algorithm == "grpo" and getattr(config, "inprocess_rollout", False)
        ):
            raise ValueError("in-process online rollout requires OPD, language NFT or opt-in GRPO")
        # In-process engines do not bind the native IPC receiver used by serving.
        if rollout_cfg.weight_transfer_backend is not None:
            raise ValueError("in-process engines do not support native vLLM IPC publication")
        rl = instantiate(config.rl)
        data_packer_config = instantiate(getattr(config, "data_packer", DataPackerConfig()))
        packer_spec = policy_data_packer_build_spec(config, data_packer_config)
        # Validate the external-launcher process group before vLLM enters a collective.
        if rollout_cfg.tensor_parallel_size > 1:
            if not torch.distributed.is_initialized():
                raise RuntimeError("per-replica rendezvous not run (need ranks=TP>1 on GPU)")
            ws = torch.distributed.get_world_size()
            if ws != rollout_cfg.tensor_parallel_size:
                raise RuntimeError(f"TP world size {ws} != TP={rollout_cfg.tensor_parallel_size}")
        # Rollout shaping uses the engine's tokenizer; the trainer scores the recorded token ids.
        return (
            rollout_cfg,
            packer_spec.build(),
            packer_spec.trust_remote_code,
            rollout_records_routing(rl),
            configured_offload_cycle(config, rl),
            rollout_topk_logprobs(rl),
        )

    # OPD and language NFT published this timing key through their previous shared builder.
    build_profile = ProfileRecord("grpo_build_rollout", progress=True)
    rollout_cfg, packer, trust_remote_code, return_routed_experts, offload_cycle, topk_logprobs = run_rank_converged(
        prepare, "in-process rollout pre-engine preparation"
    )
    build_profile.checkpoint("prepare")
    rollout = build_vllm_rollout(
        rollout_cfg,
        packer=packer,
        trust_remote_code=trust_remote_code,
        # The engine returns its per-token expert routing only when the trainer replays it.
        return_routed_experts=return_routed_experts,
        # Sleep mode is only needed when the loop will sleep the engine (colocated hand-off cycle on);
        # disaggregated placement keeps main's allocator (sleep mode on, never slept) so nothing changes there.
        enable_sleep_mode=offload_cycle or str(getattr(config.grid, "gpu_placement", "colocated")) != "colocated",
        # The engine returns and the body records the sampler's top-k head only under score centering.
        topk_logprobs=topk_logprobs,
    )
    build_profile.checkpoint("engine")
    build_profile.emit(gpu_memory_utilization=float(rollout_cfg.gpu_memory_utilization))
    return rollout
