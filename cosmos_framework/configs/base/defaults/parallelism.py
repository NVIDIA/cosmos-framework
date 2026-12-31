# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""User-facing parallelism degrees shared by VFM and VLM trainers."""


import attrs
import torch

# Canonical mapping from precision string (used in user-facing configs and
# threaded through OmegaConf) to ``torch.dtype``. Consumed by sites that
# need to translate ``precision`` / ``fsdp_master_dtype`` into concrete
# torch dtypes (e.g. ``MixedPrecisionPolicy``, ``HFModel`` meta-init).


PRECISION_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}




@attrs.define(slots=False)
class ParallelismConfig:
    # Number of ranks for sharding the model weights (FSDP). The default -1
    # auto-infers to world_size at runtime via ParallelDims.
    data_parallel_shard_degree: int = -1

    # Number of ranks for replicating the model weights (HSDP outer dim). The
    # default -1 auto-infers to world_size // data_parallel_shard_degree at
    # runtime. Explicit degrees are validated strictly against world_size.
    #
    # Pair with data_parallel_shard_degree=1 (and -1 here, which auto-infers to
    # world_size) for a replicate-only run: parameters are not sharded and
    # gradients are all-reduced, i.e. DDP semantics, obtained by handing
    # fully_shard a (dp_replicate, 1) mesh rather than by a separate DDP wrapper.
    # Note that both degrees default such that shard-only is what you get if you
    # set neither.
    data_parallel_replicate_degree: int = -1

    # Number of ranks for context parallelism.
    context_parallel_shard_degree: int = 1


    # Number of ranks for expert parallelism (MoE models only). Shards each
    # MoE layer's expert weights across this many ranks; tokens are routed to
    # the owning rank with all-to-all dispatch/combine. The remaining
    # expert_data_parallel_shard_degree ranks (by default world_size //
    # (expert_parallel_shard_degree * expert_data_parallel_replicate_degree))
    # FSDP-shard the expert weights on their input-feature dim. Must divide
    # world_size and num_experts. 1 disables EP. Supported by the MoT pipeline
    # and by the reasoner's MoE decoders.
    expert_parallel_shard_degree: int = 1

    # EP communication backend (used only when expert_parallel_shard_degree > 1). All are dropless
    # unless expert_parallel_capacity_factor caps the receive capacity:
    #   "all_to_all" (default): torch all_to_all_single with a host sync for split sizes.
    #   "hybrid_ep": NVIDIA HybridEP from DeepEP's hybrid-ep branch (deep_ep.HybridEPBuffer).
    #     Its kernels take bfloat16 activations only; other compute dtypes raise before dispatch.
    # See parallelism/strategies/ep_backends.py for what HybridEP needs installed.
    # "cudnn_mok" fuses communication and BF16 expert compute (cuDNN frontend >=1.34.0).
    expert_parallel_backend: str = "all_to_all"
    expert_parallel_num_sms: int | None = None

    # Largest token count one rank passes to one MoE call: the longest per-rank shard of the und
    # or gen token stream after sequence packing, CP sharding and padding. Required (> 0) for
    # "hybrid_ep", which sizes its buffer from it, and for "cudnn_mok" (>=512, multiple of 256).
    # A call with more tokens raises. Unused by "all_to_all".
    expert_parallel_max_tokens_per_rank: int = 0

    # Dispatch without reading token counts back to the host ("hybrid_ep"). Dropless static
    # buffers must cover the worst-case routing, min(EP, num_experts / top_k) times the balanced
    # load (4x at EP4, 16x at EP16+ for 128 experts / top-8): fine for small EP groups. Set False
    # for large EP to size buffers from each step's actual counts (one host sync per MoE call).
    expert_parallel_sync_free: bool = True

    # Sync-free "hybrid_ep" only: size the static receive capacity to this multiple of the balanced
    # load, max_tokens_per_rank * top_k rows per rank (the GShard per-expert capacity summed over a
    # rank's experts, as Megatron's HybridEP moe_expert_rank_capacity_factor). Rows routed past it are
    # dropped. None, or a factor at or above the worst-case imbalance (16 for 128 experts, top-8, at
    # EP16+), keeps the dropless worst case. Dropping dispatches are counted on the device
    # (ep_backends.hybrid_ep_token_drop_counts; logged by the hybrid_ep_token_drops callback).
    expert_parallel_capacity_factor: float | None = None

    # Number of ranks that FSDP-shard each expert weight slice (the expert mesh's
    # dp_shard axis), when expert_parallel_shard_degree > 1. The default -1
    # auto-infers to world_size // (expert_parallel_shard_degree *
    # expert_data_parallel_replicate_degree).
    expert_data_parallel_shard_degree: int = -1

    # Number of expert-mesh replicas (HSDP outer axis for the experts): each
    # replica of expert_parallel_shard_degree * expert_data_parallel_shard_degree
    # ranks holds a full copy of the experts, and expert gradients are
    # all-reduced across replicas. Bounds the expert all-gathers to one replica
    # on large jobs. The default 1 keeps the experts FSDP-only. The three expert
    # degrees must multiply to world_size.
    expert_data_parallel_replicate_degree: int = 1

    # Number of ranks for CFG parallelism.
    cfg_parallel_shard_degree: int = 1

    # Size of the group ranks exchange raw video samples within before the VAE encode, to
    # equalize each rank's predicted VAE-encode cost for the step (see
    # models.mot.vae_load_balance and OmniMoTModel._prepare_training_data). 1 (the default)
    # disables load balancing entirely -- same convention as context_parallel_shard_degree
    # and cfg_parallel_shard_degree. Must evenly divide world_size. Unlike cp/cfgp this is
    # NOT an attention-sharding overlay: it only ever runs once per cp-window (on the step
    # that actually calls the VAE encoder), and has no interaction with how the packed
    # sequence is sharded for compute. Size it to stay within one node (NVLink) to keep the
    # raw-pixel exchange cheap -- nothing here enforces that, it is a placement choice.
    vae_load_balance_group_size: int = 1

    # Inference-mode mesh toggle for ParallelDims.
    enable_inference_mode: bool = False

    # Materialize unsharded decoder weights on CPU before inference offload setup.
    inference_cpu_initialization: bool = False

    # Keep per-decoder-layer FSDP shards on CPU between forward calls. This is
    # inference-only, forces FSDP wrapping even for a singleton shard axis, and
    # requires a checkpoint load that initializes every parameter.
    fsdp_cpu_offload: bool = False
    # Optionally offload only the first N decoder blocks, keeping the rest on the GPU.
    fsdp_cpu_offload_blocks: int | None = None

    # Inference-only. Shard each decoder block's reasoner ``mlp`` as its own FSDP2 unit,
    # apart from the rest of the block. Diffusion inference with reused text K/V runs the
    # reasoner MLP only on the first forward, so the generator-only forwards then skip
    # gathering its weights (about half of a Qwen3-VL-235B-A22B block). Applies only when
    # the text K/V reuse path is active.
    fsdp_separate_reasoner_mlp: bool = False

    # Dtype of the FSDP-sharded "master" parameter copy: what nn.Parameter.data
    # holds on each rank, what the optimizer reads/writes against, and what the
    # checkpoint stores. Supplies the sharded-param storage dtype at meta-init
    # (VLM via HFModel, VFM via ``OmniMoTModel.set_up_model``) and, unless
    # ``fsdp_reduce_dtype`` overrides it, MixedPrecisionPolicy.reduce_dtype -- so the
    # reduced gradient lands in the dtype of the shard it writes back into.
    # The forward/backward compute dtype is the separate ``precision`` field on
    # the model config (mapped to MixedPrecisionPolicy.param_dtype).
    # Setting it equal to ``precision`` opts out of mixed precision entirely: no policy is
    # installed and the params are stored, computed with, and reduced in the compute dtype.
    fsdp_master_dtype: str = "float32"

    # Dtype of the gradient reduce-scatter itself (MixedPrecisionPolicy.reduce_dtype),
    # decoupled from the master-parameter dtype above. None (the default) reuses
    # fsdp_master_dtype, i.e. reduce in the master dtype for numerical headroom when
    # summing across a large shard group.
    #
    # Setting "bfloat16" halves the reduce-scatter staging buffer, which FSDP2 sizes at
    # the FULL unsharded gradient of the unit being reduced — 9.3 GiB per decoder layer
    # on Qwen3-VL-235B-A22B. The master copy is unaffected: FSDP2's foreach_reduce casts
    # the reduce output back to the sharded parameter's dtype before assigning .grad, so
    # only the collective and its staging buffer change. The cost is precision, since
    # gradients are then summed across the shard group in bf16.
    fsdp_reduce_dtype: str | None = None

    # Reasoner VLMs: wrap the trainable vision tower (Qwen3-VL-style ``model.visual``) and the
    # trainable sound encoder each as one FSDP2 unit instead of one unit per layer. They stay
    # sharded over dp_shard on the same mesh as every other unit; in training each unit stays
    # gathered from its forward to its backward, so each encoder costs one all-gather and one
    # gradient reduction per step instead of per-layer all-gathers in forward and backward and
    # per-layer reductions. Frozen sound-encoder parameters stay outside FSDP as before.
    fsdp_whole_encoders: bool = False
