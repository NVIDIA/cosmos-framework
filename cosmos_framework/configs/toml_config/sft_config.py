# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""TOML-readable pydantic schema for SFT experiment knobs.

Sibling of ``toml_config_helper.py`` — this file holds the pydantic models
(the schema the TOML must conform to). All conversion logic (TOML →
override list, ``PATH_REMAPS``, etc.) lives in ``toml_config_helper.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import tomllib
from pydantic import BaseModel, ConfigDict, Field

from cosmos_framework.configs.toml_config.toml_config_helper import (
    TASK_TO_BASE_CONFIG,
    build_hydra_overrides,
)

# Common config for every model in this file:
# - ``extra="forbid"``        → unknown TOML keys raise ValidationError (typo guard).
# - ``protected_namespaces=()`` → silence the ``model_*`` field-name warning so
#                                 the ``model:`` field on SFTExperimentConfig is allowed.
_PYDANTIC_MODEL_CONFIG = ConfigDict(extra="forbid", protected_namespaces=())


# ---------------------------------------------------------------- job
class JobConfig(BaseModel):
    """Run identity + meta-fields that pick the Hydra config tree to load."""

    model_config = _PYDANTIC_MODEL_CONFIG

    task: str = Field(
        default="vfm",
        description=(
            "META — chooses which make_config() to call: "
            "'vfm' → cosmos_framework/configs/base/config.py (video foundation model), "
            "'vlm' → cosmos_framework/configs/base/reasoner/config.py (vision-language model). "
            "'simulation' → cosmos_framework/configs/simulation/config.py (simulation training). "
            "Also picks the path-remap rules in toml_config_helper.PATH_REMAPS."
        ),
    )
    experiment: str = Field(
        default="",
        description=(
            "META — names the Hydra experiment LazyDict registered in "
            "ConfigStore under experiment/<name>. Resolved at load time via "
            "the 'experiment=<name>' Hydra-CLI override "
            "(e.g. 'vision_sft_nano')."
        ),
    )
    project: str = Field(
        default="",
        description=(
            "Wandb project (team-level bucket). Flows to config.job.project "
            "and is what shows up under 'Projects' in the wandb UI."
        ),
    )
    group: str = Field(
        default="",
        description=(
            "Wandb group — sub-label under <project> for clustering related "
            "runs (e.g. 'sft', 'action_bridge'). Flows to config.job.group."
        ),
    )
    name: str = Field(
        default="",
        description=(
            "Wandb run name. Flows to config.job.name and forms part of the "
            "output-dir path: $IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>. "
            "Leave empty (or use Hydra ${now:%Y-%m-%d}_${now:%H-%M-%S}) to "
            "get an auto-timestamped subdir."
        ),
    )
    wandb_mode: str = Field(
        default="disabled",
        description=(
            "Wandb upload mode: 'online' (real-time, needs WANDB_API_KEY), "
            "'offline' (log locally, sync later with `wandb sync`), or "
            "'disabled' (no wandb at all)."
        ),
    )
    upload_reproducible_setup: bool = Field(
        default=False,
        description=(
            "Upload the reproducible-setup bundle and wandb save_s3 artifacts "
            "to S3. Defaults False (OSS: no S3 access). Set True only when S3 "
            "upload is configured. Remapped out of [job] to the top-level "
            "config.upload_reproducible_setup, overriding the base config value "
            "(the VLM base defaults it True). Always emitted by "
            "load_experiment_from_toml, so omitting it forces False."
        ),
    )


# ---------------------------------------------------------------- model
class EMAConfig(BaseModel):
    """Exponential Moving Average of the generation-pathway weights.

    Lands at ``model.config.ema.*`` on both VFM and VLM. When enabled the
    trainer keeps a second fp32 copy of the trainable params updated as
    ``ema_w = (1 - rate^k) · w_curr + rate^k · ema_w_prev``. EMA weights
    are used for inference; the live weights keep training.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    enabled: bool = Field(
        default=True,
        description=(
            "Turn EMA tracking on/off. Full fine-tunes typically enable it; "
            "LoRA recipes leave it off because the adapter weights are tiny."
        ),
    )
    rate: float = Field(
        default=0.1,
        description=(
            "Base EMA decay rate. Lower = slower decay = EMA tracks the live "
            "weights more tightly. Effective per-step rate is ramped by the "
            "iteration counter so the EMA 'warms up' from init."
        ),
    )
    iteration_shift: int = Field(
        default=0,
        description=(
            "Step offset added before computing the warmup ramp. Use a "
            "positive value when resuming so the EMA doesn't reset to "
            "'early-iter' decay strength."
        ),
    )


class ParallelismConfig(BaseModel):
    """FSDP / context-parallel / classifier-free-guidance topology.

    Lands at ``model.config.parallelism.*`` on both VFM and VLM.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    data_parallel_shard_degree: int = Field(
        default=-1,
        description=(
            "FSDP shard degree. -1 = auto-fit WORLD_SIZE from torchrun. "
            "Set explicitly when you want the run to fail loudly on the "
            "wrong GPU count."
        ),
    )
    data_parallel_replicate_degree: int = Field(
        default=1,
        description=(
            "FSDP replicate degree (HSDP). >1 adds an outer replicate loop "
            "so the same shard topology runs N times in parallel; usually "
            "only needed for very large clusters."
        ),
    )
    context_parallel_shard_degree: int = Field(
        default=1,
        description=(
            "Context-parallel shard degree. >1 splits the sequence dimension "
            "across this many ranks, which lets long-context models fit in "
            "memory. Used by super-tier configs (DP=4, CP=2 → 8 GPUs)."
        ),
    )
    cfg_parallel_shard_degree: int = Field(
        default=1,
        description=(
            "Classifier-free-guidance parallel shard degree. Splits the "
            "duplicated conditional/unconditional forward across ranks. "
            "Almost always 1 for SFT."
        ),
    )


class CompileConfig(BaseModel):
    """torch.compile knobs.

    Lands at ``model.config.compile.*`` on both VFM and VLM. These two
    fields used to live on ``ParallelismConfig`` as ``use_torch_compile``
    and ``compile_dynamic``; the rename is the only behavior change.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    enabled: bool = Field(
        default=False,
        description=(
            "torch.compile the network (was ``parallelism.use_torch_compile``). "
            "Big speedup on stable shapes; conflicts with some custom CUDA "
            "kernels and deterministic modes."
        ),
    )
    compile_dynamic: bool = Field(
        default=True,
        description=(
            "When enabled=True, recompile per-shape rather than specializing "
            "for one static shape. Required for the compile_tokenizer "
            "callback's progressive warmup."
        ),
    )


class ActivationCheckpointingConfig(BaseModel):
    """Recompute activations during backward to trade FLOPs for memory.

    Lands at ``model.config.activation_checkpointing.*`` on both VFM and VLM.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    mode: str = Field(
        default="full",
        description=(
            "AC mode: 'selective' (per-op SAC; save matmuls/FMHA, recompute "
            "the rest — MoT path only), 'full' (checkpoint each whole "
            "transformer block), or 'none' (no checkpointing — fastest but "
            "highest memory)."
        ),
    )
    save_ops_regex: list[str] = Field(
        default_factory=lambda: ["fmha"],
        description=(
            "Regex patterns for ops to KEEP saved when mode='selective'. "
            "Ignored in 'full'/'none' mode. Default keeps flash/multi-head-"
            "attention outputs."
        ),
    )
    preserve_rng_state: bool = Field(
        default=True,
        description=(
            "Stash and restore CUDA RNG across recompute boundaries. Required "
            "for deterministic results vs. non-checkpointed runs; small slowdown."
        ),
    )
    determinism_check: str = Field(
        default="default",
        description=(
            "Forwarded to torch.utils.checkpoint. 'default' disables the "
            "extra determinism check; 'match' cross-checks recomputed "
            "activations against the original (debug-only, very slow)."
        ),
    )


class ModelTokenizerConfig(BaseModel):
    """Video tokenizer (VAE) settings. VFM only — VLM skips this sub-tree."""

    model_config = _PYDANTIC_MODEL_CONFIG

    vae_path: str = Field(
        default="pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth",
        description=(
            "Path to Wan2.2_VAE.pth. SFT recipes typically pass this via "
            "env interpolation: vae_path = '${oc.env:WAN_VAE_PATH}'."
        ),
    )


class BackboneConfig(BaseModel):
    """Foundation backbone settings. VLM only — VFM keeps its backbone
    wiring inline in the experiment Python (vlm_config.model_instance)
    and skips this sub-tree.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    model_name: str = Field(
        default="???",
        description=(
            "HF repo ID or local snapshot path of the VLM backbone "
            "(e.g. 'Qwen/Qwen3-VL-8B-Instruct'). Drives AutoConfig + "
            "AutoModel selection (architecture). Remapped to "
            "'model.config.policy.backbone.model_name' on VLM; skipped on "
            "VFM. Default '???' is the OmegaConf MISSING sentinel — "
            "recognized by build_hydra_overrides and skipped, so the "
            "experiment Python's default takes effect when the TOML omits "
            "[model.backbone]."
        ),
    )
    safetensors_path: str = Field(
        default="???",
        description=(
            "Optional local path to a .safetensors file (or directory) used "
            "for weight loading. When set, overrides the auto-downloaded "
            "snapshot under model_name; the architecture is still driven by "
            "model_name. Useful for pointing at a converted/finetuned "
            "checkpoint while keeping the public HF model_name for tokenizer "
            "and architecture discovery. Remapped to "
            "'model.config.policy.backbone.safetensors_path' on VLM; "
            "skipped on VFM. Default '???' = MISSING sentinel (omitted from "
            "overrides; falls back to '' from VLMConfig, which means "
            "'use the auto-downloaded model_name snapshot')."
        ),
    )


class ModelConfig(BaseModel):
    """Top-level model knobs.

    Lands at ``model.config.*`` on both VFM and VLM. After the ParallelismConfig
    split, the training-infra surface (parallelism, compile, activation_
    checkpointing, precision) lives at the same depth on both tasks; per-task
    leaf skips are handled by ``PATH_REMAPS``.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    precision: str = Field(
        default="bfloat16",
        description=(
            "Compute dtype for the network forward/backward "
            "(``MixedPrecisionPolicy.param_dtype``). Was "
            "``parallelism.precision`` before the ParallelismConfig split; "
            "lands at ``model.config.precision`` now."
        ),
    )
    max_num_tokens_after_packing: int = Field(
        default=13312,
        description=(
            "Token-packing target: max number of tokens after sequence "
            "packing. -1 disables the cap. VFM-only — VLM uses "
            "data_setting.max_tokens and policy.qwen_max_video_token_length."
        ),
    )
    joint_attn_implementation: str = Field(
        default="two_way",
        description=(
            "VFM attention layout: 'two_way' (separate U/G blocks with "
            "cross-attention), 'three_way' (adds a sparsity-aware third "
            "block — NATTEN), or 'flex' (legacy). Used when "
            "[job].task='vfm'; skipped on VLM."
        ),
    )
    attn_implementation: str = Field(
        default="cosmos",
        description=(
            "VLM HF attention impl: 'cosmos' (cosmos NATTEN/Blackwell-FMHA "
            "wrapper), 'flash_attention_2' (HF flash-attn-2), 'sdpa' "
            "(torch SDPA), or 'eager' (pure-python fallback). Used when "
            "[job].task='vlm'; skipped on VFM."
        ),
    )
    lora_enabled: bool = Field(
        default=False,
        description=(
            "Inject LoRA adapters into the generation pathway BEFORE FSDP "
            "wraps the network. Pair with optimizer.keys_to_select=['lora_'] "
            "(train only adapters) and checkpoint.keys_to_skip_loading=["
            "..., 'lora_'] (don't load missing adapter tensors). Used by "
            "SUPER-tier configs (e.g. vision_sft_super); NANO-tier leaves "
            "it off. Skipped on VLM."
        ),
    )
    lora_rank: int = Field(
        default=16,
        description=(
            "LoRA rank `r`. Adapter shape is (rank × hidden_dim) per target module. Standard values are 4, 8, 16, 32."
        ),
    )
    lora_alpha: int = Field(
        default=32,
        description=(
            "LoRA scaling factor. Effective magnitude of the adapter update "
            "is alpha/rank; rank=16 alpha=32 gives a 2× scale."
        ),
    )
    lora_target_modules: str = Field(
        default="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
        description=(
            "Comma-separated substrings of param names that get a LoRA "
            "adapter. Defaults target the four MoE-gen projection matrices."
        ),
    )
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lora_bias: Literal["none", "all", "lora_only"] = "none"
    lora_use_rslora: bool = False
    lora_modules_to_save: str = Field(
        default="",
        description="Comma-separated module-name suffixes trained and saved with LoRA adapters.",
    )
    lora_precision: Literal["float32", "float16", "bfloat16"] | None = None
    qwen3_vl_patch_embed: Literal["auto", "linear", "conv3d"] = "auto"

    ema: EMAConfig = Field(default_factory=EMAConfig)
    parallelism: ParallelismConfig = Field(default_factory=ParallelismConfig)
    compile: CompileConfig = Field(default_factory=CompileConfig)
    activation_checkpointing: ActivationCheckpointingConfig = Field(default_factory=ActivationCheckpointingConfig)
    tokenizer: ModelTokenizerConfig = Field(default_factory=ModelTokenizerConfig)
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)


# ---------------------------------------------------------------- optimizer
class OptimizerConfig(BaseModel):
    """AdamW-family optimizer parameters. Same shape on VFM and VLM (eps skipped on VLM)."""

    model_config = _PYDANTIC_MODEL_CONFIG

    betas: list[float] = Field(
        default_factory=lambda: [0.9, 0.99],
        description=(
            "Adam β1, β2 — gradient and squared-gradient EMAs. Standard pair "
            "is (0.9, 0.999); SFT recipes commonly use (0.9, 0.99) or "
            "(0.9, 0.95) for tighter tracking of recent gradients."
        ),
    )
    eps: float = Field(
        default=1.0e-8,
        description=(
            "Adam numerical stability epsilon. 1e-8 is the PyTorch default; "
            "1e-6 is sometimes used in bf16 to avoid underflow in the "
            "squared-gradient denominator. Skipped on VLM (no eps field)."
        ),
    )
    fused: bool = Field(
        default=True,
        description=(
            "Use the fused AdamW kernel. Faster on modern GPUs; slightly "
            "different numerical behavior vs. the foreach implementation."
        ),
    )
    keys_to_select: list[str] = Field(
        default_factory=list,
        description=(
            "Substring allowlist for params that the optimizer trains. "
            "Empty list = train everything. ['lora_'] = LoRA-only fine-tune "
            "(freezes everything except adapters)."
        ),
    )
    lr: float = Field(
        default=2.0e-4,
        description="Base learning rate.",
    )
    lr_multipliers: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Per-param-group LR multipliers (substring → multiplier). Used "
            "by action recipes to e.g. give 'action_modality_embed' 5× the "
            "base lr. Substrings not in the dict default to 1.0."
        ),
    )
    weight_decay: float = Field(
        default=0.0,
        description="AdamW decoupled weight decay. 0 disables.",
    )


# ---------------------------------------------------------------- scheduler
class SchedulerConfig(BaseModel):
    """LambdaLinear / LambdaCosine LR scheduler knobs.

    All four ``f_*`` values are **ratios of the optimizer's base lr** —
    effective lr at the corresponding milestone = ``lr × f_x``. Each list
    has one entry per scheduler cycle.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    cycle_lengths: list[int] = Field(
        default_factory=lambda: [20000],
        description=(
            "Length of each cycle in optimizer steps. With one entry, the "
            "scheduler completes one full warmup→peak→trough cycle over "
            "that many iterations."
        ),
    )
    f_max: list[float] = Field(
        default_factory=lambda: [1.0],
        description="Peak LR multiplier reached at the end of warmup.",
    )
    f_min: list[float] = Field(
        default_factory=lambda: [0.0],
        description=(
            "Final LR multiplier at the end of each cycle (the 'floor'). "
            "For LambdaCosine the LR decays toward lr × f_min."
        ),
    )
    f_start: list[float] = Field(
        default_factory=lambda: [1.0e-6],
        description=("Initial LR multiplier at step 0, before warmup ramps up."),
    )
    verbosity_interval: int = Field(
        default=0,
        description=(
            "How often the scheduler logs the current LR (in optimizer steps). 0 = silent. VFM only — skipped on VLM."
        ),
    )
    warm_up_steps: list[int] = Field(
        default_factory=lambda: [100],
        description=(
            "Linear warmup duration in optimizer steps. LR ramps from "
            "lr × f_start to lr × f_max linearly over this many iters "
            "before the cosine/linear decay begins."
        ),
    )


# ---------------------------------------------------------------- trainer
class CompileTokenizerCallback(BaseModel):
    """Lazy ``torch.compile`` of the VAE tokenizer once shapes stabilize.

    VFM only — skipped on VLM (no tokenizer to compile).
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    compile_after_iterations: int = Field(
        default=3,
        description=(
            "Wait this many training iterations after start before triggering "
            "the compile (lets one-shot init / dataloader settle)."
        ),
    )
    enabled: bool = Field(
        default=True,
        description="Master switch for the callback.",
    )
    warmup_resolutions: Optional[list[str]] = Field(
        default=None,
        description=(
            "Resolutions to 'prime' the compile cache with. The callback "
            "runs the tokenizer once per listed resolution so the compiled "
            "graph for each is ready before training hits it. None = use "
            "whatever resolutions the tokenizer's encode_chunk_frames knows."
        ),
    )


class GradClipCallback(BaseModel):
    """Gradient clipping callback. Present on both VFM and VLM."""

    model_config = _PYDANTIC_MODEL_CONFIG

    clip_norm: float = Field(
        default=1.0,
        description=(
            "Maximum global L2 norm of the gradient. Steps with a larger norm are rescaled so ||grad|| ≤ clip_norm."
        ),
    )
    force_finite: bool = Field(
        default=True,
        description=(
            "When True, replace NaN/Inf grads with zero before the step "
            "(treats them as no-op rather than crashing). VFM defaults to "
            "True; VLM defaults to False."
        ),
    )


class WorkflowStatusCallbackConfig(BaseModel):
    """Cosmos-compatible lifecycle and training/validation metric logging."""

    model_config = _PYDANTIC_MODEL_CONFIG

    enabled: bool = Field(default=False, description="Enable Cosmos status.json logging.")
    status_file_path: Optional[str] = Field(
        default=None,
        description=(
            "Explicit status.json path. When unset, COSMOS_JOB_ID/COSMOS_RESULTS_ROOT, "
            "legacy Cosmos API variables, then job.path_local are used."
        ),
    )
    experiment_name: str = Field(
        default="",
        description="Cosmos component name. Empty uses job.name.",
    )
    logging_interval: int = Field(
        default=1,
        ge=1,
        description="Multiplier applied to trainer.logging_iter for Cosmos training records.",
    )
    validation_heartbeat_interval: int = Field(
        default=1,
        ge=1,
        description="Write validation progress every N validation batches.",
    )


class LossSpikeRollbackCallback(BaseModel):
    """Gradient-norm spike guard. Rewinds past a spike instead of training through it."""

    model_config = _PYDANTIC_MODEL_CONFIG

    enabled: bool = Field(
        default=False,
        description=(
            "Rewind the model when the gradient norm spikes. Defaults off because the snapshot "
            "ring scales with the TRAINABLE parameter count: roughly 1.2GB for a rank-64 LoRA "
            "adapter, but hundreds of GB for full fine-tuning of an 8B model. Turn on for PEFT."
        ),
    )
    grad_norm_factor: float = Field(
        default=10.0,
        description=(
            "Trip when the gradient norm exceeds this multiple of the median of the recent window. "
            "Relative rather than absolute because the healthy norm drifts over a run."
        ),
    )
    window: int = Field(default=50, description="Number of recent gradient norms the median is taken over.")
    min_observations: int = Field(
        default=12,
        description=(
            "Steps to observe before the guard arms. Too high and an early spike passes unseen; "
            "a 30-step arming window missed a real spike at step 27."
        ),
    )
    rollback_depth: int = Field(
        default=4,
        description=(
            "Snapshots retained. Restoring the OLDEST discards the several steps before the spike "
            "as well, which is deliberate: the gradient norm leads the loss, so by the time it "
            "trips, nearby earlier steps are already contaminated."
        ),
    )
    max_consecutive: int = Field(
        default=8,
        description=(
            "Consecutive rollbacks before standing down. Once a run has genuinely diverged every "
            "norm looks like a spike, and a guard that never yields freezes training instead of "
            "rescuing it."
        ),
    )
    lr_backoff: float = Field(default=0.5, description="Learning-rate multiplier applied on each rollback.")
    lr_recovery: float = Field(default=1.02, description="Per-clean-step multiplier walking the rate back to base.")
    lr_min_scale: float = Field(default=0.1, description="Floor on the learning-rate scale, as a fraction of base.")


class TrainerCallbacksConfig(BaseModel):
    """Callbacks surfaced by the structured TOML schema. The full
    callbacks dict (norm_monitor, mfu, heart_beat, …) stays in the
    experiment Python.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    compile_tokenizer: CompileTokenizerCallback = Field(default_factory=CompileTokenizerCallback)
    grad_clip: GradClipCallback = Field(default_factory=GradClipCallback)
    loss_spike_rollback: LossSpikeRollbackCallback = Field(default_factory=LossSpikeRollbackCallback)
    workflow_status: WorkflowStatusCallbackConfig = Field(default_factory=WorkflowStatusCallbackConfig)


class TrainerConfig(BaseModel):
    """Trainer-level knobs that the TOML drives directly."""

    model_config = _PYDANTIC_MODEL_CONFIG

    distributed_parallelism: str = Field(
        default="fsdp",
        description=(
            "Distributed strategy. 'fsdp' (the only supported value today) routes through cosmos's FSDP wrapper."
        ),
    )
    grad_accum_iter: int = Field(
        default=1,
        description=(
            "Number of micro-batches accumulated before each "
            "optimizer.step(). Effective global batch = grad_accum_iter × "
            "per-rank batch × world_size."
        ),
    )
    logging_iter: int = Field(
        default=50,
        description="Console / wandb log frequency (in optimizer steps).",
    )
    max_iter: int = Field(
        default=500,
        description="Total number of optimizer steps the run will execute.",
    )
    num_epochs: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Number of complete training epochs. Requires steps_per_epoch and takes priority over max_iter. "
            "scheduler.cycle_lengths must cover the resulting optimizer-step horizon."
        ),
    )
    steps_per_epoch: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optimizer updates in one training epoch.",
    )
    max_val_iter: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum validation batches per validation pass. None consumes a finite validation loader.",
    )
    run_validation: bool = Field(
        default=False,
        description="Enable validation during training.",
    )
    validation_iter: int = Field(
        default=100,
        ge=1,
        description="Run validation every N optimizer steps.",
    )
    validation_freq_in_epoch: int = Field(
        default=0,
        ge=0,
        description="Validate every N completed epochs; 0 uses validation_iter.",
    )
    run_validation_on_start: bool = Field(
        default=False,
        description="Run one validation pass before the first training step.",
    )
    validation_seed: Optional[int] = Field(
        default=None,
        description=(
            "Reseed the Python, NumPy and torch RNGs (seed + rank) for each validation pass and restore the "
            "training RNG afterwards, so every pass scores the same samples, noise and timesteps. None keeps "
            "the RNG running through validation."
        ),
    )
    callbacks: TrainerCallbacksConfig = Field(default_factory=TrainerCallbacksConfig)


# ---------------------------------------------------------------- checkpoint
class CheckpointConfig(BaseModel):
    """Resume + save policy. Lands at ``config.checkpoint.*``."""

    model_config = _PYDANTIC_MODEL_CONFIG

    keys_to_skip_loading: list[str] = Field(
        default_factory=list,
        description=(
            "Substring blocklist applied at load time. Any tensor whose FQN "
            "contains one of these substrings is skipped (kept at fresh-"
            "init). Used to mask EMA + LoRA + action layers when "
            "warm-starting from a base checkpoint without them."
        ),
    )
    load_path: str = Field(
        default="???",
        description=(
            "Path to the checkpoint directory to load. '???' is the "
            "OmegaConf MISSING sentinel — recognized by build_hydra_overrides "
            "and skipped, so the user must provide a real path at runtime "
            "(via env interpolation or CLI extra-override)."
        ),
    )
    save_iter: int = Field(
        default=100,
        description="Save a new checkpoint every N optimizer steps.",
    )
    save_freq_in_epoch: int = Field(
        default=0,
        ge=0,
        description="Save every N completed epochs; 0 uses save_iter.",
    )
    dcp_async_mode_enabled: bool = Field(
        default=True,
        description=(
            "Stage distributed checkpoints to a background process. Set false "
            "for synchronous checkpoint completion before training continues."
        ),
    )


# ---------------------------------------------------------------- dataloader_train
class DataloaderTrainConfig(BaseModel):
    """Top-level dataloader scalars only. The dataloader's class (LazyCall)
    and full pipeline wiring (datasets, packers, …) stay in the experiment
    Python — they vary too much between VFM IterativeJointDataLoader,
    PackingDataLoader, and VLM CosmosDataLoader to model uniformly.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    max_samples_per_batch: Optional[int] = Field(
        default=None,
        description=(
            "Cap on samples per micro-batch. Remapped to "
            "'dataloader_train.batcher.max_batch_size' on the VLM CosmosDataLoader "
            "(its PoolPackingBatcher). None = no per-count cap "
            "(the packer's token budget is what limits batch size)."
        ),
    )
    max_sequence_length: Optional[int] = Field(
        default=None,
        description=(
            "Cap on tokens per packed sequence. Remapped to "
            "'dataloader_train.batcher.max_tokens' on the VLM CosmosDataLoader "
            "(its PoolPackingBatcher). None = no per-token cap."
        ),
    )
    max_caption_tokens: Optional[int] = Field(
        default=None,
        description=(
            "VFM only. Per-caption token cap before truncation — remapped to the SFT "
            "dataset's 'max_caption_tokens'. Structured-JSON captions are longer than dense "
            "prose, so the example recipes set 2048 (measured max ~1790). None = keep the "
            "recipe default. Skipped on VLM (the data packer caps via max_sequence_length)."
        ),
    )
    seed: int = Field(
        default=42,
        description=("Dataloader RNG seed. Skipped on VLM (CosmosDataLoader has no seed ctor kwarg there)."),
    )


# ---------------------------------------------------------------- top
class SFTExperimentConfig(BaseModel):
    """Top-level structured-TOML schema. Each field corresponds to a
    top-level ``[<section>]`` block in the TOML and to a sub-model above.
    """

    model_config = _PYDANTIC_MODEL_CONFIG

    job: JobConfig = Field(default_factory=JobConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    dataloader_train: DataloaderTrainConfig = Field(default_factory=DataloaderTrainConfig)
    custom: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Free-form, project-owned escape hatch. Arbitrary nested content "
            "passes through verbatim — the framework never validates inside it. "
            "Injected onto the loaded config as ``config.custom`` after Hydra "
            "resolution; specify concrete values here (no ${...} interpolation)."
        ),
    )


# ---------------------------------------------------------------------------
# End-to-end loader: TOML → validate → Hydra overrides → merged Config.
# ---------------------------------------------------------------------------
def load_experiment_from_toml(
    toml_path: str | Path,
    extra_overrides: list[str] | None = None,
) -> Any:
    """End-to-end loader for the SFT structured-TOML schema.

    The base config module is picked from ``[job].task`` in the TOML:

    - ``task = "vfm"`` → ``cosmos_framework/configs/base/config.py``
    - ``task = "vlm"`` → ``cosmos_framework/configs/base/reasoner/config.py``
    - ``task = "simulation"`` → ``cosmos_framework/configs/simulation/config.py``

    ``extra_overrides`` is appended after the TOML-derived Hydra overrides, so
    command-line entries take precedence over TOML values. Each entry must be
    Hydra dotted-path syntax (``key.path=value``); the ``--`` separator token
    is filtered out. Examples::

        ["optimizer.lr=1e-5", "trainer.max_iter=200"]
        ["model.config.parallelism.data_parallel_shard_degree=4"]

    The load then:

    1. Runs ``load_config`` — imports the base config module, runs
       ``make_config()`` (registers config groups + experiment modules), and
       lets Hydra ``compose`` resolve the ``experiment=<name>`` selector and
       apply the dotted-path overrides, followed by ``extra_overrides``.
    2. Injects the TOML's ``[custom]`` table (if any) verbatim onto
       ``config.custom`` *after* loading — kept out of ``build_hydra_overrides``
       so it lands as-is, not per-leaf-remapped. Because this happens after
       Hydra resolution, ``[custom]`` must hold concrete values; ``${...}``
       interpolation against ``custom`` is not supported.

    Returns the merged ``Config`` instance, ready for ``launch()``.
    """
    with open(toml_path, "rb") as fh:
        raw = tomllib.load(fh)

    # Validate structure against the pydantic schema (raises ValidationError on
    # unknown keys because of ``extra="forbid"``).
    cfg = SFTExperimentConfig.model_validate(raw)

    # ``build_hydra_overrides`` walks the *raw* dict, so an omitted field emits
    # no override and the base config's value wins. ``upload_reproducible_setup``
    # must instead default to False (OSS: no S3), overriding the VLM base's True.
    # Inject the pydantic-resolved value back into raw so the override is always
    # emitted — the default lives in exactly one place (JobConfig.Field).
    raw.setdefault("job", {})["upload_reproducible_setup"] = cfg.job.upload_reproducible_setup

    task = raw.get("job", {}).get("task", "vfm")
    try:
        base_config_path = TASK_TO_BASE_CONFIG[task]
    except KeyError as e:
        raise ValueError(
            f"{toml_path}: [job].task={task!r} is not supported. Valid values: {sorted(TASK_TO_BASE_CONFIG)}"
        ) from e

    overrides = build_hydra_overrides(raw)

    if extra_overrides:
        # Filter "--" separator tokens (argparse may include them) and skip empty entries.
        # Hydra requires "key=value" shape — reject anything malformed early.
        for o in extra_overrides:
            if not o or o == "--":
                continue
            if "=" not in o:
                raise ValueError(f"extra override {o!r} must be Hydra dotted-path syntax (e.g. 'optimizer.lr=1e-5').")
            overrides.append(o)

    # Import lazily so this module stays cheap to import in non-training contexts.
    from cosmos_framework.configs.base.config import load_config

    if task == "simulation":
        # Match train_experiment's public VAE/reasoner asset resolution.
        # Registration is lazy: this does not download model weights.
        from cosmos_framework.inference.common.checkpoints import register_checkpoints

        register_checkpoints()

    config = load_config(base_config_path, overrides)

    # Inject [custom] verbatim after Hydra resolution. Kept off the base config
    # schema so the framework-owned hydra configs stay untouched; lands as a
    # plain dict reachable via config.custom.
    config.custom = raw.get("custom", {})
    return config
