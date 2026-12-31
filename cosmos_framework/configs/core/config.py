# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Shared configuration values and attrs freezing; no trainer construction."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, TypeVar, Union

import attrs

from cosmos_framework.runtime.logging.color import Color

T = TypeVar("T")


def _is_attrs_instance(obj: object) -> bool:
    """
    Helper function to check if an object is an instance of an attrs-defined class.

    Args:
        obj: The object to check.

    Returns:
        bool: True if the object is an instance of an attrs-defined class, False otherwise.
    """
    return hasattr(obj, "__attrs_attrs__")


def make_freezable(cls: T) -> T:
    """
    A decorator that adds the capability to freeze instances of an attrs-defined class.

    NOTE: This requires the wrapped attrs to be defined with attrs.define(slots=False) because we need
    to hack on a "_is_frozen" attribute.

    This decorator enhances an attrs-defined class with the ability to be "frozen" at runtime.
    Once an instance is frozen, its attributes cannot be changed. It also recursively freezes
    any attrs-defined objects that are attributes of the class.

    Usage:
        @make_freezable
        @attrs.define(slots=False)
        class MyClass:
            attribute1: int
            attribute2: str

        obj = MyClass(1, 'a')
        obj.freeze()  # Freeze the instance
        obj.attribute1 = 2  # Raises AttributeError

    Args:
        cls: The class to be decorated.

    Returns:
        The decorated class with added freezing capability.
    """

    if not hasattr(cls, "__dict__"):
        raise TypeError(
            "make_freezable cannot be used with classes that do not define __dict__. Make sure that the wrapped "
            "class was defined with `@attrs.define(slots=False)`"
        )

    original_setattr = cls.__setattr__

    def setattr_override(self, key, value) -> None:  # noqa: ANN001
        """
        Override __setattr__ to allow modifications during initialization
        and prevent modifications once the instance is frozen.
        """
        if hasattr(self, "_is_frozen") and self._is_frozen and key != "_is_frozen":
            raise AttributeError("Cannot modify frozen instance")
        original_setattr(self, key, value)  # type: ignore

    cls.__setattr__ = setattr_override  # type: ignore

    def freeze(self: object) -> None:
        """
        Freeze the instance and all its attrs-defined attributes.
        """
        for _, value in attrs.asdict(self, recurse=False).items():
            if _is_attrs_instance(value) and hasattr(value, "freeze"):
                value.freeze()
        self._is_frozen = True  # type: ignore

    cls.freeze = freeze  # type: ignore

    return cls


def _pretty_print_attrs_instance(obj: object, indent: int = 0, use_color: bool = False) -> str:
    """
    Recursively pretty prints attrs objects with color.
    """

    assert attrs.has(obj.__class__)

    lines: list[str] = []
    for attribute in attrs.fields(obj.__class__):
        value = getattr(obj, attribute.name)
        if attrs.has(value.__class__):
            if use_color:
                lines.append("   " * indent + Color.cyan("* ") + Color.green(attribute.name) + ":")
            else:
                lines.append("   " * indent + "* " + attribute.name + ":")
            lines.append(_pretty_print_attrs_instance(value, indent + 1, use_color))
        else:
            if use_color:
                lines.append(
                    "   " * indent + Color.cyan("* ") + Color.green(attribute.name) + ": " + Color.yellow(value)
                )
            else:
                lines.append("   " * indent + "* " + attribute.name + ": " + str(value))
    return "\n".join(lines)


def pretty_print_overrides(overrides: Optional[list[str]] = None, use_color: bool = False) -> str:
    """
    Pretty prints overrides.
    """

    lines: list[str] = []
    lines.append(Color.cyan("* ") + Color.green("overrides") + ": ")
    for override in overrides:
        if override == "--":
            continue
        if override.startswith("~"):
            attribute_name = override[1:]
            attribute_value = None
        else:
            attribute_name, attribute_value = override.split("=")
        if use_color:
            lines.append("   " + Color.cyan("* ") + Color.green(attribute_name) + ": " + Color.yellow(attribute_value))
        else:
            lines.append("   " + "* " + attribute_name + ": " + str(attribute_value))

    return "\n".join(lines)


@make_freezable
@attrs.define(slots=False)  # slots=False is required for make_freezable. See the make_freezable notes for more info.
class ObjectStoreConfig:
    # Whether the file I/O is from object store instead of local disk.
    enabled: bool = False
    # Path to the object store credentials file.
    credentials: str = ""
    # Object store bucket to read from / write to the objects.
    bucket: str = ""


@make_freezable
@attrs.define(slots=False)
class HFExportConfig:
    # Whether to enable HuggingFace safetensors export after each DCP checkpoint.
    enabled: bool = False
    # HuggingFace Hub repo ID to push exported weights to (e.g. "your-org/your-model").
    # None means local/S3 only.
    hf_repo_id: Optional[str] = None
    # Object store for uploading exports. If not enabled, upload is skipped.
    # To reuse the DCP checkpoint bucket, copy checkpoint.save_to_object_store here.
    upload_to_object_store: ObjectStoreConfig = attrs.field(factory=ObjectStoreConfig)
    # Export every N DCP checkpoints. Must be >= 1 and ideally a multiple of checkpoint.save_iter.
    export_every_n: int = attrs.field(default=1, validator=attrs.validators.ge(1))


@make_freezable
@attrs.define(slots=False)
class JobConfig:
    # Project name used for output, checkpoint, and resume paths.
    project: str = ""
    # Experiment name.
    group: str = ""
    # Run/job name.
    name: str = ""
    # W&B mode, can be "online", or "disabled".
    wandb_mode: str = "disabled"
    # Cluster configuration (optional, for cluster-specific settings).
    cluster: Optional[Any] = None

    @property
    def path(self) -> str:
        return f"{self.project}/{self.group}/{self.name}"

    @property
    def path_local(self) -> str:
        local_root = os.environ.get("IMAGINAIRE_OUTPUT_ROOT", "/tmp/cosmos-framework-output")
        return f"{local_root}/{self.path}"


@make_freezable
@attrs.define(slots=False)
class EMAConfig:
    # Enable tracking a set of exponential moving average (EMA) weights.
    enabled: bool = False
    # EMA decay rate.
    beta: float = 0.9999
    # Enable removing "_orig_mod-" from buffer names that is added by torch.compile
    torch_compile_buffer_renaming: bool = False


@make_freezable
@attrs.define(slots=False)
class PowerEMAConfig:
    # Enable tracking a set of exponential moving average (EMA) weights.
    enabled: bool = False
    # EDM2 paper EMA decay rate.
    s: float = 0.1
    # Enable removing "_orig_mod-" from buffer names that is added by torch.compile
    torch_compile_buffer_renaming: bool = False


@make_freezable
@attrs.define(slots=False)
class DDPConfig:
    # Traverse the computation graph to find parameters that don't receive gradients.
    find_unused_parameters: bool = False
    # Set to True if the computation graph does not change during the whole training loop.
    static_graph: bool = True
    # Set to True if we want to synchronize buffers. Set to False if the sync is going to be handled elsewhere.
    broadcast_buffers: bool = True


@make_freezable
@attrs.define(slots=False)
class CuDNNConfig:
    # Set to True for better reproducibility of the results (only using deterministic cudnn functions).
    deterministic: bool = False
    # If set to True, cudnn will benchmark several algorithms and pick the fastest one.
    benchmark: bool = True


@make_freezable
@attrs.define(slots=False)
class JITConfig:
    # Enable exporting a JIT compiled model.
    enabled: bool = False
    # Input tensor shape, for example input.
    input_shape: Union[list[int], None] = None
    # Device to compile onto.
    device: str = "cuda"
    # # Data type to compile onto.
    dtype: str = "bfloat16"
    # Strict mode for PyTorch JIT.
    strict: bool = True


@make_freezable
@attrs.define(slots=False)
class CheckpointConfig:
    # Optional generator K/V warm-start policy. None preserves legacy shape-driven loading.
    # source_attention: auto/gqa/mha; base_init: preserve/replicate/pool_replicate;
    # delta_init: None/orthogonal_residual (must agree with the target model).
    # pooled_num_kv_heads: required only for factor-free MHA sources.
    kv_init: dict[str, Any] | None = None

    # possible checkpoint class
    type: Optional[Dict] = None

    # for dcp, whether to use async mode
    dcp_async_mode_enabled: bool = False

    # Opt in to bounded GPU -> CPU -> local SSD staging instead of a full pinned snapshot.
    # Must be a disk-backed, node-local directory; requires dcp_async_mode_enabled=True.
    dcp_staging_dir: str | None = None
    dcp_staging_chunk_bytes: int = 64 * 1024 * 1024

    # For dcp load, whether to deduplicate redundant storage reads of replicated state and
    # broadcast the data over the (NCCL) device mesh instead. Two replication patterns waste
    # reads at large world sizes: (1) fully-replicated entries (e.g. optimizer scalar `step`
    # tensors) are saved on global rank 0 yet read by *every* rank — a single-object S3 hotspot;
    # (2) sharded DTensors are byte-identical across their mesh's replicate dims (e.g. HSDP's
    # `dp_replicate`), so each shard file is read by `dp_replicate` ranks. When enabled, each leaf
    # is read by exactly one rank — global rank 0 for fully-replicated non-DTensor leaves, and
    # local rank 0 along the DTensor's own replicate mesh dims otherwise — then broadcast to the
    # rest, cutting reads from O(world_size) to O(dp_shard).
    dcp_load_dedup: bool = False

    # Configs for saving the checkpoints to object store.
    save_to_object_store: ObjectStoreConfig = attrs.field(factory=ObjectStoreConfig)

    # Save the checkpoint every N iterations.
    save_iter: int = 999999999
    # Save every N completed epochs when trainer.steps_per_epoch is configured.
    # A positive value takes priority over save_iter.
    save_freq_in_epoch: int = 0
    # Save a checkpoint when training ends (unless the last step already saved one). Set False for runs whose
    # end state is not needed, e.g. learning-rate-0 sampling jobs whose weights equal the checkpoint they loaded.
    save_on_train_end: bool = True

    # Load state_dict to the models in strict mode. If True, `allow_partial_load` in dcp
    # planner will be set to False. DCP will raise an error if there are missing keys.
    # If False, `allow_partial_load` in dcp planner will be set to True. DCP will not
    # raise an error if there are missing keys.
    strict_resume: bool = True

    # Configs for loading the checkpoints from object store.
    load_from_object_store: ObjectStoreConfig = attrs.field(factory=ObjectStoreConfig)

    # Path of model weights to resume the checkpoint from.
    load_path: str = ""

    # The following flags (load_training_state, only_load_scheduler_state, keys_to_skip_loading,
    # keys_not_to_resume) only take effect when checkpoints are loaded from `load_path`.
    # If loading happens from the previous checkpoint of the same model, these flags are ignored.

    # Whether to load the training states (optimizer/scheduler/grad-scaler) from the checkpoint path.
    load_training_state: bool = False

    # Whether to load the scheduler state only from the checkpoint path. If
    # load_training_state is True, this will be ignored.
    only_load_scheduler_state: bool = False

    # When loading checkpoints from `load_path`, this list serves as a filter
    # to bypass the loading for specific model parameters. A key is considered
    # a match—and thus its loading is skipped—if it contains any element of this
    # list as a substring. This mechanism allows for broad suppression of entire
    # modules or parameter groups without requiring the specification of fully
    # qualified names (FQNs). Skipping loading of keys is useful when the new model
    # has a different component architecture, e.g. different RoPE embeddings than
    # the current model.
    keys_to_skip_loading: list[str] = []

    # Substrings selecting the model state this job writes to its checkpoints (a key is saved when it
    # contains any of them); empty saves the whole model. Meant for adapter training over a frozen base,
    # e.g. ["lora_", "expert_bias"]: the checkpoint then holds only the adapters (and any other state
    # training changes), not a copy of the frozen base. On same-job resume the model is first warm-started
    # from the locked base checkpoint recorded in the completion marker (with `keys_to_skip_loading` and
    # `load_ema_to_reg`), then the selected keys, optimizer, scheduler and trainer state are restored from
    # the job's own checkpoint. Requires a DCP `load_path`. The first save refuses a filter that leaves out
    # a trainable parameter; persistent buffers that training updates (e.g. `expert_bias`, or `router_bias`
    # with EMA input centering) are not checked and must be listed, or they return to the base values on resume.
    model_save_key_filter: list[str] = attrs.field(factory=list, kw_only=True)

    # Configs for JIT compiling EMA model.
    jit: JITConfig = attrs.field(factory=JITConfig)

    # Print detailed information during checkpoint saving/loading.
    verbose: bool = True

    # Checkpoint components not to resume when warm-starting from `load_path`.
    # Choices: ["model", "optim", "scheduler", "trainer", "dataloader"]
    keys_not_to_resume: list[str] = []

    # Whether to use the local filesystem for broadcasting checkpoint data (used for Tensor Parallel Checkpointer).
    broadcast_via_filesystem: bool = False
    # On a warm start from `load_path`, initialize the regular weights (net.*) from the checkpoint's EMA
    # weights (net_ema.*). Requires load_training_state=False. With model.config.ema.enabled=True the EMA
    # module (fp32) is loaded too and its values copied into net.*; with ema.enabled=False (sample-only or
    # evaluation reads) the EMA weights are read straight into net.* and no fp32 EMA copy is built. The
    # regular weights are the same in both cases: the EMA values cast to the regular parameter dtype.
    load_ema_to_reg: bool = False

    # Enable GCS patch in boto3 for loading/saving checkpoints from/to GCS
    enable_gcs_patch_in_boto3: bool = False

    # Config for exporting HuggingFace-compatible safetensors after each DCP checkpoint.
    hf_export: HFExportConfig = attrs.field(factory=HFExportConfig)


@make_freezable
@attrs.define(slots=False)
class NVTXConfig:
    """Config for NVTX ranges used in the main training loop.

    See tutorials/nanogpt for more details on how to integrate profiling into your model."""

    # Enable the NVTX ranges.
    enabled: bool = False
    # Synchronize everything in each NVTX range.
    cuda_synchronize: bool = False


@make_freezable
@attrs.define(slots=False)
class StragglerDetectionConfig:
    """Config for Straggler detection tool: https://invalid_url"""

    # Enable the Straggler Detection.
    enabled: bool = False
    # How frequently should the Straggler reports be generated.
    report_freq: int = 100
    # How frequently iterations should be profiled
    profile_freq: int = 1
    # What is the maximum relative difference between GPUs after they are considered stragglers
    max_diff: float = 2.0
    # Should the error be raised when straggler is detected
    raise_error: bool = True
    # Analyze kernels in the forward pass.
    analyze_forward: bool = True
    # Analyze kernels in the backward pass.
    analyze_backward: bool = True
    # Analyze kernels in the optimizer.
    analyze_optimizer: bool = True
    # Analyze dataloading time.
    analyze_dataloading: bool = True
    # Whether to save logs to S3
    save_s3: bool = False


@make_freezable
@attrs.define(slots=False)
class TorchProfilerConfig:
    # Torch profiler: set this True to dump chrome traces.
    enabled: bool = False
    profile_freq: int = 100
    # Number of warmup iterations before the active profile iterations.
    profile_warmup: int = 3
    # Number of consecutive active iterations to capture in one trace.
    profile_active: int = 1
    # Target ranks for exporting torch traces.
    # Each entry must be >=0 and < world_size.
    target_ranks: list[int] = attrs.field(factory=lambda: list(range(8)))
    # The options below apply only to the torch profiler.
    # Set `record_shape` and `profile_memory` to False to reduce profile size.
    record_shape: bool = False
    profile_memory: bool = False
    with_stack: bool = False
    with_modules: bool = False


@make_freezable
@attrs.define(slots=False)
class NsysProfilerConfig:
    # Nsight Systems: set this True AND launch under `nsys profile --capture-range=cudaProfilerApi`.
    enabled: bool = False
    # First training step to capture (one-based); capture happens once, without a separate warmup.
    start_step: int = 97
    # Number of consecutive steps to capture. With the defaults, steps 97-100 are captured.
    num_steps: int = 4
    # Each entry must be >=0 and < world_size.
    target_ranks: list[int] = attrs.field(factory=lambda: list(range(8)))


@make_freezable
@attrs.define(slots=False)
class CpuMemoryProfilerConfig:
    # CPU RAM: sample the selected ranks and their recursive child processes throughout training.
    enabled: bool = False
    # Seconds between CPU RSS/PSS/USS samples; independent of the torch/CUDA profile frequency.
    sample_interval: float = 5.0
    # Each entry must be >=0 and < world_size.
    target_ranks: list[int] = attrs.field(factory=lambda: list(range(8)))


@make_freezable
@attrs.define(slots=False)
class GpuMemoryProfilerConfig:
    # CUDA memory snapshot: set this True to dump allocator snapshots.
    enabled: bool = False
    profile_freq: int = 100
    # Target ranks for exporting snapshots; each entry must be >=0 and < world_size.
    target_ranks: list[int] = attrs.field(factory=lambda: list(range(8)))


@make_freezable
@attrs.define(slots=False)
class GpuAllocatorProfilerConfig:
    # CUDA allocator JSONL stats: sample every training step on all ranks, independent of other profilers.
    enabled: bool = False
    # Number of training steps between buffered allocator-stat log flushes.
    flush_interval: int = 10


@make_freezable
@attrs.define(slots=False)
class Profiling:
    torch: TorchProfilerConfig = attrs.field(factory=TorchProfilerConfig)
    nsys: NsysProfilerConfig = attrs.field(factory=NsysProfilerConfig)
    cpu_memory: CpuMemoryProfilerConfig = attrs.field(factory=CpuMemoryProfilerConfig)
    gpu_memory: GpuMemoryProfilerConfig = attrs.field(factory=GpuMemoryProfilerConfig)
    gpu_allocator: GpuAllocatorProfilerConfig = attrs.field(factory=GpuAllocatorProfilerConfig)


@make_freezable
@attrs.define(slots=False)
class CompileConfig:
    """
    torch.compile config options passed to set_torch_compile_options function.
    """

    recompile_limit: int = 8
    use_duck_shape: bool = True
    # Inductor fuses a backward's row and column reductions (e.g. an RMSNorm's input and weight gradients)
    # unconditionally, instead of guarding on the token count to skip small inputs. Those guards recompile a
    # dynamic-shape graph each time the token count crosses a size threshold.
    mix_order_reduction_non_strict_mode: bool = False
