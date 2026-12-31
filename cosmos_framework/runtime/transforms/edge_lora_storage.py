# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Single-rank Edge Generation LoRA: keep only verified frozen matrices in BF16.

With ``scripts.train_experiment`` on one rank, set ``+model.edge_lora_frozen_bf16=true``,
``optimizer=adamw`` and ``optimizer.keys_to_select=[lora_]``. Explicitly
override FusedAdam recipes: this mode requires PyTorch AdamW without AMSGrad.
Use only a trusted local DCP that is not concurrently modified: metadata is
deserialized, not authenticated. Both warm start and same-job resume require
the pinned Cosmos3-Edge matrices identified below.
Preflight reads each selected tensor once on CPU before FSDP materializes
parameters (about 6.3 GiB on startup and 7.35 GiB on rank-16 resume).
The checkpointer still owns source selection and the actual load.
For a local dense weights export, add ``EdgeLoraFP32Export(output_dir=...)``
to the trainer callbacks. The Reasoner HF callback does not export MoT.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, TensorStorageMetadata
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.checkpoint.dcp import CheckpointLoadSource, DistributedCheckpointer
from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase
    from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig


# https://huggingface.co/nvidia/Cosmos3-Edge/tree/2a00e87e9976dc3ed5533dd18caf4cdbc3a1bcb2/transformer (*.safetensors)
# After Diffusers key mapping, hash sorted network names, shapes and raw BF16 bytes
# (see _verify_matrices). Neither a tokenizer revision nor a DCP directory name proves this.
_EDGE_SHA256 = "bba6ba0b5c339f4fb77013c14e4e07e5c90f8ed7c7642fac40e6bec7c441fbd2"
_LAYERS = range(28)
_ATTENTION = {f"language_model.model.layers.{i}.self_attn.{p}_proj_moe_gen" for i in _LAYERS for p in "qkvo"}
_ADAPTERS = {f"{path}.lora_{side}.weight" for path in _ATTENTION for side in "AB"}
_MATRICES = {
    f"language_model.model.layers.{i}.{path}.weight"
    for i in _LAYERS
    for suffix in ("", "_moe_gen")
    for path in (
        *(f"self_attn.{p}_proj{suffix}" for p in "qkvo"),
        f"mlp{suffix}.up_proj",
        f"mlp{suffix}.down_proj",
    )
}


def _read_metadata(reader: FileSystemReader) -> Metadata:
    metadata = reader.read_metadata()
    if not metadata.storage_meta or not metadata.storage_meta.save_id:
        raise ValueError(f"Edge LoRA requires a versioned filesystem DCP with save_id: {reader.path}")
    if not isinstance(metadata.storage_data, dict):
        raise ValueError(f"Missing Edge DCP storage_data mapping: {reader.path}")
    return metadata


def _read_record(reader: FileSystemReader, metadata: Metadata, index: MetadataIndex) -> object:
    info = metadata.storage_data.get(index)
    if (
        info is None
        or getattr(info, "transform_descriptors", None)
        or Path(info.relative_path).name != info.relative_path
        or not info.relative_path.endswith(".distcp")
    ):
        raise ValueError(f"Expected plain local Edge DCP shard for {index.fqn}")
    # DCP's regular reader copy_ casts to the destination dtype. Check the serialized
    # tensor itself, not just the metadata or the already cast destination.
    with (Path(reader.path) / info.relative_path).open("rb") as stream:
        record = reader._slice_file(stream, info)
        return torch.load(record, map_location="cpu", weights_only=True)  # [*shape] or scalar option


def _read_tensor(
    reader: FileSystemReader, metadata: Metadata, key: str, shape: torch.Size, dtype: torch.dtype
) -> torch.Tensor:  # [*shape]
    entry = metadata.state_dict_metadata.get(key)
    if (
        not isinstance(entry, TensorStorageMetadata)
        or entry.size != shape
        or entry.properties.dtype != dtype
        or len(entry.chunks) != 1
        or entry.chunks[0].sizes != shape
        or tuple(entry.chunks[0].offsets) != (0,) * len(shape)
    ):
        raise ValueError(f"Missing or incompatible Edge DCP tensor {key}, expected {dtype} {shape}")
    value = _read_record(reader, metadata, MetadataIndex(key, entry.chunks[0].offsets))  # [*shape]
    if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.shape != shape:
        raise ValueError(f"Expected native {dtype} Edge payload of shape {shape} for {key}")
    return value


def _verify_matrices(directory: Path, params: dict[str, nn.Parameter], warm_start: bool) -> None:
    reader = FileSystemReader(directory)
    metadata = _read_metadata(reader)
    digest = hashlib.sha256()
    for name in sorted(params):
        key = "net." + name
        if warm_start and name in _ADAPTERS:
            if key in metadata.state_dict_metadata:
                raise ValueError(f"Expected an adapter-free Edge base, found {key}")
            continue
        expected = torch.bfloat16 if warm_start or name in _MATRICES else torch.float32
        value = _read_tensor(reader, metadata, key, params[name].shape, expected)  # [*parameter_shape]
        if name in _MATRICES:
            digest.update(f"{name}:{tuple(value.shape)}:".encode())
            digest.update(value.contiguous().view(torch.uint8).numpy())  # [O,2I]
        del value
    if digest.hexdigest() != _EDGE_SHA256:
        raise ValueError("Frozen matrices do not match the pinned Cosmos3-Edge revision")

    if not warm_start:
        # Even a non-strict resume must not silently initialize missing Adam moments.
        reader = FileSystemReader(directory.parent / "optim")
        optim = _read_metadata(reader)
        # Restoring a saved param group can override the live optimizer's options.
        for key in optim.state_dict_metadata:
            if key.endswith(".max_exp_avg_sq") or (
                key.endswith(".amsgrad") and _read_record(reader, optim, MetadataIndex(key)) is not False
            ):
                raise ValueError(f"Edge LoRA does not support AMSGrad checkpoints: {key}")
        for name in _ADAPTERS:
            for field in ("step", "exp_avg", "exp_avg_sq"):
                key = f"state.net.{name}.{field}"
                shape = torch.Size([]) if field == "step" else params[name].shape
                _read_tensor(reader, optim, key, shape, torch.float32)  # [] or [O,R]/[R,I]


class EdgeLoraStorage:
    """One model construction and its corresponding trainer restore."""

    def __init__(self, checkpointer: DistributedCheckpointer, optimizer: Any) -> None:
        if (
            type(checkpointer) is not DistributedCheckpointer
            or not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() != 1
        ):
            raise ValueError("Frozen Edge LoRA storage requires single-rank DistributedCheckpointer training")
        if str(getattr(optimizer, "optimizer_type", "")).lower() != "adamw" or getattr(
            optimizer, "keys_to_select", None
        ) != ["lora_"]:
            raise ValueError("Expected PyTorch AdamW: set optimizer=adamw and optimizer.keys_to_select=[lora_]")
        if getattr(optimizer, "amsgrad", False):
            raise ValueError("Edge LoRA does not support AMSGrad")
        keys, source = checkpointer.keys_to_resume_during_load()
        if source is None or source.uses_object_store or "model" not in keys:
            raise ValueError("Frozen Edge LoRA storage requires a local model DCP")
        self.source = source
        self.keys = keys
        self.directory = Path(source.path) / "model"
        self._validate_route(checkpointer)
        self.version = self._version()

    def _version(self) -> dict[Path, tuple[int, int, int, int]]:
        versions = {}
        for component in self.keys & {"model", "optim"}:
            directory = Path(self.source.path) / component
            for path in (directory / ".metadata", *directory.glob("*.distcp")):
                stat = path.stat()
                versions[path] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
        return versions

    def _validate_route(self, checkpointer: DistributedCheckpointer) -> None:
        cfg = checkpointer.config_checkpoint
        if not self.source.warm_start and "optim" not in self.keys:
            raise ValueError("Expected Edge LoRA optimizer state on resume")
        if self.source.warm_start and (
            self.keys != {"model"}
            or cfg.load_ema_to_reg
            or cfg.kv_init is not None
            or set(cfg.keys_to_skip_loading) - {"net_ema.", "lora_"}
            or (cfg.strict_resume and "lora_" not in cfg.keys_to_skip_loading)
        ):
            raise ValueError("Expected a direct Edge model warm start skipping only LoRA and EMA")

    def prepare(self, net: nn.Module, config: MoTPipelineConfig, policy: MixedPrecisionPolicy | None) -> None:
        if (
            not config.lora_enabled
            or not config.vision_gen
            or config.action_gen
            or config.sound_gen
            or config.ema.enabled
            or config.compile.enabled
            or config.parallelism.enable_inference_mode
            or config.parallelism.fsdp_cpu_offload
            or config.parallelism.fsdp_cpu_offload_blocks
            or config.quantization.method
            or config.quantization.modelopt_fp8_checkpoint_path
            or config.vlm_config.pretrained_weights.enabled
            or config.exclude_reasoner_weights_from_checkpoint
            or policy is None
            or policy.param_dtype != torch.bfloat16
            or policy.reduce_dtype != torch.bfloat16
            or policy.cast_forward_inputs
        ):
            raise ValueError(
                "Expected unquantized Edge vision LoRA with BF16 FSDP compute, no EMA, compile or reseeding"
            )
        params = dict(net.named_parameters(remove_duplicate=False))
        if any(not p.is_meta or p.dtype != torch.float32 for p in params.values()):
            raise ValueError("Expected FP32 meta parameters before sharding")
        if {n for n, p in params.items() if p.requires_grad} != _ADAPTERS:
            raise ValueError("Expected only generation attention LoRA A/B to be trainable")
        if not _MATRICES <= params.keys() or any(params[n].ndim != 2 for n in _MATRICES):
            raise ValueError("Missing Edge attention or MLP matrix")
        tensors = [*params.values(), *(b for _, b in net.named_buffers(remove_duplicate=False))]
        if len({t.untyped_storage() for t in tensors}) != len(tensors):
            raise ValueError("Shared parameter or buffer storage is unsupported")
        layers: list[LoraInjectedLinear] = []
        for name in _ATTENTION:
            layer = net.get_submodule(name)
            if not isinstance(layer, LoraInjectedLinear):
                raise ValueError("Expected generation attention LoRA projections")
            layers.append(layer)

        _verify_matrices(self.directory, params, self.source.warm_start)
        self.check_version()
        # Stage all casts first. No validation or allocation after the first mutation.
        converted = {n: params[n].detach().bfloat16() for n in _MATRICES}  # [O,I] per matrix
        for name, value in converted.items():
            params[name].data = value  # [O,I]
        for layer in layers:
            layer.allow_inplace_merge = False

    def check_version(self) -> None:
        if self._version() != self.version:
            raise ValueError("Edge DCP changed during startup")

    def validate_load(
        self,
        checkpointer: DistributedCheckpointer,
        source: CheckpointLoadSource | None,
        keys: set[str],
        model: nn.Module,
        optimizer: Any,
    ) -> None:
        # Auto-resume can supersede load_path or fall back to an earlier complete
        # checkpoint. Fail before loading if selection changed since model construction.
        if type(checkpointer) is not DistributedCheckpointer or source != self.source or keys != self.keys:
            raise ValueError("Edge DCP source changed after preflight")
        self._validate_route(checkpointer)
        self.check_version()
        optimizers = getattr(optimizer, "optimizers", None)
        if (
            not isinstance(optimizers, list)
            or not optimizers
            or not all(isinstance(opt, torch.optim.AdamW) for opt in optimizers)
        ):
            raise ValueError("Edge LoRA restore requires the trainer's AdamW optimizer container")
        if any(group.get("amsgrad", False) for opt in optimizers for group in opt.param_groups):
            raise ValueError("Edge LoRA does not support AMSGrad")
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        selected = [id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]]
        if (
            len(selected) != len(_ADAPTERS)
            or set(selected) != trainable
            or any(p.requires_grad and p.dtype != torch.float32 for p in model.parameters())
        ):
            raise ValueError("Edge LoRA optimizer must update exactly the FP32 adapters")


class EdgeLoraFP32Export(Callback):
    """Write merged flat ``model.net.*`` Safetensors once at training end.

    Add ``+trainer.callbacks.edge_export._target_=cosmos_framework.runtime.transforms.edge_lora_storage.EdgeLoraFP32Export``
    and ``+trainer.callbacks.edge_export.output_dir=/new/local/path``. Weights
    only, not an inference bundle or a resumable checkpoint. Use a fresh
    absolute path on a trusted local filesystem with room for about 12.6 GiB
    of FP32 weights. Reserve it for one writer throughout training and export;
    the final existence check and directory rename are not an atomic lock.
    """

    def __init__(self, output_dir: str) -> None:
        super().__init__()
        self.output_dir: Path = Path(output_dir)
        if not self.output_dir.is_absolute() or ".." in self.output_dir.parts:
            raise ValueError("Expected an absolute local Edge export path")

    def _validate_export(self, model: PipelineBase) -> nn.Module:
        from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

        if type(model) is not MoTPipeline or not isinstance(
            getattr(model, "checkpoint_load_guard", None), EdgeLoraStorage
        ):
            raise ValueError("EdgeLoraFP32Export requires +model.edge_lora_frozen_bf16=true")
        if self.output_dir.exists() or self.output_dir.is_symlink():
            raise FileExistsError(self.output_dir)
        return model.net

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        self._validate_export(model)
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        # Exercise staging permissions before the first step, without reserving the destination.
        with TemporaryDirectory(dir=self.output_dir.parent):
            pass

    @torch.no_grad()
    def on_train_end(self, model: PipelineBase, iteration: int = 0) -> None:
        from cosmos_framework.checkpoint.formats.checkpoint_readers import (
            stream_safetensors_checkpoint,
        )
        from cosmos_framework.checkpoint.formats.safetensors_writer import TensorSource

        net = self._validate_export(model)
        # state_dict removes activation checkpoint wrappers. At world size one
        # every local shard is complete; avoid gathering a full dense host copy.
        state = net.state_dict()
        if {key for key in state if ".lora_" in key} != _ADAPTERS or not _MATRICES <= state.keys():
            raise ValueError("Expected all Edge base and LoRA weights")

        def cpu(name: str) -> torch.Tensor:  # [*parameter_shape]
            tensor = state[name]  # [*parameter_shape]
            if isinstance(tensor, DTensor):
                tensor = tensor.to_local()  # [*parameter_shape]
            return tensor.cpu()  # [*parameter_shape]

        def load(name: str) -> torch.Tensor:  # [*parameter_shape]
            base = cpu(name)  # [*parameter_shape]
            path = name.removesuffix(".weight")
            if path not in _ATTENTION:
                return base.float()  # [*parameter_shape]
            layer = net.get_submodule(path)
            if not isinstance(layer, LoraInjectedLinear):
                raise ValueError(f"Missing Edge LoRA projection: {path}")
            return layer.merged_weight(
                base, cpu(path + ".lora_A.weight"), cpu(path + ".lora_B.weight"), dtype=torch.float32
            )  # [O,I]

        sources = {
            "model.net." + name: TensorSource(
                name,
                torch.empty(t.shape, device="meta", dtype=torch.float32),
                load,  # [*parameter_shape]
            )
            for name, t in state.items()
            if name not in _ADAPTERS
        }
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.output_dir.parent) as staging:
            stream_safetensors_checkpoint(
                sources,
                output_dir=Path(staging),
                filename_pattern="model{suffix}.safetensors",
                index_filename="model.safetensors.index.json",
                max_shard_size=4 * 1024**3,
                prepare_fragment=lambda _, fragment: fragment.tensor,
            )
            self._validate_export(model)
            Path(staging).rename(self.output_dir)
