# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read published Cosmos MoT component metadata and load canonical VFM weights.

This module reads JSON as data. It never restores the legacy model/Trainer
configuration graph, registers recipes, or imports the original OmniMoTModel.
The strict reader loads a supplied canonical network; construction, codecs and
sampling remain outside this checkpoint format adapter.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

# The public-checkpoint name mapping is transferred unchanged from
# packages/cosmos3/cosmos3/model.py at ebca305ffae6, plus the multiview rows of
# main 09e71fb667f (lidar_proj_* -> lidar2llm/llm2lidar, rig_view_embed.; RF-032-MV
# MV1), plus the radar rows (radar_proj_* -> radar2llm/llm2radar) that the radar
# snapshot export (tools/export/hf_snapshot.py --radar-tokenizer-checkpoint) publishes.
# Keep the original loader unchanged: training and existing package inference
# continue using it.
_DIFFUSERS_ROOT_INDEX = "model.safetensors.index.json"
_DIFFUSERS_MODEL_INDEX = "model_index.json"
_MODELOPT_CALIBRATION_SUFFIXES = (
    ".input_quantizer._amax",
    ".weight_quantizer._amax",
    ".weight_quantizer._scale",
)
_DIFFUSERS_DROP_WEIGHT_PATH_RES: tuple[re.Pattern[str], ...] = (re.compile(r"^(?!transformer/|vision_encoder/)"),)
_DIFFUSERS_DROP_KEY_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:feature_extractor|image_processor|scheduler|sound_tokenizer|text_encoder|tokenizer|vae)\."),
)
_DIFFUSERS_KEY_MAPPING_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^transformer\."), ""),
    (re.compile(r"^vision_encoder\."), ""),
    (re.compile(r"^model\.net\."), ""),
    (re.compile(r"^action_proj_in\."), "action2llm."),
    (re.compile(r"^action_proj_out\."), "llm2action."),
    (re.compile(r"^audio_proj_in\."), "sound2llm."),
    (re.compile(r"^audio_proj_out\."), "llm2sound."),
    (re.compile(r"^audio_modality_embed$"), "sound_modality_embed"),
    (re.compile(r"^lidar_proj_in\."), "lidar2llm."),
    (re.compile(r"^lidar_proj_out\."), "llm2lidar."),
    (re.compile(r"^radar_proj_in\."), "radar2llm."),
    (re.compile(r"^radar_proj_out\."), "llm2radar."),
    (re.compile(r"^proj_in\."), "vae2llm."),
    (re.compile(r"^proj_out\."), "llm2vae."),
    (re.compile(r"^time_embedder\.linear_1\."), "time_embedder.mlp.0."),
    (re.compile(r"^time_embedder\.linear_2\."), "time_embedder.mlp.2."),
    (re.compile(r"\.self_attn\.to_q\."), ".self_attn.q_proj."),
    (re.compile(r"\.self_attn\.to_k\."), ".self_attn.k_proj."),
    (re.compile(r"\.self_attn\.to_v\."), ".self_attn.v_proj."),
    (re.compile(r"\.self_attn\.to_out\."), ".self_attn.o_proj."),
    (re.compile(r"\.self_attn\.norm_q\."), ".self_attn.q_norm."),
    (re.compile(r"\.self_attn\.norm_k\."), ".self_attn.k_norm."),
    (re.compile(r"\.self_attn\.add_q_proj\."), ".self_attn.q_proj_moe_gen."),
    (re.compile(r"\.self_attn\.add_k_proj\."), ".self_attn.k_proj_moe_gen."),
    (re.compile(r"\.self_attn\.add_v_proj\."), ".self_attn.v_proj_moe_gen."),
    (re.compile(r"\.self_attn\.to_add_out\."), ".self_attn.o_proj_moe_gen."),
    (re.compile(r"\.self_attn\.norm_added_q\."), ".self_attn.q_norm_moe_gen."),
    (re.compile(r"\.self_attn\.norm_added_k\."), ".self_attn.k_norm_moe_gen."),
    (re.compile(r"^model\.lm_head\."), "language_model.lm_head."),
    (re.compile(r"^lm_head\."), "language_model.lm_head."),
    (re.compile(r"^model\.visual\."), "language_model.visual."),
    (re.compile(r"^visual\."), "language_model.visual."),
    (
        re.compile(r"^(blocks\.|deepstack_merger_list\.|merger\.|patch_embed\.|pos_embed\.)(.*)$"),
        r"language_model.visual.\1\2",
    ),
    (
        re.compile(
            r"^language_model\.(?!model\.|lm_head\.|visual\.)(embed_tokens\.|layers\.|norm(?:_moe_gen)?\.)(.*)$"
        ),
        r"language_model.model.\1\2",
    ),
    (
        re.compile(r"^model\.(embed_tokens\.|layers\.|norm(?:_moe_gen)?\.)(.*)$"),
        r"language_model.model.\1\2",
    ),
    (
        re.compile(r"^(embed_tokens\.|layers\.|norm(?:_moe_gen)?\.)(.*)$"),
        r"language_model.model.\1\2",
    ),
)
_DIFFUSERS_NET_KEY_PREFIXES: tuple[str, ...] = (
    "action2llm.",
    "action_pos_embed.",
    "language_model.",
    "latent_pos_embed.",
    "lidar2llm.",
    "llm2action.",
    "llm2lidar.",
    "llm2radar.",
    "llm2sound.",
    "llm2vae.",
    "radar2llm.",
    "rig_view_embed.",
    "sound2llm.",
    "time_embedder.",
    "vae2llm.",
)
_DIFFUSERS_NET_KEYS: frozenset[str] = frozenset(
    {
        "action_modality_embed",
        "latent_pos_embed",
        # Surround radar: the per-sensor embedding, published under its network name (diffusers_export).
        "radar_sensor_embed.weight",
        "sound_modality_embed",
    }
)


def _should_drop_diffusers_weight_path(path: str) -> bool:
    path = path.replace("\\", "/")
    return bool(path) and any(pattern.search(path) is not None for pattern in _DIFFUSERS_DROP_WEIGHT_PATH_RES)


def _should_drop_diffusers_key(name: str) -> bool:
    return any(pattern.search(name) is not None for pattern in _DIFFUSERS_DROP_KEY_RES)


def _is_diffusers_model_weight_path(path: str) -> bool:
    return bool(path) and not _should_drop_diffusers_weight_path(path)


def _apply_diffusers_key_mapping(name: str) -> str:
    for pattern, replacement in _DIFFUSERS_KEY_MAPPING_RES:
        name = pattern.sub(replacement, name)
    return name


def _is_loadable_diffusers_net_key(name: str) -> bool:
    return name in _DIFFUSERS_NET_KEYS or name.startswith(_DIFFUSERS_NET_KEY_PREFIXES)


def _diffusers_to_net_key(name: str, weight_path: str = "") -> str | None:
    """Rename a diffusers checkpoint key to its OmniMoTModel.net subtree key.

    Returns None for non-Cosmos model components in a full diffusers pipeline.
    """
    if _should_drop_diffusers_weight_path(weight_path) or _should_drop_diffusers_key(name):
        return None

    net_key = _apply_diffusers_key_mapping(name)
    if _should_drop_diffusers_key(net_key) or not _is_loadable_diffusers_net_key(net_key):
        return None
    return net_key


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return value


def _relative_shard(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Checkpoint shard must be a relative path inside the snapshot: {value!r}")
    if path.suffix != ".safetensors":
        raise ValueError(f"Expected a safetensors checkpoint shard, got {value!r}")
    return str(path)


def _read_weight_map(path: Path) -> dict[str, str]:
    value = _json_object(path).get("weight_map")
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path} must contain a nonempty safetensors weight_map.")
    result: dict[str, str] = {}
    for name, shard in value.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            raise ValueError(f"{path} weight_map must contain string keys and values.")
        result[name] = _relative_shard(shard)
    return result


def _validate_modelopt_declaration(config: dict[str, Any], label: str, *, require_identity: bool = False) -> None:
    """Reject declarations that conflict with the supported static FP8 representation."""
    expected = {"quant_method": "modelopt", "quant_algo": "FP8", "quant_type": "FP8_FP8", "weight_only": False}
    for field, value in expected.items():
        if field not in config and not (require_identity and field in {"quant_method", "quant_algo"}):
            continue
        actual = config.get(field)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{label}.{field} must declare {value!r} for published static ModelOpt FP8.")
    groups = config.get("config_groups")
    if groups is None:
        return
    if not isinstance(groups, dict):
        raise ValueError(f"{label}.config_groups must be an object.")
    for name, group in groups.items():
        if not isinstance(group, dict):
            raise ValueError(f"{label}.config_groups.{name} must be an object.")
        for role in ("input_activations", "weights"):
            if role not in group:
                continue
            declaration = group[role]
            if not isinstance(declaration, dict):
                raise ValueError(f"{label}.config_groups.{name}.{role} must be an object.")
            for field, value in {"dynamic": False, "num_bits": 8, "type": "float", "strategy": "tensor"}.items():
                if field in declaration and (
                    type(declaration[field]) is not type(value) or declaration[field] != value
                ):
                    raise ValueError(f"{label}.config_groups.{name}.{role}.{field} must declare {value!r}.")


@dataclass(frozen=True)
class DiffusersSnapshot:
    """Resolved publication metadata without any training configuration objects."""

    path: Path
    config: dict[str, Any]
    transformer: dict[str, Any]
    vae: dict[str, Any]
    weight_map: dict[str, str]
    revision: str | None = None

    @property
    def family(self) -> str:
        """Identify the canonical reasoner from explicit publication metadata."""
        families = {
            "qwen3_vl": "qwen3_vl",
            "qwen3_vl_text": "qwen3_vl",
            "cosmos3_multiview": "qwen3_vl",
            "cosmos3_edge": "nemotron",
            "cosmos3_edge_text": "nemotron",
            "cosmos3_edge_nemotron_dense": "nemotron",
            "nemotron_siglip2": "nemotron",
            "nemotron_h": "nemotron",
            "nemotron_3_dense_vl_text": "nemotron",
        }
        text_config = self.config.get("text_config", {})
        declarations = {
            "config.model_type": self.config.get("model_type"),
            "text_config.model_type": text_config.get("model_type") if isinstance(text_config, dict) else None,
            "transformer.model_type": self.transformer.get("model_type"),
            "transformer.backbone_type": self.transformer.get("backbone_type"),
        }
        resolved: set[str] = set()
        for field, value in declarations.items():
            if value is None or (field == "config.model_type" and value == "cosmos3_omni"):
                continue
            if not isinstance(value, str) or value not in families:
                raise ValueError(f"Unsupported publication architecture: {field}={value!r}.")
            resolved.add(families[value])
        if len(resolved) != 1:
            raise ValueError("Conflicting or missing publication architecture metadata.")
        return next(iter(resolved))

    @property
    def quantization_config(self) -> dict[str, Any] | None:
        """Read the data-only ModelOpt publication declaration, if present."""
        path = self.path / "hf_quant_config.json"
        embedded = {
            "config.quantization_config": self.config.get("quantization_config"),
            "transformer.quantization_config": self.transformer.get("quantization_config"),
        }
        if not path.exists():
            if any(config is not None for config in embedded.values()):
                raise ValueError("Published quantization metadata requires hf_quant_config.json.")
            return None
        config = _json_object(path)
        _validate_modelopt_declaration(config, "hf_quant_config", require_identity=True)
        for label, declaration in embedded.items():
            if declaration is None:
                continue
            if not isinstance(declaration, dict):
                raise ValueError(f"{label} must be an object.")
            # Runtime step policies can legitimately appear only in the
            # transformer metadata. Compare the representation declarations,
            # not whole dictionaries, and leave runtime policy to inference.
            _validate_modelopt_declaration(declaration, label)
        return config

    @property
    def is_modelopt_fp8(self) -> bool:
        return self.quantization_config is not None

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> DiffusersSnapshot:
        """Read a local snapshot or download a Hub publication, without remote code."""
        local = Path(source).expanduser()
        if not local.is_dir():
            if isinstance(source, Path) or local.is_absolute() or str(source).startswith("."):
                raise FileNotFoundError(f"Diffusers checkpoint directory does not exist: {local}")
            from huggingface_hub import snapshot_download

            local = Path(
                snapshot_download(
                    repo_id=str(source),
                    revision=revision,
                    local_files_only=local_files_only,
                    allow_patterns=[
                        "config.json",
                        "model_index.json",
                        "model.safetensors.index.json",
                        "hf_quant_config.json",
                        "tokenizer*",
                        "special_tokens_map.json",
                        "processor_config.json",
                        "preprocessor_config.json",
                        "video_preprocessor_config.json",
                        "chat_template*",
                        "transformer/*",
                        "vision_encoder/*",
                        "vae/*",
                        "sound_tokenizer/*",
                        # the bundled radar codec of a radar snapshot (inference/loading/radar.py)
                        "radar_vae/*",
                        "text_tokenizer/*",
                        "scheduler/*",
                        "image_processor/*",
                    ],
                    ignore_patterns=["*.py", "*.ckpt", "*.bin", "*.pth"],
                )
            )
            revision = local.name
        local = local.absolute()
        config = _json_object(local / "config.json")
        transformer = _json_object(local / "transformer/config.json")
        vae = _json_object(local / "vae/config.json")
        if transformer.get("_class_name") != "Cosmos3OmniTransformer":
            raise ValueError("Diffusers loading requires a Cosmos3OmniTransformer component.")
        for name in ("text_config", "vision_config"):
            if not isinstance(config.get(name), dict):
                raise ValueError(f"Diffusers config.json is missing the {name} object.")
        if transformer.get("latent_channel") != vae.get("z_dim"):
            raise ValueError("Transformer latent_channel must match the VAE z_dim.")
        if transformer.get("patch_latent_dim") != (
            transformer["latent_channel"] * transformer["latent_patch_size"] ** 2
        ):
            raise ValueError("Transformer patch_latent_dim does not match its latent geometry.")
        root_index = local / _DIFFUSERS_ROOT_INDEX
        weights = _read_weight_map(root_index) if root_index.exists() else {}
        component_index = local / "transformer/diffusion_pytorch_model.safetensors.index.json"
        family = cls(local, config, transformer, vae, weights, revision).family
        if component_index.exists():
            # As in the original package loader, the root index wins. The
            # component index supplies generation weights when a root manifest
            # only lists the understanding pathway. Edge's exported generator
            # k-norm is authoritative in the component index; some root indexes
            # retain an obsolete doubled layers prefix for this tensor.
            component_weights = _read_weight_map(component_index)
            if family == "nemotron":
                for key in list(weights):
                    if ".k_norm_und_for_gen." in key:
                        canonical = key.replace("layers.layers.", "layers.", 1)
                        if canonical not in component_weights:
                            raise ValueError(f"Edge generator k-norm has no component index entry: {key}")
                        del weights[key]
            for key, shard in component_weights.items():
                weights.setdefault(key, f"transformer/{shard}")
        if not weights:
            raise FileNotFoundError("Publication needs a root or transformer safetensors index.")
        snapshot = cls(local, config, transformer, vae, weights, revision)
        # Reject unsupported declarations before allocating a network.
        _ = snapshot.quantization_config
        return snapshot


def _canonical_state_dict(model: torch.nn.Module) -> dict[str, Any]:
    """The model's tensors under their canonical names, as the original loader addressed them.

    ``torch.compile`` wraps each decoder block in an ``OptimizedModule`` whose children live under ``_orig_mod``,
    so ``model.state_dict()`` names a compiled network's tensors ``...layers.N._orig_mod....``. The original loaded
    its checkpoints through ``get_model_state_dict`` + ``dcp.load`` (``model.py:653-662``), whose FQNs
    drop that wrapper prefix; the same API gives the plain names here, the same tensors (shared storage), and the
    unchanged names and order of an uncompiled network. ``get_submodule`` with a plain name already resolves
    through ``OptimizedModule``'s attribute forwarding.
    """
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    return get_model_state_dict(model)


def _validated_checkpoint(
    model: torch.nn.Module, snapshot: DiffusersSnapshot
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Validate every destination and shape before modifying any model tensor."""
    import torch
    from safetensors import safe_open

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
        is_transposed_expert_weight,
    )

    targets = _canonical_state_dict(model)
    has_visual = any(name.startswith("language_model.visual.") for name in targets)
    plan: dict[str, tuple[str, str]] = {}
    shards: dict[str, list[tuple[str, str]]] = {}
    scale_sources: set[str] = set()
    calibration_sources: dict[str, str] = {}
    fp8_weights: dict[str, str] = {}
    is_fp8 = snapshot.is_modelopt_fp8
    for source, shard in snapshot.weight_map.items():
        if _should_drop_diffusers_weight_path(shard):
            continue
        if shard.startswith("vision_encoder/") and not has_visual:
            continue
        if source.endswith((".weight_scale", ".input_scale")):
            scale_sources.add(source)
            continue
        calibration_suffix = next(
            (suffix for suffix in _MODELOPT_CALIBRATION_SUFFIXES if source.endswith(suffix)), None
        )
        if calibration_suffix is not None:
            calibration_sources[source] = source.removesuffix(calibration_suffix) + ".weight"
            continue
        destination = _diffusers_to_net_key(source, shard)
        if destination is None:
            raise KeyError(f"Checkpoint tensor {source!r} in {shard!r} has no canonical VFM mapping.")
        if destination not in targets:
            raise KeyError(f"Checkpoint tensor {source!r} maps to an absent model tensor {destination!r}.")
        if destination in plan:
            raise ValueError(f"Multiple checkpoint tensors map to model tensor {destination!r}.")
        plan[destination] = (shard, source)
        shards.setdefault(shard, []).append((source, destination))
    missing = sorted(set(targets) - set(plan))
    if missing:
        raise ValueError(f"Diffusers checkpoint is missing {len(missing)} model tensors: {missing[:10]}")
    for shard, items in shards.items():
        path = snapshot.path / _relative_shard(shard)
        if not path.is_file():
            raise FileNotFoundError(f"Diffusers checkpoint shard does not exist: {path}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            keys = set(tensors.keys())
            for source, destination in items:
                if source not in keys:
                    raise KeyError(f"Indexed tensor {source!r} is absent from {path}.")
                view = tensors.get_slice(source)
                if view.get_dtype().startswith("F8"):
                    if not is_fp8 or view.get_dtype() != "F8_E4M3" or not source.endswith(".weight"):
                        raise ValueError("FP8 tensors require a declared ModelOpt E4M3 weight publication.")
                    module = model.get_submodule(destination.removesuffix(".weight"))
                    if not isinstance(module, torch.nn.Linear):
                        raise ValueError(f"ModelOpt FP8 target must be a linear weight: {destination}")
                    fp8_weights[destination] = source
                actual = tuple(view.get_shape())
                expected = tuple(targets[destination].shape)
                # Published MoE experts are [E,D,2I] / [E,I,D]; the model stores them output-first.
                if actual != expected and not is_transposed_expert_weight(destination, actual, expected):
                    raise ValueError(f"Shape mismatch for {destination}: checkpoint {actual}, model {expected}.")
    scale_keys: dict[str, tuple[str, str]] = {}
    scale_shards: dict[str, list[str]] = {}
    used_scales: set[str] = set()
    for destination, source in fp8_weights.items():
        keys = tuple(source.removesuffix(".weight") + suffix for suffix in (".weight_scale", ".input_scale"))
        scale_keys[destination] = (keys[0], keys[1])
        for suffix in (".weight_scale", ".input_scale"):
            key = source.removesuffix(".weight") + suffix
            if key not in scale_sources:
                raise ValueError(f"ModelOpt FP8 weight {source!r} is missing scale {key!r}.")
            scale_shards.setdefault(snapshot.weight_map[key], []).append(key)
            used_scales.add(key)
    if scale_sources != used_scales:
        raise ValueError(f"Orphan ModelOpt scales have no FP8 weight: {sorted(scale_sources - used_scales)}")
    # Some ModelOpt exports retain these three scalar calibration records in
    # addition to the runtime scales. They are data for the very same E4M3
    # weight, never extra model parameters or a blanket quantizer-key escape.
    for key, source_weight in calibration_sources.items():
        if source_weight not in fp8_weights.values():
            raise ValueError(f"Orphan ModelOpt calibration tensor has no FP8 weight: {key!r}")
        scale_shards.setdefault(snapshot.weight_map[key], []).append(key)
    # Consolidated exports may put every scalar in a separate scale shard.
    # Open each indexed shard once, even for models with thousands of linears.
    values: dict[str, torch.Tensor] = {}
    for shard, keys in scale_shards.items():
        scale_path = snapshot.path / _relative_shard(shard)
        with safe_open(scale_path, framework="pt", device="cpu") as tensors:
            for key in keys:
                if key not in tensors.keys():
                    raise KeyError(f"Indexed ModelOpt scale {key!r} is absent from {scale_path}.")
                scale = tensors.get_tensor(key)
                if not scale.is_floating_point() or scale.numel() != 1:
                    raise ValueError(f"ModelOpt scale {key!r} must contain one floating-point value.")
                if not torch.isfinite(scale.float()).all() or not (scale.float() > 0).all():
                    raise ValueError(f"ModelOpt scale {key!r} must be finite and positive.")
                values[key] = scale.float().reshape(1, 1)
    scales = {destination: (values[keys[0]], values[keys[1]]) for destination, keys in scale_keys.items()}
    if is_fp8 and not fp8_weights:
        raise ValueError("ModelOpt FP8 publication contains no applicable E4M3 linear weights.")
    return plan, scales


def _checkpoint_plan(model: torch.nn.Module, snapshot: DiffusersSnapshot) -> dict[str, tuple[str, str]]:
    """Validate complete global coverage, shapes and publication scales."""
    return _validated_checkpoint(model, snapshot)[0]


def modelopt_fp8_scales(
    model: torch.nn.Module, snapshot: DiffusersSnapshot
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return validated per-weight and per-input scales without constructing modules."""
    return _validated_checkpoint(model, snapshot)[1]


def load_diffusers_weights(model: torch.nn.Module, snapshot: DiffusersSnapshot) -> frozenset[str]:
    """Stream complete publication weights into a materialized canonical network.

    Strict coverage prevents missing generation weights from leaving random
    parameters. DTensor destinations receive only their local shard; quantized
    destinations must have been prepared by the inference runtime beforehand.
    """
    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
        match_expert_layout,
    )

    targets = _canonical_state_dict(model)
    local_slices: dict[str, tuple[slice, ...]] = {}
    for name, target in targets.items():
        if target.is_meta:
            raise ValueError(f"Materialize model tensor {name!r} before loading Diffusers weights.")
        if isinstance(target, DTensor):
            if not all(isinstance(placement, (Replicate, Shard)) for placement in target.placements):
                raise ValueError(f"Unsupported checkpoint DTensor placement for {name!r}.")
            shape, offset = compute_local_shape_and_global_offset(
                tuple(target.shape), target.device_mesh, target.placements
            )
            if tuple(target.to_local().shape) != tuple(shape):
                raise ValueError(f"Local DTensor shape does not match placements for {name!r}.")
            local_slices[name] = tuple(slice(start, start + size) for start, size in zip(offset, shape))
    plan, scales = _validated_checkpoint(model, snapshot)
    quantized_storage: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for destination in scales:
        target = targets[destination]
        module = model.get_submodule(destination.removesuffix(".weight"))
        local = target.to_local() if isinstance(target, DTensor) else target
        data = getattr(local, "qdata", None)
        weight_scale = getattr(local, "scale", None)
        input_scale = getattr(local, "act_quant_scale", None)
        if (
            getattr(module, "_modelopt_high_precision_dtype", None) != local.dtype
            or not isinstance(data, torch.Tensor)
            or isinstance(data, DTensor)
            or data.dtype != torch.float8_e4m3fn
            or data.is_meta
            or data.device != local.device
            or data.shape != local.shape
        ):
            raise ValueError(f"Prepare ModelOpt FP8 inference modules before loading {destination!r}.")
        for scale in (weight_scale, input_scale):
            if (
                not isinstance(scale, torch.Tensor)
                or isinstance(scale, DTensor)
                or scale.is_meta
                or scale.dtype != torch.float32
                or scale.shape != (1, 1)
                or scale.device != local.device
            ):
                raise ValueError(f"Materialize the published FP8 scale storage for {destination!r} before loading.")
        quantized_storage[destination] = (data, weight_scale, input_scale)
    shards: dict[str, list[tuple[str, str]]] = {}
    for destination, (shard, source) in plan.items():
        shards.setdefault(shard, []).append((source, destination))
    with torch.no_grad():
        for shard, items in shards.items():
            with safe_open(snapshot.path / shard, framework="pt", device="cpu") as tensors:
                for source, destination in items:
                    target = targets[destination]
                    tensor = match_expert_layout(destination, tensors.get_tensor(source), target)
                    if destination in quantized_storage:
                        data, weight_scale, input_scale = quantized_storage[destination]
                        if destination in local_slices:
                            tensor = tensor[local_slices[destination]]
                        data.copy_(tensor)
                        published_weight_scale, published_input_scale = scales[destination]
                        weight_scale.copy_(published_weight_scale)
                        input_scale.copy_(published_input_scale)
                    elif isinstance(target, DTensor):
                        target.to_local().copy_(tensor[local_slices[destination]])
                    else:
                        target.copy_(tensor)
    for destination in scales:
        model.get_submodule(destination.removesuffix(".weight"))._modelopt_weight_loaded = True
    return frozenset(plan)
