# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Write the published diffusers layout: the forward tensor-name map and the index writers.

The reverse direction (published name -> canonical ``net`` name) lives in ``diffusers.py`` and is what the
inference route loads with. This module is the other half of ownership row M-10.10: the units the legacy
conversion used to *produce* a publication, moved verbatim from
``packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py`` (:123-150, :262-333) and
``packages/cosmos3/cosmos3/scripts/convert_model_to_diffusers.py`` (:144-172, :211-221, :258-331) at **main
bff8f757088**, not at T f29a23915ed: the multiview rows (``lidar2llm``/``llm2lidar`` -> ``lidar_proj_{in,out}``,
``rig_view_embed.weight``) that the published ``nvidia/Cosmos3-Nano-Transfer-Auto`` carries, and that the route's
reverse map already admits (main 09e71fb667f), reached the forward map only on main (b488cd1ae36, 2026-10-20).
``_write_modular_model_index`` drops its one ``log.info`` line (no logger import here). Nothing here imports the
training configuration graph or the diffusers model classes; the transformer metadata itself is composed by the
exporter in ``tools/export``.
"""

from __future__ import annotations

import json
import shutil
import struct
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pydantic
from safetensors.torch import save_file

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    MappedCheckpointSource,
    SafetensorsCheckpoint,
    key_mapping,
)
from cosmos_framework.checkpoint.formats.huggingface import (
    convert_weight_from_nemotron_vl_hf,
    convert_weight_from_qwen3_hf,
)

if TYPE_CHECKING:
    import torch

# --- packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py:123-150 -----------------------------------

_ATTN_KEY_REMAP = (
    (".q_proj_moe_gen.", ".add_q_proj."),
    (".k_proj_moe_gen.", ".add_k_proj."),
    (".v_proj_moe_gen.", ".add_v_proj."),
    (".o_proj_moe_gen.", ".to_add_out."),
    (".q_norm_moe_gen.", ".norm_added_q."),
    (".k_norm_moe_gen.", ".norm_added_k."),
    (".q_proj.", ".to_q."),
    (".k_proj.", ".to_k."),
    (".v_proj.", ".to_v."),
    (".o_proj.", ".to_out."),
    (".q_norm.", ".norm_q."),
    (".k_norm.", ".norm_k."),
)

_LANGUAGE_MODEL_VISION_PREFIXES = ("model.visual.", "visual.")

# Legacy TimestepEmbedder stored its MLP as `nn.Sequential([Linear, SiLU, Linear])`,
# so state-dict keys were `mlp.0.*` / `mlp.2.*`. The diffusers `TimestepEmbedding`
# stores them as named attributes `linear_1` / `linear_2`. Index 1 (SiLU) has no
# parameters and therefore does not appear in either state dict.
_TIME_EMBEDDER_KEY_REMAP = {
    "mlp.0.weight": "linear_1.weight",
    "mlp.0.bias": "linear_1.bias",
    "mlp.2.weight": "linear_2.weight",
    "mlp.2.bias": "linear_2.bias",
}

VISION_ENCODER_CHECKPOINT_PREFIX = "model.visual."
VISION_ENCODER_CHECKPOINT_PREFIXES = (
    VISION_ENCODER_CHECKPOINT_PREFIX,
    "model.net.language_model.visual.",
    "net.language_model.visual.",
)
VISION_ENCODER_CHECKPOINT_SUBFOLDER = "vision_encoder"
COSMOS3_EDGE_REASONER_INDEX_FILE = "model.safetensors.index.json"
REASONER_AUDIO_SUBFOLDER = "reasoner_audio"


# --- packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py:237-307 -----------------------------------


def _remap_language_model_key(key: str) -> str:
    """Rename a source language-model state-dict key to the diffusers
    `Cosmos3OmniTransformer` layout: strip the leading `model.` prefix and
    apply the attention-projection renames from `_ATTN_KEY_REMAP`.
    """
    key = key.removeprefix("model.")
    for old, new in _ATTN_KEY_REMAP:
        if old in key:
            key = key.replace(old, new)
            break
    return key


def _remap_time_embedder_key(key: str) -> str:
    try:
        return _TIME_EMBEDDER_KEY_REMAP[key]
    except KeyError as exc:
        supported_keys = sorted(_TIME_EMBEDDER_KEY_REMAP)
        raise ValueError(
            f"Unsupported time_embedder state-dict key {key!r}; expected one of {supported_keys}."
        ) from exc


def _network_to_diffusers_key(name: str) -> str | None:
    """Map an OmniMoT ``net`` tensor name to the Diffusers transformer layout."""
    if name.startswith("language_model."):
        language_name = name.removeprefix("language_model.")
        if language_name.startswith(_LANGUAGE_MODEL_VISION_PREFIXES):
            return None
        return _remap_language_model_key(language_name)

    prefix_map = {
        "vae2llm.": "proj_in.",
        "llm2vae.": "proj_out.",
        "sound2llm.": "audio_proj_in.",
        "llm2sound.": "audio_proj_out.",
        "action2llm.": "action_proj_in.",
        "llm2action.": "action_proj_out.",
        "action_proj_in.": "action_proj_in.",
        "action_proj_out.": "action_proj_out.",
        "lidar2llm.": "lidar_proj_in.",
        "llm2lidar.": "lidar_proj_out.",
        "radar2llm.": "radar_proj_in.",
        "llm2radar.": "radar_proj_out.",
    }
    for source_prefix, target_prefix in prefix_map.items():
        if name.startswith(source_prefix):
            return target_prefix + name.removeprefix(source_prefix)

    if name.startswith("time_embedder."):
        return "time_embedder." + _remap_time_embedder_key(name.removeprefix("time_embedder."))
    if name == "sound_modality_embed":
        return "audio_modality_embed"
    if name == "action_modality_embed":
        return name
    if name == "rig_view_embed.weight":
        return name
    if name == "radar_sensor_embed.weight":
        # Surround radar: one row per radar sensor slot; the loader (diffusers.py) admits the same name.
        return name
    return None


def _hf_export_to_diffusers_key(name: str) -> str | None:
    """Map a Stage-1 HF export tensor to the Diffusers transformer layout."""
    for prefix in ("model.net.", "net."):
        if name.startswith(prefix):
            return _network_to_diffusers_key(name.removeprefix(prefix))
    return None


def _reasoner_to_diffusers_key(name: str) -> str | None:
    """Map a Qwen3-VL reasoner tensor to the shared UND transformer layout."""
    if name == "lm_head.weight":
        return name
    prefix = "model.language_model."
    if not name.startswith(prefix):
        return None
    return _remap_language_model_key("model." + name.removeprefix(prefix))


def select_visual_checkpoint_tensors(tensor_names: list[str]) -> tuple[str, list[str]]:
    """Select one supported visual prefix without mixing duplicate keyspaces."""
    matches = {
        prefix: [name for name in tensor_names if name.startswith(prefix)] for prefix in _LANGUAGE_MODEL_VISION_PREFIXES
    }
    populated = [(prefix, names) for prefix, names in matches.items() if names]
    if len(populated) > 1:
        raise ValueError(
            "Vision checkpoint mixes both supported key prefixes; provide one unambiguous visual tensor keyspace."
        )
    if not populated:
        return "", []
    return populated[0]


def reasoner_weight_sources(
    reasoner: SafetensorsCheckpoint,
    map_key: Callable[[str], str],
    *,
    checkpoint_format: str | None = None,
) -> list[MappedCheckpointSource]:
    """Select the external Reasoner weights and supply the tied LM head when omitted."""
    converter = (
        convert_weight_from_nemotron_vl_hf
        if checkpoint_format == "nemotron_3_dense_vl"
        else convert_weight_from_qwen3_hf
    )

    def map_reasoner_tensor(source_name: str, tensor: torch.Tensor) -> tuple[str | None, torch.Tensor | None]:
        reasoner_name, tensor = converter(tensor, source_name, None)
        return (
            map_key(reasoner_name) if reasoner_name is not None else None,
            tensor,
        )

    checkpoint_sources: list[MappedCheckpointSource] = []
    reasoner_targets: set[str] = {
        target_name
        for source_name in reasoner.tensor_names
        for target_name, metadata in [map_reasoner_tensor(source_name, reasoner.metadata(source_name))]
        if target_name is not None and metadata is not None
    }
    checkpoint_sources.append(
        MappedCheckpointSource(
            reasoner.tensor_names,
            reasoner.metadata,
            reasoner.load,
            map_reasoner_tensor,
            reasoner.load_many,
            overwrite=True,
            load_fragments=reasoner.load_fragments,
        )
    )

    lm_head_name = map_key("lm_head.weight")
    embed_name = next(
        (
            name
            for name in (
                "model.language_model.embed_tokens.weight",
                "model.language_model.model.embed_tokens.weight",
                "model.embed_tokens.weight",
            )
            if name in reasoner.weight_map
        ),
        None,
    )
    if lm_head_name not in reasoner_targets and embed_name is not None:
        checkpoint_sources.append(
            MappedCheckpointSource(
                [embed_name],
                reasoner.metadata,
                reasoner.load,
                key_mapping(lambda _source_name: lm_head_name),
                reasoner.load_many,
                overwrite=True,
                load_fragments=reasoner.load_fragments,
            )
        )
    return checkpoint_sources


def export_reasoner_audio(
    source_path: Path,
    output_path: Path,
    *,
    rank: int = 0,
) -> dict[str, Any] | None:
    """Copy an exported component, or save its original CPU tensors on rank zero."""
    config = json.loads((source_path / "config.json").read_text())
    audio_config = config.get("cosmos_audio")
    if audio_config is None or rank != 0:
        return audio_config

    destination = output_path / REASONER_AUDIO_SUBFOLDER
    destination.mkdir(parents=True, exist_ok=True)
    for path in destination.glob("model*.safetensors*"):
        path.unlink()
    component = source_path / REASONER_AUDIO_SUBFOLDER
    if component.is_dir():
        shutil.copytree(component, destination, dirs_exist_ok=True)
        return audio_config

    checkpoint = SafetensorsCheckpoint(source_path)
    names = [name for name in checkpoint.tensor_names if name.startswith("sound_und_model.")]
    if not names:
        raise ValueError(f"Reasoner declares cosmos_audio but contains no sound_und_model weights: {source_path}")
    save_file(checkpoint.load_many(names), destination / "model.safetensors", metadata={"format": "pt"})
    (destination / "config.json").write_text(json.dumps(audio_config, indent=2) + "\n")
    return audio_config


# --- packages/cosmos3/cosmos3/scripts/convert_model_to_diffusers.py:144-172 ------------------------------------


class SafetensorsIndexMetadata(pydantic.BaseModel):
    total_size: int = 0


class SafetensorsIndex(pydantic.BaseModel):
    metadata: SafetensorsIndexMetadata = pydantic.Field(default_factory=SafetensorsIndexMetadata)
    weight_map: dict[str, str] = pydantic.Field(default_factory=dict)

    def update(self, safetensors_path: Path, rel_path: str, exclude_key_prefixes: tuple[str, ...] = ()) -> None:
        with safetensors_path.open("rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_size).decode("utf-8"))

        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name.startswith(exclude_key_prefixes):
                continue
            self.metadata.total_size += info["data_offsets"][1] - info["data_offsets"][0]
            if name in self.weight_map:
                raise ValueError(f"Key {name} already in weight map")
            self.weight_map[name] = rel_path

    def update_dir(self, safetensors_dir: Path, rel_path: str):
        for safetensors_path in safetensors_dir.glob("*.safetensors"):
            self.update(safetensors_path, f"{rel_path}/{safetensors_path.name}")


# --- packages/cosmos3/cosmos3/scripts/convert_model_to_diffusers.py:211-221 ------------------------------------


def _write_diffusers_weight_index(output_path: Path) -> None:
    """Write the root index over Diffusers component shards."""
    index = SafetensorsIndex()
    index.update_dir(output_path / "transformer", "transformer")
    vision_encoder_path = output_path / "vision_encoder/model.safetensors"
    if vision_encoder_path.is_file():
        index.update(vision_encoder_path, "vision_encoder/model.safetensors")
    index.update_dir(output_path / REASONER_AUDIO_SUBFOLDER, REASONER_AUDIO_SUBFOLDER)
    (output_path / "model.safetensors.index.json").write_text(index.model_dump_json(indent=2))


# --- packages/cosmos3/cosmos3/scripts/convert_model_to_diffusers.py:258-331 ------------------------------------

MODULAR_PIPELINE_CLASSES = {
    False: ("Cosmos3OmniModularPipeline", "Cosmos3OmniBlocks"),
    True: ("Cosmos3DistilledModularPipeline", "Cosmos3DistilledBlocks"),
}


def _write_modular_model_index(output_path: Path, repo_id: str) -> None:
    """Write modular_model_index.json next to the task-based model_index.json.

    Component classes (tokenizer, scheduler, vae, transformer) are derived from
    the already-written model_index.json rather than hardcoded, so the modular
    index always matches whatever the pipeline save produced (e.g. UniPC vs.
    FlowMatchEuler scheduler, slow vs. fast tokenizer). The distilled vs. base
    pipeline/blocks classes are selected from the exported scheduler config.

    Note: the distilled modular pipeline classes are not yet in a released
    diffusers version (they ship via the modular Cosmos3 PR), so `_diffusers_version`
    is copied from the pipeline save rather than asserted, and the classes are only
    referenced by name here — loading the result requires a diffusers build that
    provides them.
    """
    model_index = json.loads((output_path / "model_index.json").read_text())

    # Distilled checkpoints register `fixed_step_sampler_config` on the scheduler.
    scheduler_config_path = output_path / "scheduler" / "scheduler_config.json"
    is_distilled = False
    distilled_sigmas = None
    if scheduler_config_path.is_file():
        scheduler_config = json.loads(scheduler_config_path.read_text())
        fixed_step_cfg = scheduler_config.get("fixed_step_sampler_config")
        is_distilled = fixed_step_cfg is not None
        if fixed_step_cfg and fixed_step_cfg.get("t_list"):
            distilled_sigmas = [float(s) for s in fixed_step_cfg["t_list"]]
    pipeline_class, blocks_class = MODULAR_PIPELINE_CLASSES[is_distilled]

    modular_index: dict[str, Any] = {
        "_blocks_class_name": blocks_class,
        "_class_name": pipeline_class,
        "_diffusers_version": model_index.get("_diffusers_version"),
        "is_distilled": is_distilled,
    }
    if is_distilled:
        # diffusers distilled modular pipeline reads its fixed sampling schedule from this pipeline config rather
        # than off the scheduler; `scheduler_config.json` keeps `fixed_step_sampler_config` for non-modular
        # consumers (e.g. vllm-omni).
        modular_index["distilled_sigmas"] = distilled_sigmas

    for name, value in model_index.items():
        # Keep only saved components: [library, class] pairs with non-null entries.
        # Skips meta keys (_class_name, ...) and unset components ([null, null]).
        if name.startswith("_"):
            continue
        if not (isinstance(value, list) and len(value) == 2):
            continue
        library, class_name = value
        if library is None or class_name is None:
            continue
        modular_index[name] = [
            library,
            class_name,
            {
                "pretrained_model_name_or_path": repo_id,
                "subfolder": name,
                "type_hint": [library, class_name],
                "variant": None,
            },
        ]

    (output_path / "modular_model_index.json").write_text(json.dumps(modular_index, indent=2) + "\n")


# --- packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py:184-240 ------------------------------------


def _get_config_value(*configs, name, default=None):
    for config in configs:
        if config is None:
            continue
        if hasattr(config, name):
            value = getattr(config, name)
            if value is not None:
                return value
        if isinstance(config, dict) and config.get(name) is not None:
            return config[name]
    return default


def _resolve_fixed_step_sampler_config(model_cfg) -> dict | None:
    """Extract the distilled fixed-step sampler settings from a checkpoint config.

    Distilled (few-step) Cosmos3 checkpoints carry a `fixed_step_sampler_config`
    with a fixed flow-sigma schedule (`t_list`) and a `sample_type` (`ode`/`sde`).
    Returns `None` for non-distilled checkpoints.
    """
    fixed_step_cfg = _get_config_value(model_cfg, name="fixed_step_sampler_config", default=None)
    if fixed_step_cfg is None:
        return None

    t_list = _get_config_value(fixed_step_cfg, name="t_list", default=None)
    if t_list is None:
        raise ValueError("`fixed_step_sampler_config` is set, but `t_list` is missing.")
    t_list = [float(t) for t in t_list]
    if len(t_list) == 0:
        raise ValueError("`fixed_step_sampler_config.t_list` must contain at least one value.")
    if t_list[-1] == 0.0:
        t_list = t_list[:-1]
    if len(t_list) == 0:
        raise ValueError("`fixed_step_sampler_config.t_list` cannot contain only terminal 0.0.")

    # Default "sde" matches i4's FixedStepSamplerConfig; "ode" is still a valid explicit value.
    sample_type = str(_get_config_value(fixed_step_cfg, name="sample_type", default="sde")).lower()
    if sample_type not in {"ode", "sde"}:
        raise ValueError(
            f"Unsupported `fixed_step_sampler_config.sample_type={sample_type!r}` (expected 'ode' or 'sde')."
        )

    rf_inference_cfg = _get_config_value(model_cfg, name="rectified_flow_inference_config", default=None)
    num_train_timesteps = int(_get_config_value(rf_inference_cfg, name="num_train_timesteps", default=1000))
    return {
        "t_list": t_list,
        "sample_type": sample_type,
        "num_train_timesteps": num_train_timesteps,
    }


# --- The transformer metadata and the tensor set a model document implies. ----------------------------------------
# The legacy conversion (:1468-1592, :1753-1797) reads these from the legacy model it constructs (`_tmp.net.*`) and
# from the model config; the route has no legacy model, so the same expressions are evaluated over the exported
# document (`model` block of the stage-1 export / root config.json) and the base snapshot's published metadata:
#   - reasoner-derived fields (hidden sizes, heads, rope, vocab, hidden_act) come from the base snapshot's
#     transformer/config.json, which is the same reasoner for a fine-tune;
#   - model-derived fields are recomputed below; a key the base does not carry stays absent (the route reads
#     max_action_dim / video_temporal_causal / joint_attn_implementation from model.config when absent);
#   - `_tmp.net.timestep_scale`, `latent_channel`, `latent_patch_size`, `patch_latent_dim` are the network's
#     constructor values: timestep_range / num_train_timesteps, state_ch, patch_spatial, state_ch * patch_spatial**2.

ACTION_TENSOR_PREFIXES = ("action_proj_in.", "action_proj_out.")
ACTION_EMBED = "action_modality_embed"
SOUND_TENSOR_PREFIXES = ("audio_proj_in.", "audio_proj_out.")
SOUND_EMBED = "audio_modality_embed"
LIDAR_TENSOR_PREFIXES = ("lidar_proj_in.", "lidar_proj_out.")
RADAR_TENSOR_PREFIXES = ("radar_proj_in.", "radar_proj_out.")
RIG_VIEW_EMBED = "rig_view_embed.weight"


def _document_parts(
    model_block: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Any, Mapping[str, Any]]:
    if not isinstance(model_block, Mapping) or not isinstance(model_block.get("config"), Mapping):
        raise ValueError("The model document must be the exported `model` block: a mapping with a `config` mapping.")
    model_cfg = model_block["config"]
    diffusion_expert_cfg = _get_config_value(model_cfg, name="diffusion_expert_config", default=None) or {}
    net_cfg = _get_config_value(model_cfg, name="net", default=None)
    vlm_config = _get_config_value(model_cfg, name="vlm_config", default=None)
    model_instance = _get_config_value(vlm_config, name="model_instance", default=None)
    vlm_instance_cfg = _get_config_value(model_instance, name="config", default=None) or {}
    return model_cfg, diffusion_expert_cfg, net_cfg, vlm_instance_cfg


def document_generation_flags(model_block: Mapping[str, Any], published_names: Iterable[str]) -> dict[str, bool]:
    """action_gen / sound_gen as the legacy conversion resolves them: the config flag OR the presence of the weights."""
    names = set(published_names)
    model_cfg, _, net_cfg, _ = _document_parts(model_block)
    has_action_weights = any(name.startswith(ACTION_TENSOR_PREFIXES) or name == ACTION_EMBED for name in names)
    has_sound_weights = any(name.startswith(SOUND_TENSOR_PREFIXES) or name == SOUND_EMBED for name in names)
    return {
        "action_gen": bool(
            _get_config_value(net_cfg, model_cfg, name="action_gen", default=False) or has_action_weights
        ),
        "sound_gen": bool(_get_config_value(net_cfg, model_cfg, name="sound_gen", default=False) or has_sound_weights),
    }


def document_includes_visual(model_block: Mapping[str, Any]) -> bool:
    """Whether the document's reasoner builds its vision tower (``include_visual``; the network's default is off)."""
    _, _, _, vlm_instance_cfg = _document_parts(model_block)
    return bool(_get_config_value(vlm_instance_cfg, name="include_visual", default=False))


def derive_transformer_metadata(
    base_transformer: Mapping[str, Any], model_block: Mapping[str, Any], *, action_gen: bool, sound_gen: bool
) -> dict[str, Any]:
    """The base snapshot's transformer/config.json with the model-derived fields recomputed from the document."""
    model_cfg, dec, net_cfg, vlm_inst = _document_parts(model_block)
    max_action_dim = _get_config_value(model_cfg, name="max_action_dim")
    action_dim = _get_config_value(net_cfg, model_cfg, name="action_dim", default=None)
    if action_dim is None:
        action_dim = max_action_dim
    latent_channel = int(_get_config_value(model_cfg, name="state_ch"))
    latent_patch_size = int(_get_config_value(dec, name="patch_spatial"))
    rf_inference_cfg = _get_config_value(model_cfg, name="rectified_flow_inference_config", default=None)
    num_train_timesteps = int(_get_config_value(rf_inference_cfg, name="num_train_timesteps", default=1000))
    derived: dict[str, Any] = {
        "action_dim": action_dim,
        "action_gen": action_gen,
        "max_action_dim": max_action_dim,
        "base_fps": int(_get_config_value(dec, name="base_fps")),
        "enable_fps_modulation": bool(_get_config_value(dec, name="enable_fps_modulation", default=False)),
        "latent_channel": latent_channel,
        "latent_patch_size": latent_patch_size,
        "patch_latent_dim": latent_channel * latent_patch_size**2,
        "num_embodiment_domains": int(_get_config_value(net_cfg, model_cfg, name="num_embodiment_domains", default=32)),
        "sound_dim": _get_config_value(net_cfg, model_cfg, name="sound_dim", default=None),
        "sound_gen": sound_gen,
        "sound_latent_fps": _get_config_value(net_cfg, model_cfg, name="sound_latent_fps", default=25.0),
        "timestep_scale": float(_get_config_value(dec, name="timestep_range")) / num_train_timesteps,
        "unified_3d_mrope_reset_spatial_ids": _get_config_value(dec, name="unified_3d_mrope_reset_spatial_ids"),
        "unified_3d_mrope_temporal_modality_margin": _get_config_value(
            dec, name="unified_3d_mrope_temporal_modality_margin"
        ),
        "joint_attn_implementation": _get_config_value(
            net_cfg, model_cfg, name="joint_attn_implementation", default=None
        ),
        "video_temporal_causal": _get_config_value(net_cfg, model_cfg, name="video_temporal_causal", default=None),
        "temporal_compression_factor_sound": _get_config_value(
            net_cfg, model_cfg, name="temporal_compression_factor_sound", default=1
        ),
        "qk_norm_for_text": bool(_get_config_value(vlm_inst, name="qk_norm_for_text", default=True)),
        "use_und_k_norm_for_gen": bool(_get_config_value(vlm_inst, name="use_und_k_norm_for_gen", default=False)),
        "sound_base_temporal_compression_factor": _get_config_value(
            dec, name="sound_base_temporal_compression_factor", default=None
        ),
    }
    out = dict(base_transformer)
    for key, value in derived.items():
        if key in out:
            out[key] = value
    return out


def document_tensor_names(
    base_names: Iterable[str], model_block: Mapping[str, Any], *, action_gen: bool, sound_gen: bool
) -> frozenset[str]:
    """The transformer tensor set the document implies, derived from the base snapshot's set by the legacy
    module toggles (action / sound projections, LiDAR projections, the rig-view embedding).

    A document that enables a module the base snapshot does not ship is refused: its tensors cannot be named from
    the base, which is what the legacy conversion's constructed transformer would have provided.
    """
    model_cfg, dec, net_cfg, _ = _document_parts(model_block)
    names = set(base_names)
    problems: list[str] = []

    def toggle(enabled: bool, prefixes: tuple[str, ...], singles: tuple[str, ...], what: str) -> None:
        group = {n for n in names if n.startswith(prefixes) or n in singles}
        if enabled and not any(n.startswith(prefixes) for n in names):
            problems.append(f"the document enables {what} but the base snapshot ships no {what} tensors")
        if not enabled:
            names.difference_update(group)

    toggle(action_gen, ACTION_TENSOR_PREFIXES, (ACTION_EMBED,), "action generation")
    toggle(sound_gen, SOUND_TENSOR_PREFIXES, (SOUND_EMBED,), "sound generation")
    for flag, what in (
        (_get_config_value(net_cfg, dec, name="enable_action_modality_embedding", default=True), "action"),
        (_get_config_value(net_cfg, dec, name="enable_sound_modality_embedding", default=True), "sound"),
    ):
        if not flag and (what == "action" and action_gen or what == "sound" and sound_gen):
            problems.append(
                f"enable_{what}_modality_embedding=False with {what} generation enabled is not derivable here"
            )
    toggle(
        _get_config_value(model_cfg, name="lidar_state_ch", default=None) is not None,
        LIDAR_TENSOR_PREFIXES,
        (),
        "LiDAR",
    )
    toggle(
        bool(_get_config_value(dec, name="num_view_embeddings", default=0)),
        (RIG_VIEW_EMBED,),
        (RIG_VIEW_EMBED,),
        "rig-view embedding",
    )
    if problems:
        raise ValueError("; ".join(problems))
    return frozenset(names)


def radar_tensor_shapes(
    model_block: Mapping[str, Any], base_shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, tuple[int, ...]]:
    """The published radar projections a document with ``radar_state_ch`` implies, by name and shape (``{}`` without).

    No published base snapshot ships radar heads, so unlike the toggles of ``document_tensor_names`` their names and
    shapes cannot be read from the base. They are the network's constructor values instead
    (``model/mot/network.py``): ``radar2llm = Linear(radar_patch_latent_dim, hidden_size, bias=enable_input_bias)``
    and ``llm2radar = Linear(hidden_size, radar_patch_latent_dim)``, with ``radar_patch_latent_dim`` =
    ``radar_state_ch * radar_patch_spatial_hw`` (the camera's ``patch_spatial`` when unset). ``hidden_size`` and the
    input-bias choice are read from the base's camera input projection (``proj_in``), the same constructor's twin.

    A surround-radar document (``radar_sensor_embedding_slots`` > 0) also implies the per-sensor embedding
    ``radar_sensor_embed = Embedding(radar_sensor_embedding_slots, hidden_size)``, one row per radar sensor slot
    (front + corners), published under its network name. Front-radar documents (0 / unset) get no embedding.
    """
    model_cfg, dec, _, _ = _document_parts(model_block)
    channels = _get_config_value(model_cfg, name="radar_state_ch", default=None)
    slots = _get_config_value(model_cfg, name="radar_sensor_embedding_slots", default=None)
    slots = 0 if slots is None else slots
    # An integral float (5.0, as a JSON round trip may write it) is accepted, as the inference reader does (hf.py).
    if isinstance(slots, float) and slots.is_integer():
        slots = int(slots)
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 0:
        raise ValueError(f"radar_sensor_embedding_slots must be a non-negative integer, got {slots!r}.")
    if channels is None:
        if slots:
            raise ValueError(f"radar_sensor_embedding_slots={slots} needs the radar stream (radar_state_ch).")
        return {}
    patch = _get_config_value(dec, name="radar_patch_spatial_hw", default=None)
    if patch is None:
        side = int(_get_config_value(dec, name="patch_spatial"))
        patch = (side, side)
    elif isinstance(patch, int):
        patch = (patch, patch)
    if len(patch) != 2 or int(channels) <= 0 or any(int(value) <= 0 for value in patch):
        raise ValueError(f"radar_state_ch={channels!r} and radar_patch_spatial_hw={patch!r} must be positive.")
    if "proj_in.weight" not in base_shapes:
        raise ValueError("The base snapshot has no camera input projection (proj_in.weight) to size the radar heads.")
    hidden = int(base_shapes["proj_in.weight"][0])
    patch_dim = int(channels) * int(patch[0]) * int(patch[1])
    shapes = {
        "radar_proj_in.weight": (hidden, patch_dim),
        "radar_proj_out.weight": (patch_dim, hidden),
        "radar_proj_out.bias": (patch_dim,),
    }
    if "proj_in.bias" in base_shapes:
        shapes["radar_proj_in.bias"] = (hidden,)
    if slots:
        shapes["radar_sensor_embed.weight"] = (slots, hidden)  # [S,D]: one row per radar sensor slot
    return shapes


def distilled_scheduler(model_block: Mapping[str, Any]):
    """The FlowMatchEulerDiscreteScheduler the legacy conversion saves for a distilled checkpoint (:1888-1912), or
    None for a regular one. The caller writes it with ``save_pretrained(<snapshot>/scheduler)``."""
    model_cfg, _, _, _ = _document_parts(model_block)
    fixed_step_sampler_cfg = _resolve_fixed_step_sampler_config(model_cfg)
    if fixed_step_sampler_cfg is None:
        return None
    from diffusers import FlowMatchEulerDiscreteScheduler

    # Distilled checkpoints are trained against a fixed flow-sigma schedule
    # (`fixed_step_sampler_config.t_list`). We export FlowMatchEulerDiscreteScheduler because:
    #   1) it is a flow-prediction scheduler (same parameterization expected
    #      by distilled Cosmos3 checkpoints),
    #   2) it supports explicit sigma injection through `set_timesteps(..., sigmas=...)`,
    #   3) `stochastic_sampling` maps directly to the distilled sample_type:
    #      `sde` -> stochastic, `ode` -> deterministic.
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=fixed_step_sampler_cfg["num_train_timesteps"],
        shift=1.0,
        use_dynamic_shifting=False,
        use_karras_sigmas=False,
        use_exponential_sigmas=False,
        use_beta_sigmas=False,
        invert_sigmas=False,
        stochastic_sampling=(fixed_step_sampler_cfg["sample_type"] == "sde"),
    )
    # Persist checkpoint-defined fixed-step settings so distilled inference can
    # call scheduler.set_timesteps(..., sigmas=t_list) at runtime.
    scheduler.register_to_config(
        fixed_step_sampler_config={
            "t_list": fixed_step_sampler_cfg["t_list"],
            "sample_type": fixed_step_sampler_cfg["sample_type"],
        },
        fixed_step_requires_explicit_sigmas=True,
    )
    return scheduler
