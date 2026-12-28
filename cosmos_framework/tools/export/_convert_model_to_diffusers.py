# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Implementation for `convert_model_to_diffusers.py`."""

import contextlib
import copy
import gc
import inspect
import json
import pathlib
import re
import shutil
import struct
import zipfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from time import perf_counter
from typing import Any, Literal

import pydantic
import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLWan,
    Cosmos3OmniTransformer,
    FlowMatchEulerDiscreteScheduler,
    UniPCMultistepScheduler,
)
from transformers import AutoConfig, AutoTokenizer

try:
    from diffusers import Cosmos3OmniPipeline
except ImportError:
    # Some intermediate main-branch revisions used this renamed export.
    from diffusers import Cosmos3OmniDiffusersPipeline as Cosmos3OmniPipeline

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    GEN_EXPERT_BIAS_SUFFIX,
    DcpCheckpoint,
    ExportDcpFileSystemReader,
    MappedCheckpointSource,
    OutputShard,
    SafetensorsCheckpoint,
    TensorFragment,
    TensorSource,
    build_mapped_tensor_sources,
    key_mapping,
    stream_safetensors_checkpoint,
)
from cosmos_framework.checkpoint.formats.diffusers_export import (
    reasoner_weight_sources,
    select_visual_checkpoint_tensors,
)
from cosmos_framework.model.reasoner.default_rope import default_rope_in_registry
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
    match_expert_layout,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface
from cosmos_framework.tools.export import source_model
from cosmos_framework.tools.export.complementary_kv import fold_complementary_kv
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_export import (
    find_causal_manifest,
    load_causal_manifest,
    validate_manifest_against_checkpoint,
    write_expected_diffusers_inventory,
)
from cosmos_framework.tools.export.export_config_utils import (
    resolve_generator_kv_heads,
)
from cosmos_framework.tools.export.multiview_export import (
    SHARED_SLOT_ACTION_PROJECTOR,
    shared_slot_action_export_config,
)
from cosmos_framework.tools.export.safetensors_copy import copy_safetensors_shard

DEFAULT_SOUND_TOKENIZER_CONFIG = {
    "model_type": "autoencoder_v2",
    "sampling_rate": 48000,
    "stereo": True,
    "use_wav_as_input": True,
    "normalize_volume": True,
    "hop_size": 1920,
    "input_channels": 1,
    "enc_type": "spec_convnext",
    "enc_dim": 192,
    "enc_intermediate_dim": 768,
    "enc_num_layers": 12,
    "enc_num_blocks": 2,
    "enc_n_fft": 64,
    "enc_hop_length": 16,
    "enc_latent_dim": 128,
    "enc_c_mults": [1, 2, 4],
    "enc_strides": [4, 5, 6],
    "enc_identity_init": False,
    "enc_use_snake": True,
    "dec_type": "oobleck",
    "dec_dim": 320,
    "dec_c_mults": [1, 2, 4, 8, 16],
    "dec_strides": [2, 4, 5, 6, 8],
    "dec_use_snake": True,
    "dec_final_tanh": False,
    "dec_out_channels": 2,
    "dec_anti_aliasing": False,
    "dec_use_nearest_upsample": False,
    "dec_use_tanh_at_final": False,
    "bottleneck_type": "vae",
    "bottleneck": {"type": "vae"},
    "activation": "snakebeta",
    "snake_logscale": True,
    "anti_aliasing": False,
    "use_cuda_kernel": False,
    "causal": False,
    "padding_mode": "zeros",
    "vocoder_input_dim": 64,
    "latent_mean": None,
    "latent_std": None,
}

# Wrapper prefixes that may appear on every key of a legacy AVAE state dict
# (DDP wrappers, full-model saves, training exports). Stripped iteratively
# until each key reaches a recognised target prefix.
_SOUND_TOKENIZER_PER_KEY_PREFIXES = ("module.", "generator.", "model.", "state_dict.")
_SOUND_TOKENIZER_TARGET_PREFIXES = ("decoder.", "encoder.", "bottleneck.")

# Inside a residual unit the legacy `nn.Sequential` layout was
# [snake1, conv1, snake2, conv2]; map sub-index → named attribute.
_SOUND_TOKENIZER_RES_UNIT_INNER_NAMES = {0: "snake1", 1: "conv1", 2: "snake2", 3: "conv2"}

# The source language_model nests its transformer stack under a `model.`
# attribute (HF Qwen-style); the diffusers `Cosmos3OmniTransformer` holds
# those layers flat, so the leading `model.` prefix is stripped. The
# PackedAttentionMoT projections are renamed from the source Qwen-style
# names (`q_proj`/… plus cosmos-specific `*_moe_gen`) to the diffusers
# AttentionModuleMixin canonical names. Order matters: the `*_moe_gen`
# substrings must be substituted before the plain ones.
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

DEFAULT_VISION_ENCODER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
VISION_ENCODER_CHECKPOINT_PREFIX = "model.visual."
VISION_ENCODER_CHECKPOINT_PREFIXES = (
    VISION_ENCODER_CHECKPOINT_PREFIX,
    "model.net.language_model.visual.",
    "net.language_model.visual.",
)
VISION_ENCODER_CHECKPOINT_SUBFOLDER = "vision_encoder"

COSMOS3_EDGE_REASONER = "nvidia/Cosmos3-Edge"
COSMOS3_EDGE_REASONER_REVISION = "be935d6931e4e176d7353abad41ca529d7b33b12"

WAN_VIDEO_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


# Keep the Edge metadata and vision sidecar, but do not copy the source
# Transformers shards into the Diffusers output. The source reasoner is only an
# intermediate Stage 1 export; Stage 2 owns the Diffusers transformer shards.
COSMOS3_EDGE_REASONER_METADATA_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)
COSMOS3_EDGE_REASONER_INDEX_FILE = "model.safetensors.index.json"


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
    # Training convention excludes terminal 0.0; normalize defensively if it is present.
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
    if name in {"action_modality_embed", "rig_view_embed.weight", "radar_sensor_embed.weight"}:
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


def _copy_und_shards(
    reasoner: SafetensorsCheckpoint,
    sources: dict[str, TensorSource],
    output_dir: pathlib.Path,
    *,
    max_shard_size: int,
    rank: int,
    world_size: int,
) -> list[OutputShard]:
    tensors_by_file: dict[str, dict[str, str]] = {}
    for name, source in sources.items():
        source_spec = reasoner.metadata(source.name)
        if source_spec.shape == source.metadata.shape and source_spec.dtype == source.metadata.dtype:
            filename = reasoner.weight_map[source.name]
            # A tied LM head can reference the same source as the embedding.
            # Leave any second consumer to the regular writer.
            tensors_by_file.setdefault(filename, {}).setdefault(source.name, name)

    shards = []
    copied_bytes = 0
    copied_count = 0
    started = perf_counter()
    for filename, names in sorted(tensors_by_file.items()):
        size_bytes = sum(sources[name].metadata.nbytes for name in names.values())
        if size_bytes > max_shard_size and len(names) > 1:
            continue
        index = len(shards)
        output_name = f"diffusion_pytorch_model-und-{index + 1:05d}.safetensors"
        shards.append(OutputShard(index, output_name, tuple(names.values()), size_bytes))
        if index % world_size == rank:
            copy_safetensors_shard(reasoner.path / filename, output_dir / output_name, names)
            copied_bytes += size_bytes
            copied_count += 1
    if copied_count:
        log.info(
            f"[RANK {rank}] Copied {copied_count} UND shards "
            f"({copied_bytes / 1024**3:.2f} GiB) in {perf_counter() - started:.2f}s",
            rank0_only=world_size == 1,
        )
    return shards


def _stream_transformer_weights(
    *,
    checkpoint_path: pathlib.Path,
    output_dir: pathlib.Path,
    target_state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
    reasoner_path: pathlib.Path | None,
    use_ema_weights: bool,
    max_shard_size: int,
    max_load_size: int,
    gen_kv_delta_rank: int | None = None,
    gen_kv_delta_lambda: float = 1.0,
    use_stage1_reasoner_mapping: bool = False,
    stream_fragments: bool = False,
    pipeline_exports: Sequence[Callable[[], None]] = (),
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Stream source tensors into validated Diffusers safetensors shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if next(output_dir.glob("diffusion_pytorch_model*.safetensors*"), None) is not None:
        raise FileExistsError(f"Transformer weights already exist in {output_dir}; use a new output directory.")
    if world_size > 1:
        dist.barrier()
    checkpoint_sources: list[MappedCheckpointSource] = []
    is_dcp = (checkpoint_path / ".metadata").is_file()
    reasoner = None
    if reasoner_path is not None and is_dcp:
        reasoner = SafetensorsCheckpoint(reasoner_path)
        log.info(f"Streaming UND weights from {reasoner_path} …")
        if use_stage1_reasoner_mapping:
            checkpoint_sources.extend(reasoner_weight_sources(reasoner, _remap_language_model_key))
        else:
            checkpoint_sources.append(
                MappedCheckpointSource(
                    reasoner.tensor_names,
                    reasoner.metadata,
                    reasoner.load,
                    key_mapping(_reasoner_to_diffusers_key),
                    reasoner.load_many,
                )
            )

    checkpoint: DcpCheckpoint | SafetensorsCheckpoint
    if is_dcp:
        dcp_checkpoint = DcpCheckpoint(
            ExportDcpFileSystemReader(checkpoint_path),
            use_ema_weights=use_ema_weights,
            output_dtype=dtype if gen_kv_delta_rank is not None else torch.bfloat16,
            preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,),
        )
        checkpoint = dcp_checkpoint
        map_checkpoint_tensor = key_mapping(
            lambda source_name: _network_to_diffusers_key(dcp_checkpoint.core_name(source_name))
        )
        log.info(f"Streaming checkpoint weights from {checkpoint_path} using {dcp_checkpoint.prefix} …")
    else:
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        map_checkpoint_tensor = key_mapping(_hf_export_to_diffusers_key)
        log.info(f"Streaming checkpoint weights from {checkpoint_path} …")
    checkpoint_sources.append(
        fold_complementary_kv(
            MappedCheckpointSource(
                checkpoint.tensor_names,
                checkpoint.metadata,
                checkpoint.load,
                map_checkpoint_tensor,
                checkpoint.load_many,
                load_fragments=checkpoint.load_fragments if stream_fragments else None,
            ),
            rank=gen_kv_delta_rank,
            scale=gen_kv_delta_lambda,
            dtype=dtype,
        )
    )

    output_metadata = {
        name: tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
        for name, tensor in target_state_dict.items()
    }
    und_sources: dict[str, TensorSource] = {}
    if stream_fragments and reasoner is not None:
        und_sources = build_mapped_tensor_sources(checkpoint_sources[:-1], target_metadata=output_metadata)
        checkpoint_sources = checkpoint_sources[-1:]
    sources = build_mapped_tensor_sources(
        checkpoint_sources,
        target_metadata=output_metadata,
        preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,),
    )
    sources.update(und_sources)

    missing = sorted(set(target_state_dict) - sources.keys())
    if missing:
        raise RuntimeError(
            f"Transformer conversion is missing {len(missing)} configured tensors, starting with {missing[:16]}."
        )

    def prepare_tensor(
        source_name: str, target_name: str, tensor: torch.Tensor, *, row_start: int | None = None
    ) -> torch.Tensor:
        target = target_state_dict[target_name]
        if row_start is not None:
            target = target.narrow(0, row_start, tensor.shape[0])
        tensor = match_expert_layout(target_name, tensor, target)
        if tensor.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {source_name!r} -> {target_name!r}: "
                f"source={tuple(tensor.shape)}, target={tuple(target.shape)}."
            )
        return tensor.to(dtype=sources[target_name].metadata.dtype) if tensor.is_floating_point() else tensor

    def prepare_fragment(target_name: str, fragment: TensorFragment) -> torch.Tensor:
        return prepare_tensor(fragment.name, target_name, fragment.tensor, row_start=fragment.row_start)

    copied_und_shards: list[OutputShard] = []
    if stream_fragments and reasoner is not None:
        copy_reasoner = partial(
            _copy_und_shards,
            reasoner,
            und_sources,
            output_dir,
            max_shard_size=max_shard_size,
            rank=rank,
            world_size=world_size,
        )
        local_exports = pipeline_exports[rank::world_size]
        if local_exports:
            log.info(f"[RANK {rank}] Saving pipeline components while copying UND weights.", rank0_only=False)
            with ThreadPoolExecutor(max_workers=1) as executor:
                copy_future = executor.submit(copy_reasoner)
                started = perf_counter()
                for export_component in local_exports:
                    export_component()
                    gc.collect()
                log.info(
                    f"[RANK {rank}] Pipeline components ready in {perf_counter() - started:.2f}s.",
                    rank0_only=False,
                )
                copied_und_shards.extend(copy_future.result())
        else:
            copied_und_shards.extend(copy_reasoner())
        # Ranks without pipeline components also wait before writing GEN.
        if pipeline_exports and world_size > 1:
            dist.barrier()
    for shard in copied_und_shards:
        for name in shard.tensor_names:
            del sources[name]

    use_fragments = is_dcp and stream_fragments
    if use_fragments:
        log.info(f"Writing transformer weights in fragments to {output_dir}")
    # Diffusers shards follow state_dict order after excluding already copied UND tensors.
    stream_safetensors_checkpoint(
        {name: sources[name] for name in target_state_dict if name in sources},
        output_dir=output_dir,
        filename_pattern="diffusion_pytorch_model{suffix}.safetensors",
        already_written_shards=copied_und_shards,
        index_filename="diffusion_pytorch_model.safetensors.index.json",
        max_shard_size=max_shard_size,
        max_load_size=max_load_size,
        rank=rank,
        world_size=world_size,
        prepare_tensor=prepare_tensor,
        prepare_fragment=prepare_fragment if use_fragments else None,
        log_timings=use_fragments,
        shard_written=lambda filename, count: log.info(
            f"[RANK {rank}] Wrote transformer shard {filename} with {count} tensors.",
            rank0_only=world_size == 1,
        ),
    )


def _load_sound_tokenizer_state_dict(checkpoint_path: pathlib.Path) -> dict[str, torch.Tensor]:
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Loading AVAE .safetensors checkpoints requires safetensors.") from exc
        checkpoint = load_file(str(checkpoint_path), device="cpu")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"AVAE checkpoint must be a dict, got {type(checkpoint)!r}.")

    for key in ("generator", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            checkpoint = value
            break

    state_dict = {
        key: value.detach().cpu().contiguous() for key, value in checkpoint.items() if isinstance(value, torch.Tensor)
    }
    if not state_dict:
        raise RuntimeError(f"No tensor state dict found in AVAE checkpoint keys: {list(checkpoint.keys())[:16]}")
    return state_dict


def _sound_tokenizer_strip_per_key_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip wrapper prefixes (`module.`, `generator.`, `model.`, `state_dict.`)
    from every key until the key reaches a recognised target prefix
    (`decoder.`, `encoder.`, `bottleneck.`) or no further prefix matches.
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        while not new_key.startswith(_SOUND_TOKENIZER_TARGET_PREFIXES):
            for prefix in _SOUND_TOKENIZER_PER_KEY_PREFIXES:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    break
            else:
                break
        out[new_key] = value
    return out


def _sound_tokenizer_filter_supported_modules(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep only encoder/decoder keys — `Cosmos3AVAEAudioTokenizer` supports
    the parameter-free `vae` bottleneck only, so bottleneck keys are dropped.
    """
    return {k: v for k, v in state_dict.items() if k.startswith(("encoder.", "decoder."))}


def _sound_tokenizer_infer_num_blocks(state_dict: dict[str, torch.Tensor]) -> int:
    """Count the decoder blocks present in a flat-`Sequential` legacy
    decoder state dict by spotting `decoder.layers.{N}.layers.{M}.*` keys.
    """
    block_indices: set[int] = set()
    for key in state_dict:
        m = re.fullmatch(r"decoder\.layers\.(\d+)\.layers\.\d+\..+", key)
        if m:
            block_indices.add(int(m.group(1)))
    return len(block_indices)


def _sound_tokenizer_remap_flat_layout(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rewrite a legacy `decoder.layers.{N}.*` flat-`Sequential` layout to the
    diffusers Cosmos3AudioDecoder named-attribute layout.

    The legacy decoder is
        Sequential([conv1, block_0, ..., block_{N-1}, snake1, conv2])
    and each block is itself
        Sequential([snake1, conv_t1, res_unit1, res_unit2, res_unit3])
    where each residual unit is
        Sequential([snake1, conv1, snake2, conv2]).

    For the default `dec_strides=[2, 4, 5, 6, 8]` there are 5 blocks, so
    `decoder.layers.0` is conv1, `decoder.layers.{1..5}` are the blocks,
    `decoder.layers.6` is snake1, and `decoder.layers.7` is conv2.
    """
    if not any(re.match(r"decoder\.layers\.\d+\.", key) for key in state_dict):
        return state_dict

    num_blocks = _sound_tokenizer_infer_num_blocks(state_dict)
    if num_blocks == 0:
        raise RuntimeError(
            "Detected flat `decoder.layers.*` layout but no blocks "
            "(`decoder.layers.N.layers.M.*`) were found — cannot remap."
        )
    snake1_idx = num_blocks + 1
    conv2_idx = num_blocks + 2

    def _remap(key: str) -> str:
        m = re.fullmatch(r"decoder\.layers\.(\d+)\.layers\.(\d+)\.layers\.(\d+)\.(.+)", key)
        if m:
            block_n, res_n, inner_n, rest = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
            if res_n not in (2, 3, 4):
                raise RuntimeError(f"Unexpected residual position res_n={res_n} in {key!r}.")
            inner_name = _SOUND_TOKENIZER_RES_UNIT_INNER_NAMES.get(inner_n)
            if inner_name is None:
                raise RuntimeError(f"Unexpected residual inner index inner_n={inner_n} in {key!r}.")
            return f"decoder.block.{block_n - 1}.res_unit{res_n - 1}.{inner_name}.{rest}"

        m = re.fullmatch(r"decoder\.layers\.(\d+)\.layers\.(\d+)\.(.+)", key)
        if m:
            block_n, sub_n, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            block_idx = block_n - 1
            if sub_n == 0:
                return f"decoder.block.{block_idx}.snake1.{rest}"
            if sub_n == 1:
                return f"decoder.block.{block_idx}.conv_t1.{rest}"
            raise RuntimeError(f"Unexpected block sub-index sub_n={sub_n} in {key!r}.")

        m = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", key)
        if m:
            layer_n, rest = int(m.group(1)), m.group(2)
            if layer_n == 0:
                return f"decoder.conv1.{rest}"
            if layer_n == snake1_idx:
                return f"decoder.snake1.{rest}"
            if layer_n == conv2_idx:
                return f"decoder.conv2.{rest}"
            raise RuntimeError(
                f"Unexpected leaf layer index {layer_n} (expected 0, {snake1_idx}, or {conv2_idx}) in {key!r}."
            )

        return key

    return {_remap(key): value for key, value in state_dict.items()}


def _sound_tokenizer_reshape_snake_params(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Snake1d alpha/beta are stored with shape `[C]` in the legacy AVAE but
    `[1, C, 1]` in diffusers' Snake1d — unsqueeze when they arrive as 1-D.
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if (
            key.startswith(("encoder.", "decoder."))
            and (key.endswith(".alpha") or key.endswith(".beta"))
            and value.ndim == 1
        ):
            value = value.unsqueeze(0).unsqueeze(-1).contiguous()
        out[key] = value
    return out


def _sound_tokenizer_reapply_weight_norm(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """If a Conv layer has the folded `.weight` tensor but neither `.weight_g`
    nor `.weight_v`, reconstruct the pair so the resulting checkpoint can be
    loaded into the weight-norm-wrapped diffusers Cosmos3AudioDecoder.

    `weight_norm` with `dim=0` parameterises `weight = g * v / ||v||`. Setting
    `v = weight` and `g = ||weight||` along all non-zero axes is an exact
    inverse: `g * v / ||v|| = ||weight|| * weight / ||weight|| = weight`.
    """
    out = dict(state_dict)
    candidate_keys = [
        key
        for key in state_dict
        if key.endswith(".weight")
        and (
            any(f".{layer}." in key for layer in ("conv1", "conv2", "conv_t1"))
            or re.fullmatch(r"encoder\.layers\.\d+\.weight", key)
        )
    ]
    for key in candidate_keys:
        stem = key[: -len(".weight")]
        weight_g_key = f"{stem}.weight_g"
        weight_v_key = f"{stem}.weight_v"
        if weight_g_key in state_dict or weight_v_key in state_dict:
            continue
        weight = state_dict[key]
        norm_dims = tuple(range(1, weight.ndim))
        weight_g = weight.norm(p=2, dim=norm_dims, keepdim=True).contiguous()
        out.pop(key)
        out[weight_g_key] = weight_g
        out[weight_v_key] = weight
    return out


def _remap_sound_tokenizer_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply the full legacy → diffusers conversion pipeline to a sound
    tokenizer state dict: strip prefixes, drop unsupported (bottleneck) keys,
    remap the flat `nn.Sequential` layout to named attributes, reshape Snake1d
    params, and reconstruct `weight_g` / `weight_v` for any folded conv weights.
    """
    state_dict = _sound_tokenizer_strip_per_key_prefixes(state_dict)
    state_dict = _sound_tokenizer_filter_supported_modules(state_dict)
    if not state_dict:
        raise RuntimeError("Sound tokenizer state dict has no `encoder.*`/`decoder.*` keys after prefix stripping.")
    if not any(key.startswith("decoder.") for key in state_dict):
        raise RuntimeError("Sound tokenizer state dict has no `decoder.*` keys after prefix stripping.")
    state_dict = _sound_tokenizer_remap_flat_layout(state_dict)
    state_dict = _sound_tokenizer_reshape_snake_params(state_dict)
    state_dict = _sound_tokenizer_reapply_weight_norm(state_dict)
    if any(re.match(r"decoder\.layers\.\d+", key) for key in state_dict):
        raise RuntimeError("Flat `decoder.layers.*` keys remain after remap; conversion is incomplete.")
    return state_dict


def _load_sound_tokenizer_config(config_path: pathlib.Path | None) -> dict:
    if config_path is None:
        return dict(DEFAULT_SOUND_TOKENIZER_CONFIG)
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def _build_sound_tokenizer(
    checkpoint_path: pathlib.Path,
    config_path: pathlib.Path | None,
) -> Any:
    try:
        from diffusers import Cosmos3AVAEAudioTokenizer
    except ImportError as error:
        raise RuntimeError(
            "This Diffusers build does not provide Cosmos3AVAEAudioTokenizer, which is required for sound exports."
        ) from error

    config = _load_sound_tokenizer_config(config_path)

    log.info(f"Loading AVAE sound tokenizer weights from {checkpoint_path} …")
    raw_state_dict = _load_sound_tokenizer_state_dict(checkpoint_path)
    state_dict = _remap_sound_tokenizer_state_dict(raw_state_dict)
    has_encoder = any(key.startswith("encoder.") for key in state_dict)
    log.info(
        f"Remapped {len(raw_state_dict)} → {len(state_dict)} tokenizer keys "
        f"({'encoder+decoder' if has_encoder else 'decoder-only'})."
    )

    # `Cosmos3AVAEAudioTokenizer` accepts exactly the keys of the default
    # config; unknown keys in a source config JSON are ignored.
    tokenizer_kwargs = {name: config.get(name, default) for name, default in DEFAULT_SOUND_TOKENIZER_CONFIG.items()}
    sound_tokenizer = Cosmos3AVAEAudioTokenizer(**tokenizer_kwargs, encoder_enabled=has_encoder)
    load_result = sound_tokenizer.load_state_dict(state_dict, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Cosmos3 AVAE sound tokenizer load did not match strictly: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}."
        )
    return sound_tokenizer


def _load_native_video_vae(checkpoint_path: pathlib.Path) -> AutoencoderKLWan:
    from cosmos_framework.inference.codecs.wan import native_wan_weight_name

    checkpoint_path = checkpoint_path.expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Wan 2.2 VAE checkpoint not found: {checkpoint_path}")

    config = AutoencoderKLWan.load_config(WAN_VIDEO_VAE_REPO, subfolder="vae")
    with init_empty_weights():
        vae = AutoencoderKLWan.from_config(config)
    name_map = {name: native_wan_weight_name(name, vae.config.num_res_blocks) for name in vae.state_dict()}
    source_names = set(name_map.values())
    log.info(f"Loading native Wan 2.2 VAE weights from {checkpoint_path} …")
    native_weights = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(checkpoint_path)
    )
    missing = sorted(source_names - native_weights.keys())
    unexpected = sorted(native_weights.keys() - source_names)
    if missing or unexpected or len(source_names) != len(name_map):
        raise ValueError(f"Wan 2.2 VAE weight names do not match: missing={missing}, unexpected={unexpected}.")
    weights = {target: native_weights[source] for target, source in name_map.items()}
    vae.load_state_dict(weights, strict=True, assign=True)
    del native_weights, weights
    vae.register_to_config(_name_or_path=WAN_VIDEO_VAE_REPO)
    return vae.to(dtype=torch.bfloat16).eval()


def _checkpoint_weight_map(checkpoint_path: pathlib.Path) -> dict[str, str]:
    index_path = checkpoint_path / "model.safetensors.index.json"
    if not index_path.exists():
        return {}
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    return index.get("weight_map", {})


def _is_edge_exported_checkpoint(checkpoint_path: pathlib.Path) -> bool:
    """Return whether a Stage 1 HF export uses the Nemotron Edge backbone."""
    config_path = checkpoint_path / "config.json"
    if not config_path.is_file():
        return False
    config = _load_json(config_path)
    model_config = config.get("model", {}).get("config", {})
    vlm_config = model_config.get("vlm_config", {})
    pretrained_weights = vlm_config.get("pretrained_weights", {})
    model_instance = vlm_config.get("model_instance", {})
    return bool(
        pretrained_weights.get("checkpoint_format") == "nemotron_3_dense_vl"
        or "Nemotron3" in str(model_instance.get("_target_", ""))
    )


def _checkpoint_has_weight_prefix(checkpoint_path: pathlib.Path, prefix: str) -> bool:
    return any(key.startswith(prefix) for key in _checkpoint_weight_map(checkpoint_path))


def _checkpoint_vision_subfolder_files(checkpoint_path: pathlib.Path) -> dict[str, list[str]]:
    """Group root-index keys stored under vision_encoder/ by shard file.

    Diffusers-layout source checkpoints keep bare Qwen3VLVisionModel keys
    (`blocks.*`, `patch_embed.*`, …) in the root weight map, mapped to files
    under the vision_encoder/ subfolder.
    """
    files_to_keys: dict[str, list[str]] = {}
    for key, filename in _checkpoint_weight_map(checkpoint_path).items():
        if filename.replace("\\", "/").startswith(f"{VISION_ENCODER_CHECKPOINT_SUBFOLDER}/"):
            files_to_keys.setdefault(filename, []).append(key)
    return files_to_keys


def _load_prefixed_safetensors_state_dict(checkpoint_path: pathlib.Path, prefix: str) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Loading sharded safetensors vision weights requires safetensors.") from exc

    weight_map = _checkpoint_weight_map(checkpoint_path)
    if not weight_map:
        raise FileNotFoundError(
            f"Could not find model.safetensors.index.json under {checkpoint_path}; cannot stream {prefix!r} weights."
        )

    files_to_keys: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        if key.startswith(prefix):
            files_to_keys.setdefault(filename, []).append(key)

    state_dict: dict[str, torch.Tensor] = {}
    for filename, keys in sorted(files_to_keys.items()):
        shard_path = checkpoint_path / filename
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            for key in sorted(keys):
                state_dict[key[len(prefix) :]] = shard.get_tensor(key).detach().cpu().contiguous()

    if not state_dict:
        raise RuntimeError(f"No checkpoint tensors found with prefix {prefix!r}.")
    return state_dict


def _get_source_vision_state_dict(model) -> dict[str, torch.Tensor] | None:
    for candidate in (
        getattr(model, "visual", None),
        getattr(getattr(model, "net", None), "visual", None),
        getattr(getattr(getattr(model, "net", None), "language_model", None), "visual", None),
    ):
        if candidate is None:
            continue
        state_dict = {
            key.removeprefix("visual.").removeprefix("model.visual."): value.detach().cpu().contiguous()
            for key, value in candidate.state_dict().items()
            if isinstance(value, torch.Tensor)
        }
        if state_dict:
            return state_dict
    return None


def _build_vision_encoder(
    state_dict: dict[str, torch.Tensor],
    model_name_or_path: str,
    dtype: torch.dtype,
):
    try:
        from transformers import Qwen3VLVisionModel
    except ImportError as exc:
        raise ImportError(
            "Saving the Cosmos3 Qwen3-VL vision encoder requires a transformers version "
            "that provides Qwen3VLVisionModel."
        ) from exc

    config_path = pathlib.Path(model_name_or_path) / "config.json"
    document = _load_json(config_path) if config_path.is_file() else {}
    if document.get("model_type") == "cosmos3_omni":
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

        vision_config = Qwen3VLVisionConfig.from_dict(document["vision_config"])
    else:
        qwen_config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        vision_config = getattr(qwen_config, "vision_config", None)
    if vision_config is None:
        raise ValueError(f"{model_name_or_path!r} does not provide a Qwen3-VL vision_config.")

    with init_empty_weights():
        vision_encoder = Qwen3VLVisionModel(vision_config)
    load_result = vision_encoder.load_state_dict(state_dict, strict=True, assign=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Qwen3-VL vision encoder load did not match strictly: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}."
        )
    return vision_encoder.to(dtype=dtype)


def _load_vision_subfolder_state_dict(checkpoint_path: pathlib.Path) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Loading sharded safetensors vision weights requires safetensors.") from exc

    files_to_keys = _checkpoint_vision_subfolder_files(checkpoint_path)
    state_dict: dict[str, torch.Tensor] = {}
    for filename, keys in sorted(files_to_keys.items()):
        shard_path = checkpoint_path / filename
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            for key in sorted(keys):
                state_dict[key] = shard.get_tensor(key).detach().cpu().contiguous()

    if not state_dict:
        raise RuntimeError(
            f"No vision encoder tensors found under {VISION_ENCODER_CHECKPOINT_SUBFOLDER}/. "
            "If the source checkpoint has no Qwen3-VL visual weights (e.g. a vision-generation-only "
            "post-training checkpoint), pass --skip-vision-encoder to export without vision_encoder/."
        )
    return state_dict


def _load_reasoner_vision_state_dict(reasoner_path: pathlib.Path) -> dict[str, torch.Tensor]:
    reasoner = SafetensorsCheckpoint(reasoner_path)
    prefix, names = select_visual_checkpoint_tensors(reasoner.tensor_names)
    if not names:
        raise ValueError(f"No vision weights found in {reasoner_path}.")
    return {name.removeprefix(prefix): tensor for name, tensor in reasoner.load_many(names).items()}


def _load_vision_encoder(
    checkpoint_path: pathlib.Path,
    source_model: Any | None,
    model_name_or_path: str,
    dtype: torch.dtype,
    *,
    reasoner_snapshot: bool = False,
) -> Any:
    state_dict = _get_source_vision_state_dict(source_model) if source_model is not None else None
    if reasoner_snapshot:
        state_dict = _load_reasoner_vision_state_dict(checkpoint_path)
    elif state_dict is not None:
        log.info("Extracting Qwen3-VL vision encoder weights from loaded source model …")
    else:
        checkpoint_prefix = next(
            (
                prefix
                for prefix in VISION_ENCODER_CHECKPOINT_PREFIXES
                if _checkpoint_has_weight_prefix(checkpoint_path, prefix)
            ),
            None,
        )
        if checkpoint_prefix is not None:
            log.info(f"Loading Qwen3-VL vision encoder weights from {checkpoint_path} …")
            state_dict = _load_prefixed_safetensors_state_dict(checkpoint_path, checkpoint_prefix)
        else:
            log.info(f"Loading Qwen3-VL vision encoder weights from {checkpoint_path}/vision_encoder …")
            state_dict = _load_vision_subfolder_state_dict(checkpoint_path)
    log.info(f"Building Qwen3-VL vision encoder from {model_name_or_path} …")
    return _build_vision_encoder(state_dict, model_name_or_path, dtype)


class _MetadataVideoTokenizer(VideoTokenizerInterface):
    """Expose video-tokenizer metadata without loading the source VAE."""

    def __init__(
        self,
        latent_ch: int,
        spatial_compression_factor: int,
        temporal_compression_factor: int,
        chunk_duration: int,
        causal: bool,
    ) -> None:
        self._latent_ch = latent_ch
        self._spatial_compression_factor = spatial_compression_factor
        self._temporal_compression_factor = temporal_compression_factor
        self._chunk_duration = chunk_duration
        self._causal = causal

    def reset_dtype(self) -> None:
        pass

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("The metadata-only converter tokenizer cannot encode media.")

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("The metadata-only converter tokenizer cannot decode media.")

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // self._temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: Any) -> int:
        del kwargs
        return (num_latent_frames - 1) * self._temporal_compression_factor + 1

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def spatial_resolution(self) -> int:
        return 512

    @property
    def pixel_chunk_duration(self) -> int:
        return self._chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self.get_latent_num_frames(self._chunk_duration)

    @property
    def latent_ch(self) -> int:
        return self._latent_ch


@contextlib.contextmanager
def _skip_source_tokenizer_load() -> Iterator[None]:
    # Metadata-only streaming export does not construct the training pipeline
    # or need its dataset dependencies in the inference image.
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline as OmniMoTModel

    original_set_up_tokenizers = OmniMoTModel.set_up_tokenizers

    def set_up_tokenizers_without_source_checkpoints(self: OmniMoTModel) -> None:
        source_tokenizer = self.config.tokenizer
        source_tokenizer_target = str(source_tokenizer.get("_target_", ""))
        skip_video_tokenizer = "Wan2pt2VAEInterface" in source_tokenizer_target
        skip_sound_tokenizer = bool(getattr(self.config, "sound_gen", False))
        original_video_tokenizer = source_tokenizer
        original_sound_gen = self.config.sound_gen
        if skip_video_tokenizer:
            self.config.tokenizer = {
                "_target_": f"{__name__}._MetadataVideoTokenizer",
                "latent_ch": int(self.config.state_ch),
                "spatial_compression_factor": int(source_tokenizer.get("spatial_compression_factor", 16)),
                "temporal_compression_factor": int(source_tokenizer.get("temporal_compression_factor", 4)),
                "chunk_duration": int(source_tokenizer.get("chunk_duration", 93)),
                "causal": bool(source_tokenizer.get("causal", True)),
            }
        if skip_sound_tokenizer:
            self.config.sound_gen = False
        original_lidar_tokenizer = self.config.lidar_tokenizer
        # Weight conversion does not encode or decode LiDAR; preserve its config for later export.
        self.config.lidar_tokenizer = None
        try:
            return original_set_up_tokenizers(self)
        finally:
            self.config.tokenizer = original_video_tokenizer
            self.config.sound_gen = original_sound_gen
            self.config.lidar_tokenizer = original_lidar_tokenizer

    OmniMoTModel.set_up_tokenizers = set_up_tokenizers_without_source_checkpoints
    try:
        yield
    finally:
        OmniMoTModel.set_up_tokenizers = original_set_up_tokenizers


def _validate_edge_action_pipeline_support(transformer_cls: type = Cosmos3OmniTransformer) -> None:
    pipeline_params = inspect.signature(Cosmos3OmniPipeline.__call__).parameters
    required_params = {"action", "action_latents"}
    missing_params = sorted(required_params - set(pipeline_params))
    transformer_params = inspect.signature(transformer_cls.__init__).parameters
    required_transformer_params = {
        "action_gen",
        "action_dim",
        "num_embodiment_domains",
    }
    missing_transformer_params = sorted(required_transformer_params - set(transformer_params))
    if missing_params or missing_transformer_params:
        details = []
        if missing_params:
            details.append(f"pipeline call parameters {missing_params}")
        if missing_transformer_params:
            details.append(f"transformer constructor parameters {missing_transformer_params}")
        raise RuntimeError(
            "The checkpoint has action generation weights, but the checked-out Diffusers main does not provide "
            "the action-enabled Cosmos3 pipeline/transformer API (missing "
            f"{'; '.join(details)}). Use the merged action-enabled Diffusers main before converting an Edge "
            "policy checkpoint; this converter does not drop action weights."
        )


def _resolve_edge_reasoner_path(args, exported_checkpoint_path: pathlib.Path | None = None) -> pathlib.Path:
    if args.reasoner_path is not None:
        reasoner_path = pathlib.Path(args.reasoner_path).expanduser().absolute()
    elif exported_checkpoint_path is not None and (exported_checkpoint_path / "edge_reasoner").is_dir():
        reasoner_path = exported_checkpoint_path / "edge_reasoner"
    else:
        from huggingface_hub import snapshot_download

        print(
            "Downloading the pinned Cosmos3 Edge reasoner snapshot "
            f"({args.reasoner_repo_id}@{args.reasoner_revision}) …"
        )
        reasoner_path = pathlib.Path(
            snapshot_download(
                repo_id=args.reasoner_repo_id,
                revision=args.reasoner_revision,
                allow_patterns=[*COSMOS3_EDGE_REASONER_METADATA_FILES, "*.safetensors", "vision_encoder/*.safetensors"],
            )
        )

    if not reasoner_path.is_dir():
        raise FileNotFoundError(f"Cosmos3 Edge reasoner directory not found: {reasoner_path}")

    missing_files = [
        filename
        for filename in COSMOS3_EDGE_REASONER_METADATA_FILES + (COSMOS3_EDGE_REASONER_INDEX_FILE,)
        if filename != "processor_config.json" and not (reasoner_path / filename).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(f"Cosmos3 Edge reasoner at {reasoner_path} is missing required files: {missing_files}")
    source_index = _load_json(reasoner_path / COSMOS3_EDGE_REASONER_INDEX_FILE)
    source_weight_map = source_index.get("weight_map", {})
    referenced_shards = {str(shard) for shard in source_weight_map.values()}
    missing_shards = [filename for filename in referenced_shards if not (reasoner_path / filename).is_file()]
    if missing_shards:
        raise FileNotFoundError(
            f"Cosmos3 Edge reasoner at {reasoner_path} is missing weight shards: {sorted(missing_shards)}"
        )
    vision_keys = {key for key in source_weight_map if key.startswith(("model.visual.", "model.projector."))}
    vision_shards = {source_weight_map[key] for key in vision_keys}
    missing_vision_shards = [filename for filename in vision_shards if not (reasoner_path / filename).is_file()]
    if not vision_keys or missing_vision_shards:
        raise FileNotFoundError(
            f"Cosmos3 Edge reasoner at {reasoner_path} has invalid vision assets: "
            f"vision_keys={len(vision_keys)}, missing_shards={missing_vision_shards}"
        )
    return reasoner_path


def _load_json(path: pathlib.Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(payload: dict, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def _native_edge_text_config(source_config: dict) -> dict:
    """Express the source text layout as standard Edge decoder blocks."""
    source_rope_parameters = source_config.get("rope_parameters") or {}
    source_layer_count = int(source_config.get("num_hidden_layers", 28))
    if source_config.get("model_type") == "nemotron_h":
        if source_layer_count % 2:
            raise ValueError(f"Legacy Nemotron Edge text layer count must be even, got {source_layer_count}.")
        source_layer_count //= 2
    native_config = {
        "model_type": "cosmos3_edge_text",
        "num_hidden_layers": source_layer_count,
        "hidden_act": source_config.get("hidden_act", source_config.get("mlp_hidden_act", "relu2")),
        "rms_norm_eps": source_config.get("rms_norm_eps", source_config.get("layer_norm_epsilon", 1e-5)),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": source_rope_parameters.get("rope_theta", source_config.get("rope_theta", 100_000_000.0)),
            "mrope_section": source_rope_parameters.get(
                "mrope_section", source_config.get("mrope_section", [24, 20, 20])
            ),
        },
    }
    for key in (
        "attention_bias",
        "attention_dropout",
        "bos_token_id",
        "dtype",
        "eos_token_id",
        "head_dim",
        "hidden_size",
        "initializer_range",
        "intermediate_size",
        "max_position_embeddings",
        "mlp_bias",
        "num_attention_heads",
        "num_key_value_heads",
        "pad_token_id",
        "use_cache",
        "vocab_size",
    ):
        if key in source_config:
            native_config[key] = source_config[key]
    return native_config


def _native_edge_projector_config(source_config: dict) -> dict:
    merger_intermediate_size = source_config.get("merger_intermediate_size")
    if merger_intermediate_size is None:
        merger_intermediate_size = source_config.get("merger_intermedia")
    if merger_intermediate_size is None:
        raise ValueError(
            "Cosmos3 Edge projector config must define `merger_intermediate_size` "
            "(or the legacy `merger_intermedia` alias)."
        )
    return {
        "model_type": "cosmos3_edge_projector",
        "input_hidden_size": source_config["input_hidden_size"],
        "merger_intermediate_size": merger_intermediate_size,
        "out_hidden_size": source_config["out_hidden_size"],
        "spatial_merge_size": source_config["spatial_merge_size"],
        "use_postshuffle_norm": source_config["use_postshuffle_norm"],
    }


def _native_edge_vision_config(source_config: dict) -> dict:
    native_config = {"model_type": "cosmos3_edge_vision"}
    for key in (
        "attention_dropout",
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "layer_norm_eps",
        "num_attention_heads",
        "num_channels",
        "num_hidden_layers",
        "num_patches",
        "patch_size",
        "spatial_merge_size",
    ):
        if key in source_config:
            native_config[key] = source_config[key]
    return native_config


def _native_edge_config(source_config: dict) -> dict:
    native_config = {
        key: value
        for key, value in source_config.items()
        if key not in {"architectures", "auto_map", "model_type", "projector_config", "text_config", "vision_config"}
    }
    native_config["architectures"] = ["Cosmos3EdgeForConditionalGeneration"]
    native_config["model_type"] = "cosmos3_edge"
    native_config["allow_patterns_overrides"] = ["*/*.safetensors"]
    native_config["text_config"] = _native_edge_text_config(source_config["text_config"])
    native_config["vision_config"] = _native_edge_vision_config(source_config["vision_config"])

    projector_config = _native_edge_projector_config(source_config["projector_config"])
    native_config["projector_config"] = projector_config
    native_config["vision_config"].setdefault("spatial_merge_size", projector_config["spatial_merge_size"])
    if projector_config["input_hidden_size"] != native_config["vision_config"]["hidden_size"]:
        raise ValueError("Edge projector input size must match the vision tower hidden size.")
    if projector_config["out_hidden_size"] != native_config["text_config"]["hidden_size"]:
        raise ValueError("Edge projector output size must match the text tower hidden size.")
    if projector_config["use_postshuffle_norm"]:
        raise ValueError("The native Cosmos3 Edge architecture only supports pre-shuffle projector normalization.")
    native_config["projector_hidden_size"] = projector_config["merger_intermediate_size"]
    return native_config


def _native_edge_tokenizer_config(source_config: dict) -> dict:
    native_config = dict(source_config)
    native_config["return_mm_token_type_ids"] = True
    return native_config


def _build_edge_processor_config(reasoner_path: pathlib.Path) -> dict:
    """Build current Edge processor metadata from an older reasoner export."""
    image_config = _normalize_edge_preprocessor_config(
        _load_json(reasoner_path / "preprocessor_config.json"),
        processor_type_key="image_processor_type",
        processor_type="Cosmos3EdgeImageProcessor",
    )
    video_config = _normalize_edge_preprocessor_config(
        _load_json(reasoner_path / "video_preprocessor_config.json"),
        processor_type_key="video_processor_type",
        processor_type="Cosmos3EdgeVideoProcessor",
    )
    video_config["return_metadata"] = True
    return {"processor_class": "Cosmos3EdgeProcessor", "image_processor": image_config, "video_processor": video_config}


def _normalize_edge_preprocessor_config(
    config: dict[str, Any],
    processor_type_key: str,
    processor_type: str,
) -> dict[str, Any]:
    """Map legacy reasoner preprocessing metadata to the native Edge processor."""
    normalized_config = json.loads(json.dumps(config))
    normalized_config.pop("auto_map", None)
    normalized_config["processor_class"] = "Cosmos3EdgeProcessor"
    normalized_config[processor_type_key] = processor_type
    return normalized_config


def _write_edge_vision_encoder(
    reasoner_path: pathlib.Path,
    output_dir: pathlib.Path,
    source_weight_map: dict[str, str],
) -> None:
    vision_keys = {key for key in source_weight_map if key.startswith(("model.visual.", "model.projector."))}
    vision_shards = {source_weight_map[key] for key in vision_keys}
    if len(vision_shards) != 1:
        raise RuntimeError(f"Edge visual tensors unexpectedly span shards: {sorted(vision_shards)}")

    vision_dir = output_dir / "vision_encoder"
    vision_dir.mkdir(parents=True, exist_ok=True)
    vision_path = vision_dir / "model.safetensors"
    print(f"Copying {len(vision_keys)} Cosmos3 Edge vision/projector tensors to {vision_path} …")
    source_vision_path = reasoner_path / next(iter(vision_shards))
    from safetensors import safe_open
    from safetensors.torch import save_file

    vision_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(source_vision_path), framework="pt", device="cpu") as source_file:
        for key in source_file.keys():
            if key in vision_keys:
                vision_tensors[key] = source_file.get_tensor(key)
    if set(vision_tensors) != vision_keys:
        missing_keys = sorted(vision_keys - set(vision_tensors))
        raise RuntimeError(f"Missing Edge vision/projector tensors while writing {vision_path}: {missing_keys}")
    save_file(vision_tensors, str(vision_path), metadata={"format": "pt"})
    # This is an auxiliary shard consumed through the root safetensors index;
    # it is not a standalone Diffusers component. Do not leave a stale legacy
    # config beside it when converting into an existing output directory.
    (vision_dir / "config.json").unlink(missing_ok=True)


def _write_diffusers_safetensors_index(output_dir: pathlib.Path) -> None:
    """Write the existing Edge root index over shared component shards."""
    metadata = {"total_size": 0}
    weight_map: dict[str, str] = {}
    for subdir in ("transformer", "vision_encoder"):
        component_dir = output_dir / subdir
        if not component_dir.is_dir():
            continue
        for safetensors_path in sorted(component_dir.glob("*.safetensors")):
            with safetensors_path.open("rb") as file:
                header_size = struct.unpack("<Q", file.read(8))[0]
                header = json.loads(file.read(header_size).decode("utf-8"))
            relative_path = f"{subdir}/{safetensors_path.name}"
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                if not _is_edge_shared_diffusers_key(name):
                    continue
                if name in weight_map:
                    raise ValueError(f"Key {name} already exists in the Diffusers weight map.")
                metadata["total_size"] += info["data_offsets"][1] - info["data_offsets"][0]
                weight_map[name] = relative_path

    if not weight_map:
        raise FileNotFoundError(f"No Diffusers safetensors were found under {output_dir}.")
    _save_json(
        {"metadata": metadata, "weight_map": weight_map},
        output_dir / COSMOS3_EDGE_REASONER_INDEX_FILE,
    )


def _is_edge_shared_diffusers_key(name: str) -> bool:
    """Return whether a Diffusers key belongs in the existing Edge root index."""
    if name.startswith("model."):
        return True
    if name in {"embed_tokens.weight", "lm_head.weight", "norm.weight"}:
        return True
    if not name.startswith("layers."):
        return False
    generator_markers = (
        ".input_layernorm_moe_gen.",
        ".post_attention_layernorm_moe_gen.",
        ".mlp_moe_gen.",
        ".self_attn.add_",
        ".self_attn.norm_added_",
        ".self_attn.to_add_out.",
    )
    return not any(marker in name for marker in generator_markers)


def _copy_edge_reasoner_metadata(reasoner_path: pathlib.Path, output_dir: pathlib.Path) -> None:
    """Copy Edge metadata and its vision sidecar into a Diffusers repository."""
    print(f"Writing the shared Cosmos3 Edge metadata into {output_dir} …")
    source_index = _load_json(reasoner_path / COSMOS3_EDGE_REASONER_INDEX_FILE)
    for filename in COSMOS3_EDGE_REASONER_METADATA_FILES:
        if filename == "config.json":
            continue
        if filename == "preprocessor_config.json":
            _save_json(
                _normalize_edge_preprocessor_config(
                    _load_json(reasoner_path / filename),
                    processor_type_key="image_processor_type",
                    processor_type="Cosmos3EdgeImageProcessor",
                ),
                output_dir / filename,
            )
            continue
        if filename == "video_preprocessor_config.json":
            _save_json(
                _normalize_edge_preprocessor_config(
                    _load_json(reasoner_path / filename),
                    processor_type_key="video_processor_type",
                    processor_type="Cosmos3EdgeVideoProcessor",
                )
                | {"return_metadata": True},
                output_dir / filename,
            )
            continue
        if filename == "processor_config.json" and not (reasoner_path / filename).is_file():
            _save_json(_build_edge_processor_config(reasoner_path), output_dir / filename)
            continue
        if filename == "tokenizer_config.json":
            _save_json(_native_edge_tokenizer_config(_load_json(reasoner_path / filename)), output_dir / filename)
            continue
        shutil.copy2(reasoner_path / filename, output_dir / filename)

    for filename in (
        "configuration_nemotron_siglip2_h.py",
        "modeling_cosmos3_edge_omni.py",
        "modeling_nemotron_siglip2_h.py",
        "processing.py",
    ):
        (output_dir / filename).unlink(missing_ok=True)
    _save_json(_native_edge_config(_load_json(reasoner_path / "config.json")), output_dir / "config.json")
    _write_edge_vision_encoder(reasoner_path, output_dir, source_index["weight_map"])
    for filename in ("00000.safetensors", "00001.safetensors", "model.safetensors"):
        (output_dir / filename).unlink(missing_ok=True)
    _write_diffusers_safetensors_index(output_dir)


def _write_edge_transformer_config(output_dir: pathlib.Path, model_cfg: Any) -> None:
    """Persist Edge fields and the existing multi-axis RoPE format."""
    transformer_config_path = output_dir / "transformer" / "config.json"
    transformer_config = _load_json(transformer_config_path)
    tokenizer_config = _get_config_value(model_cfg, name="tokenizer", default=None)
    temporal_compression_factor = _get_config_value(tokenizer_config, name="temporal_compression_factor", default=None)
    if temporal_compression_factor is None:
        raise ValueError("Cosmos3 Edge export config is missing tokenizer.temporal_compression_factor.")
    transformer_config.update(
        {
            "backbone_type": "cosmos3_edge_nemotron_dense",
            "temporal_compression_factor": int(temporal_compression_factor),
        }
    )
    rope_axes_dim = transformer_config.get("rope_axes_dim")
    if rope_axes_dim is not None:
        transformer_config["rope_scaling"] = {"mrope_section": rope_axes_dim}
    _save_json(transformer_config, transformer_config_path)


def _write_transformer_backbone_type(output_dir: pathlib.Path, backbone_type: str) -> None:
    """Persist an explicit deployment backbone type in the converted transformer config."""
    transformer_config_path = output_dir / "transformer" / "config.json"
    transformer_config = _load_json(transformer_config_path)
    transformer_config["backbone_type"] = backbone_type
    _save_json(transformer_config, transformer_config_path)


def _normalize_edge_model_index(output_dir: pathlib.Path) -> None:
    """Keep Edge pipeline metadata consistent with the existing Hub export."""
    model_index_path = output_dir / "model_index.json"
    model_index = _load_json(model_index_path)
    model_index.update(
        {
            "default_use_system_prompt": False,
            "text_tokenizer": ["transformers", "PreTrainedTokenizerFast"],
            "use_native_flow_schedule": True,
        }
    )
    _save_json(model_index, model_index_path)


def _add_edge_reasoner_to_pipeline(args) -> None:
    output_dir = pathlib.Path(args.output).expanduser().absolute()
    expected_paths = ("model_index.json", "scheduler", "text_tokenizer", "transformer", "vae")
    missing_paths = [str(output_dir / path) for path in expected_paths if not (output_dir / path).exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Expected an existing Cosmos3 Edge Diffusers pipeline before adding its reasoner; "
            f"missing paths: {missing_paths}"
        )

    reasoner_path = _resolve_edge_reasoner_path(args)
    _copy_edge_reasoner_metadata(reasoner_path, output_dir)
    _normalize_edge_model_index(output_dir)
    print("Done.")


class Args(pydantic.BaseModel):
    checkpoint_path: pathlib.Path
    """Path to a Stage-1 HF export or a local DCP or a named non-Edge HF checkpoint."""
    output: str
    """Directory to save the converted diffusers model."""
    save_pipeline: bool = False
    """Save the full pipeline (transformer + VAE + tokenizer + scheduler)."""
    dtype: str = "bf16"
    """Dtype to save the transformer in."""
    sound_tokenizer_path: str | None = None
    """Optional AVAE sound tokenizer checkpoint to save under sound_tokenizer/."""
    sound_tokenizer_config_path: str | None = None
    """Optional AVAE config JSON describing the sound tokenizer architecture."""
    include_sound_tokenizer: bool = False
    """Require saving sound_tokenizer/ even if the source transformer is video-only."""
    vision_encoder_model: str | None = None
    """Optional override for the model used to instantiate model.visual.* weights."""
    skip_vision_encoder: bool = False
    """Do not save vision_encoder/ when saving a full pipeline."""
    distilled_scheduler: Literal["auto", "on", "off"] = "auto"
    """How to export the scheduler for distilled (few-step) checkpoints.

    * auto: export the distilled scheduler when `fixed_step_sampler_config` is present.
    * on: require and always export the distilled scheduler.
    * off: always export the UniPC scheduler.
    """

    include_reasoner: bool = True
    """Include the pinned Edge metadata and vision sidecar in an exported Edge checkpoint."""

    reasoner_repo_id: str = COSMOS3_EDGE_REASONER
    """Hugging Face repository containing the Cosmos3 Edge reasoner checkpoint."""

    reasoner_revision: str = COSMOS3_EDGE_REASONER_REVISION
    """Pinned revision of the Cosmos3 Edge reasoner checkpoint."""

    reasoner_path: pathlib.Path | None = None
    """Optional local reasoner snapshot used for UND and vision weights."""

    copy_edge_reasoner: bool = False
    """Add the shared-weight Edge reasoner to an existing Diffusers pipeline at `output`."""
    backbone_type: str = ""
    """Optional deployment backbone type written into transformer/config.json when non-empty."""

    max_shard_size_gib: pydantic.PositiveFloat = 5_000_000_000 / 1024**3
    """Maximum transformer safetensors shard size in GiB."""

    max_load_size_gib: pydantic.PositiveFloat = 480.0
    """Per-worker staging budget in GiB for whole tensors. Fragment streaming ignores this setting."""


def convert_model_to_diffusers(
    args: Args,
    model_dict: dict[str, Any] | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    use_ema_weights: bool = True,
    video_vae_path: pathlib.Path | None = None,
    prepare_tokenizers: Callable[[], tuple[pathlib.Path | None, pathlib.Path | None, pathlib.Path | None]]
    | None = None,
    sensor_vae_exports: Sequence[Callable[[], None]] = (),
    exclude_reasoner_weights_from_checkpoint: bool | None = None,
) -> dict | None:
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]

    if args.copy_edge_reasoner:
        _add_edge_reasoner_to_pipeline(args)
        return

    sound_tokenizer_path = (
        pathlib.Path(args.sound_tokenizer_path).expanduser().absolute() if args.sound_tokenizer_path else None
    )
    sound_tokenizer_config_path = (
        pathlib.Path(args.sound_tokenizer_config_path).expanduser().absolute()
        if args.sound_tokenizer_config_path
        else None
    )

    def validate_sound_paths(path: pathlib.Path | None, config_path: pathlib.Path | None) -> None:
        if args.include_sound_tokenizer and path is None:
            raise ValueError("Sound tokenizer output was requested, but --sound-tokenizer-path was not provided.")
        if path is not None and not path.exists():
            raise FileNotFoundError(f"Sound tokenizer checkpoint not found: {path}")
        if config_path is not None and not config_path.exists():
            raise FileNotFoundError(f"Sound tokenizer config not found: {config_path}")

    deployment_only_source = exclude_reasoner_weights_from_checkpoint is not None
    if deployment_only_source:
        assert args.save_pipeline
        if rank == 0:
            # Validate the paths after downloading the tokenizers during the UND copy.
            assert prepare_tokenizers is not None
    else:
        validate_sound_paths(sound_tokenizer_path, sound_tokenizer_config_path)

    checkpoint_path = args.checkpoint_path
    manifest_path = find_causal_manifest(checkpoint_path)
    causal_manifest = load_causal_manifest(manifest_path) if manifest_path is not None else None
    if causal_manifest is not None and not args.save_pipeline:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual conversion requires save_pipeline=True to publish model_index.json."
        )
    is_dcp = (checkpoint_path / ".metadata").is_file()
    is_edge_model = _is_edge_exported_checkpoint(checkpoint_path)
    edge_reasoner_path = None
    if is_edge_model and args.include_reasoner:
        if not args.save_pipeline:
            raise ValueError(
                "Including the Cosmos3 Edge reasoner requires --save-pipeline so the native Transformers "
                "repository can be written alongside the Diffusers components."
            )
        edge_reasoner_path = _resolve_edge_reasoner_path(args, exported_checkpoint_path=checkpoint_path)
    stream_reasoner_path = (
        args.reasoner_path.expanduser().absolute() if is_dcp and args.reasoner_path is not None else None
    )
    if stream_reasoner_path is not None and not stream_reasoner_path.is_dir():
        raise FileNotFoundError(f"Reasoner checkpoint directory not found: {stream_reasoner_path}")
    if deployment_only_source and stream_reasoner_path is None:
        raise ValueError("Direct deployment export requires the original reasoner checkpoint for vision weights.")

    # G2b (RF-032-4 section 41.4): the retired HF wrapper's meta-device instantiation goes through tools/export/source_model --
    # the same facts derived from the configuration document, nothing instantiated. Legacy: Cosmos3OmniConfig.from_pretrained /
    # Cosmos3OmniConfig(model=...) with the inference parallelism / compile / quantization blocks set, then
    # Cosmos3OmniModel(source_config).model under _skip_source_tokenizer_load(), init_empty_weights() and (main 1e411d46cb9)
    # architecture_only_model_construction() -- the surrogate instantiates nothing, so that construction scope is subsumed.
    log.info("Deriving the source architecture from its configuration document …")
    source_document = (
        source_model.source_model_dict(checkpoint_path) if model_dict is None else copy.deepcopy(model_dict)
    )
    _tmp = source_model.source_architecture(source_document)

    # Extract architecture config without materializing source checkpoint weights.
    lidar2llm = getattr(_tmp.net, "lidar2llm", None)
    llm2lidar = getattr(_tmp.net, "llm2lidar", None)
    if _tmp.config.lidar_state_ch is not None and (lidar2llm is None or llm2lidar is None):
        raise ValueError("Joint checkpoint is missing LiDAR input/output projections.")
    rig_view_embed = getattr(_tmp.net, "rig_view_embed", None)
    # The language model may carry a nested VL config (e.g. Qwen3VLConfig);
    # the text-model fields read below live on its text config.
    lm_cfg = _tmp.net.language_model.config.get_text_config()
    net_cfg = _tmp.net.config
    model_cfg = _tmp.config
    gen_kv_delta_rank = getattr(net_cfg.vlm_config, "gen_kv_delta_rank", None)
    gen_kv_delta_lambda = getattr(net_cfg.vlm_config, "gen_kv_delta_lambda", 1.0)
    excludes_reasoner_weights = exclude_reasoner_weights_from_checkpoint
    if excludes_reasoner_weights is None:
        excludes_reasoner_weights = bool(
            _get_config_value(model_cfg, name="exclude_reasoner_weights_from_checkpoint", default=False)
        )
    if is_dcp and excludes_reasoner_weights and stream_reasoner_path is None:
        raise ValueError("The DCP excludes reasoner weights; provide --reasoner-path with the matching checkpoint.")
    # External reasoner assets may still supply vision weights, but only supply
    # transformer UND weights when the training checkpoint intentionally omits them.
    transformer_reasoner_path = stream_reasoner_path if excludes_reasoner_weights else None
    patch_latent_dim = _tmp.net.patch_latent_dim
    hidden_size = _tmp.net.hidden_size
    num_attention_heads = _tmp.net.num_heads
    num_key_value_heads = _tmp.net.num_und_kv_heads
    head_dim = _tmp.net.head_dim
    num_hidden_layers = _tmp.net.num_hidden_layers
    latent_patch_size = _tmp.net.latent_patch_size
    latent_channel = _tmp.net.latent_channel
    timestep_scale = _tmp.net.timestep_scale
    base_fps = int(net_cfg.base_fps)
    enable_fps_modulation = net_cfg.enable_fps_modulation
    max_action_dim = _tmp.config.max_action_dim
    unified_3d_mrope_reset_spatial_ids = _tmp.config.diffusion_expert_config.unified_3d_mrope_reset_spatial_ids
    unified_3d_mrope_temporal_modality_margin = (
        _tmp.config.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin
    )
    action_proj_in = getattr(_tmp.net, "action2llm", None)
    if action_proj_in is None:
        action_proj_in = getattr(_tmp.net, "action_proj_in", None)
    action_proj_out = getattr(_tmp.net, "llm2action", None)
    if action_proj_out is None:
        action_proj_out = getattr(_tmp.net, "action_proj_out", None)
    action_modality_embed = getattr(_tmp.net, "action_modality_embed", None)
    has_action_projection_weights = any(
        module is not None for module in (action_proj_in, action_proj_out, action_modality_embed)
    )
    action_gen = bool(
        _get_config_value(net_cfg, model_cfg, name="action_gen", default=False) or has_action_projection_weights
    )
    diffusion_expert_cfg = _get_config_value(model_cfg, name="diffusion_expert_config", default=None)
    enable_action_modality_embedding = bool(
        _get_config_value(
            net_cfg,
            diffusion_expert_cfg,
            name="enable_action_modality_embedding",
            default=True,
        )
    )
    action_dim = _get_config_value(net_cfg, model_cfg, name="action_dim", default=None)
    if action_dim is None and action_proj_in is not None:
        action_dim = getattr(action_proj_in, "input_size", None)
    if action_dim is None:
        action_dim = max_action_dim
    action_io_projector_type = _get_config_value(
        net_cfg,
        model_cfg,
        name="action_io_projector_type",
        default="domain_aware",
    )
    shared_slot_action = shared_slot_action_export_config(model_cfg)
    num_embodiment_domains = int(_get_config_value(net_cfg, model_cfg, name="num_embodiment_domains", default=32))
    if causal_manifest is not None:
        # The loaded model is ground truth. A manifest that disagrees with it
        # describes some other checkpoint — fail here, before any output is
        # written, rather than shipping a self-inconsistent artifact.
        tokenizer_cfg = _get_config_value(model_cfg, name="tokenizer", default=None)
        validate_manifest_against_checkpoint(
            causal_manifest,
            derived={
                "fixed_step_sampler_config": _resolve_fixed_step_sampler_config(model_cfg),
                "base_fps": base_fps,
                "enable_fps_modulation": enable_fps_modulation,
                "temporal_modality_margin": unified_3d_mrope_temporal_modality_margin,
                "reset_spatial_ids": unified_3d_mrope_reset_spatial_ids,
                "max_action_dim": max_action_dim,
                "action_dim": action_dim,
                "num_embodiment_domains": num_embodiment_domains,
                "latent_patch_size": latent_patch_size,
                "temporal_compression_factor": _get_config_value(
                    tokenizer_cfg, name="temporal_compression_factor", default=None
                ),
                "spatial_compression_factor": _get_config_value(
                    tokenizer_cfg, name="spatial_compression_factor", default=None
                ),
                "joint_attn_implementation": _get_config_value(
                    net_cfg, model_cfg, name="joint_attn_implementation", default=None
                ),
                "video_temporal_causal": _get_config_value(
                    net_cfg, model_cfg, name="video_temporal_causal", default=None
                ),
                "teacher_forcing_frames_per_chunk": _get_config_value(
                    net_cfg,
                    model_cfg,
                    name="teacher_forcing_frames_per_chunk",
                    default=None,
                ),
                "action_gen": action_gen,
                "teacher_forcing_replay_policy": _get_config_value(
                    model_cfg, name="teacher_forcing_replay_policy", default=None
                ),
                "transfer_control_attention_mode": _get_config_value(
                    net_cfg, model_cfg, name="transfer_control_attention_mode", default=None
                ),
            },
        )
    sound2llm = getattr(_tmp.net, "sound2llm", None)
    llm2sound = getattr(_tmp.net, "llm2sound", None)
    sound_modality_embed = getattr(_tmp.net, "sound_modality_embed", None)
    has_sound_projection_weights = any(module is not None for module in (sound2llm, llm2sound, sound_modality_embed))
    sound_gen = bool(
        _get_config_value(net_cfg, model_cfg, name="sound_gen", default=False) or has_sound_projection_weights
    )
    sound_dim = _get_config_value(net_cfg, model_cfg, name="sound_dim", default=None)
    if sound_dim is None and sound2llm is not None:
        sound_dim = sound2llm.in_features
    sound_latent_fps = _get_config_value(net_cfg, model_cfg, name="sound_latent_fps", default=25.0)
    enable_input_bias = bool(_get_config_value(net_cfg, model_cfg, name="enable_input_bias", default=True))
    enable_sound_modality_embedding = bool(
        _get_config_value(net_cfg, diffusion_expert_cfg, name="enable_sound_modality_embedding", default=True)
    )
    sound_base_temporal_compression_factor_value = _get_config_value(
        diffusion_expert_cfg, name="sound_base_temporal_compression_factor", default=None
    )
    sound_base_temporal_compression_factor = (
        int(sound_base_temporal_compression_factor_value)
        if sound_base_temporal_compression_factor_value is not None
        else None
    )
    if sound_gen:
        sound_modules = {"sound2llm": sound2llm, "llm2sound": llm2sound}
        if enable_sound_modality_embedding:
            sound_modules["sound_modality_embed"] = sound_modality_embed
        missing_sound_modules = [name for name, module in sound_modules.items() if module is None]
        if missing_sound_modules:
            raise RuntimeError(
                "Source checkpoint is configured for sound generation but is missing "
                f"sound projection weights: {missing_sound_modules}."
            )
        if sound_dim is None:
            raise RuntimeError("Source checkpoint is configured for sound generation but sound_dim is missing.")
    if action_gen:
        action_modules = {
            "action_proj_in/action2llm": action_proj_in,
            "action_proj_out/llm2action": action_proj_out,
        }
        if enable_action_modality_embedding:
            action_modules["action_modality_embed"] = action_modality_embed
        missing_action_modules = [name for name, module in action_modules.items() if module is None]
        if missing_action_modules:
            raise RuntimeError(
                "Source checkpoint is configured for action generation but is missing "
                f"action projection weights: {missing_action_modules}."
            )

    vlm_config = source_document["config"]["vlm_config"]
    tokenizer_config = vlm_config.get("tokenizer") or {}
    tokenizer_model = tokenizer_config.get("pretrained_model_name") or tokenizer_config.get("tokenizer_type")
    vision_checkpoint_path = stream_reasoner_path or checkpoint_path
    has_vision_encoder_weights = (
        deployment_only_source
        or any(
            _checkpoint_has_weight_prefix(vision_checkpoint_path, prefix)
            for prefix in VISION_ENCODER_CHECKPOINT_PREFIXES
        )
        or bool(_checkpoint_vision_subfolder_files(vision_checkpoint_path))
    )
    vision_gen = bool(
        _get_config_value(net_cfg, model_cfg, name="vision_gen", default=False) or has_vision_encoder_weights
    )
    include_vision_encoder = bool(
        args.save_pipeline and vision_gen and not args.skip_vision_encoder and not is_edge_model
    )
    overlap_und = args.save_pipeline and deployment_only_source and transformer_reasoner_path is not None
    load_vision_encoder = partial(
        _load_vision_encoder,
        vision_checkpoint_path,
        None,
        args.vision_encoder_model or tokenizer_model or vlm_config.get("model_name") or DEFAULT_VISION_ENCODER_MODEL,
        dtype,
        reasoner_snapshot=deployment_only_source,
    )
    vision_encoder = None
    if include_vision_encoder and rank == 0 and not overlap_und:
        vision_encoder = load_vision_encoder()
    elif args.save_pipeline and vision_gen and args.skip_vision_encoder:
        log.info("Skipping vision_encoder/ save because --skip-vision-encoder was set.")
    source_vlm_config = _get_config_value(model_cfg, name="vlm_config", default=None)
    source_model_instance = _get_config_value(source_vlm_config, name="model_instance", default=None)
    source_vlm_instance_config = _get_config_value(source_model_instance, name="config", default=None)
    gen_num_key_value_heads = _get_config_value(
        source_vlm_instance_config, name="gen_num_key_value_heads", default=num_key_value_heads
    )
    hidden_act = _get_config_value(lm_cfg, name="hidden_act", default=None)
    if hidden_act is None:
        hidden_act = _get_config_value(lm_cfg, name="mlp_hidden_act", default="silu")
    qk_norm_for_text = bool(_get_config_value(source_vlm_instance_config, name="qk_norm_for_text", default=True))
    use_und_k_norm_for_gen = bool(
        _get_config_value(source_vlm_instance_config, name="use_und_k_norm_for_gen", default=False)
    )
    if _get_config_value(lm_cfg, name="num_experts", default=0) or shared_slot_action is not None:
        raise ValueError("This converter supports dense Cosmos3 transformers.")
    resolve_generator_kv_heads(
        num_key_value_heads, gen_num_key_value_heads, is_moe=False
    )
    transformer_cls = Cosmos3OmniTransformer
    transformer_kwargs: dict[str, Any] = {
        "rope_axes_dim": _get_config_value(lm_cfg.rope_scaling, name="mrope_section", default=None),
    }
    log.info(
        "Building Diffusers transformer from exported config: "
        f"hidden_act={hidden_act!r}, qk_norm_for_text={qk_norm_for_text}, "
        f"action_gen={action_gen}, "
        f"action_io_projector_type={action_io_projector_type!r}"
    )

    if action_gen and args.save_pipeline:
        _validate_edge_action_pipeline_support(transformer_cls)

    # Build Diffusers Cosmos3OmniTransformer from the exported HF architecture config.
    log.info(
        "Constructing Cosmos3OmniTransformer "
        f"from {inspect.getfile(inspect.unwrap(transformer_cls.__init__))} "
        f"(module={transformer_cls.__module__})"
    )
    # The public Diffusers 0.39 constructor fixes some architecture options
    # internally. Newer versions expose them as constructor parameters.
    transformer_kwargs.update(
        hidden_act=hidden_act,
        qk_norm_for_text=qk_norm_for_text,
        use_und_k_norm_for_gen=use_und_k_norm_for_gen,
    )
    if transformer_cls is Cosmos3OmniTransformer:
        parameters = inspect.signature(transformer_cls.__init__).parameters
        if not any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            for name in ("hidden_act", "qk_norm_for_text", "use_und_k_norm_for_gen", "rope_axes_dim"):
                if name in transformer_kwargs and name not in parameters:
                    value = transformer_kwargs.pop(name)
                    log.warning(
                        f"Installed Diffusers transformer has no {name} argument. Omitting the exported value {value!r}."
                    )
    with init_empty_weights(), default_rope_in_registry():
        transformer = transformer_cls(
            attention_bias=lm_cfg.attention_bias,
            attention_dropout=lm_cfg.attention_dropout,
            base_fps=base_fps,
            enable_fps_modulation=enable_fps_modulation,
            head_dim=head_dim,
            hidden_size=hidden_size,
            intermediate_size=lm_cfg.intermediate_size,
            latent_channel=latent_channel,
            latent_patch_size=latent_patch_size,
            action_dim=action_dim,
            action_gen=action_gen,
            num_embodiment_domains=num_embodiment_domains,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=num_key_value_heads,
            patch_latent_dim=patch_latent_dim,
            rms_norm_eps=lm_cfg.rms_norm_eps,
            rope_scaling=lm_cfg.rope_scaling,
            rope_theta=lm_cfg.rope_theta,
            sound_dim=sound_dim,
            sound_gen=sound_gen,
            sound_latent_fps=sound_latent_fps,
            timestep_scale=timestep_scale,
            unified_3d_mrope_reset_spatial_ids=unified_3d_mrope_reset_spatial_ids,
            unified_3d_mrope_temporal_modality_margin=unified_3d_mrope_temporal_modality_margin,
            vocab_size=lm_cfg.vocab_size,
            **transformer_kwargs,
        )
    if lidar2llm is not None:
        # The deployment transformer extends the standard Diffusers backbone
        # with two small, unquantized projections. Register them before collecting
        # target metadata so the streaming path validates and saves both tensors.
        transformer.lidar_proj_in = lidar2llm
        transformer.lidar_proj_out = llm2lidar
    if hasattr(_tmp.net, "radar2llm"):
        # Radar projections are supplied by the checkpoint and consumed by the multiview runtime.
        transformer.radar_proj_in = _tmp.net.radar2llm
        transformer.radar_proj_out = _tmp.net.llm2radar
        if hasattr(_tmp.net, "radar_sensor_embed"):
            transformer.radar_sensor_embed = _tmp.net.radar_sensor_embed
    if rig_view_embed is not None:
        # Physical sensor rows added to every camera and LiDAR token. The multiview
        # deployment metadata records which row belongs to which sensor.
        transformer.rig_view_embed = rig_view_embed
    log.info(
        "Constructed Cosmos3OmniTransformer "
        f"from {inspect.getfile(type(transformer))} "
        f"(module={type(transformer).__module__})"
    )
    target_state_dict = dict(transformer.state_dict())
    del (
        _tmp,
        action_proj_in,
        action_proj_out,
        action_modality_embed,
        sound2llm,
        llm2sound,
        sound_modality_embed,
        lidar2llm,
        llm2lidar,
        rig_view_embed,
    )

    transformer = transformer.to(dtype=dtype)

    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if causal_manifest is not None and rank == 0:
        source_inventory = checkpoint_path / "cosmos3_nano_sim_bimanual_expected_weights.json"
        if not source_inventory.is_file():
            raise FileNotFoundError(
                f"Cosmos3-Nano-Sim-Bimanual Stage-1 export is missing its selected EMA inventory: {source_inventory}."
            )
        shutil.copy2(source_inventory, output_dir / source_inventory.name)
        write_expected_diffusers_inventory(output_dir, transformer.state_dict())
    if world_size > 1:
        dist.barrier()

    if is_edge_model and args.save_pipeline and args.skip_vision_encoder:
        log.info("Skipping standalone vision_encoder/ construction; the embedded Edge reasoner owns those weights.")

    fixed_step_sampler_cfg = _resolve_fixed_step_sampler_config(model_cfg)
    if args.distilled_scheduler == "on":
        if fixed_step_sampler_cfg is None:
            raise ValueError(
                "distilled_scheduler='on' was requested, but the checkpoint does not define "
                "`fixed_step_sampler_config`."
            )
        use_distilled_scheduler = True
    elif args.distilled_scheduler == "off":
        if fixed_step_sampler_cfg is not None:
            raise ValueError(
                "distilled_scheduler='off' was requested, but the checkpoint defines "
                "`fixed_step_sampler_config`. Exporting a UniPC scheduler for a distilled "
                "checkpoint produces a broken pipeline (it is trained for the fixed few-step "
                "schedule). Use 'auto' or 'on' instead."
            )
        use_distilled_scheduler = False
    else:
        use_distilled_scheduler = fixed_step_sampler_cfg is not None

    if use_distilled_scheduler and fixed_step_sampler_cfg is not None:
        log.info(
            "Detected distilled checkpoint scheduler config: "
            f"sample_type={fixed_step_sampler_cfg['sample_type']}, t_list={fixed_step_sampler_cfg['t_list']}"
        )

    def save_pipeline_components() -> None:
        if prepare_tokenizers is None:
            video_path, sound_path, sound_config = video_vae_path, sound_tokenizer_path, sound_tokenizer_config_path
        else:
            started = perf_counter()
            video_path, sound_path, sound_config = prepare_tokenizers()
            log.info(f"[RANK {rank}] Prepared tokenizers in {perf_counter() - started:.2f}s.")
            validate_sound_paths(sound_path, sound_config)
        if sound_gen and sound_path is None:
            raise ValueError(
                "The source checkpoint is configured for sound generation, so --sound-tokenizer-path "
                "is required when saving a full pipeline."
            )

        # Match the training prompts even when the Reasoner ships a different chat template.
        tokenizer_source = str(edge_reasoner_path) if is_edge_model else tokenizer_model or DEFAULT_VISION_ENCODER_MODEL
        text_tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if is_edge_model:
            for token in ("<|vision_start|>", "<|vision_end|>"):
                token_id = text_tokenizer.convert_tokens_to_ids(token)
                if token_id is None or token_id < 0 or token_id >= transformer.config.vocab_size:
                    raise ValueError(
                        f"Cosmos3 Edge tokenizer token {token!r} has invalid ID {token_id!r} for "
                        f"vocab_size={transformer.config.vocab_size}."
                    )

        if video_path is not None and not is_edge_model:
            diffusers_vae = _load_native_video_vae(video_path)
        else:
            diffusers_vae = AutoencoderKLWan.from_pretrained(
                WAN_VIDEO_VAE_REPO, subfolder="vae", torch_dtype=torch.bfloat16
            )

        sound_tokenizer = _build_sound_tokenizer(sound_path, sound_config) if sound_path is not None else None

        if use_distilled_scheduler:
            assert fixed_step_sampler_cfg is not None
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
        else:
            # Karras schedule approximating FlowUniPCMultistepScheduler with shift=5, 35 steps.
            # Measured from that schedule: first flow-sigma=0.9998, last flow-sigma=0.1281.
            # EDM sigma = flow_sigma / (1 - flow_sigma), so:
            #   sigma_max = 0.9998 / 0.0002 = 4999  (but capped at 200 to avoid duplicate
            #               integer timesteps from Karras clustering near the top)
            #   sigma_min = 0.1281 / (1 - 0.1281)  = 0.1281 / 0.8719 ≈ 0.147
            scheduler = UniPCMultistepScheduler(
                use_karras_sigmas=True,
                use_flow_sigmas=True,
                prediction_type="flow_prediction",
                sigma_max=200.0,
                sigma_min=0.147,
            )

        # enable_safety_checker=False: constructing the checker imports
        # cosmos_guardrail, which the converter environment does not ship.
        # Consumers can opt back in at load time via
        # Use the pipeline class exported by the checked-out Diffusers main.
        # Keep optional components gated by the constructor signature because
        # the main branch does not expose the legacy sound-tokenizer and safety
        # checker arguments used by older Cosmos3 pipeline implementations.
        pipeline_kwargs: dict[str, Any] = {
            "transformer": transformer,
            "text_tokenizer": text_tokenizer,
            "vae": diffusers_vae,
            "scheduler": scheduler,
        }
        pipeline_parameters = inspect.signature(Cosmos3OmniPipeline.__init__).parameters
        if "sound_tokenizer" in pipeline_parameters:
            pipeline_kwargs["sound_tokenizer"] = sound_tokenizer
        if "enable_safety_checker" in pipeline_parameters:
            pipeline_kwargs["enable_safety_checker"] = False
        pipeline = Cosmos3OmniPipeline(**pipeline_kwargs)
        log.info(f"Saving full pipeline to {output_dir} …")
        pipeline.save_config(str(output_dir))
        transformer_dir = output_dir / "transformer"
        transformer.save_config(str(transformer_dir))
        text_tokenizer.save_pretrained(str(output_dir / "text_tokenizer"))
        diffusers_vae.save_pretrained(str(output_dir / "vae"), safe_serialization=True)
        scheduler.save_pretrained(str(output_dir / "scheduler"))
        if sound_tokenizer is not None:
            sound_tokenizer.save_pretrained(
                str(output_dir / "sound_tokenizer"),
                safe_serialization=True,
            )

    def save_vision_encoder() -> None:
        nonlocal vision_encoder
        if overlap_und:
            vision_encoder = load_vision_encoder()
        assert vision_encoder is not None
        # Not a Cosmos3OmniPipeline component — saved as a sidecar folder for
        # the transformers/vLLM consumers of the exported repository.
        log.info(f"Saving Qwen3-VL vision encoder to {output_dir / 'vision_encoder'} …", rank0_only=False)
        vision_encoder.save_pretrained(str(output_dir / "vision_encoder"), safe_serialization=True)
        vision_encoder = None

    # Keep model_index.json and its registered components together on rank 0.
    pipeline_exports = [save_pipeline_components]
    if include_vision_encoder:
        pipeline_exports.append(save_vision_encoder)
    pipeline_exports.extend(sensor_vae_exports)

    if not overlap_und:
        if args.save_pipeline and rank == 0:
            for export_component in pipeline_exports:
                export_component()
                gc.collect()
        if world_size > 1:
            dist.barrier()

    if args.save_pipeline:
        transformer_dir = output_dir / "transformer"
        _stream_transformer_weights(
            checkpoint_path=checkpoint_path,
            output_dir=transformer_dir,
            target_state_dict=target_state_dict,
            dtype=dtype,
            reasoner_path=transformer_reasoner_path,
            use_ema_weights=use_ema_weights,
            max_shard_size=int(args.max_shard_size_gib * 1024**3),
            max_load_size=int(args.max_load_size_gib * 1024**3),
            gen_kv_delta_rank=gen_kv_delta_rank,
            gen_kv_delta_lambda=gen_kv_delta_lambda,
            use_stage1_reasoner_mapping=deployment_only_source,
            stream_fragments=deployment_only_source,
            pipeline_exports=pipeline_exports if overlap_und else (),
            rank=rank,
            world_size=world_size,
        )
        if is_edge_model and rank == 0:
            assert edge_reasoner_path is not None
            _copy_edge_reasoner_metadata(edge_reasoner_path, output_dir)
            _normalize_edge_model_index(output_dir)
            _write_edge_transformer_config(output_dir, model_cfg)
        elif args.backbone_type and rank == 0:
            _write_transformer_backbone_type(output_dir, args.backbone_type)
    else:
        if rank == 0:
            log.info(f"Saving transformer to {output_dir} …")
            transformer.save_config(str(output_dir))
        if world_size > 1:
            dist.barrier()
        _stream_transformer_weights(
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            target_state_dict=target_state_dict,
            dtype=dtype,
            reasoner_path=transformer_reasoner_path,
            use_ema_weights=True,
            max_shard_size=int(args.max_shard_size_gib * 1024**3),
            max_load_size=int(args.max_load_size_gib * 1024**3),
            gen_kv_delta_rank=gen_kv_delta_rank,
            gen_kv_delta_lambda=gen_kv_delta_lambda,
            rank=rank,
            world_size=world_size,
        )
        if sound_tokenizer_path is not None and rank == 0:
            log.info("Skipping sound_tokenizer/ save because --save-pipeline was not set.")
        if vision_gen and not args.skip_vision_encoder and rank == 0:
            log.info("Skipping vision_encoder/ save because --save-pipeline was not set.")

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        log.info("Done.")
    return {
        "complementary_kv": {
            "folded": gen_kv_delta_rank is not None,
            "rank": gen_kv_delta_rank,
            "scale": gen_kv_delta_lambda,
            "dtype": str(dtype).removeprefix("torch."),
        }
    }
