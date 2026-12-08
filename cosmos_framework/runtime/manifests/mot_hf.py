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

"""Published Nano, Super and Edge construction over explicit HF metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import torch

    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.configs.base.defaults.multiview_attention import MultiviewAttentionConfig
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
    from cosmos_framework.parallelism.mesh import ParallelDims


def published_model_family(
    source_config: Mapping[str, Any], architecture: Mapping[str, Any]
) -> Literal["qwen3_vl", "nemotron"]:
    """Resolve only supported published backbones, without evaluating targets."""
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
    text_config = source_config.get("text_config", {})
    declarations = {
        "transformer.backbone_type": architecture.get("backbone_type"),
        "transformer.model_type": architecture.get("model_type"),
        "config.model_type": source_config.get("model_type"),
        "config.text_config.model_type": text_config.get("model_type") if isinstance(text_config, Mapping) else None,
    }
    resolved = set()
    for field, value in declarations.items():
        if value is None or (field == "config.model_type" and value == "cosmos3_omni"):
            continue
        if not isinstance(value, str) or value not in families:
            raise ValueError(f"Unsupported published architecture: {field}={value!r}.")
        resolved.add(families[value])
    if len(resolved) != 1:
        raise ValueError(f"Missing or conflicting published architecture declarations: {declarations!r}.")
    return "nemotron" if "nemotron" in resolved else "qwen3_vl"


def normalize_published_architecture(
    source_config: Mapping[str, Any], architecture: Mapping[str, Any]
) -> dict[str, Any]:
    """Translate Edge export omissions into canonical VFM constructor defaults.

    Nano/Super retain their explicit metadata. This returns a separate mapping;
    the original snapshot remains available for provenance and serialization.
    """
    family = published_model_family(source_config, architecture)
    normalized = dict(architecture)
    if family == "nemotron":
        defaults = {
            "model_type": "cosmos3_edge_text",
            "qk_norm_for_diffusion": True,
            "use_moe": True,
            "joint_attn_implementation": "two_way",
            "temporal_compression_factor_sound": 1,
            "video_temporal_causal": False,
        }
        for key, value in defaults.items():
            normalized.setdefault(key, value)
        if "dtype" not in normalized:
            text_config = source_config.get("text_config", {})
            for config in (source_config, text_config):
                if isinstance(config, Mapping):
                    dtype = config.get("dtype", config.get("torch_dtype"))
                    if dtype is not None:
                        normalized["dtype"] = dtype
                        break
        if "max_action_dim" not in normalized and "action_dim" in normalized:
            normalized["max_action_dim"] = normalized["action_dim"]
    if (
        "action_dim" in normalized
        and "max_action_dim" in normalized
        and normalized["action_dim"] != normalized["max_action_dim"]
    ):
        raise ValueError("Published action_dim and max_action_dim disagree.")
    return normalized


def published_multiview_attention(saved: Mapping[str, Any]) -> MultiviewAttentionConfig:
    """Bring a published ``model.config.multiview_attention`` block to the shared schema, as the original model does.

    The public export keeps the block as JSON data under alias ``_type`` keys. The original restores ``model.config``
    as a DictConfig, upgrades a saved ``multiview_attention`` in place (the earlier ``decomposed_temporal_window_seconds``
    and frame-count window keys) and normalizes its temporal windows before the attrs config is built
    (``omni_mot_model.py:337``; ``packages/cosmos3/cosmos3/model.py:579-584`` on main). This runs the same two
    helpers over the same DictConfig view and structures the result through the route's own converter, which does not
    read the alias keys. The input mapping is left unchanged.
    """
    from omegaconf import OmegaConf

    from cosmos_framework.configs.base.defaults.multiview_attention import (
        MultiviewAttentionConfig,
        normalize_multiview_temporal_windows,
        upgrade_saved_multiview_attention,
    )
    from cosmos_framework.configs.core.serialization import config_converter

    config = OmegaConf.create(dict(saved))
    upgrade_saved_multiview_attention(config)
    normalize_multiview_temporal_windows(config.mask)
    return config_converter.structure(OmegaConf.to_container(config, resolve=True), MultiviewAttentionConfig)


def _nemotron_text_config(source_config: Mapping[str, Any]) -> dict[str, Any]:
    """Translate native Edge HF names to the existing paired Nemotron config."""
    text = source_config.get("text_config")
    if not isinstance(text, Mapping):
        raise ValueError("Published Edge requires a text_config object.")
    translated = dict(text)
    translated.pop("model_type", None)
    for published, canonical in (("hidden_act", "mlp_hidden_act"), ("rms_norm_eps", "layer_norm_epsilon")):
        if published in translated:
            value = translated.pop(published)
            if canonical in translated and translated[canonical] != value:
                raise ValueError(f"Published Edge {published} and {canonical} disagree.")
            translated[canonical] = value
    rope = translated.pop("rope_parameters", None)
    if rope is not None:
        if not isinstance(rope, Mapping):
            raise ValueError("Published Edge rope_parameters must be an object.")
        translated.setdefault("rope_theta", rope.get("rope_theta", 100_000_000.0))
        translated.setdefault("rope_scaling", {key: value for key, value in rope.items() if key != "rope_theta"})
        if "mrope_section" in rope:
            translated.setdefault("mrope_section", rope["mrope_section"])
    for key, value in source_config.items():
        if key == "tie_word_embeddings" or key.endswith("_token_id"):
            translated[key] = value
    return translated


def published_flex_backend(preference: str) -> Literal["flex_flash", "flex_triton"]:
    """Preserve the older Flex-only automatic policy at the metadata boundary."""
    if preference == "flash":
        return "flex_flash"
    if preference == "triton":
        return "flex_triton"
    if preference != "auto":
        raise ValueError(f"Unsupported historical FlexAttention backend: {preference!r}")

    import torch

    from cosmos_framework.model.attention.flex.torch_backend import flash_backend_unavailable_reason

    # Use the same local device and availability verdict as network construction.
    # Current-schema multiview 'auto' retains its separate maskless-first policy.
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    return "flex_flash" if flash_backend_unavailable_reason(device) is None else "flex_triton"


def build_modelopt_fp8_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.nn.Linear:
    """Construct the canonical FP8 linear; inference owns only loading policy."""
    from cosmos_framework.model.common.modelopt_float8_linear import _ModelOptFloat8Linear

    return _ModelOptFloat8Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)


def parallelize_inference_network(
    model: torch.nn.Module,
    parallel_dims: ParallelDims | None,
    device: torch.device,
    *,
    compile_config: CompileConfig | None = None,
    attention_io_layout: str = "sequence_sharded",
) -> torch.nn.Module:
    """Compose the canonical inference mesh and CP/FSDP/compile policy.

    ``parallel_dims=None`` is the single-device network (no mesh, no CP, no FSDP); the policy then applies
    only the compile switches. ``compile_config=None`` keeps the former uncompiled default.
    ``attention_io_layout`` is the pipeline config's layout at the attention boundary under CP.
    """
    from contextlib import nullcontext

    import torch

    from cosmos_framework.configs.base.defaults.activation_checkpointing import (
        ActivationCheckpointingConfig,
    )
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.runtime.manifests.mot import parallelize_model

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        if parallel_dims is not None:
            parallel_dims.build_meshes(device.type)
            model.parallel_dims = parallel_dims
        return parallelize_model(
            model,
            parallel_dims=parallel_dims,
            compile_config=CompileConfig(enabled=False) if compile_config is None else compile_config,
            ac_config=ActivationCheckpointingConfig(mode="none"),
            attention_io_layout=attention_io_layout,
        )


def build_published_language_model(
    family: str,
    config_dict: Mapping[str, Any],
    *,
    qk_norm_for_text: bool,
    qk_norm_for_diffusion: bool,
    include_visual: bool,
    include_gen_pathway: bool,
    use_und_k_norm_for_gen: bool = False,
) -> torch.nn.Module:
    """Materialize the resolved backbone declaration stored in MoTPipelineConfig."""
    from omegaconf import OmegaConf

    from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM
    from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
    from cosmos_framework.model.mot.unified_mot import Nemotron3DenseVLMoTConfig, Qwen3VLMoTConfig

    # The pipeline owns an OmegaConf value tree. HF configuration constructors
    # expect native nested dictionaries, not DictConfig nodes (which some HF
    # classes otherwise replace with their own large default architecture).
    if OmegaConf.is_config(config_dict):
        config_dict = OmegaConf.to_container(config_dict, resolve=True)

    if family not in ("qwen3_vl", "nemotron"):
        raise ValueError(f"Unsupported published backbone: {family!r}")
    config_class = Qwen3VLMoTConfig if family == "qwen3_vl" else Nemotron3DenseVLMoTConfig
    model_class = Qwen3VLTextForCausalLM if family == "qwen3_vl" else Nemotron3DenseVLTextForCausalLM
    language_config = config_class(
        config_dict,
        qk_norm_for_text=qk_norm_for_text,
        qk_norm_for_diffusion=qk_norm_for_diffusion,
        # Nemotron's separate Siglip2 tower is hydrated after text weights load.
        include_visual=include_visual,
        include_gen_pathway=include_gen_pathway,
    )
    if family == "nemotron":
        language_config.use_und_k_norm_for_gen = use_und_k_norm_for_gen
    return model_class(language_config)


def build_mot_network(
    config: Any,
    *,
    device: str | torch.device = "meta",
) -> Cosmos3VFMNetwork:
    """Build from the same config-to-network projection used by training.

    ``meta`` permits validating the full checkpoint before allocating weights.
    No pretrained weights or tokenizers are loaded by this function. As in the
    original Nano config, the optional reasoner visual tower is disabled by
    default; image/video generation uses the independent VAE codec.
    """
    from types import MethodType

    import torch

    from cosmos_framework.runtime.manifests.mot import (
        bind_reasoner_generation,
        build_model,
        generate_reasoner_text,
    )

    # Match OmniMoTModel.set_precision for the inference construction path.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    with torch.device(device):
        network = build_model(config)
        bind_reasoner_generation(network.language_model)
        # Same non-owning network-level entry that parallelize_model binds on the training route.
        network.generate_reasoner_text = MethodType(generate_reasoner_text, network)
    network = network.to(dtype=getattr(torch, config.precision))
    return network.eval().requires_grad_(False)
