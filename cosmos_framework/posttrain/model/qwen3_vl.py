# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native Qwen3-VL policy adapter and shared family semantics.

The native model classes are imported lazily from ``projects.cosmos3``; this adapter never routes
through posttrain's generic ``HFModel``. This module owns Qwen construction and assembles explicit
lifecycle hooks for native activation checkpointing, FSDP, materialization, and checkpoint loading.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from cosmos_framework.data.sequence_packing.reasoner.true_packing import build_packed_position_ids
from cosmos_framework.posttrain.comm.weight_transfer import BucketPlan, WeightWitnessSpec, WireManifest
from cosmos_framework.posttrain.model.policy_projection import (
    forward_projection,
    projection_vocab_size,
    validate_projection_parallelism,
)
from cosmos_framework.posttrain.model.protocol import VLMPolicyOutput
from cosmos_framework.posttrain.model.sft_source import register_native_sft_source
from cosmos_framework.posttrain.model.tiled_projection import ProjectionRequest, ProjectionScores

if TYPE_CHECKING:
    from cosmos_framework.posttrain.config.model import Qwen3VLModelConfig

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"qwen3_vl", "qwen3_vl_moe"})
NON_MODEL_BATCH_KEYS: frozenset[str] = frozenset(
    {
        "logprob_masks",
        "label_ids",
        "labels",
        "collated",
        "completion_text",
        "completion_token_count",
        "sequence_lengths",
    }
)


@dataclass(frozen=True)
class Qwen3VLBuildHooks:
    """Injectable native lifecycle operations, called in their load-bearing order."""

    model_factory: Callable[[Any], nn.Module] | None = None
    prepare_model: Callable[[nn.Module], None] | None = None
    parallelize: Callable[[nn.Module, Any], None] | None = None
    materialize: Callable[[nn.Module], None] | None = None
    load_weights: Callable[[nn.Module, str, str | None, Any], None] | None = None


def override_qwen3_vl_forward(model: nn.Module) -> None:
    """Compatibility entry point for callers that previously installed the native forward directly."""
    from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import (
        _NATIVE_BACKBONES,
        install_single_vision_forward,
    )

    if (type(model).__module__, type(model).__name__) not in _NATIVE_BACKBONES:
        raise ValueError("Qwen3-VL forward override requires a native Qwen3VLModel or Qwen3VLMoeModel")
    if not getattr(model, "_posttrain_forward_override", False):
        install_single_vision_forward(model)
        model._posttrain_forward_override = True


def _qwen3_vl_causal_mask(
    config: Any,
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor,
    past_key_values: Any | None,
    position_ids: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor | None:
    """Delegate the legacy mask entry point to the framework's native mask builder."""
    from cosmos_framework.model.reasoner.qwen3_vl.utils import create_causal_mask

    return create_causal_mask(
        config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, **kwargs
    )


def validate_qwen3_vl_parallelism(parallel_dims: Any | None, *, projection_backend: str | None = None) -> None:
    """Accept FSDP/HSDP inside one policy WorkerGroup, optionally with context parallelism.

    Both data-parallel axes consume distinct samples. FSDP2 owns gradient averaging over
    ``dp_replicate * dp_shard`` ranks; the framework must not reduce replica gradients again.
    Context parallelism overlays those ranks; ``apply_cp`` validates its model-side constraints.
    """
    validate_projection_parallelism(parallel_dims, setting=projection_backend)
    if parallel_dims is None:
        return
    for axis in ("tp", "ep", "pp", "cfgp"):
        value = int(getattr(parallel_dims, axis, 1))
        if value != 1:
            raise ValueError(
                f"Qwen3-VL policy requires {axis}=1, got {value}; only FSDP2 and context parallelism are supported"
            )
    replicate = int(getattr(parallel_dims, "dp_replicate", 1))
    world_size = int(getattr(parallel_dims, "world_size", 1))
    shard = int(getattr(parallel_dims, "dp_shard", world_size))
    if world_size < 1 or replicate < 1 or shard < 1 or replicate * shard != world_size:
        raise ValueError(
            "Qwen3-VL policy requires positive dp_replicate and dp_shard whose product equals "
            "its WorkerGroup rank width, got "
            f"dp_replicate={replicate}, dp_shard={shard}, world_size={world_size}"
        )


def _native_qwen3_vl_classes(model_type: str) -> tuple[type[Any], type[nn.Module]]:
    """Resolve the vendored upstream config/model classes without eager family imports."""
    if model_type == "qwen3_vl":
        from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import Qwen3VLForConditionalGeneration

        return Qwen3VLConfig, Qwen3VLForConditionalGeneration
    if model_type == "qwen3_vl_moe":
        from cosmos_framework.posttrain.model.qwen3_vl_moe import native_qwen3_vl_moe_classes

        return native_qwen3_vl_moe_classes()
    raise ValueError(f"unsupported Qwen3-VL model_type {model_type!r}; expected {sorted(_SUPPORTED_MODEL_TYPES)}")


# =============================================================================
# TEMPORARY NATIVE QWEN3-VL COMPATIBILITY BOUNDARY — DELETE WHEN UPSTREAM SUPPORTS IT
#
# The native causal-mask selection and config conversion below, and the padded-MoE adapter in
# `qwen3_vl_moe.py`, bridge the currently vendored i4 modeling snapshot. They must not become a second
# permanent model implementation. Remove them once i4 natively supports the same installed
# Transformers version and padded MoE policy batches. The one-vision-call forward is the framework's
# own installer (`cosmos_framework/model/reasoner/qwen3_vl/single_vision_forward.py`).
# The compatibility code below is scoped to these native policy builders.
# =============================================================================
def _select_native_causal_mask(model_type: str) -> None:
    """Build both native Qwen3-VL families' masks with the framework's vendored helper.

    The dense snapshot always calls ``qwen3_vl.utils.create_causal_mask``. The MoE snapshot calls the
    Transformers helper, whose keyword contract changed in Transformers 5, until the framework's
    ``use_vendored_causal_mask`` switches it to the same vendored helper (process-wide). That helper
    returns ``None`` for non-eager attention: native flash/i4 attention is causal internally, policy
    batches are right padded so valid queries never attend a future padding key, and padded query
    outputs are masked from the loss. ``Qwen3VLPolicy.validate_policy_padding`` refuses any other layout.
    """
    if model_type == "qwen3_vl_moe":
        from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
            use_vendored_causal_mask,
        )

        use_vendored_causal_mask()


def _checkpoint_text_config(model_config: Any) -> Mapping[str, Any] | None:
    """Return ``text_config`` as written in the ``config.json`` a loaded config came from.

    ``None`` when the config was not loaded from a checkpoint (no ``name_or_path``). Parsing fills an
    omitted RoPE base with the installed Transformers class default (4.x: 5e6, 5.x: 5e5), and 4.x also
    sets that default beside a 5.x ``rope_parameters`` it does not read, so only the file says which
    base the checkpoint pins.
    """
    name_or_path = getattr(model_config, "name_or_path", None)
    if not name_or_path:
        return None
    from transformers import PretrainedConfig

    text_values = PretrainedConfig.get_config_dict(name_or_path)[0].get("text_config")
    return text_values if isinstance(text_values, Mapping) else {}


def _pinned_rope_theta(text_values: Mapping[str, Any]) -> Any:
    """Return the RoPE base a serialized text config pins in either layout, or ``None`` if it pins none."""
    rope_theta = text_values.get("rope_theta")
    rope_parameters = text_values.get("rope_parameters")
    folded_theta = rope_parameters.get("rope_theta") if isinstance(rope_parameters, Mapping) else None
    if rope_theta is not None and folded_theta is not None and rope_theta != folded_theta:
        raise ValueError(
            f"Qwen3-VL text config rope_theta={rope_theta!r} conflicts with rope_parameters rope_theta={folded_theta!r}"
        )
    return folded_theta if rope_theta is None else rope_theta


def _vendored_text_config_values(
    text_values: Mapping[str, Any],
    tie_word_embeddings: Any,
    checkpoint_text_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Express a serialized text config in the keys the vendored (Transformers 4) text config reads.

    Transformers 5 serializes RoPE as one ``rope_parameters`` dict with ``rope_theta`` folded in and
    writes neither ``rope_theta`` nor ``rope_scaling``. The vendored config reads only those two keys:
    ``mrope_section`` survives through Transformers 5's ``rope_scaling`` alias, but ``rope_theta``
    silently falls back to the class default 5e6, which every published Qwen3-VL happens to use.
    Transformers 5 also serializes the MoE text default ``tie_word_embeddings=True`` beside the
    composite ``False``; Transformers 4 ties the LM head from the text flag while Transformers 5 and
    this adapter read the composite one, so the text flag mirrors the composite flag.

    ``checkpoint_text_values`` is the checkpoint file's own text config (see ``_checkpoint_text_config``).
    With it, ``rope_parameters`` wins over a parsed ``rope_theta`` that can be a Transformers 4 class
    default, and the result must carry exactly the base the file pins: a file that pins none is refused,
    because Transformers 4 and 5 (and the rollout engine on each) would build different RoPE from it.
    """
    values = dict(text_values)
    rope_parameters = values.pop("rope_parameters", None)
    if rope_parameters is not None:
        if not isinstance(rope_parameters, Mapping) or rope_parameters.get("rope_theta") is None:
            raise ValueError(
                f"Qwen3-VL text rope_parameters must be a mapping with rope_theta, got {rope_parameters!r}"
            )
        rope_scaling = {key: value for key, value in rope_parameters.items() if key != "rope_theta"}
        if values.get("rope_scaling") is not None and values["rope_scaling"] != rope_scaling:
            raise ValueError(
                f"Qwen3-VL text config rope_scaling={values['rope_scaling']!r} conflicts with "
                f"rope_parameters ({rope_scaling!r})"
            )
        explicit_theta = values.get("rope_theta")
        if checkpoint_text_values is None and explicit_theta not in (None, rope_parameters["rope_theta"]):
            raise ValueError(
                f"Qwen3-VL text config rope_theta={explicit_theta!r} conflicts with rope_parameters "
                f"({rope_parameters['rope_theta']!r}); Transformers 4 sets its class default rope_theta beside "
                "the rope_parameters of a Transformers 5 config, so pass the loaded config object or drop rope_theta"
            )
        values["rope_theta"] = rope_parameters["rope_theta"]
        values["rope_scaling"] = rope_scaling
    if checkpoint_text_values is not None:
        pinned_theta = _pinned_rope_theta(checkpoint_text_values)
        if pinned_theta is None:
            raise ValueError(
                "Qwen3-VL checkpoint config.json text_config pins no rope_theta; Transformers 4 and 5 default "
                "it differently (5e6 vs 5e5), so the native policy and rollout engine could disagree"
            )
        if values.get("rope_theta") != pinned_theta:
            raise ValueError(
                f"Qwen3-VL config rope_theta={values.get('rope_theta')!r} differs from the "
                f"rope_theta={pinned_theta!r} its checkpoint config.json pins"
            )
    if tie_word_embeddings is not None:
        values["tie_word_embeddings"] = tie_word_embeddings
    return values


def _coerce_native_config(config_cls: type[Any], model_config: Any, attn_implementation: str) -> Any:
    """Convert an HF-compatible config/dict into the selected vendored config class."""
    source_num_experts: int | None = None
    checkpoint_text_values: Mapping[str, Any] | None = None
    if isinstance(model_config, config_cls):
        native_config = model_config
    else:
        if isinstance(model_config, Mapping):
            values = dict(model_config)
        else:
            to_dict = getattr(model_config, "to_dict", None)
            if not callable(to_dict):
                raise TypeError(
                    f"Qwen3-VL model_config must be {config_cls.__name__}, a mapping, or expose to_dict(); "
                    f"got {type(model_config).__name__}"
                )
            values = dict(to_dict())
            checkpoint_text_values = _checkpoint_text_config(model_config)
            source_text_config = getattr(model_config, "text_config", None)
            raw_num_experts = getattr(source_text_config, "num_experts", None)
            if checkpoint_text_values is not None and checkpoint_text_values.get("num_experts") is None:
                # A Transformers 5 file carries the count only as ``num_local_experts``, which
                # Transformers 4 does not read: its parsed ``num_experts`` is the 60-expert default.
                raw_num_experts = checkpoint_text_values.get("num_local_experts", raw_num_experts)
            if raw_num_experts is not None:
                if isinstance(raw_num_experts, bool) or not isinstance(raw_num_experts, int) or raw_num_experts < 1:
                    raise ValueError(f"Qwen3-VL-MoE num_experts must be a positive integer, got {raw_num_experts!r}")
                source_num_experts = raw_num_experts
                text_values = values.get("text_config")
                if not isinstance(text_values, Mapping):
                    raise ValueError("Qwen3-VL-MoE serialized config has no text_config mapping")
                # Transformers 5 exposes the canonical value as the live ``num_experts``
                # attribute but serializes only its ``num_local_experts`` alias. Passing that
                # lossy dictionary to the vendored config silently selects its 60-expert default,
                # which no longer matches either the 128-expert checkpoint or FSDP shard shapes.
                values["text_config"] = {**text_values, "num_experts": source_num_experts}
        text_values = values.get("text_config")
        if isinstance(text_values, Mapping):
            values["text_config"] = _vendored_text_config_values(
                text_values, values.get("tie_word_embeddings"), checkpoint_text_values
            )
        from_dict = getattr(config_cls, "from_dict", None)
        native_config = from_dict(values) if callable(from_dict) else config_cls(**values)
    setattr(native_config, "_attn_implementation", attn_implementation)
    text_config = getattr(native_config, "text_config", None)
    vision_config = getattr(native_config, "vision_config", None)
    if source_num_experts is not None and getattr(text_config, "num_experts", None) != source_num_experts:
        raise ValueError(
            "native Qwen3-VL-MoE config changed the live expert count: "
            f"source={source_num_experts}, native={getattr(text_config, 'num_experts', None)!r}"
        )
    if text_config is not None:
        setattr(text_config, "_attn_implementation", attn_implementation)
        # Transformers 5 no longer supplies this inherited Transformers 4 default, but the
        # native decoder still reads it when constructing its embedding. Preserve explicit IDs.
        if not hasattr(text_config, "pad_token_id"):
            text_config.pad_token_id = None
    if vision_config is not None:
        setattr(vision_config, "_attn_implementation", attn_implementation)
    return native_config


# END TEMPORARY NATIVE QWEN3-VL COMPATIBILITY BOUNDARY


def _normalize_parameter_dtype(model: nn.Module, dtype: torch.dtype) -> None:
    """Normalize floating-point parameters while they are still cheap meta tensors."""
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point() and parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype=dtype)  # [*weight]


def _default_materialize(model: nn.Module) -> None:
    """Allocate meta tensors and co-locate existing buffers on the compute device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def materialize(tensor: torch.Tensor) -> torch.Tensor:  # tensor: [*], returns [*]
        if tensor.device.type == "meta":
            return torch.empty_like(tensor, device=device)  # [*]
        return tensor.to(device=device)  # [*]

    model._apply(materialize, recurse=True)


def _tie_embeddings(model: nn.Module, config: Any) -> None:
    """Bind the tied output head before loading a checkpoint that may omit it."""
    if not bool(getattr(config, "tie_word_embeddings", False)):
        return
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if not callable(get_input_embeddings):
        raise TypeError("tied Qwen3-VL model exposes no get_input_embeddings()")
    input_embeddings = get_input_embeddings()
    if input_embeddings is None or not hasattr(input_embeddings, "weight"):
        raise TypeError("tied Qwen3-VL model has no input embedding weight")
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    output_embeddings = get_output_embeddings() if callable(get_output_embeddings) else None
    if output_embeddings is not None:
        output_embeddings.weight = input_embeddings.weight
        return
    tied_keys = tuple(getattr(model, "_tied_weights_keys", None) or ())
    if not tied_keys:
        raise ValueError("tie_word_embeddings=True but the native Qwen3-VL declares no output-weight path")
    for key in tied_keys:
        *module_path, attribute = key.split(".")
        target: Any = model
        for component in module_path:
            target = getattr(target, component, None)
            if target is None:
                raise ValueError(f"cannot resolve tied Qwen3-VL output path {key!r}")
        setattr(target, attribute, input_embeddings.weight)


def _default_load_weights(
    model: nn.Module,
    checkpoint_path: str,
    credential_path: str | None,
    parallel_dims: Any,
) -> None:
    """Use the i4-native dense/MoE safetensors loader."""
    from cosmos_framework.checkpoint.formats.huggingface import load_vlm_model

    load_vlm_model(
        model=model,
        checkpoint_path=checkpoint_path,
        credential_path=credential_path,
        parallel_dims=parallel_dims,
    )


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)  # [*]
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _position_input_ids(
    config: Any,
    input_ids: torch.Tensor,  # [1,S]
    lengths: list[int],
    has_media: bool,
) -> torch.Tensor:  # returns [1,S]
    """Give the packed RoPE builder a layout in which only media openings read as vision-start.

    The unpacked ``get_rope_index`` opens media only at a vision-start followed by an image or video
    pad; any other vision-start is a text position. The shared packed builder refuses one instead, so
    sampled text (a completion's vision-start followed by an ordinary token, or ending the sample) would
    abort the update. So would the outer opening that vLLM 0.30 can retain around one or more
    timestamp + start + video pads + end groups. Each such opening reads here as vision-end, also a text
    position, so packed positions equal the unpacked ones. The model keeps the real IDs. Openings
    followed by a pad run stay, and the shared builder checks each run against its grid. Without media the
    builder assigns text positions and never scans the layout.
    """
    if not has_media:
        return input_ids
    total = sum(lengths)
    tokens = input_ids[0, :total]  # [S]
    follower = torch.full_like(tokens, -1)  # [S]
    follower[:-1] = tokens[1:]
    follower[torch.tensor(lengths).cumsum(0) - 1] = -1  # [S]: a sample's last token has no follower
    opens_media = (follower == config.image_token_id) | (follower == config.video_token_id)  # [S]
    text_starts = (tokens == config.vision_start_token_id) & ~opens_media  # [S]
    if not bool(text_starts.any()):
        return input_ids
    layout = input_ids.clone()  # [1,S]
    layout[0, :total].masked_fill_(text_starts, config.vision_end_token_id)
    return layout


class Qwen3VLPolicy:
    """Posttrain capability adapter over a native Qwen3-VL family module."""

    def __init__(self, net: nn.Module, model_type: str) -> None:
        if model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(f"unsupported Qwen3-VL model_type {model_type!r}")
        self.net = net
        config = getattr(net, "config", None)
        self.weight_mapper = Qwen3VLWeightMapper(
            model_type,
            tie_word_embeddings=bool(getattr(config, "tie_word_embeddings", False)),
        )

    def validate_policy_batch(self, batch: dict[str, Any]) -> None:
        """Validate the model-input contract before any FSDP rank enters forward."""
        if "input_ids" not in batch:
            raise ValueError("Qwen3-VL policy batch is missing input_ids")
        input_ids = batch["input_ids"]
        if batch.get("cu_seq_lens_q") is not None:
            if self.net.config.text_config._attn_implementation != "cosmos":
                raise ValueError("Packed Qwen policy inputs require attn_impl='cosmos'")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise ValueError(
                f"Qwen3-VL input_ids must be a [B,T] tensor, got {type(input_ids).__name__} "
                f"with shape {getattr(input_ids, 'shape', None)}"
            )
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError(
                    f"Qwen3-VL attention_mask must be [B,T], got {type(attention_mask).__name__} "
                    f"with shape {getattr(attention_mask, 'shape', None)}"
                )
            if tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError(
                    f"Qwen3-VL attention_mask shape {tuple(attention_mask.shape)} does not match "
                    f"input_ids {tuple(input_ids.shape)}"
                )

    def prepare_policy_batch_cpu(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Compute packed positions while tokens and media grids are still on CPU."""
        if "sequence_lengths" in batch and "position_ids" not in batch:
            batch = dict(batch)
            batch["position_ids"] = build_packed_position_ids(
                self.net.config,
                _position_input_ids(
                    self.net.config,
                    batch["input_ids"],
                    batch["sequence_lengths"],
                    has_media=batch.get("image_grid_thw") is not None or batch.get("video_grid_thw") is not None,
                ),
                batch["sequence_lengths"],
                image_grid_thw=batch.get("image_grid_thw"),
                video_grid_thw=batch.get("video_grid_thw"),
            )  # [3,1,S]
        return batch

    def validate_policy_padding(self, attention_mask: torch.Tensor | None) -> None:  # attention_mask: [B,T] or None
        """Refuse a CPU padding layout that the configured attention would silently ignore.

        Only eager attention receives a mask (``_select_native_causal_mask``). sdpa, flash and ``cosmos`` attend
        causally over the whole row, which is exact only when every row is right padded: a valid query then never
        attends a later padding key, and padded queries are masked from the loss.

        The attention mode is read first, and a mask already on an accelerator is left unread, so this never
        synchronizes the device. Callers that copy before ``prepare_policy_batch`` check their CPU inputs through
        ``algorithm/primitives/policy_forward.py::validate_policy_padding`` (every PPO role); the SFT collator
        builds right padding itself (``data/packer/sft.py``).
        """
        if attention_mask is None:
            return
        attn_implementation = self.net.config.text_config._attn_implementation
        if attn_implementation == "eager" or attention_mask.device.type != "cpu":
            return
        valid = attention_mask != 0  # [B,T]
        reopened = valid[:, 1:] & ~valid[:, :-1]  # [B,T-1]: a valid token after padding
        if not bool(reopened.any()):
            return
        rows = torch.nonzero(reopened.any(dim=1)).flatten().tolist()
        raise ValueError(
            f"Qwen3-VL attention_mask rows {rows} have valid tokens after padding, but attn_impl="
            f"{attn_implementation!r} applies no padding mask, so those tokens would attend padding. "
            "Pad policy batches on the right."
        )

    def prepare_policy_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Validate and move the complete batch before peers enter FSDP forward."""
        self.validate_policy_batch(batch)
        self.validate_policy_padding(batch.get("attention_mask"))
        try:
            device = next(self.net.parameters()).device
        except StopIteration as error:
            raise ValueError("Qwen3-VL policy has no parameters") from error
        batch = self.prepare_policy_batch_cpu(batch)
        prepared = {
            key: _move_to_device(value, device) for key, value in batch.items() if key not in NON_MODEL_BATCH_KEYS
        }
        if "cu_seq_lens_q" in prepared:
            # Self-attention uses the identical boundary object; separate H2D copies would
            # violate the native attention adapter's shared-Q/K-boundary contract.
            prepared["cu_seq_lens_k"] = prepared["cu_seq_lens_q"]  # [B+1]
        return prepared

    def tiled_policy_vocab_size(self) -> int | None:
        return projection_vocab_size(self.net)

    def forward_policy_projection(
        self, batch: dict[str, Any], requests: tuple[ProjectionRequest, ...]
    ) -> tuple[ProjectionScores, ...]:
        filtered = {key: value for key, value in batch.items() if key not in NON_MODEL_BATCH_KEYS}
        return forward_projection(self.net, filtered, requests)

    def forward_policy_batch(self, batch: dict[str, Any]) -> VLMPolicyOutput:
        """Forward a batch already prepared by the rank-converged preflight."""
        self.validate_policy_batch(batch)
        input_ids = batch["input_ids"]  # [B,T]
        model_batch = {key: value for key, value in batch.items() if key not in NON_MODEL_BATCH_KEYS}
        output = self.net(**model_batch, use_cache=False)  # output.logits: [B,T,V]
        # Do not validate post-forward rank-local output here. The OPD objective extracts and checks
        # logits inside its rank-converged finalization phase, so a malformed lane cannot strand a
        # peer before the next collective. ``cast`` changes only the static type, never the value.
        raw_logits = output if isinstance(output, torch.Tensor) else getattr(output, "logits", None)
        logits = cast(torch.Tensor, raw_logits)  # [B,T,V] (validated by the objective)
        return VLMPolicyOutput(logits=logits)


def build_qwen3_vl_policy(
    *,
    model_type: str,
    model_config: Any,
    checkpoint_path: str | None = None,
    credential_path: str | None = None,
    parallel_dims: Any | None = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "eager",
    hooks: Qwen3VLBuildHooks | None = None,
    initialize_on_meta: bool = True,
    projection_backend: str | None = None,
) -> Qwen3VLPolicy:
    """Build a native Qwen3-VL in explicit lifecycle order.

    Order: native config/model construction -> model preparation -> FSDP/AC ->
    materialization -> embedding tie -> checkpoint load. A distributed build must
    inject the native parallelization hook; silently running an unsharded copy on each
    rank is forbidden.
    """
    validate_qwen3_vl_parallelism(parallel_dims, projection_backend=projection_backend)
    hooks = hooks or Qwen3VLBuildHooks()
    config_cls, model_cls = _native_qwen3_vl_classes(model_type)
    _select_native_causal_mask(model_type)
    native_config = _coerce_native_config(config_cls, model_config, attn_implementation)
    if attn_implementation == "cosmos":
        # Load the native attention backend only when selected; eager does not require it.
        from transformers import AttentionInterface

        from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos

        AttentionInterface.register("cosmos", hf_attention_cosmos)
    if initialize_on_meta and not checkpoint_path and hooks.load_weights is None:
        raise ValueError("meta-initialized Qwen3-VL requires checkpoint_path or an injected load_weights hook")
    if parallel_dims is not None and hooks.parallelize is None:
        raise ValueError("distributed Qwen3-VL build requires an injected native FSDP/activation-checkpointing hook")

    if initialize_on_meta:
        from accelerate import init_on_device

        init_context = init_on_device("meta", include_buffers=False)
    else:
        init_context = nullcontext()
    with init_context:
        factory = hooks.model_factory or model_cls
        net = factory(native_config)
    if not isinstance(net, nn.Module):
        raise TypeError(f"Qwen3-VL model factory returned {type(net).__name__}, expected torch.nn.Module")
    net._posttrain_projection_backend = projection_backend
    _normalize_parameter_dtype(net, dtype)

    if hooks.prepare_model is not None:
        hooks.prepare_model(net)
    if hooks.parallelize is not None:
        hooks.parallelize(net, parallel_dims)
    (hooks.materialize or _default_materialize)(net)
    _tie_embeddings(net, native_config)
    if checkpoint_path:
        (hooks.load_weights or _default_load_weights)(net, checkpoint_path, credential_path, parallel_dims)
    elif hooks.load_weights is not None:
        hooks.load_weights(net, "", credential_path, parallel_dims)
    if model_type == "qwen3_vl_moe":
        from cosmos_framework.posttrain.model.qwen3_vl_moe import Qwen3VLMoePolicy

        return Qwen3VLMoePolicy(net)
    return Qwen3VLPolicy(net, model_type)


def build_qwen3_vl_native_policy(
    model_id: str,
    cfg: "Qwen3VLModelConfig",
    pdims: Any = None,
) -> Qwen3VLPolicy:
    """Build from the generic native seam's single policy/tokenizer identity.

    ``checkpoint_path`` may still name a local or object-store mirror of the same weights. The
    structural model identity, processor, rollout engine, and native config all use ``model_id``.
    """
    if cfg.name_or_path and cfg.name_or_path != model_id:
        raise ValueError(
            "NativePolicyBuildSpec.model_id and Qwen3VLModelConfig.name_or_path must match, got "
            f"{model_id!r} and {cfg.name_or_path!r}"
        )
    cfg.name_or_path = model_id
    return build_qwen3_vl_model(cfg, pdims)


@register_native_sft_source(f"{__name__}.{build_qwen3_vl_native_policy.__name__}")
def qwen3_vl_sft_source(spec: Any) -> tuple[str, bool]:
    """The SFT seat of this family (declared here, not in the entrypoint).

    ``spec.model_id`` is the one model/tokenizer artifact the SFT packer and :func:`build_qwen3_vl_native_policy` share;
    its ``config.json`` must name a ``model_type`` this module builds (``qwen3_vl`` or ``qwen3_vl_moe``). The metadata
    read is the same local/public ``config.json`` read the packer builder performs; no model or processor is constructed.
    """
    from transformers import PretrainedConfig

    trust_remote_code = bool(getattr(spec.model_config, "trust_remote_code", False))
    model_type = PretrainedConfig.get_config_dict(spec.model_id, trust_remote_code=trust_remote_code)[0].get(
        "model_type"
    )
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"SFT native seat requires model_type in {sorted(_SUPPORTED_MODEL_TYPES)}, got {model_type!r} for "
            f"{spec.model_id!r}"
        )
    return spec.model_id, trust_remote_code


def build_qwen3_vl_native_value_model(
    model_id: str,
    cfg: "Qwen3VLModelConfig",
    pdims: Any = None,
) -> nn.Module:
    """Build a Qwen3-VL backbone and attach the shared scalar value head."""
    from cosmos_framework.posttrain.model.value import DenseValueModel

    # Retain the native preparation capability; DenseValueModel registers its underlying network
    # as well, so optimization, checkpointing and residency include the critic backbone.
    return DenseValueModel(build_qwen3_vl_native_policy(model_id, cfg, pdims), pdims=pdims)


def build_qwen3_vl_model(cfg: "Qwen3VLModelConfig", pdims: Any = None) -> Qwen3VLPolicy:
    """Build a native dense/MoE Qwen3-VL policy with model-owned AC and FSDP setup."""
    if not cfg.name_or_path:
        raise ValueError("Qwen3VLModelConfig.name_or_path must be non-empty")
    validate_qwen3_vl_parallelism(pdims, projection_backend=cfg.policy_projection_backend)

    from transformers import AutoConfig

    from cosmos_framework.configs.base.defaults.activation_checkpointing import (
        ActivationCheckpointingConfig,
    )
    from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
    from cosmos_framework.model.reasoner.parallelize import apply_ac, apply_cp, apply_fsdp
    from cosmos_framework.model.reasoner.qwen3_vl.context_parallel import (
        qwen3_vl_context_parallel_spec,
    )
    from cosmos_framework.posttrain.model.parallel_dims import context_parallel_size

    # One artifact owns both architecture semantics and rollout identity. A separate config path
    # would let RoPE/vision defaults drift while parameter names and shapes still appeared valid.
    model_config = AutoConfig.from_pretrained(cfg.name_or_path)
    resolved_model_type = getattr(model_config, "model_type", None)
    if resolved_model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            "Qwen3VLModelConfig.name_or_path must resolve to model_type qwen3_vl|qwen3_vl_moe before "
            f"meta/FSDP construction, got {resolved_model_type!r}"
        )
    if resolved_model_type == "qwen3_vl_moe" and cfg.dtype != "bfloat16":
        raise ValueError(
            "Qwen3VLModelConfig.dtype must be 'bfloat16' for qwen3_vl_moe; the native grouped-mm "
            f"expert kernel does not support {cfg.dtype!r}"
        )
    if bool(getattr(model_config, "tie_word_embeddings", False)):
        raise ValueError(
            "native Qwen3-VL OPD requires tie_word_embeddings=False: publishing one tied policy tensor "
            "into the rollout engine's live embedding/head namespace is not supported"
        )
    activation_checkpointing = ActivationCheckpointingConfig(mode=cfg.activation_checkpointing)
    parallelism_config = ParallelismConfig(
        data_parallel_shard_degree=1 if pdims is None else int(pdims.dp_shard),
        data_parallel_replicate_degree=1 if pdims is None else int(pdims.dp_replicate),
        context_parallel_shard_degree=context_parallel_size(pdims),
        cfg_parallel_shard_degree=1,
        fsdp_master_dtype=cfg.dtype,
        fsdp_reduce_dtype=cfg.fsdp_reduce_dtype,
    )

    def prepare_native(net: nn.Module) -> None:
        from cosmos_framework.model.reasoner.qwen3_vl.rope import configure_qwen3_vl_fp32_rope
        from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import (
            install_single_vision_forward,
        )
        from cosmos_framework.posttrain.model.qwen3_vl_moe import override_qwen3_vl_moe_for_padded_batches

        backbone = getattr(net, "model", None)
        if backbone is None:
            raise TypeError(f"native Qwen3-VL {type(net).__name__} exposes no `.model` VLM backbone")
        # Every policy rank enters the vision FSDP units once per forward. The framework's forward
        # uses a graph-connected empty image for text-only shards and real media otherwise.
        install_single_vision_forward(backbone)
        # The native RoPE phases are a float32 outer-product matmul. When TF32 is allowed (NGC
        # containers force it on), cuBLAS rounds both operands to TF32 for some forward lengths, and the
        # phase error grows with position, so log-probabilities would depend on how many tokens a
        # forward holds. Elementwise float32 phases do not depend on that.
        configure_qwen3_vl_fp32_rope(backbone.language_model.rotary_emb)
        if resolved_model_type == "qwen3_vl_moe":
            overridden = override_qwen3_vl_moe_for_padded_batches(net)
            if overridden < 1:
                raise ValueError("qwen3_vl_moe model contains no native sparse-MoE block to adapt")

    def parallelize_native(net: nn.Module, parallel_dims: Any) -> None:
        # `parallelize_vlm` reads `.model`, the disabled audio flag and (since an upstream change, the
        # Qwen3.5 caption port) `.hf_config.model_type` to decide whether vision blocks stay in the
        # root FSDP unit. Keep the shim here so the generic native module does not depend on posttrain's
        # policy wrapper; `hf_config` is the same AutoConfig the policy was built from, so the
        # qwen3_vl|qwen3_vl_moe branch keeps the pre-97c344f2be8 wrapping exactly.
        class NativeVLMShim:
            model: nn.Module = net
            sound_und: bool = False
            hf_config: Any = model_config
            context_parallel_batch_policy: Any = None

            def context_parallel_spec(self) -> Any:
                # The PPO roles score and train on the per-position outputs of each CP rank's slice
                # (`model/context_parallel.py`), so the objective is external rather than the fused CE.
                return qwen3_vl_context_parallel_spec(net, external_objective=True)

        shim = NativeVLMShim()
        if context_parallel_size(parallel_dims) > 1:
            # Before activation checkpointing and FSDP wrap the attention modules it binds.
            apply_cp(shim, parallel_dims.cp_mesh.get_group())
        slots = apply_ac(shim, activation_checkpointing)
        if parallel_dims is not None:
            apply_fsdp(shim, slots, parallel_dims, parallelism_config, cfg.dtype)

    policy = build_qwen3_vl_policy(
        model_type=resolved_model_type,
        model_config=model_config,
        checkpoint_path=cfg.checkpoint_path or cfg.name_or_path,
        credential_path=cfg.credential_path or None,
        parallel_dims=pdims,
        dtype=getattr(torch, cfg.dtype),
        attn_implementation=cfg.attn_impl,
        hooks=Qwen3VLBuildHooks(prepare_model=prepare_native, parallelize=parallelize_native),
        initialize_on_meta=True,
        projection_backend=cfg.policy_projection_backend,
    )
    if (
        type(policy) is Qwen3VLPolicy
        and type(policy.weight_mapper) is Qwen3VLWeightMapper
        and resolved_model_type == "qwen3_vl"
        and cfg.dtype == "bfloat16"
        and policy.weight_mapper.tie_word_embeddings is False
        and getattr(model_config, "architectures", None) == ["Qwen3VLForConditionalGeneration"]
        and all(
            part is not None
            and not any(getattr(part, key, None) is not None for key in ("quantization_config", "compression_config"))
            for part in (
                model_config,
                getattr(model_config, "text_config", None),
                getattr(model_config, "vision_config", None),
            )
        )
    ):
        # Only the qualified native dense/untied loader declares this default. The wire plan is built later.
        from cosmos_framework.posttrain.comm.vllm_weight_transfer import plan_for_reserved_ipc_capacity

        policy.weight_mapper.native_ipc_default_bucket_plan = plan_for_reserved_ipc_capacity
    return policy


_WRAPPER_PREFIXES: tuple[str, ...] = ("_orig_mod.", "_checkpoint_wrapped_module.")
_UNSUPPORTED_MOE_STATE_PARTS: tuple[str, ...] = (
    ".shared_expert.",
    ".gate_noise.",
    ".cosine_router.",
    ".expert_bias",
)
_EMBEDDING_NAME: str = "model.language_model.embed_tokens.weight"
_LM_HEAD_NAME: str = "lm_head.weight"
# vLLM's routed-expert parameters, addressed on the module the checkpoint calls ``experts``
# (checkpoint-container form). Which live module owns them differs by vLLM version; the rollout,
# which owns the engine, resolves that layout (roles/rollout/vllm_weights.VllmMoeLayout). This
# module therefore never names a nesting such as ``routed_experts``.
_ROUTED_EXPERT_GATE_UP_PARAMETER: str = "w13_weight"
_ROUTED_EXPERT_DOWN_PARAMETER: str = "w2_weight"


@dataclass(frozen=True)
class WeightTensorSpec:
    """One tensor placed on the policy-to-rollout wire.

    ``engine_targets`` names the vLLM parameter(s) this source contributes to,
    in checkpoint-container form: packed dense names are live names, and routed
    expert names sit on the ``experts`` container until the rollout resolves
    them onto its live layout. Several source tensors may intentionally share
    one packed destination, distinguished by ``packed_part``.
    """

    source_name: str
    wire_name: str
    shape: tuple[int, ...]
    dtype: str
    engine_targets: tuple[str, ...]
    layout: str = "identity"
    packed_part: str | None = None


def canonical_qwen3_vl_weight_name(name: str) -> str:
    """Strip compile/checkpoint-wrapper components from one state-dict name."""
    canonical = name
    for prefix in _WRAPPER_PREFIXES:
        canonical = canonical.replace(prefix, "")
    return canonical


def _net(model: Any) -> Any:
    return getattr(model, "net", model)


def _canonical_state_dict(model: Any) -> dict[str, tuple[str, Any]]:
    """Return canonical name -> (original name, tensor), rejecting collisions."""
    state = _net(model).state_dict()
    canonical: dict[str, tuple[str, Any]] = {}
    for source_name, tensor in state.items():
        wire_name = canonical_qwen3_vl_weight_name(source_name)
        existing = canonical.get(wire_name)
        if existing is not None:
            raise ValueError(
                "Qwen3-VL weight-name normalization collision: "
                f"{existing[0]!r} and {source_name!r} both map to {wire_name!r}"
            )
        canonical[wire_name] = (source_name, tensor)
    return canonical


def _engine_name(wire_name: str) -> str:
    """Map one HF/native wire name to vLLM's live parameter namespace."""
    if wire_name.startswith("model.language_model."):
        return wire_name.replace("model.language_model.", "language_model.model.", 1)
    if wire_name.startswith("model.visual."):
        return wire_name.replace("model.visual.", "visual.", 1)
    if wire_name == _LM_HEAD_NAME:
        return "language_model.lm_head.weight"
    raise ValueError(
        f"unsupported Qwen3-VL weight {wire_name!r}: expected model.language_model.*, model.visual.*, or lm_head.weight"
    )


def _semantic_layout(wire_name: str) -> tuple[tuple[str, ...], str, str | None]:
    """Return ``(engine_targets, layout, packed_part)`` for one wire tensor."""
    engine_name = _engine_name(wire_name)

    attention_match = re.search(r"\.self_attn\.(q_proj|k_proj|v_proj)(\.(?:weight|bias))$", engine_name)
    if attention_match is not None:
        part = attention_match.group(1).removesuffix("_proj")
        target = re.sub(r"\.(?:q|k|v)_proj(\.(?:weight|bias))$", r".qkv_proj\1", engine_name)
        return (target,), "packed_qkv", part

    mlp_match = re.search(r"\.mlp\.(gate_proj|up_proj)(\.weight)$", engine_name)
    if mlp_match is not None:
        part = mlp_match.group(1).removesuffix("_proj")
        target = re.sub(r"\.(?:gate|up)_proj(\.weight)$", r".gate_up_proj\1", engine_name)
        return (target,), "packed_gate_up", part

    if ".mlp.experts.gate_up_proj" in engine_name:
        return (
            (engine_name.replace("experts.gate_up_proj", f"experts.{_ROUTED_EXPERT_GATE_UP_PARAMETER}"),),
            "moe_gate_up_fused",
            None,
        )
    if ".mlp.experts.down_proj" in engine_name:
        return (
            (engine_name.replace("experts.down_proj", f"experts.{_ROUTED_EXPERT_DOWN_PARAMETER}"),),
            "moe_down_fused",
            None,
        )

    return (engine_name,), "identity", None


def _validate_moe_tensor(
    *,
    wire_name: str,
    shape: tuple[int, ...],
    model_type: str,
    num_experts: int | None,
) -> None:
    is_expert = ".mlp.experts." in wire_name
    if is_expert and model_type != "qwen3_vl_moe":
        raise ValueError(f"dense qwen3_vl policy unexpectedly exposes MoE tensor {wire_name!r}")
    if not is_expert:
        return
    if len(shape) != 3:
        raise ValueError(f"fused MoE tensor {wire_name!r} must be rank 3, got shape {shape}")
    if num_experts is not None and shape[0] != num_experts:
        raise ValueError(f"fused MoE tensor {wire_name!r} has {shape[0]} experts, but config declares {num_experts}")
    if wire_name.endswith("experts.gate_up_proj") and shape[2] % 2:
        raise ValueError(f"fused MoE gate/up tensor {wire_name!r} must have even final dimension 2F, got shape {shape}")


class Qwen3VLWeightMapper:
    """Build and validate the semantic native-policy -> vLLM manifest."""

    native_ipc_default_bucket_plan: Callable[[WireManifest, int], BucketPlan] | None = None

    def __init__(self, model_type: str, *, tie_word_embeddings: bool | None = None) -> None:
        if model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"unsupported Qwen3-VL model_type {model_type!r}; expected {sorted(_SUPPORTED_MODEL_TYPES)}"
            )
        self.model_type = model_type
        self.tie_word_embeddings = tie_word_embeddings
        self._manifest_owner_ref: weakref.ReferenceType[Any] | None = None
        self._manifest_cache: tuple[WeightTensorSpec, ...] = ()
        self._specs_by_wire: dict[str, WeightTensorSpec] = {}
        self._export_state: dict[str, torch.Tensor] | None = None

    @contextmanager
    def export_session(self, model: Any) -> Iterator[None]:
        """Reuse detached local shards during one quiescent, producer-driven publication.

        Rebuilding the whole state dict per bucket creates DTensor wrappers and can trigger long
        CPU garbage collections while other ranks wait in all-gather. Full tensors remain
        bucket-scoped; these references only retain the model's existing shard storage.
        """
        state = _net(model).state_dict()  # values: local tensors or sharded DTensors, no gather
        self._export_state = state
        try:
            yield
        finally:
            self._export_state = None
            # Clear the dictionary too: a failed export's retained traceback may still refer to it.
            state.clear()

    def manifest(self, model: Any) -> list[WeightTensorSpec]:
        """Return a sorted metadata-only manifest without materializing FSDP tensors."""
        net = _net(model)
        cached_owner = self._manifest_owner_ref() if self._manifest_owner_ref is not None else None
        if cached_owner is net:
            return list(self._manifest_cache)
        state = _canonical_state_dict(net)
        config = getattr(net, "config", None)
        text_config = getattr(config, "text_config", None) or config
        num_experts_raw = getattr(text_config, "num_experts", None)
        num_experts = int(num_experts_raw) if num_experts_raw not in (None, 0) else None
        tied = (
            bool(getattr(config, "tie_word_embeddings", False))
            if self.tie_word_embeddings is None
            else bool(self.tie_word_embeddings)
        )

        if tied:
            missing_alias_endpoints = [name for name in (_EMBEDDING_NAME, _LM_HEAD_NAME) if name not in state]
            if missing_alias_endpoints:
                raise ValueError(
                    f"tied Qwen3-VL embeddings require both state-dict aliases; missing {missing_alias_endpoints}"
                )
            embed_shape = tuple(int(dim) for dim in state[_EMBEDDING_NAME][1].shape)
            head_shape = tuple(int(dim) for dim in state[_LM_HEAD_NAME][1].shape)
            if embed_shape != head_shape:
                raise ValueError(f"tied embedding/head shapes differ: {embed_shape} vs {head_shape}")

        specs: list[WeightTensorSpec] = []
        for wire_name, (original_name, tensor) in sorted(state.items()):
            if tied and wire_name == _LM_HEAD_NAME:
                continue
            if self.model_type == "qwen3_vl_moe" and any(part in wire_name for part in _UNSUPPORTED_MOE_STATE_PARTS):
                raise ValueError(
                    f"native MoE policy tensor {wire_name!r} has no stock vLLM destination; "
                    "disable shared/noisy/cosine/loss-free router extensions for OPD"
                )

            shape = tuple(int(dim) for dim in tensor.shape)
            engine_targets, layout, packed_part = _semantic_layout(wire_name)
            # Native experts store [E,out,in]; HF/vLLM checkpoint tensors store [E,in,out].
            if layout in {"moe_gate_up_fused", "moe_down_fused"} and len(shape) == 3:
                shape = (shape[0], shape[2], shape[1])
            _validate_moe_tensor(
                wire_name=wire_name,
                shape=shape,
                model_type=self.model_type,
                num_experts=num_experts,
            )
            if tied and wire_name == _EMBEDDING_NAME:
                engine_targets = (*engine_targets, _engine_name(_LM_HEAD_NAME))
            specs.append(
                WeightTensorSpec(
                    source_name=original_name,
                    wire_name=wire_name,
                    shape=shape,
                    dtype=str(tensor.dtype),
                    engine_targets=engine_targets,
                    layout=layout,
                    packed_part=packed_part,
                )
            )

        self.validate_manifest(specs)
        self._manifest_owner_ref = weakref.ref(net)
        self._manifest_cache = tuple(specs)
        self._specs_by_wire = {spec.wire_name: spec for spec in specs}
        return list(self._manifest_cache)

    def validate_manifest(self, specs: Iterable[WeightTensorSpec]) -> None:
        """Reject duplicate names and incomplete/ambiguous packed destinations."""
        materialized = list(specs)
        source_names = [spec.source_name for spec in materialized]
        wire_names = [spec.wire_name for spec in materialized]
        if len(source_names) != len(set(source_names)):
            raise ValueError("Qwen3-VL weight manifest contains duplicate source names")
        if len(wire_names) != len(set(wire_names)):
            raise ValueError("Qwen3-VL weight manifest contains duplicate wire names")

        by_target: dict[str, list[WeightTensorSpec]] = {}
        for spec in materialized:
            for target in spec.engine_targets:
                by_target.setdefault(target, []).append(spec)
        for target, contributors in by_target.items():
            layouts = {spec.layout for spec in contributors}
            parts = {spec.packed_part for spec in contributors}
            if layouts == {"packed_qkv"}:
                if parts == {"q", "k", "v"} and len(contributors) == 3:
                    continue
                raise ValueError(
                    f"vLLM packed QKV destination {target!r} requires exactly q/k/v contributors, got "
                    f"{[(spec.wire_name, spec.packed_part) for spec in contributors]}"
                )
            if layouts == {"packed_gate_up"}:
                if parts == {"gate", "up"} and len(contributors) == 2:
                    continue
                raise ValueError(
                    f"vLLM packed gate/up destination {target!r} requires exactly gate/up contributors, got "
                    f"{[(spec.wire_name, spec.packed_part) for spec in contributors]}"
                )
            if len(contributors) == 1:
                continue
            # A tied alias intentionally gives one source two targets, never two
            # sources one target, so it does not enter this branch.
            raise ValueError(
                f"vLLM destination {target!r} has ambiguous contributors "
                f"{[(spec.wire_name, spec.layout, spec.packed_part) for spec in contributors]}"
            )

    def wire_manifest(self, model: Any) -> list[tuple[str, tuple[int, ...], str]]:
        """Project the rich semantic manifest onto the generic transport tuple shape."""
        return [(spec.wire_name, spec.shape, spec.dtype) for spec in self.manifest(model)]

    def destination_names(self, model: Any) -> tuple[str, ...]:
        """Return the deduplicated post-packing vLLM destinations in checkpoint-container form.

        Dense/packed names are exact live names. Routed-expert names address ``w13_weight``/``w2_weight``
        on the ``experts`` container; the rollout resolves them onto its engine's live layout before
        comparing against the engine namespace.
        """
        specs = self.manifest(model)
        return tuple(sorted({target for spec in specs for target in spec.engine_targets}))

    def witness_spec(self, model: Any) -> WeightWitnessSpec:
        """Select the first language q-projection to prove packed-QKV TP slicing."""
        candidates = [
            spec
            for spec in self.manifest(model)
            if re.fullmatch(
                r"model\.language_model\.layers\.\d+\.self_attn\.q_proj\.weight",
                spec.wire_name,
            )
            and len(spec.shape) == 2
            and spec.layout == "packed_qkv"
            and spec.packed_part == "q"
            and len(spec.engine_targets) == 1
        ]
        if not candidates:
            raise ValueError("Qwen3-VL weight manifest has no language q_proj.weight witness for packed QKV")
        selected = min(candidates, key=lambda spec: spec.wire_name)
        return WeightWitnessSpec(
            wire_name=selected.wire_name,
            destination_name=selected.engine_targets[0],
            shape=selected.shape,
            dtype=selected.dtype,
            layout=selected.layout,
            packed_part=str(selected.packed_part),
        )

    def _bucket_specs(
        self,
        model: Any,
        bucket: Iterable[WeightTensorSpec | tuple[str, tuple[int, ...], str]],
    ) -> list[WeightTensorSpec]:
        """Resolve one generic wire bucket to its validated semantic specs."""
        self.manifest(model)
        selected: list[WeightTensorSpec] = []
        for entry in bucket:
            if isinstance(entry, WeightTensorSpec):
                wire_name, shape, dtype = entry.wire_name, entry.shape, entry.dtype
            else:
                wire_name, shape, dtype = entry
            spec = self._specs_by_wire.get(wire_name)
            if spec is None:
                raise ValueError(f"wire bucket names unknown mapped Qwen3-VL tensor {wire_name!r}")
            normalized_shape = tuple(int(dim) for dim in shape)
            if normalized_shape != spec.shape or dtype != spec.dtype:
                raise ValueError(
                    f"wire metadata for {wire_name!r} changed from {(spec.shape, spec.dtype)!r} "
                    f"to {(normalized_shape, dtype)!r}"
                )
            selected.append(spec)
        return selected

    def export_bucket(
        self,
        model: Any,
        bucket: Iterable[WeightTensorSpec | tuple[str, tuple[int, ...], str]],
    ) -> dict[str, torch.Tensor]:
        """Materialize one generic wire bucket in the HF layout vLLM's loader consumes."""
        return self._export_specs(model, self._bucket_specs(model, bucket))

    def export_sources(
        self,
        model: Any,
        bucket: Iterable[WeightTensorSpec | tuple[str, tuple[int, ...], str]],
    ) -> dict[str, torch.Tensor]:
        """Project each source shard to wire layout, so its all-gather targets the transfer buffer."""
        return self._source_tensors(model, self._bucket_specs(model, bucket))

    def export_state(self, model: Any) -> dict[str, torch.Tensor]:
        """Materialize the complete mapped state for the legacy whole-model batch API."""
        return self._export_specs(model, self.manifest(model))

    def _source_tensors(self, model: Any, bucket: Iterable[WeightTensorSpec]) -> dict[str, torch.Tensor]:
        """Look up and validate the canonical source of already-validated semantic specs, shards ungathered."""
        # Direct bucket/whole-model calls outside a publication still read fresh source tensors.
        state = self._export_state if self._export_state is not None else _net(model).state_dict()  # values: shards
        out: dict[str, torch.Tensor] = {}
        for spec in bucket:
            tensor = state.get(spec.source_name)
            if tensor is None:
                raise ValueError(f"mapped source tensor {spec.source_name!r} disappeared before export")
            source_shape = (
                (spec.shape[0], spec.shape[2], spec.shape[1])
                if spec.layout in {"moe_gate_up_fused", "moe_down_fused"}
                else spec.shape
            )
            if tuple(int(dim) for dim in tensor.shape) != source_shape:
                raise ValueError(
                    f"mapped tensor {spec.wire_name!r} shape changed from {source_shape} to {tuple(tensor.shape)}"
                )
            if str(tensor.dtype) != spec.dtype:
                raise ValueError(f"mapped tensor {spec.wire_name!r} dtype changed from {spec.dtype} to {tensor.dtype}")
            if spec.wire_name in out:
                raise ValueError(f"duplicate mapped bucket output {spec.wire_name!r}")
            if spec.layout in {"moe_gate_up_fused", "moe_down_fused"}:
                tensor = tensor.transpose(-1, -2)  # [E,in,out], local shards retain the expert axis
            out[spec.wire_name] = tensor
        return out

    def _export_specs(self, model: Any, bucket: Iterable[WeightTensorSpec]) -> dict[str, torch.Tensor]:
        """Materialize already-validated semantic specs from canonical source tensors."""
        out: dict[str, torch.Tensor] = {}
        for wire_name, tensor in self._source_tensors(model, bucket).items():
            full_tensor = getattr(tensor, "full_tensor", None)
            full = full_tensor() if callable(full_tensor) else tensor  # [*weight]
            out[wire_name] = full.detach()  # [*weight]
        return out
