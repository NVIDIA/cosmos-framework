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

"""Replica sharding, greedy packing and batch validation of the standalone inference requests."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import torch

from cosmos_framework.data.sequence_packing.common.modality import compute_text_split_length
from cosmos_framework.inference.preprocessing import control_requests
from cosmos_framework.inference.preprocessing.high_resolution_runtime import (
    compute_high_resolution_vision_tokens,
)
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleArgs
from cosmos_framework.inference.preprocessing.prompts import get_prompt_sample_data
from cosmos_framework.inference.preprocessing.super_resolution import (
    is_lr_to_high_resolution_request,
)


def is_video_editing(mode: ModelMode, editing_instruction: str | None) -> bool:
    """Whether ``mode`` with ``editing_instruction`` is the video-editing route."""
    return mode == ModelMode.VIDEO2VIDEO and editing_instruction is not None


class ReplicaLayout(NamedTuple):
    replica_id: int
    num_replicas: int
    writer: bool


def replica_layout(rank: int, world_size: int, replica_size: int) -> ReplicaLayout:
    """This rank's replica of ``replica_size`` consecutive ranks; a replica's first rank writes the artifacts."""
    return ReplicaLayout(
        rank // replica_size, world_size // replica_size if world_size else 1, rank % replica_size == 0
    )


def shard_groups_respect_replicas(dp_shard_size: int, cp_size: int, cfgp_size: int) -> bool:
    """Whether every FSDP shard group holds whole replicas or lies inside one replica."""
    replica_size = cp_size * cfgp_size
    return dp_shard_size % replica_size == 0 or replica_size % dp_shard_size == 0


def shard_group_rule_message(dp_shard_size: int, cp_size: int, cfgp_size: int, origin: str = "") -> str:
    """The refusal text for parallelism degrees that violate :func:`shard_groups_respect_replicas`."""
    return (
        f"dp_shard_size({dp_shard_size}) with cp_size({cp_size}) * cfgp_size({cfgp_size}){origin}: the FSDP shard "
        "group must hold whole replicas or lie inside one replica (dp_shard a multiple of cp * cfgp, or cp * cfgp a "
        "multiple of dp_shard), otherwise the ranks of one replica would disagree on a step's forwards"
    )


def vision_token_estimate(sample: OmniSampleArgs, settings: Any) -> int:
    """The vision-token estimate of one sample, from the request's frame count and bucket before any decoding."""
    return vision_token_count(
        sample,
        spatial_compression_factor=int(settings.tokenizer.spatial_compression_factor),
        temporal_compression_factor=int(settings.tokenizer.temporal_compression_factor),
        patch_spatial=int(settings.diffusion_expert_config.patch_spatial),
    )


def vision_token_count(
    sample: OmniSampleArgs,
    *,
    spatial_compression_factor: int,
    temporal_compression_factor: int,
    patch_spatial: int,
) -> int:
    """The vision-token count of one sample under the given VAE and patch geometry.

    The planner passes the published settings' geometry (:func:`vision_token_estimate`); the inferencer's runtime
    high-resolution check passes the loaded pipeline's tokenizer and config, as the original did.
    """
    # legacy: packages/cosmos3/cosmos3/inference.py:_compute_num_tokens_for_sample
    spatial_cf = spatial_compression_factor
    temporal_cf = temporal_compression_factor
    stride = spatial_cf * patch_spatial
    latent_t = 1 + (sample.num_frames - 1) // temporal_cf
    if is_video_editing(sample.model_mode, sample.editing_instruction) and getattr(sample, "multiview", None) is None:
        num_vision_tokens = 2 * math.ceil(sample.max_pixels / stride**2) * latent_t
    else:
        w, h = sample.vision_size
        if getattr(sample, "vision_tokenizer_resolution", None) is None:
            num_vision_tokens = (h // stride) * (w // stride) * latent_t
        else:
            num_vision_tokens = compute_high_resolution_vision_tokens(
                (w, h),
                num_frames=sample.num_frames,
                spatial_compression_factor=spatial_cf,
                temporal_compression_factor=temporal_cf,
                patch_spatial=patch_spatial,
            )
            if sample.lr_vision_size is not None:
                # An LR-to-HR request also packs its LR, as a clean vision item before the HR target.
                num_vision_tokens += compute_high_resolution_vision_tokens(
                    sample.lr_vision_size,
                    num_frames=sample.num_frames,
                    spatial_compression_factor=spatial_cf,
                    temporal_compression_factor=temporal_cf,
                    patch_spatial=patch_spatial,
                )
    # legacy: inference.py:790-792 (one camera-major item per view, two with the control item); getattr: the packing
    # stand-ins of the route's own tests carry no multiview field, a built OmniSampleArgs always does.
    multiview = getattr(sample, "multiview", None)
    if multiview is not None:
        # 1326aefc3ec: an editing request packs [sources, targets], two items per camera like a transfer request
        has_editing = bool(getattr(multiview, "has_editing_instructions", False))
        num_vision_tokens *= len(multiview.views) * (2 if multiview.has_control or has_editing else 1)
    return num_vision_tokens


def high_resolution_packing_limits(sample: OmniSampleArgs, settings: Any) -> tuple[int, int]:
    """The packed-token lower bound and model limit of one explicit-route (HR/SR) sample, before any media loads.

    Raises when the tokenizer route is not configured or the sample alone exceeds the model's packed-token limit.
    The text term is the generation split of an empty caption under the MoT pipeline's special tokens, which never
    include a BOS token or an end-of-generation token (``add_special_tokens`` + EOS;
    ``_derive_include_end_of_generation_token``); the inferencer repeats the exact check against the loaded pipeline
    (``high_resolution_runtime.validate_high_resolution_runtime``) before loading the batch's media.
    """
    # legacy: packages/cosmos3/cosmos3/inference.py:_iter_packed_batches (the explicit-route preflight, a51298a600c)
    tokenizer_resolution = sample.vision_tokenizer_resolution
    assert tokenizer_resolution is not None
    encode_chunk_frames = getattr(settings.tokenizer, "encode_chunk_frames", None)
    if not isinstance(encode_chunk_frames, Mapping) or tokenizer_resolution not in encode_chunk_frames:
        raise ValueError(f"High-resolution tokenizer route {tokenizer_resolution!r} is not available at runtime.")
    minimum_packed_tokens = vision_token_estimate(sample, settings) + compute_text_split_length(
        0, {}, has_generation=True
    )
    max_packed_tokens = int(settings.max_num_tokens_after_packing)
    if max_packed_tokens >= 0 and minimum_packed_tokens > max_packed_tokens:
        raise ValueError(
            f"High-resolution output requires at least {minimum_packed_tokens} packed tokens, "
            f"which exceeds max_num_tokens_after_packing={max_packed_tokens}."
        )
    return minimum_packed_tokens, max_packed_tokens


def iter_packed_batches(
    items: Iterable[OmniSampleArgs],
    *,
    max_model_len: int | None,
    max_num_seqs: int | None,
    num_tokens: Callable[[OmniSampleArgs], int],
    high_resolution_limits: Callable[[OmniSampleArgs], tuple[int, int]] | None = None,
    batch_key: Callable[[OmniSampleArgs], object | None] | None = None,
) -> Iterator[list[OmniSampleArgs]]:
    """Greedily pack ``items`` in order under the one budget set; a reasoner, multiview or Transfer sample is always a batch of its own.

    ``batch_key`` (``condition_stream_encode``; legacy ``get_batch_key``, inference.py:702, :773-822) lets Transfer samples
    share a batch: consecutive samples with different keys start a new batch, and a Transfer sample whose key is ``None``
    stays alone.

    Explicit high-resolution (``vision_tokenizer_resolution``) samples never share a batch with legacy samples and
    additionally keep each batch's summed minimum packed tokens within the model's packed-token limit;
    ``high_resolution_limits`` returns that ``(minimum, limit)`` pair per explicit sample and raises before any media
    loads when the sample cannot run.
    """
    # legacy: packages/cosmos3/cosmos3/inference.py:_iter_packed_batches (multiview singleton :704)
    assert max_model_len is not None or max_num_seqs is not None, "Either max_model_len or max_num_seqs must be set"
    assert max_model_len is None or max_num_seqs is None, "Either max_model_len or max_num_seqs must be set, not both"
    budget = max_model_len if max_model_len is not None else max_num_seqs
    cur: list[OmniSampleArgs] = []
    used = 0
    running_minimum_packed_tokens = 0
    current_key: object | None = None
    for sa in items:
        assert sa.num_outputs == 1, "num_outputs must be 1"
        key = batch_key(sa) if batch_key is not None else None
        uses_explicit_resolution = getattr(sa, "vision_tokenizer_resolution", None) is not None
        minimum_packed_tokens = 0
        max_packed_tokens = -1
        if uses_explicit_resolution:
            if high_resolution_limits is None:
                raise ValueError("Explicit high-resolution samples need the model's packed-token limits.")
            minimum_packed_tokens, max_packed_tokens = high_resolution_limits(sa)
        if cur and uses_explicit_resolution != (getattr(cur[0], "vision_tokenizer_resolution", None) is not None):
            yield cur
            cur, used, running_minimum_packed_tokens = [], 0, 0
        # legacy: inference.py:3477-3486 transfer_batch_key -> None (a Transfer sample is a batch of its own), :4047 (D-T2-2)
        if (
            sa.model_mode == ModelMode.REASONER
            or getattr(sa, "multiview", None) is not None
            or (bool(control_requests.transfer_hints(sa)) and key is None)
        ):
            if cur:
                yield cur
                cur, used, running_minimum_packed_tokens = [], 0, 0
            yield [sa]
            continue
        if cur and key != current_key:
            yield cur
            cur, used, running_minimum_packed_tokens = [], 0, 0
        current_key = key
        if (
            cur
            and uses_explicit_resolution
            and max_packed_tokens >= 0
            and running_minimum_packed_tokens + minimum_packed_tokens > max_packed_tokens
        ):
            yield cur
            cur, used, running_minimum_packed_tokens = [], 0, 0
        cost = num_tokens(sa) if max_model_len is not None else 1
        if cur and used + cost > budget:
            yield cur
            cur, used, running_minimum_packed_tokens = [], 0, 0
        used += cost
        cur.append(sa)
        running_minimum_packed_tokens += minimum_packed_tokens
    if cur:
        yield cur


# legacy: packages/cosmos3/cosmos3/inference.py:_get_same_sample_attr
BATCH_ATTRIBUTES = (
    "guidance",
    "shift",
    "shift_radar",
    "native_prompt_upsampling",
    "guidance_interval",
    "num_steps",
    "sigma_max",
    "normalize_cfg",
    "prompt_upsampler_max_tokens",
    "prompt_upsampler_temperature",
    "prompt_upsampler_top_k",
    "prompt_upsampler_top_p",
    "prompt_upsampler_repetition_penalty",
    "prompt_upsampler_presence_penalty",
    "prompt_upsampler_seed",
)


def conditioning_family(sample: OmniSampleArgs) -> str:
    """The conditioning structure of a sample's data; samples of different families cannot share a batch."""
    if sample.model_mode == ModelMode.REASONER:
        return "reasoner"
    if sample.model_mode == ModelMode.IMAGE2IMAGE or is_video_editing(sample.model_mode, sample.editing_instruction):
        return "editing"
    if sample.model_mode.is_action or getattr(sample, "camera_trajectory", None) is not None:
        # a camera-trajectory sample's data is the action arm's batch whatever its model_mode (legacy inference.py:2421-2449)
        return "action"
    if sample.vision_path is not None or sample.condition_frame_indexes_vision:
        return "conditioned"
    return "unconditioned"


def validate_batch(batch: Sequence[OmniSampleArgs], settings: Any, prompt_port: Any) -> None:
    """Reject a packed batch whose samples differ in a per-batch attribute or in the structure of their data."""

    def same(attr: str, values: list[Any]) -> None:
        if any(value != values[0] for value in values):
            raise ValueError(f"Attribute '{attr}' is not the same for all samples: {values}")

    distilled = settings.get("fixed_step_sampler_config") is not None
    for attr in BATCH_ATTRIBUTES:
        if not (distilled and attr in ("guidance", "shift")):
            same(attr, [getattr(sample, attr) for sample in batch])
    same("policy", [sample.model_mode == ModelMode.POLICY for sample in batch])
    same("system_prompt", [sample.system_prompt for sample in batch])
    same("media", ["image" if sample.num_frames == 1 else "video" for sample in batch])
    same("conditioning", [conditioning_family(sample) for sample in batch])
    # legacy: inference.py:2387-2440 (_merge_data_batches rejects per-sample dicts with different key sets; only sound
    # samples carry "sound" / "sequence_plan"), so a batch mixing sound and no-sound requests fails before generation.
    same("sound", [bool(sample.enable_sound) for sample in batch])
    # legacy: inference.py:2387-2440 (_merge_data_batches rejects per-sample dicts with different key sets; a multiview
    # sample's dict carries the camera-major keys). iter_packed_batches already keeps a multiview sample alone (:704);
    # this states the rule for any batch handed in directly.
    same("multiview", [sample.multiview is not None for sample in batch])
    # legacy: inference.py:2387-2440 (the Transfer sample's dict carries the control items); iter_packed_batches keeps a hint
    # sample alone, this states the rule for any batch handed in directly (D-T2-2).
    same("transfer", [bool(control_requests.transfer_hints(sample)) for sample in batch])
    # legacy: inference.py:OmniInference.generate_batch (a51298a600c) refuses a batch mixing LR-to-HR and other requests.
    lr_to_hr_flags = [is_lr_to_high_resolution_request(sample, settings) for sample in batch]
    if any(lr_to_hr_flags) and not all(lr_to_hr_flags):
        raise ValueError("Cannot mix LR-to-HR and non-SR requests in one batch.")
    neg_key = "neg_" + prompt_port.input_caption_key
    same(
        "has_negative_prompt",
        [neg_key in get_prompt_sample_data(sample, prompt_port, h=1, w=1, device=None) for sample in batch],
    )


def batch_geometry(values: Sequence[Any]) -> Any:
    """One value for a single-sample batch, the per-sample list otherwise."""
    return values[0] if len(values) == 1 else list(values)


def validate_replica_sample_set(samples: Sequence[OmniSampleArgs], num_replicas: int) -> None:
    """Reject a sample set that several replicas cannot generate in lockstep, before any model is loaded."""
    if num_replicas <= 1:
        return
    if len({sample.model_mode == ModelMode.REASONER for sample in samples}) > 1:
        raise ValueError(
            "Reasoner and vision samples cannot share a run over several replicas "
            f"(num_replicas={num_replicas}): the reasoner decode is a collective of every rank."
        )
    if samples and all(sample.model_mode == ModelMode.REASONER for sample in samples):
        limits = [sample.max_new_tokens for sample in samples]
        if any(limit != limits[0] for limit in limits):
            raise ValueError(
                f"Attribute 'max_new_tokens' is not the same for all samples: {limits} "
                f"(num_replicas={num_replicas}): the replicas decode in lockstep, one collective of "
                "every rank per decode step up to the sample's limit."
            )
    upsampled = [
        sample.name for sample in samples if sample.model_mode != ModelMode.REASONER and sample.native_prompt_upsampling
    ]
    if upsampled:
        raise ValueError(
            f"Native prompt upsampling needs one replica (num_replicas={num_replicas}; opted in: {upsampled}): the "
            "native upsampler decodes each opted-in prompt through the reasoner, whose decode loop votes 'finished' over "
            "every rank at each step (decoding_policy._all_ranks_finished), so replicas holding different numbers of "
            "upsampled prompts cannot stay in lockstep; run one replica (--parallelism-preset latency, cp_size * "
            "cfgp_size == WORLD_SIZE) or drop prompt_upsampling."
        )


def plan_replica_batches(
    samples: Sequence[OmniSampleArgs],
    *,
    replica_id: int,
    num_replicas: int,
    max_model_len: int | None,
    max_num_seqs: int | None,
    settings: Any,
    prompt_port: Any,
    batch_key: Callable[[OmniSampleArgs], object | None] | None = None,
) -> list[list[OmniSampleArgs]]:
    """This replica's batches: samples ``replica_id, replica_id + num_replicas, ...`` packed and judged.

    With ``batch_key`` (``condition_stream_encode``) a single-view Transfer batch is judged by the streaming preparation
    instead (legacy inference.py:4387-4397 dispatched it before any ``_get_same_sample_attr`` check).
    """
    validate_replica_sample_set(samples, num_replicas)
    batches = list(
        iter_packed_batches(
            samples[replica_id::num_replicas],
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            num_tokens=lambda sample: vision_token_estimate(sample, settings),
            high_resolution_limits=lambda sample: high_resolution_packing_limits(sample, settings),
            batch_key=batch_key,
        )
    )
    for batch in batches:
        streamed = (
            batch_key is not None
            and bool(control_requests.transfer_hints(batch[0]))
            and getattr(batch[0], "multiview", None) is None
        )
        if not streamed:
            validate_batch(batch, settings, prompt_port)
    return batches


def padding_batches(sample: OmniSampleArgs, count: int) -> list[list[OmniSampleArgs]]:
    """``count`` batches of one copy of ``sample`` written nowhere, so that every replica issues the same collectives."""
    padding = sample.model_copy(update={"output_dir": None, "name": "padding"})
    return [[padding] for _ in range(count)]


def distilled_sampling_options(executor: Any) -> dict[str, Any]:
    """The original inference entry's choice for a distilled model (``inference.py:3704-3707``, ``:4085-4086``): sample
    with ``model.fixed_step_sampler`` and guidance 1.0 (no text CFG). Shift stays the solver's business
    (``omni_mot_model.py:4504-4506`` forces 0.0 for a ``FixedStepSampler``). Empty for a regular model and for a
    training owner's executor (pipeline and executor inference mode unset: the original's training-side callbacks sampled with
    the model's default solver and their own guidance; only the inference entry chose the distilled solver), so the
    pipeline's configured default solver runs with the request's guidance."""
    inference_mode = getattr(executor, "inference_mode", None)
    if inference_mode is None:
        pipeline_config = getattr(getattr(executor, "pipeline", None), "config", None)
        inference_mode = getattr(
            getattr(executor, "config", None),
            "enable_inference_mode",
            getattr(getattr(pipeline_config, "parallelism", None), "enable_inference_mode", False),
        )
    if not inference_mode:
        return {}
    sampler = getattr(executor, "fixed_step_sampler", None)
    return {} if sampler is None else {"sampler": sampler, "guidance": 1.0}


def _copy_data_batch_structure(value: Any) -> Any:
    """Copy mutable container structure while keeping tensor payloads shared."""
    if isinstance(value, dict):
        return {key: _copy_data_batch_structure(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_data_batch_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_data_batch_structure(item) for item in value)
    return value


def _finalize_data_batch(data_batch: dict[str, Any], batch_size: int, model: Any) -> dict[str, Any]:
    """Return a finalized + validated copy of *data_batch*.

    All mutations (key renames, tensor -> list unbind) are applied to a fresh
    copy of the dict/list/tuple structure so the caller's input dict is never
    modified. Tensor payloads remain shared to avoid expensive copies. This
    prevents one warmup or benchmark iteration from changing the next pass's
    input containers.

    Args:
        data_batch: Input data dict.  Not modified.
        batch_size: Expected number of samples in the batch (used for
            validation against the caption-list length).
        model: Model used to resolve the canonical key names.

    Returns:
        New dict with renames + unbinds applied.

    Raises:
        ValueError: If both old and new variants of a renamed key are
            present, or if the post-finalize caption-list length doesn't
            match ``batch_size``.
    """
    data_batch = _copy_data_batch_structure(data_batch)

    for old_key, new_key in [
        ("video", model.input_video_key),
        ("images", model.input_image_key),
        ("ai_caption", model.input_caption_key),
    ]:
        if old_key in data_batch and new_key != old_key:
            if new_key in data_batch:
                raise ValueError(f"Conflicting keys: '{old_key}' and '{new_key}'")
            data_batch[new_key] = data_batch.pop(old_key)

    # Unstack variable length tensors
    _multi_item_keys = {
        "text_token_ids",
        "action",
        model.input_video_key,
        model.input_image_key,
    }
    for key in _multi_item_keys:
        if key in data_batch and isinstance(data_batch[key], torch.Tensor):
            if key == model.input_image_key:
                data_batch[key] = [
                    t.unsqueeze(0).squeeze(2) for t in torch.unbind(data_batch[key])
                ]  # list of [1,C,H,W]
            elif key == model.input_video_key:
                if data_batch.get("is_preprocessed", False):
                    data_batch[key] = [t.unsqueeze(0) for t in torch.unbind(data_batch[key])]  # list of [1,C,T,H,W]
                else:
                    data_batch[key] = list(torch.unbind(data_batch[key]))
            else:
                data_batch[key] = [[t] for t in torch.unbind(data_batch[key])]

    # Validate
    if len(data_batch[model.input_caption_key]) != batch_size:
        raise ValueError(
            f"Data batch length ({len(data_batch[model.input_caption_key])}) does not match batch size ({batch_size})"
        )

    return data_batch


def supplied_sample_media(item: Any) -> torch.Tensor:  # [C,T,H,W] or [1,C,T,H,W]
    """One sample's media of a supplied raw batch.

    A stacked batch tensor is unbound per sample by ``_finalize_data_batch``; a caller's list passes through as given, and
    the legacy action / camera builders give ``[[video]] * batch_size`` (action.py:368, interactive.py:177), whose
    one-item inner list the model stacks.
    """
    if isinstance(item, (list, tuple)):
        (item,) = item
    return item


def create_batches_from_dataset(
    samples: Iterable[tuple[OmniSampleArgs, dict[str, Any]]],
    model: Any,
    *,
    max_num_seqs: int | None = None,
    max_model_len: int | None = None,
) -> Iterator[tuple[list[OmniSampleArgs], dict[str, Any]]]:
    """Create batches from pre-loaded ``(sample_args, data_batch)`` pairs (legacy: inference.py:2792).

    The dataset-driven resident callers (action eval, the Lance action viewer, the benchmarks' native adapter) hand
    samples that already carry their data. Every writing sample is output-indexed and seed-expanded through
    ``_finalize_sample_args_list``; batches pack under the same one-budget rule as the request route, counting
    tokens with the loaded pipeline's tokenizer and patch geometry as the original did.

    ``model`` is the loaded pipeline (``tokenizer_vision_gen`` + ``config.diffusion_expert_config.patch_spatial``).
    """
    from cosmos_framework.inference.preprocessing.samples import _finalize_sample_args_list

    # Tensor keys whose non-batch dims may differ across samples; promoted to length-1 ``list[Tensor]`` so the
    # merge flattens them by list extension instead of ``torch.cat`` (variable-size videos/actions, 0-D domain_id).
    variable_shape_tensor_keys = {"video", "action", "action_raw", "domain_id"}

    def _prepare_for_merge(db: dict[str, Any]) -> dict[str, Any]:
        updated_db: dict[str, Any] = {}
        for key, value in db.items():
            if key in variable_shape_tensor_keys:
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"Expected {key} to be a tensor, got {type(value)}")
                updated_db[key] = [value.squeeze(0)]
            else:
                updated_db[key] = value
        return updated_db

    def _expanded_samples() -> Iterator[tuple[OmniSampleArgs, dict[str, Any]]]:
        # Each seed-expanded sibling gets its own shallow copy so a caller-side top-level reassignment on a
        # singleton merged batch cannot leak into the next sibling (legacy: inference.py:2880-2900).
        for sa, db in samples:
            updated_db = _prepare_for_merge(db)
            for exp_sa in _finalize_sample_args_list([sa]):
                yield exp_sa, dict(updated_db)

    def _num_tokens(sa: OmniSampleArgs) -> int:
        tokenizer = getattr(model, "tokenizer_vision_gen", None)
        if tokenizer is None:
            raise ValueError("Vision token counting requires a vision tokenizer.")
        return vision_token_count(
            sa,
            spatial_compression_factor=int(tokenizer.spatial_compression_factor),
            temporal_compression_factor=int(tokenizer.temporal_compression_factor),
            patch_spatial=int(model.config.diffusion_expert_config.patch_spatial),
        )

    pairs: dict[int, dict[str, Any]] = {}

    def _items() -> Iterator[OmniSampleArgs]:
        for sa, db in _expanded_samples():
            pairs[id(sa)] = db
            yield sa

    for batch in iter_packed_batches(
        _items(), max_model_len=max_model_len, max_num_seqs=max_num_seqs, num_tokens=_num_tokens
    ):
        chunk_data = [pairs.pop(id(sa)) for sa in batch]
        yield batch, _merge_data_batches(chunk_data)


def _merge_data_batches(batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-sample data dicts into a single batched dict.

    Values that are lists are concatenated. Tensors with a batch dimension are
    concatenated along dim 0. Scalar/bool values are taken from the first
    batch (and must be equal across all batches).

    **Aliasing contract.** For a single-batch input, the returned dict is
    ``batches[0]`` itself (no copy) — this avoids an unnecessary
    ``torch.cat`` / list rebuild on the hot path. For a multi-batch input,
    the returned dict is freshly allocated (list values via list-comp,
    tensor values via ``torch.cat``).

    The singleton fast path is safe to consume because the in-tree
    producers already hand this function dicts that the caller fully owns:

    - ``create_batches_from_dataset`` shallow-copies the per-sample dict
      once per seed-expanded sibling in ``_expanded_samples``, so the
      ``batches[0]`` returned here aliases only that sibling's copy — a
      caller-side top-level mutation cannot leak into sibling samples.
    - ``_finalize_data_batch`` shallow-copies its input before applying
      any rename / unbind, so the ``generate_batch`` path is also safe.

    If you add a new producer that hands shared dict references in, copy
    at the producer (matching ``_expanded_samples``) rather than removing
    this fast path — concatenating a length-1 list / single tensor on
    every singleton batch is meaningful overhead on the hot path.

    Args:
        batches (list[dict[str, Any]]): List of data batches to merge. Must be
            non-empty.

    Returns:
        dict[str, Any]: Merged data batch.

    Raises:
        ValueError: If the batches have different keys, if values for the same
            key have inconsistent Python types across batches, or if
            scalar/bool values are not equal across all batches.
    """
    if len(batches) == 1:
        return batches[0]

    # First ensure that all batches have the same keys.
    reference_keys = set(batches[0].keys())
    for i, batch in enumerate(batches[1:], start=1):
        if set(batch.keys()) != reference_keys:
            raise ValueError(f"Batch {i} keys {set(batch.keys())} differ from batch 0 keys {reference_keys}")

    # Then merge the batches.
    merged: dict[str, Any] = {}
    keys = batches[0].keys()
    for key in keys:
        values = [b[key] for b in batches if key in b]
        first = values[0]
        # Without this guard, mixing ``list`` and ``Tensor`` values for the
        # same key silently produces wrong shapes: the ``isinstance(first, list)``
        # branch below uses ``for item in v`` which is also valid on Tensors
        # (it iterates dim 0), so subsequent Tensor values get unpacked into
        # the merged list as slices rather than triggering a clear error.
        if not all(isinstance(v, type(first)) for v in values):
            raise ValueError(
                f"Inconsistent value types for key '{key}': "
                f"{[type(v).__name__ for v in values]}. "
                "Normalize the type at the source (e.g. always emit a list[Tensor]) "
                "before calling _merge_data_batches."
            )
        if isinstance(first, list):
            merged[key] = [item for v in values for item in v]
        elif isinstance(first, torch.Tensor):
            if first.ndim <= 0:
                raise ValueError("Tensor must have at least one (batch) dimension")
            merged[key] = torch.cat(values, dim=0)
        else:
            if not all(v == values[0] for v in values):
                raise ValueError(f"Key {key} values are not the same: {values}")
            merged[key] = first
    return merged
