# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The Interactive executor's shared generation prep for one autoregressive request (RF-032-4 T4 block 1 S2; D-T4-14).

The original prepared the loop's inputs inside ``iter_samples_from_batch_autoregressive`` (``omni_mot_causal_model.py`` at
T f29a23915ed, CM:2105-2203): ``get_data_and_condition`` on the call site's batch (``build_transfer_batch`` for Transfer,
transfer.py:1340-1356; ``get_sample_data`` otherwise) and ``_get_inference_text_tokens`` (omni_mot_model.py:2899-2940) once,
before the first frame. The route has no legacy batch: ``MoTPipelineExecutor.generate_latents`` (trainer/pipelines/mot/
executor.py) builds the clean latents from plain values and the ``control_generation`` request mapping, and this module is
the single-sample slice of that construction for the AR loop -- the same ``video_tokenizer.encode`` calls on the same
tensors (the control items and the target whole, the i2v prefix only, zeros elsewhere), the same ``fps_vision`` tensor, the
same ``tokenize_caption`` for the conditional and the unconditional caption (``negative_prompt or ""``: the original's
unconditional list was never ``None``). It stays beside the shared executor instead of being factored out of it because
that file is RF-030 gate-pinned (task record RF-032-4.md section 18, open item for Area C). The sequence plans and
``share_vision_temporal_positions`` stay with the loop, which reads them from the request, as at T.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.data.generator.causal.data_batch import condition_frame_indexes_vision_from_batch
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
    GenerationDataClean,
)
from cosmos_framework.data.sequence_packing import SequencePlan, build_sequence_plans_from_data_batch
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import vae_component_guard
from cosmos_framework.trainer.pipelines.interactive import (
    ar_lidar_inputs,
    ar_rolling_prompts,
)
from cosmos_framework.trainer.pipelines.mot import (
    action_generation,
    control_generation,
    multiview_generation,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import _per_view_caption_groups
from cosmos_framework.trainer.pipelines.mot.sampling_batches import batch_geometry


def prepare_single_view_ar_batch(
    pipeline: Any,
    data_batch: dict[str, Any],
    mode: str,
    prefix_frame_count: int | None,
) -> tuple[list[int], GenerationDataClean]:
    condition_frame_indexes: list[int] = []
    if mode == "image2video":
        if prefix_frame_count is not None:
            if prefix_frame_count < 1:
                raise ValueError(f"prefix_frame_count must be >= 1, got {prefix_frame_count}")
            condition_frame_indexes = list(range(prefix_frame_count))
        else:
            condition_frame_indexes = condition_frame_indexes_vision_from_batch(data_batch) or [0]
    elif mode == "forward_dynamics":
        condition_frame_indexes = condition_frame_indexes_vision_from_batch(data_batch)

    gen_data_clean = pipeline.get_data_and_condition(
        data_batch,
        vision_condition_indexes=[condition_frame_indexes] if condition_frame_indexes else None,
        retain_raw_state_vision=(INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY not in data_batch),
    )
    pipeline._release_inference_raw_vision(data_batch, gen_data_clean)
    return condition_frame_indexes, gen_data_clean


def prepare_multiview_transfer_ar_batch(
    pipeline: Any, data_batch: dict[str, Any]
) -> tuple[list[SequencePlan], list[list[str]], GenerationDataClean]:
    sequence_plans = build_sequence_plans_from_data_batch(
        data_batch=data_batch,
        input_video_key=pipeline.input_video_key,
        input_image_key=pipeline.input_image_key,
    )
    if len(sequence_plans) != 1:
        raise ValueError(f"Multiview transfer AR requires batch_size=1, got {len(sequence_plans)} samples.")
    caption_groups = _per_view_caption_groups(data_batch[pipeline.input_caption_key])
    pipeline._apply_inference_caption_plan(sequence_plans, caption_groups)
    vision_condition_indexes = [sequence_plans[0].condition_frame_indexes_vision]
    gen_data_clean = pipeline.get_data_and_condition(
        data_batch,
        vision_condition_indexes=vision_condition_indexes,
        retain_raw_state_vision=False,
    )
    pipeline._release_inference_raw_vision(data_batch, gen_data_clean)
    return sequence_plans, caption_groups, gen_data_clean


def _encode_item(
    pipeline: Any,
    pixels: torch.Tensor,  # [3,T,H,W] normalized pixels at the generation size
    plural: str,
    singular: str,
    sample_height: int,
    sample_width: int,
) -> torch.Tensor:  # [1,C_latent,T_latent,H/spatial,W/spatial]
    """``generate_latents.encode_item`` for one item: the whole clip through the pipeline's video tokenizer, float32 in."""
    tokenizer = pipeline.video_tokenizer
    spatial = tokenizer.spatial_compression_factor
    if (
        pixels.dim() != 4
        or pixels.shape[0] != 3
        or pixels.shape[2:] != (sample_height, sample_width)
        or not pixels.is_floating_point()
    ):
        raise ValueError(f"{plural} must be normalized floating tensors shaped [3,T,H,W] at the generation size.")
    item_latent_frames = tokenizer.get_latent_num_frames(pixels.shape[1])
    with vae_component_guard("vae_encoder"):
        encoded = tokenizer.encode(pixels.to(device=pipeline.device, dtype=torch.float32)[None])
    if encoded.shape != (1, tokenizer.latent_ch, item_latent_frames, sample_height // spatial, sample_width // spatial):
        raise ValueError(f"The {singular} encode must produce its latent frames at the generation size.")
    return encoded.contiguous().float()


def prepare_ar_generation_inputs(
    pipeline: Any,
    prompt: str,
    *,
    height: int,
    width: int,
    num_frames: int,
    fps: float,
    negative_prompt: str | None = None,
    system_prompt: str | None = None,
    conditioning_image: torch.Tensor | None = None,
    condition_frame_indexes_vision: Sequence[int] | None = None,
    control: Mapping[str, Any] | None = None,
    action: Sequence[Mapping[str, Any]] | None = None,
    multiview: Mapping[str, Any] | None = None,
    caption_chunk: Mapping[str, Any] | None = None,
    lidar: Any | None = None,
) -> ARGenerationInputs:
    """The AR loop's inputs for one sample, built as ``generate_latents`` builds a one-prompt batch.

    ``height`` / ``width`` / ``num_frames`` / ``fps`` are the generated clip's geometry (``num_frames`` in pixel frames);
    ``conditioning_image`` is the i2v prefix (``[3,H,W]`` or ``[3,T,H,W]``, normalized, at most the conditioned latent
    prefix's pixel frames, padded by repeating its last frame) with ``condition_frame_indexes_vision`` its latent frames
    (``None`` keeps ``generate_latents``' rule: ``[0]`` with a tensor, ``[]`` without); ``control`` is the
    ``control_generation.CONTROL_REQUEST_KEYS`` mapping of the whole clip (Transfer: the control items ahead of the target,
    the target's conditioning from the mapping) and excludes prefix conditioning. ``action`` is the legacy action batch dict of
    the action modes (one entry; ``preprocessing/action.py``'s ``get_action_sample_data``), consumed as ``generate_latents`` consumes it:
    the clean vision latent comes from the batch's padded clip (``action_generation.clean_vision_latents``) and the five action fields
    land on the data (``with_action_data``); the plan stays with the loop (``action_plans``), the conditioned prefix is the plan's.
    """
    geometry = batch_geometry(1, height=height, width=width, num_frames=num_frames, fps=fps)
    (sample_height,), (sample_width,), (frame_count,) = geometry.heights, geometry.widths, geometry.frame_counts
    if any(value <= 0 for value in geometry.fps_values):
        raise ValueError("fps must be positive.")
    tokenizer = pipeline.video_tokenizer
    spatial = tokenizer.spatial_compression_factor
    if sample_height <= 0 or sample_width <= 0 or sample_height % spatial or sample_width % spatial:
        raise ValueError("height and width must be positive multiples of the VAE spatial stride.")
    latent_frames = tokenizer.get_latent_num_frames(frame_count)
    if frame_count <= 0 or tokenizer.get_pixel_num_frames(latent_frames) != frame_count:
        raise ValueError("num_frames must round-trip through the video tokenizer's frame geometry.")

    controls = control_generation.control_requests([control], count=1) if control is not None else None
    actions = (
        action_generation.action_batch(action, count=1, input_video_key=pipeline.input_video_key) if action else None
    )
    views = (
        multiview_generation.multiview_requests([multiview], count=1, controls=controls)
        if multiview is not None
        else None
    )
    plans: list[SequencePlan] | None = None
    if controls is not None:
        if conditioning_image is not None or (condition_frame_indexes_vision and views is None):
            raise ValueError("Control requests are exclusive with conditioning images and prefix conditioning.")
        if actions is not None:
            raise ValueError("Control requests are exclusive with action and sound generation.")
        indexes = list(controls[0].condition_frame_indexes)
        control_pixels = control_generation.control_items(controls, 0)
        assert control_pixels is not None
        if views is not None:
            # T4c-A (D-T4c-4): the multiview Transfer sample as ``generate_latents`` builds it -- camera-major [control, target] items
            # encoded per camera (``multiview_generation.encode_items``), the control plan then the caption plan (``text_view_ids``).
            if views[0].frames_per_view != frame_count:
                raise ValueError(
                    "The multiview request's frames_per_view must equal num_frames (the per-view frame count)."
                )
            if condition_frame_indexes_vision is not None and list(condition_frame_indexes_vision) != indexes:
                raise ValueError(
                    "The multiview prefix must equal the control request's condition_frame_indexes (per-view-local)."
                )
            clean_latents = multiview_generation.encode_items(
                pipeline, views[0], control_pixels, sample_height=sample_height, sample_width=sample_width
            )
            base_plan = SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[])
            plans = multiview_generation.multiview_plans(
                views,
                control_generation.control_plans(controls, [base_plan]),
                joint_attn_implementation=pipeline.config.joint_attn_implementation,
            )
        else:
            if tokenizer.get_latent_num_frames(control_pixels[-1].shape[1]) != latent_frames:
                raise ValueError("The control target must have the generation's frame count.")
            clean_latents = [
                _encode_item(pipeline, item, "Control items", "control item", sample_height, sample_width)
                for item in control_pixels[:-1]
            ]
            clean_latents.append(
                _encode_item(
                    pipeline, control_pixels[-1], "Control targets", "control target", sample_height, sample_width
                )
            )
    else:
        if actions is not None:
            if conditioning_image is not None or condition_frame_indexes_vision:
                # the action batch carries the clip and its plan's conditioned prefix (D4 of RF-032-3: a function of the mode)
                raise ValueError("An action batch is exclusive with conditioning images and prefix conditioning.")
            indexes = list(actions.plans[0].condition_frame_indexes_vision)
        elif condition_frame_indexes_vision is None:
            indexes = [] if conditioning_image is None else [0]
        else:
            indexes = [int(frame) for frame in condition_frame_indexes_vision]
        latent = torch.zeros(
            1,
            tokenizer.latent_ch,
            latent_frames,
            sample_height // spatial,
            sample_width // spatial,
            device=pipeline.device,
            dtype=torch.float32,
        )
        if actions is None:
            if indexes and conditioning_image is None:
                raise ValueError("Conditioned latent frames need a conditioning tensor.")
            if conditioning_image is not None:
                if not tokenizer.is_causal:
                    raise ValueError("Image-prefix conditioning requires a causal video tokenizer.")
                image = conditioning_image
                if image.dim() == 3:
                    if image.shape != (3, sample_height, sample_width) or not image.is_floating_point():
                        raise ValueError("Conditioning images must be normalized floating tensors shaped [3,H,W].")
                    pixels = image[:, None]  # [3,1,H,W]
                elif (
                    image.dim() == 4
                    and image.shape[0] == 3
                    and image.shape[2:] == (sample_height, sample_width)
                    and image.is_floating_point()
                ):
                    pixels = image  # [3,T,H,W]
                else:
                    raise ValueError("Conditioning videos must be normalized floating tensors shaped [3,T,H,W].")
                needed_latent = max(indexes) + 1 if indexes else 1
                needed_pixels = tokenizer.get_pixel_num_frames(needed_latent)
                if pixels.shape[1] > needed_pixels:
                    raise ValueError(
                        "Conditioning videos may carry at most the pixel frames of the conditioned latent prefix."
                    )
                if pixels.shape[1] < needed_pixels:
                    # The original builds the batch by repeating the last conditioning frame.
                    pad = pixels[:, -1:].expand(-1, needed_pixels - pixels.shape[1], -1, -1)
                    pixels = torch.cat([pixels, pad], dim=1)
                with vae_component_guard("vae_encoder"):
                    encoded = tokenizer.encode(pixels.to(device=pipeline.device, dtype=torch.float32)[None])
                if encoded.shape != (
                    1,
                    tokenizer.latent_ch,
                    needed_latent,
                    sample_height // spatial,
                    sample_width // spatial,
                ):
                    raise ValueError("The causal prefix encode must produce exactly the conditioned latent frames.")
                latent[:, :, :needed_latent].copy_(encoded.contiguous().float())
        # an action batch: the zeros template is replaced by the batch's clip below (clean_vision_latents)
        clean_latents = [latent]
    # generate_latents (mot/executor.py:570, :582): the action batch's padded clip becomes the clean vision latent and the
    # five action fields ride on the data; both are no-ops without an action batch.
    clean_latents = action_generation.clean_vision_latents(pipeline, actions, clean_latents)

    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=geometry.is_image_batch,
        x0_tokens_vision=clean_latents,
        fps_vision=geometry.fps_tensor(device=pipeline.device, dtype=pipeline.dtype),
        num_vision_items_per_sample=[len(clean_latents)] if len(clean_latents) > 1 else None,
    )
    data = control_generation.with_control_data(data, controls)
    data = action_generation.with_action_data(data, actions, device=pipeline.device)
    if lidar is not None:
        # T4d J4: the joint camera + LiDAR sample -- the LiDAR pair and the joint plan flags on top of the camera arm
        # (legacy build_joint_cam_lidar_batch; the admission's LidarARInputs is the control side)
        if views is None or controls is None or plans is None:
            raise ValueError("Joint LiDAR inputs need the multiview control arm (a camera-major control request).")
        data, plans = ar_lidar_inputs.with_joint_lidar(
            pipeline, data, plans, lidar, control_weight=float(controls[0].weights[0])
        )

    # Resolve the complete rig only after the LiDAR item counts are known.
    geometry_mode = "baseline"
    if lidar is not None:
        attention = getattr(pipeline.config, "multiview_attention", None)
        geometry_mode = getattr(attention, "geometry_position_encoding", "baseline")
    # Unconditional like generate_latents (mot/executor.py:602): without a multiview request the helper applies the plain
    # sample's non-rig view id on a network with rig view embeddings (legacy inference.py:2314-2315 sets the marker in the
    # generic batch before either dispatch), so the causal path refuses nothing the original accepts.
    data = multiview_generation.with_multiview_data(
        data,
        views,
        num_view_embeddings=pipeline.config.diffusion_expert_config.num_view_embeddings,
        geometry_mode=geometry_mode,
    )

    # The original tokenized both captions with the batch's system prompt (omni_mot_model.py:2912-2940, is_video=False);
    # ``tokenize_caption`` is the route's single tokenization entry with exactly that behaviour.
    def tokenize(texts: Sequence[str]) -> list[list[int]]:
        return [pipeline.tokenize_caption(text, system_prompt=system_prompt) for text in texts]

    # one list per sample, or one per camera on the per-view-caption layout (``multiview_generation.text_tokens``)
    cond_text_tokens, uncond_text_tokens = multiview_generation.text_tokens(
        views, [prompt], [negative_prompt or ""], tokenize
    )
    schedule = metadata = None
    if views is not None and ar_rolling_prompts.is_rolling_student(pipeline.config):
        schedule, metadata = ar_rolling_prompts.rolling_prompt_schedule(
            pipeline,
            cond_text_tokens,
            num_views=views[0].num_views,
            fps=fps,
            num_frames=frame_count,
            prompt=list(views[0].captions) if views[0].captions is not None else prompt,
            caption_chunk=caption_chunk,
            per_view_captions=views[0].captions is not None,
            tokenize=tokenize,
        )
    elif views is not None and caption_chunk is not None:
        # Non-segmented camera and joint samples use plain caption tokens and still publish the consumed chunk.
        metadata = [
            {
                "frame_range": [int(caption_chunk["frame_start"]), int(caption_chunk["frame_end"]) - 1],
                "prompt": list(views[0].captions) if views[0].captions is not None else prompt,
                "seed": caption_chunk["seed"],
            }
        ]
    return ARGenerationInputs(
        gen_data_clean=data,
        cond_text_tokens=cond_text_tokens,
        uncond_text_tokens=uncond_text_tokens,
        condition_frame_indexes_vision=indexes,
        sequence_plans=plans,
        rolling_prompt_schedule=schedule,
        caption_chunk_metadata=metadata,
    )
