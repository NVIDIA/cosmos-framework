# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Batched cached-video Euler inference using independent VPP2 model components.

Noise is sampled separately per request before concatenation, so batch membership
never changes a request's random stream. Video prefill and action denoising execute
with a real batch dimension. VAE encoding retains the reference per-video path.
"""

import torch


@torch.no_grad()
def infer_actions(policy, requests: list[dict]) -> torch.Tensor:
    model = policy.model
    if not requests:
        raise ValueError("An inference batch must be nonempty")
    if model.video_expert.video_attention_mask_mode not in {"bidirectional", "first_frame_causal", "three_frame"}:
        raise ValueError("Unsupported VPP2 video attention mode")
    if policy.action_horizon % model.action_chunk_size:
        raise ValueError("Action horizon must align to token chunks")
    token_horizon = policy.action_horizon // model.action_chunk_size
    device, dtype = model.device, model.torch_dtype
    conditions, clips, videos, actions = [], [], [], []
    for request in requests:
        condition = request["condition_video"].to(device=device, dtype=dtype)
        latent = model._encode_separate_condition_latents(condition, tiled=policy.tiled)
        conditions.append(latent)
        clips.append(model._encode_clip_fea_from_video(condition[:, :, :1]))
        videos.append(
            model._sample_action_video_latents(
                first_frame_latents=latent,
                num_video_frames=policy.num_video_frames,
                generator=torch.Generator(device=policy.rand_device).manual_seed(request["video_seed"]),
                rand_device=policy.rand_device,
            )
        )
        actions.append(
            torch.randn(
                (1, token_horizon, model.action_expert.action_dim),
                generator=torch.Generator(device=policy.rand_device).manual_seed(request["action_seed"]),
                device=policy.rand_device,
                dtype=torch.float32,
            ).to(device=device, dtype=dtype)
        )
    # [B,C,T,H,W] video latents; [B,action_tokens,action_dim] action noise.
    condition, video, action = map(torch.cat, (conditions, videos, actions))
    clip = torch.cat(clips) if clips[0] is not None else None
    # Preserve each request's encoder kernel shapes independently of batch peers.
    contexts, masks = [], []
    for item in requests:
        context, context_mask = model.encode_prompt(item["prompt"])
        proprio = item["proprio"].reshape(1, -1).to(device=device, dtype=dtype)
        context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
        contexts.append(context)
        masks.append(context_mask)
    context, context_mask = torch.cat(contexts), torch.cat(masks)
    timestep_video = torch.full(
        (len(requests),), float(model.train_video_scheduler.num_train_timesteps), device=device, dtype=dtype
    )
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    clean_layer = getattr(model, "action_clean_first_frame_start_layer", None)
    clean_cutoff = getattr(model, "action_clean_first_frame_timestep_cutoff", None)
    first_source = getattr(model, "action_first_frame_kv_source", "clean_prefill")
    clean_enabled = clean_layer is not None or clean_cutoff is not None
    cache, mask, length = model._build_frozen_video_cache(
        latents=video,
        timestep_video=timestep_video,
        context=context,
        context_mask=context_mask,
        condition_latents=condition,
        clip_fea=clip,
        action_seq_len=action.shape[1],
        fuse_vae_embedding_in_latents=fuse,
        return_video_prediction=False,
        max_video_layers=None if clean_enabled and first_source == "noisy_cache_prefix" else clean_layer,
    )
    clean = {}
    if clean_enabled:
        if first_source == "noisy_cache_prefix":
            clean_cache, clean_mask, clean_length = model._build_noisy_first_frame_cache_view(
                video_kv_cache=cache,
                video_seq_len=length,
                video_latent_frames=int(video.shape[2]),
                action_seq_len=int(action.shape[1]),
            )
        else:
            clean_cache, clean_mask, clean_length = model._build_frozen_video_cache(
                latents=condition[:, :, :1],
                timestep_video=torch.zeros_like(timestep_video),
                context=context,
                context_mask=context_mask,
                condition_latents=condition[:, :, :1],
                clip_fea=clip,
                action_seq_len=action.shape[1],
                fuse_vae_embedding_in_latents=fuse,
                action_visible_video_frames=1,
            )
        clean = dict(
            clean_first_frame_kv_cache=clean_cache,
            clean_first_frame_attention_mask=clean_mask,
            clean_first_frame_video_seq_len=clean_length,
        )
        if clean_layer is not None:
            clean["clean_first_frame_start_layer"] = clean_layer
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=policy.num_inference_steps,
        device=device,
        dtype=action.dtype,
        shift_override=policy.sigma_shift,
    )
    for step, delta in zip(timesteps, deltas, strict=True):
        prediction = model._predict_action_noise_with_cache(
            latents_action=action,
            timestep_action=step.expand(len(requests)).to(device=device, dtype=action.dtype),
            context=context,
            context_mask=context_mask,
            video_kv_cache=cache,
            attention_mask=mask,
            video_seq_len=length,
            **clean,
        )
        action = model.infer_action_scheduler.step(prediction, delta, action)
    return model._unpack_action_tokens(action).detach().to(device="cpu", dtype=torch.float32)
