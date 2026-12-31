# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""FLUX.2 Klein training hooks for the upstream Diffusers pipeline."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from cosmos_framework.model.common.flow_matching import flow_inputs, target_loss
from cosmos_framework.trainer.pipelines.diffusers.distributed import agree_on_inputs


@dataclass(frozen=True)
class KleinTrainingOutput:
    """A single supervised forward. Only predictions retain the Transformer graph."""

    pixels: torch.Tensor | None
    z: torch.Tensor
    noise: torch.Tensor
    sigma: torch.Tensor
    timestep: torch.Tensor
    img_ids: torch.Tensor
    txt_ids: torch.Tensor
    embeddings: torch.Tensor
    noisy: torch.Tensor
    tokens: torch.Tensor
    target: torch.Tensor
    prediction: torch.Tensor
    packed_prediction: torch.Tensor
    velocity: torch.Tensor


def klein_blocks(root: torch.nn.Module) -> list[torch.nn.Module]:
    """Follow Klein's dual-stream then single-stream execution order."""
    dual = getattr(root, "transformer_blocks", None)
    single = getattr(root, "single_transformer_blocks", None)
    if (
        not isinstance(dual, torch.nn.ModuleList)
        or not isinstance(single, torch.nn.ModuleList)
        or not dual
        or not single
    ):
        raise ValueError("Klein FSDP2 requires dual- and single-stream Transformer blocks")
    return [*dual, *single]


def configure_training(model: Any, stage: str | None, *, upstream_parity: bool = False) -> None:
    """Select full FP32 master weights or the official rank-4 LoRA recipe before sharding."""
    if stage not in ("full", "lora"):
        raise ValueError("Klein training requires stage='full' or stage='lora'")
    transformer = model.transformer
    if getattr(transformer, "peft_config", None):
        raise ValueError("Klein training requires a base Transformer without attached adapters")
    model.vae.requires_grad_(False).eval()
    model.text_encoder.requires_grad_(False).eval()
    if stage == "full":
        transformer.to(dtype=torch.float32).requires_grad_(True)
    else:
        from peft import LoraConfig

        # DreamBooth casts the entire Qwen encoder, including its non-persistent RoPE
        # frequencies. from_pretrained(torch_dtype=...) alone keeps these in FP32.
        if upstream_parity:
            model.text_encoder.to(dtype=model.vae.dtype)
        transformer.requires_grad_(False)
        # Match the upstream DreamBooth projections, including the single-stream fused layers.
        targets = [
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "to_qkv_mlp_proj",
            *[f"single_transformer_blocks.{i}.attn.to_out" for i in range(len(transformer.single_transformer_blocks))],
        ]
        transformer.add_adapter(
            LoraConfig(r=4, lora_alpha=4, lora_dropout=0.0, init_lora_weights="gaussian", target_modules=targets)
        )
        selected = [name for name, p in transformer.named_parameters() if p.requires_grad]
        if not selected or any("lora_" not in name for name in selected):
            raise ValueError("Klein LoRA must train only low-rank adapter parameters")
        if not upstream_parity:
            # PEFT adopts the base dtype on injection. Keep FP32 masters before FSDP and AdamW.
            for param in transformer.parameters():
                if param.requires_grad:
                    param.data = param.data.float()
    transformer.train()


def _latents(
    model: Any, batch: dict[str, Any], device: torch.device, lora: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Accept a PIL image, normalized RGB pixels, or already normalized patchified VAE latents."""
    if sum(k in batch for k in ("latents", "image", "pixel_values")) != 1:
        raise ValueError("Supply exactly one of image, pixel_values or latents")
    if "latents" in batch:
        return None, batch["latents"].to(device)
    pixels = batch.get("pixel_values")
    if pixels is None:
        pixels = model.image_processor.preprocess(batch["image"], height=batch.get("height"), width=batch.get("width"))
    if pixels.ndim != 4 or pixels.shape[1] != 3 or any(n % 16 for n in pixels.shape[2:]):
        raise ValueError("Klein expects normalized RGB [B,3,H,W] with H and W divisible by 16")
    pixels = pixels.to(device=device, dtype=model.vae.dtype)
    if not lora:
        return pixels, model._encode_vae_image(pixels, generator=None)
    # DreamBooth takes FP32 statistics before converting the VAE to BF16. The Base 4B
    # snapshot stores these buffers in BF16, so casting them back is lossless.
    vae = model.vae
    mean = vae.bn.running_mean.float().view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.float().view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    latent = model._patchify_latents(vae.encode(pixels).latent_dist.mode())
    return pixels, (latent - mean) / std


def _conditioning(
    model: Any, batch: dict[str, Any], device: torch.device, *, dreambooth: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if ("embeddings" in batch) != ("txt_ids" in batch):
        raise ValueError("Klein cached text requires both embeddings and txt_ids")
    if "embeddings" in batch:
        return batch["embeddings"].to(device), batch["txt_ids"].to(device)
    if "prompt" not in batch:
        raise ValueError("Klein training requires a prompt or cached text embeddings")
    # The official LoRA script selects different Qwen layers from the generation pipeline.
    return model.encode_prompt(
        prompt=batch["prompt"],
        device=device,
        max_sequence_length=512,
        text_encoder_out_layers=(10, 20, 30) if dreambooth else (9, 18, 27),
    )


def _schedule(model: Any, batch: dict[str, Any], z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    size = z.shape[0]
    if "timestep" in batch or "sigma" in batch:
        if "timestep_index" in batch or "timestep" not in batch or "sigma" not in batch:
            raise ValueError("Supply (timestep, sigma) together or timestep_index")
        timestep = torch.as_tensor(batch["timestep"], device=z.device).reshape(-1).expand(size)
        sigma = torch.as_tensor(batch["sigma"], device=z.device, dtype=z.dtype).reshape(-1).expand(size)
        if not ((sigma >= 0) & (sigma <= 1) & torch.isfinite(timestep)).all().item():
            raise ValueError("Klein expects finite timesteps and sigma in [0, 1]")
    else:
        # Inference replaces the timetable with a short Euler schedule. Never reuse that state.
        schedule = type(model.scheduler).from_config(model.scheduler.config)
        steps = len(schedule.timesteps)
        if "timestep_index" in batch:
            indices = torch.as_tensor(batch["timestep_index"], device="cpu").reshape(-1).expand(size)
            if indices.dtype not in (torch.int32, torch.int64) or (indices < 0).any() or (indices >= steps).any():
                raise ValueError("Expected an integer timestep_index inside the training schedule")
        else:
            # The official recipe samples the unweighted density on the CPU.
            indices = (torch.rand(size, device="cpu") * steps).long()
        timestep = schedule.timesteps[indices].to(z.device)
        sigma = schedule.sigmas[indices].to(z)
    return timestep, sigma.reshape(size, 1, 1, 1)


def _noise(batch: dict[str, Any], z: torch.Tensor) -> torch.Tensor:
    if "noise" in batch:
        if "noise_seed" in batch or batch["noise"].shape != z.shape:
            raise ValueError("Supply noise matching the latent shape or noise_seed")
        return batch["noise"].to(z)
    if "noise_seed" in batch:
        generator = torch.Generator(device=z.device).manual_seed(int(batch["noise_seed"]))
        return torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
    return torch.randn_like(z)


def _check_shared_positions(ids: torch.Tensor, name: str) -> None:
    # Flux2Transformer2DModel computes rotary embeddings from row zero for the whole batch.
    if ids.shape[0] > 1 and not torch.equal(ids, ids[:1].expand_as(ids)):
        raise ValueError(f"Group samples by layout: {name} must be identical across the batch")


def _append_references(
    batch: dict[str, Any], tokens: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference conditioning always follows the target and never contributes to the target loss."""
    if "reference_tokens" not in batch and "reference_ids" not in batch:
        return tokens, ids
    if "reference_tokens" not in batch or "reference_ids" not in batch:
        raise ValueError("Supply reference_tokens and reference_ids together")
    refs, pos = batch["reference_tokens"], batch["reference_ids"]
    if refs.ndim != 3 or refs.shape[::2] != tokens.shape[::2] or pos.shape != (*refs.shape[:2], 4):
        raise ValueError("Expected reference_tokens [B,N,128] and reference_ids [B,N,4]")
    _check_shared_positions(pos, "reference_ids")
    return torch.cat((tokens, refs.to(tokens)), dim=1), torch.cat((ids, pos.to(ids)), dim=1)


def forward_train(model: Any, batch: dict[str, Any], *, upstream_parity: bool = False) -> KleinTrainingOutput:
    """Run a single conditioned flow prediction. Noise and schedule may be supplied for replay."""
    transformer = model.transformer
    device = next(transformer.parameters()).device
    lora = bool(getattr(transformer, "peft_config", None))
    with agree_on_inputs(transformer), torch.no_grad():
        pixels, z = _latents(model, batch, device, lora)
        if z.ndim != 4 or z.shape[1] != 128 or not z.is_floating_point() or z.numel() == 0:
            raise ValueError("Expected normalized Klein latents [B,128,H,W]")
        # Keep noise, sigma and velocity in FP32, including for precomputed BF16 latents.
        if not upstream_parity:
            z = z.float()
        embeddings, txt_ids = _conditioning(model, batch, device, dreambooth=lora and upstream_parity)
        if (
            embeddings.ndim != 3
            or embeddings.shape[0] != z.shape[0]
            or embeddings.shape[2] != transformer.config.joint_attention_dim
            or txt_ids.shape != (*embeddings.shape[:2], 4)
        ):
            raise ValueError("Klein text embeddings or four-axis IDs do not match the image batch")
        _check_shared_positions(txt_ids, "txt_ids")
        img_ids = model._prepare_latent_ids(z).to(device)
        noise = _noise(batch, z)
        timestep, sigma = _schedule(model, batch, z)
        # Klein packs normalized 128-channel tokens. FireRed supplies only the flow arithmetic.
        tokens, velocity = flow_inputs(model._pack_latents(z), model._pack_latents(noise), sigma.flatten(2))
        noisy = tokens.transpose(1, 2).reshape_as(z)
        target = velocity.transpose(1, 2).reshape_as(z)
        hidden, position = _append_references(batch, tokens, img_ids)
    dtype = model.vae.dtype
    attention = sdpa_kernel(SDPBackend.MATH) if upstream_parity and not lora else nullcontext()
    with (
        attention,
        torch.autocast(device.type, dtype=dtype, enabled=dtype in (torch.float16, torch.bfloat16)),
    ):
        packed = transformer(
            hidden_states=hidden,
            timestep=timestep / 1000,
            guidance=None,
            encoder_hidden_states=embeddings,
            txt_ids=txt_ids,
            img_ids=position,
            return_dict=False,
        )[0]
    if packed.shape != hidden.shape:
        raise ValueError("Transformer must predict the entire ordered token stream")
    if lora:
        # Accelerate converts the mixed-precision Transformer result to FP32 before the objective.
        packed = packed.float()
    prediction = model._unpack_latents_with_ids(packed[:, : tokens.shape[1]], img_ids, z.shape[2], z.shape[3])
    return KleinTrainingOutput(
        pixels,
        z,
        noise,
        sigma,
        timestep,
        img_ids,
        txt_ids,
        embeddings,
        noisy,
        tokens,
        target,
        prediction,
        packed,
        velocity,
    )


def compute_loss(output: KleinTrainingOutput, batch: dict[str, Any]) -> torch.Tensor:
    """Compute FP32 mean squared error over the target prefix with no reference supervision."""
    return target_loss(output.packed_prediction, output.velocity)
