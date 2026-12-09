# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""TransformerVAE wrapper that accepts the native ARS 620 polar grid.

Input is ``1024×1024`` (latent ``64×64``). The sensor emits one combined
detection list per cycle, so there is a single grid shape: the learnable
positional table and the bottleneck 3D RoPE are both sized from ``resolution``
by the base ``TransformerVAE``, and input tensors are never padded.

``block_checkpointing`` (off by default here; on in the radar tokenizer training recipe) gradient-checkpoints every spatial,
temporal-attention and joint-3D block of the encoder and decoder separately instead
of the whole encoder / decoder as one segment (``gradient_checkpointing``). The
function, the weights and the state-dict keys are unchanged; only the activation
memory of the backward pass drops. With causal temporal attention the single
segment spans the whole clip, so its recompute holds every activation of every
scan at once.

``latent_noise_eps`` (opt-in, default 0 = off) adds latent-noise augmentation in
training only: ``eps * std_c(mu) * N(0, 1)`` on top of the latent the decoder sees
(``std_c`` is the detached per-channel standard deviation of the posterior mean over
the rank's batch). It follows the module's training mode, not autograd: a frozen encoder
(``freeze_encoder``) encodes under ``torch.no_grad`` in training and still gets the noise,
as the decoder fine-tune arms need. Evaluation-mode encodes and the streaming path are
unchanged.

``doppler_representation="phase_plus_a"`` (opt-in, default ``"phase"``) is the 7-channel
network of ``doppler_phase_plus_a``: the native six channels plus the per-scan Doppler
ambiguity ``A`` on occupied cells, as an input and an output. The architecture is the same
apart from the channel count; a persistent signature buffer marks its checkpoints.

``latent_stats_exclude_noise`` (opt-in, default off): with latent noise on, the model's running
latent mean / std (exported with the checkpoint, used to normalise latents for the DiT) are
measured on the latent before the noise is added (``pre_noise_latent``), since the DiT only sees
noise-free latents. Off, they are measured on the noisy latent, as the v8 run was trained.

``block_checkpointing_groups`` (network default ``None`` = every block; the training recipe sets the stage-0/1 groups):
with ``block_checkpointing`` on, checkpoint only the blocks of the listed groups (with it off they are ignored) and
keep the activations of the others. A group is ``{enc,dec}.s<i>`` (the spatial blocks of stage ``i``),
``{enc,dec}.t<i>`` (the temporal blocks of stage ``i``) or ``{enc,dec}.mid`` (the bottleneck blocks); see
``block_group``. It trades memory for recompute only: the function, the parameters and the state-dict keys are
unchanged. On the v8 network (GB200, one 8-scan clip per GPU) checkpointing only stages 0 and 1
(``[enc.s0,dec.s0,enc.s1,enc.t1,dec.s1,dec.t1]``) cuts the step 5.9% at 119 GiB peak instead of 42 GiB, and every
further scan per GPU adds about 12 GiB (against about 4 GiB with every block checkpointed). Two memory guards keep
every block checkpointed (same function) where the groups would not fit:

* ``block_checkpointing_min_gib`` (default ``None`` = no guard): the groups apply only on a CUDA device with at least
  that much memory (and never without CUDA).
* ``block_checkpointing_max_scans`` (default ``None`` = no limit): the groups apply only to a training forward whose
  batch holds at most that many scans (batch size x scans per clip); a larger batch or longer clips checkpoint every
  block for that forward.

``compile_parts`` (default empty = eager; off in the training recipe), ``compile_dynamic`` (``"auto"``) and
``compile_num_threads`` (``1``): ``torch.compile`` of the code around the attention kernels of this network
(``compile_patches``). Not bitwise: kernel fusion changes the bf16 rounding of intermediates.
``compile_start_iteration`` (default ``0``): with ``compile_parts``, ``0`` compiles when the network is built; ``N > 0``
keeps the network eager for the training steps before tokenizer iteration ``N`` and compiles it at the first training
step at or after ``N`` (``start_compile_if_due``, called by the training step). The switch depends only on the
iteration, so a run resumed before ``N`` stays eager until ``N`` and one resumed at or after ``N`` compiles at its
first step; the parameters and the checkpoint format are the same either way.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import einops
import torch
from torch.utils.checkpoint import checkpoint

from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import (
    DOPPLER_REPRESENTATIONS,
    NUM_CHANNELS_PLUS_A,
)
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import REPRESENTATION as PHASE_PLUS_A
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import (
    SIGNATURE_BUFFER as PLUS_A_SIGNATURE_BUFFER,
)
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import (
    signature_tensor as plus_a_signature_tensor,
)
from cosmos_framework.model.tokenizer.lidar.network.encoding import generate_polar_coords
from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import (
    Bottleneck3DBlock,
    SpatialBlock,
    TemporalBlock,
    TransformerVAE,
)
from cosmos_framework.model.tokenizer.radar.compile_patches import (
    compile_network,
    validate_compile_options,
)
from cosmos_framework.runtime.logging import log


def _pixel_coords(height: int, width: int, ref: torch.Tensor) -> torch.Tensor:
    return generate_polar_coords(int(height), int(width), device=ref.device).to(dtype=ref.dtype)  # [1,2,H,W]


def _device_has_gib(min_gib: float) -> bool:
    """Whether the current CUDA device has at least ``min_gib`` GiB of memory (``False`` without CUDA)."""
    if not torch.cuda.is_available():
        return False
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return total >= min_gib * 2**30


_STAGE_LIST = re.compile(r"^(spatial|temporal)_(\d+)$")


def block_group(name: str) -> str | None:
    """Checkpoint group of a block's module path in the network, or ``None`` for a path outside every group.

    ``encoder.down_levels.spatial_2.1`` -> ``enc.s2``, ``decoder.up_levels.temporal_1.0`` -> ``dec.t1``,
    ``decoder.mid_3d.0`` / ``encoder.mid_spatial.0`` / ``encoder.mid_temporal.0`` -> ``dec.mid`` / ``enc.mid``.
    """
    parts = name.split(".")
    side = {"encoder": "enc", "decoder": "dec"}.get(parts[0])
    if side is None or len(parts) < 3:
        return None
    if parts[1] in ("mid_3d", "mid_spatial", "mid_temporal"):
        return f"{side}.mid"
    if parts[1] in ("down_levels", "up_levels"):
        match = _STAGE_LIST.match(parts[2])
        if match is not None and len(parts) >= 4:
            return f"{side}.{match.group(1)[0]}{match.group(2)}"
    return None


class _BlockCheckpoint:
    """Mixin (``block_checkpointing``): gradient-checkpoint one transformer block's ``forward``.

    Only in training with grad enabled; evaluation, ``torch.no_grad`` and ``forward_stream`` are untouched. The block
    keeps its parameters and their names (only the instance's class changes), so state dicts, the EMA buffers and the
    optimizer are the same as without it.
    """

    def forward(self, *args: Any) -> Any:
        gate = getattr(self, "_radar_selective_gate", None)  # set on blocks outside the groups (scan limit only)
        if self.training and torch.is_grad_enabled() and (gate is None or not gate.selective):
            return checkpoint(super().forward, *args, use_reentrant=False)
        return super().forward(*args)


class _SelectiveGate:
    """Whether the current training forward keeps the activations of the blocks outside ``block_checkpointing_groups``
    (``selective``), or checkpoints them too because the batch holds more than ``block_checkpointing_max_scans``
    scans. One instance per network, shared by those blocks; the network sets it at each ``encode`` / ``decode``."""

    def __init__(self) -> None:
        self.selective = True


class _CheckpointedSpatialBlock(_BlockCheckpoint, SpatialBlock):
    pass


class _CheckpointedTemporalBlock(_BlockCheckpoint, TemporalBlock):
    pass


class _CheckpointedBottleneck3DBlock(_BlockCheckpoint, Bottleneck3DBlock):
    pass


_BLOCK_CHECKPOINT_CLASSES: dict[type, type] = {
    SpatialBlock: _CheckpointedSpatialBlock,
    TemporalBlock: _CheckpointedTemporalBlock,
    Bottleneck3DBlock: _CheckpointedBottleneck3DBlock,
}


class RadarTransformerVAE(TransformerVAE):
    """LiDAR TransformerVAE that encodes the native radar grid.

    The overrides below exist to feed polar cell coordinates to the encoder and
    decoder and to accept a single-frame ``[B,C,H,W]`` clip; the architecture is
    unchanged.
    """

    block_checkpointing: bool
    latent_noise_eps: float
    doppler_representation: str
    latent_stats_exclude_noise: bool
    block_checkpointing_groups: tuple[str, ...] | None
    block_checkpointing_max_scans: int | None
    compile_parts: tuple[str, ...]
    compile_start_iteration: int

    def __init__(
        self,
        *args: Any,
        block_checkpointing: bool = False,
        latent_noise_eps: float = 0.0,
        doppler_representation: str = "phase",
        latent_stats_exclude_noise: bool = False,
        block_checkpointing_groups: Sequence[str] | None = None,
        block_checkpointing_min_gib: float | None = None,
        block_checkpointing_max_scans: int | None = None,
        compile_parts: Sequence[str] | None = None,
        compile_dynamic: str = "auto",
        compile_num_threads: int | None = 1,
        compile_start_iteration: int = 0,
        **kwargs: Any,
    ) -> None:
        """``block_checkpointing``, ``latent_noise_eps``, ``doppler_representation``, ``latent_stats_exclude_noise``,
        ``block_checkpointing_groups`` and its memory guards, and the ``compile_*`` options: see the module docstring. None draws weights,
        so the trunk initialises exactly as without them."""
        if not isinstance(block_checkpointing, bool):
            raise TypeError(f"block_checkpointing must be a bool, got {block_checkpointing!r}")
        if not isinstance(latent_stats_exclude_noise, bool):
            raise TypeError(f"latent_stats_exclude_noise must be a bool, got {latent_stats_exclude_noise!r}")
        if not 0.0 <= float(latent_noise_eps) < float("inf"):
            raise ValueError(f"latent_noise_eps must be finite and >= 0, got {latent_noise_eps!r}")
        if doppler_representation not in DOPPLER_REPRESENTATIONS:
            raise ValueError(
                f"doppler_representation must be one of {DOPPLER_REPRESENTATIONS}, got {doppler_representation!r}"
            )
        if doppler_representation == PHASE_PLUS_A and (
            int(kwargs.get("in_channels", 0)) != NUM_CHANNELS_PLUS_A
            or int(kwargs.get("out_channels") or kwargs.get("in_channels", 0)) != NUM_CHANNELS_PLUS_A
        ):
            raise ValueError(f"doppler_representation='{PHASE_PLUS_A}' needs {NUM_CHANNELS_PLUS_A} in/out channels")
        if block_checkpointing_groups is not None:
            if isinstance(block_checkpointing_groups, str):
                raise TypeError(
                    f"block_checkpointing_groups must be a list of group names, got the string {block_checkpointing_groups!r}"
                )
            if not block_checkpointing:
                block_checkpointing_groups = None  # no block is checkpointed on its own, so there is nothing to select
            elif block_checkpointing_min_gib is not None and not _device_has_gib(float(block_checkpointing_min_gib)):
                log.info(
                    f"[RadarTransformerVAE] block_checkpointing_groups {list(block_checkpointing_groups)} not applied: "
                    f"needs a CUDA device with >= {block_checkpointing_min_gib} GiB; every block is checkpointed"
                )
                block_checkpointing_groups = None
        if block_checkpointing_max_scans is not None and (
            isinstance(block_checkpointing_max_scans, bool)
            or not isinstance(block_checkpointing_max_scans, int)
            or block_checkpointing_max_scans < 1
        ):
            raise ValueError(
                f"block_checkpointing_max_scans must be a positive int, got {block_checkpointing_max_scans!r}"
            )
        compile_parts = validate_compile_options(compile_parts, compile_dynamic, compile_num_threads)
        if isinstance(compile_start_iteration, bool) or not isinstance(compile_start_iteration, int):
            raise TypeError(f"compile_start_iteration must be an int, got {compile_start_iteration!r}")
        if compile_start_iteration < 0:
            raise ValueError(f"compile_start_iteration must be >= 0, got {compile_start_iteration!r}")
        super().__init__(*args, **kwargs)
        self.latent_noise_eps = float(latent_noise_eps)
        self.doppler_representation = doppler_representation
        # None registers nothing, so phase checkpoints keep exactly their historical keys.
        plus_a = plus_a_signature_tensor() if doppler_representation == PHASE_PLUS_A else None
        self.register_buffer(PLUS_A_SIGNATURE_BUFFER, plus_a, persistent=True)
        self.latent_stats_exclude_noise = latent_stats_exclude_noise
        # The last training encode's latent before the noise (only kept with latent_stats_exclude_noise).
        self.pre_noise_latent: torch.Tensor | None = None
        self.block_checkpointing = block_checkpointing
        self.block_checkpointing_groups = (
            None if block_checkpointing_groups is None else tuple(str(group) for group in block_checkpointing_groups)
        )
        if self.block_checkpointing_groups is not None:
            known = self.block_groups()
            unknown = sorted(set(self.block_checkpointing_groups) - set(known))
            if unknown:
                raise ValueError(f"unknown block_checkpointing_groups {unknown}; this network has {list(known)}")
        # Only meaningful with groups: without them every block is checkpointed whatever the batch.
        self.block_checkpointing_max_scans = (
            block_checkpointing_max_scans if self.block_checkpointing_groups is not None else None
        )
        # Shared by the blocks outside the groups when the scan limit is set (see ``_BlockCheckpoint``).
        self._selective_gate = _SelectiveGate() if self.block_checkpointing_max_scans is not None else None
        if self.block_checkpointing:
            self._install_block_checkpointing()
        self.compile_parts = compile_parts
        self.compile_start_iteration = compile_start_iteration if compile_parts else 0
        self._compile_dynamic = compile_dynamic
        self._compile_num_threads = compile_num_threads
        # Whether the compiled methods are bound (see ``start_compile_if_due``).
        self.compiled = False
        if self.compile_parts and self.compile_start_iteration == 0:
            self._compile()

    def _compile(self) -> None:
        compile_network(self, self.compile_parts, dynamic=self._compile_dynamic, num_threads=self._compile_num_threads)
        self.compiled = True

    def start_compile_if_due(self, iteration: int) -> bool:
        """Compile at the first training step at or after ``compile_start_iteration``; returns whether it compiled now.

        A no-op without ``compile_parts``, once compiled, outside training mode and for an iteration before the start.
        """
        if (
            self.compiled
            or not self.compile_parts
            or not self.training
            or int(iteration) < self.compile_start_iteration
        ):
            return False
        log.info(
            f"[RadarTransformerVAE] compiling {list(self.compile_parts)} at tokenizer iteration {int(iteration)} "
            f"(compile_start_iteration={self.compile_start_iteration})"
        )
        self._compile()
        return True

    def block_groups(self) -> tuple[str, ...]:
        """The checkpoint groups (``block_group``) of this network's spatial, temporal-attention and joint-3D blocks."""
        groups: dict[str, None] = {}
        for name, module in self.named_modules():
            if isinstance(module, tuple(_BLOCK_CHECKPOINT_CLASSES)) and (group := block_group(name)) is not None:
                groups[group] = None
        return tuple(groups)

    def _install_block_checkpointing(self) -> None:
        """Checkpoint every spatial, temporal-attention and joint-3D block of the encoder and decoder separately
        instead of the whole encoder / decoder as one segment (``gradient_checkpointing``).

        With one whole-network segment the backward recompute holds every activation of the clip at once; per-block
        segments keep only each block's input until its own recompute. The function and its gradients are unchanged
        (``network_block_checkpoint_test.py``). With ``block_checkpointing_groups`` only the blocks of those groups
        are checkpointed.
        """
        keep = self.block_checkpointing_groups
        gate = self._selective_gate
        for side, part in (("encoder", self.encoder), ("decoder", self.decoder)):
            for name, module in part.named_modules():
                replacement = _BLOCK_CHECKPOINT_CLASSES.get(type(module))
                if replacement is None:
                    continue
                if keep is None or block_group(f"{side}.{name}") in keep:
                    module.__class__ = replacement
                elif gate is not None:
                    # Outside the groups with a scan limit: checkpointed only for a batch over the limit.
                    module.__class__ = replacement
                    module._radar_selective_gate = gate

    def _update_selective_gate(self, batch: int, scans_per_clip: int) -> None:
        """Set ``_selective_gate`` for this forward from the scans in the batch (batch size x scans per clip)."""
        if self._selective_gate is not None:
            scans = int(batch) * int(scans_per_clip)
            self._selective_gate.selective = scans <= int(self.block_checkpointing_max_scans)

    def _segment_checkpointing(self) -> bool:
        """Whole encoder / decoder as one checkpoint segment (``gradient_checkpointing`` without block checkpoints)."""
        return (
            self.gradient_checkpointing and not self.block_checkpointing and self.training and torch.is_grad_enabled()
        )

    def encode(self, x: torch.Tensor):
        if x.ndim == 4:
            x = x.unsqueeze(2)  # [B,C,H,W] -> [B,C,1,H,W]
        self._input_T = x.shape[2]
        self._update_selective_gate(x.shape[0], x.shape[2])
        coords = _pixel_coords(int(x.shape[-2]), int(x.shape[-1]), x)  # [1,2,H,W]
        if self._segment_checkpointing():
            parameters = checkpoint(self.encoder, x, coords, use_reentrant=False)
        else:
            parameters = self.encoder(x, coords)

        batch, _, time, _, _ = parameters.shape
        parameters = einops.rearrange(parameters, "B C T H W -> (B T) C H W")
        parameters = self.quant_conv(parameters)
        parameters = einops.rearrange(parameters, "(B T) C H W -> B C T H W", B=batch, T=time)
        sample, (mu, log_var) = self.distribution(parameters, split=True)
        if self.training and self.latent_noise_eps > 0.0:
            if self.latent_stats_exclude_noise:
                self.pre_noise_latent = sample.detach()
            sample = self._add_latent_noise(sample, mu)
        return sample, (mu, log_var)

    def _add_latent_noise(self, sample: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """``sample + eps * std_c(mu) * N(0, 1)``; ``std_c`` over every axis but channels, detached."""
        dims = tuple(axis for axis in range(mu.ndim) if axis != 1)
        std = mu.detach().float().std(dim=dims, unbiased=False, keepdim=True)  # [1,C,1,1,1]
        noise = self.latent_noise_eps * std * torch.randn(sample.shape, device=sample.device, dtype=torch.float32)
        return sample + noise.to(dtype=sample.dtype)

    def encode_stream(
        self,
        x_new: torch.Tensor,
        temporal_kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        if not self.supports_temporal_kv_cache:
            raise NotImplementedError("This TransformerVAE config does not support temporal KV-cache streaming")
        if x_new.ndim != 5:
            raise ValueError(f"encode_stream expects [B,C,T,H,W], got {tuple(x_new.shape)}")
        batch = x_new.shape[0]
        time = x_new.shape[2]
        coords = _pixel_coords(int(x_new.shape[-2]), int(x_new.shape[-1]), x_new)  # [1,2,H,W]
        parameters, new_cache = self.encoder.forward_stream(x_new, coords, temporal_kv_cache)
        parameters = einops.rearrange(parameters, "B C T H W -> (B T) C H W")
        parameters = self.quant_conv(parameters)
        parameters = einops.rearrange(parameters, "(B T) C H W -> B C T H W", B=batch, T=time)
        sample, (mu, log_var) = self.distribution(parameters, split=True)
        return sample, (mu, log_var), new_cache

    def decode(self, z: torch.Tensor, return_validity: bool = False):
        batch, _, time, latent_h, latent_w = z.shape
        # Scans per clip: the latent's frames without temporal compression, else the last encode's input length.
        scans = (
            time
            if self.temporal_compression == 1
            else (getattr(self, "_input_T", None) or time * int(self.temporal_compression))
        )
        self._update_selective_gate(batch, scans)
        z = einops.rearrange(z, "B C T H W -> (B T) C H W")
        z = self.post_quant_conv(z)
        z = einops.rearrange(z, "(B T) C H W -> B C T H W", B=batch, T=time)
        pixel_h = int(latent_h) * int(self.spatial_compression[0])
        pixel_w = int(latent_w) * int(self.spatial_compression[1])
        coords = _pixel_coords(pixel_h, pixel_w, z)  # [1,2,H,W]
        if self._segment_checkpointing():
            out = checkpoint(self.decoder, z, coords, use_reentrant=False)
        else:
            out = self.decoder(z, coords)

        if self.temporal_compression == 1:
            target_t = time
        else:
            target_t = getattr(self, "_input_T", None)
        if target_t is not None and out.shape[2] > target_t:
            out = out[:, :, -target_t:]
        # The time axis is kept even at T=1, unlike the LiDAR image path that
        # squeezes it: ``network_to_radar_clip`` and the callers of
        # ``RadarTokenizerInterface.decode`` require [B,C,T,H,W], so squeezing
        # made a single-frame latent raise instead of round-tripping.
        if self.predict_validity:
            recon = out[:, : self.out_channels]
            validity_logits = out[:, self.out_channels :]
            if return_validity:
                return recon, validity_logits
            return recon
        if return_validity:
            return out, None
        return out

    def decode_stream(
        self,
        z_new: torch.Tensor,
        temporal_kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_validity: bool = False,
    ):
        if not self.supports_temporal_kv_cache:
            raise NotImplementedError("This TransformerVAE config does not support temporal KV-cache streaming")
        batch, _, time, latent_h, latent_w = z_new.shape
        z_new = einops.rearrange(z_new, "B C T H W -> (B T) C H W")
        z_new = self.post_quant_conv(z_new)
        z_new = einops.rearrange(z_new, "(B T) C H W -> B C T H W", B=batch, T=time)
        pixel_h = int(latent_h) * int(self.spatial_compression[0])
        pixel_w = int(latent_w) * int(self.spatial_compression[1])
        coords = _pixel_coords(pixel_h, pixel_w, z_new)  # [1,2,H,W]
        out, new_cache = self.decoder(
            z_new,
            coords,
            temporal_kv_cache=temporal_kv_cache,
            return_temporal_kv_cache=True,
        )
        if self.predict_validity:
            recon = out[:, : self.out_channels]
            validity_logits = out[:, self.out_channels :]
            if return_validity:
                return (recon, validity_logits), new_cache
            return recon, new_cache
        if return_validity:
            return (out, None), new_cache
        return out, new_cache
