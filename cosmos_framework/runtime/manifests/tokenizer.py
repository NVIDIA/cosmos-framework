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

"""Stateful SD, Flux, TAEHV and DC-AE tokenizer construction over canonical codec adapters."""

import itertools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from cosmos_framework.checkpoint.tokenizer import (
    load_dcae4x32x32_checkpoint,
    load_dcae_model,
    load_flux_ae_checkpoint,
    load_stable_diffusion_vae,
    load_taehv_checkpoint,
    restore_taehv_decoder,
)
from cosmos_framework.contracts.tokenizer import DecoderCache
from cosmos_framework.model.tokenizer.visual.dc_ae.adapters import (
    DEFAULT_MODEL_NAME,
    DCAE4x32x32Adapter,
)
from cosmos_framework.model.tokenizer.visual.dc_ae.dc_ae_v import (
    DCAEVCodec,
    DCAEVConfig,
    dc_ae_v_f32t4_encoder_causal_decoder_chunk_causal_4,
)
from cosmos_framework.model.tokenizer.visual.sd_vae.adapters import (
    FluxVAEAdapter,
    StableDiffusionVAEAdapter,
)
from cosmos_framework.model.tokenizer.visual.sd_vae.flux import FluxAEParams, FluxVAE
from cosmos_framework.model.tokenizer.visual.wan_vae.taehv import (
    append_taehv_decoder_stage,
    build_taehv_decoder,
    clear_taehv_decoder_cache,
    decode_taehv_chunk,
    forward_taehv_decoder,
    get_taehv_output_range,
    initialize_taehv_decoder,
    initialize_taehv_prefix,
)
from cosmos_framework.parallelism.context import get_rank, sync_model_states
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_compile import (
    DCAE4x32x32Compile,
    enable_taehv_decoder_compile,
)
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Resolve a string dtype name to a torch dtype."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype not in _DTYPE_BY_NAME:
        raise ValueError(f"Unsupported SD VAE dtype '{dtype}'. Supported values: {sorted(_DTYPE_BY_NAME)}.")
    return _DTYPE_BY_NAME[dtype]


def _default_device() -> torch.device:
    """Return the current CUDA device when available."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _config_value(config: Any, key: str, default: Any) -> Any:
    """Fetch a diffusers config value from object-like or dict-like configs."""
    if hasattr(config, key):
        return getattr(config, key)
    if isinstance(config, dict):
        return config.get(key, default)
    return default


class StableDiffusionVAEInterface(StableDiffusionVAEAdapter, VideoTokenizerInterface):
    """Stable Diffusion AutoencoderKL adapter using the shared video tokenizer interface."""

    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str | None = None,
        vae_path: str = "stabilityai/sd-vae-ft-ema",
        subfolder: str | None = None,
        scaling_factor: float | None = 0.18215,
        sample_posterior: bool = True,
        dtype: str | torch.dtype = "float32",
        device: str | None = None,
        chunk_duration: int = 1,
        spatial_compression_factor: int = 8,
        temporal_compression_factor: int = 1,
    ) -> None:
        super().__init__(object_store_credential_path_pretrained=object_store_credential_path_pretrained)
        self.vae_path = vae_path
        self.subfolder = subfolder
        self.sample_posterior = sample_posterior
        self._dtype = _resolve_dtype(dtype)
        self.device = torch.device(device) if device is not None else _default_device()
        self.chunk_duration = chunk_duration
        self.spatial_compression = spatial_compression_factor
        self.temporal_compression = temporal_compression_factor

        resolved_vae_path = self._resolve_vae_path(bucket_name=bucket_name, vae_path=vae_path)
        self.model = self._load_model(vae_path=resolved_vae_path, subfolder=subfolder)
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.to(device=self.device, dtype=self._dtype)

        model_config = getattr(self.model, "config", None)
        self.scaling_factor = float(
            scaling_factor if scaling_factor is not None else _config_value(model_config, "scaling_factor", 0.18215)
        )
        self._latent_ch = int(_config_value(model_config, "latent_channels", 4))
        self._spatial_resolution = int(_config_value(model_config, "sample_size", 256))

    def _resolve_vae_path(self, bucket_name: str, vae_path: str) -> str:
        """Resolve internal pretrained paths while leaving Hugging Face repo ids unchanged."""
        if vae_path.startswith("pretrained/") and bucket_name:
            return f"s3://{bucket_name}/{vae_path}"
        return vae_path

    # Preserve Python method binding and the original constructor call site.
    _load_model = load_stable_diffusion_vae


def load_ae(local_path: str, backend_args: Optional[dict] = None) -> tuple[FluxVAE, FluxAEParams]:
    ae_params = FluxAEParams(
        resolution=256,
        in_channels=3,
        downsample=8,
        ch=128,
        out_ch=3,
        ch_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        z_channels=16,
        scale_factor=0.3611,
        shift_factor=0.1159,
    )

    # Loading the autoencoder
    ae = FluxVAE(ae_params)

    load_flux_ae_checkpoint(ae, local_path, backend_args)
    return ae, ae_params


class FluxVAEInterface(FluxVAEAdapter, VideoTokenizerInterface):
    """Flux VAE interface for image tokenization."""

    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str = "",
        vae_path: Optional[str] = None,
        chunk_duration: int = 1,
        spatial_compression_factor: int = 8,
        temporal_compression_factor: int = 1,
        causal: bool = True,
    ):
        super().__init__(object_store_credential_path_pretrained=object_store_credential_path_pretrained)
        self._causal = causal

        # Load the Flux VAE model, passing backend_args for S3 support
        vae_path_full = f"s3://{bucket_name}/{vae_path}"
        self.model, self.params = load_ae(vae_path_full or "", backend_args=self.backend_args)
        self.model.eval()

        # Set device and dtype
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self._dtype = torch.bfloat16
        self.model = self.model.to(self._dtype)

        self.chunk_duration = chunk_duration

        # Flux VAE is image-only, so temporal compression is 1
        self.temporal_compression = 1
        self.spatial_compression = 8  # 256/32 = 8


PRETRAINED_TAEHV_WAN2PT2_SUPER_PTH = "pretrained/tokenizers/video/taew_2pt2_super/taew2_2_super.pth"


def get_default_taehv_super_checkpoint(bucket_name: str) -> str:
    """Build the default checkpoint location from the configured object-store bucket."""
    return (
        f"s3://{bucket_name}/{PRETRAINED_TAEHV_WAN2PT2_SUPER_PTH}"
        if bucket_name
        else PRETRAINED_TAEHV_WAN2PT2_SUPER_PTH
    )


class TAEHVSuperToWan2pt2Decoder(nn.Module):
    """TAEHV Super Wan 2.2 decoder with an I4-compatible streaming interface.

    Inputs are *model* Wan latents, not normalized pixels or Wan VAE-normalized
    latent values.

    The Super checkpoint decodes 48-channel Wan 2.2 latents. It spatially
    upsamples by 16 and temporally upsamples by four. The decoder output is
    already in the image range ``[0,1]``; unlike the Wan VAE path, it must not
    be remapped from ``[-1,1]`` by the pipeline.
    """

    # This is the Wan 2.2 5B VAE contract selected by ``taew2_2_super``.
    # These are constants derived from the TAEHV Super checkpoint requirements.
    # TAEHV emits display-space pixels directly, unlike Wan's [-1, 1] decoder output.
    output_range: str = "[0,1]"
    latent_channels: int = 48
    image_channels: int = 3  # RGB
    patch_size: int = 2
    # Each of three decoder stages and the final PixelShuffle doubles height
    # and width, so this per-operation factor yields 2**4 = 16x overall.
    spatial_upsample_factor_per_stage: int = 2
    temporal_upsample_factors: tuple[int, int, int] = (1, 2, 2)
    memory_blocks_per_stage: int = 3
    # Feature-channel width for each of the four Super decoder stages, ordered
    # from the initial latent projection through the final pre-RGB stage.
    stage_channels: tuple[int, int, int, int] = (512, 256, 128, 64)

    def get_output_range(self) -> str:
        """Return the pixel-output range produced by this decoder."""
        return get_taehv_output_range(self)

    def __init__(
        self,
        checkpoint_path: str | Path,
        object_store_credential_path_pretrained: str = "",
    ) -> None:
        super().__init__()
        initialize_taehv_decoder(self)
        self._compiled_decode_chunk: (
            Callable[[torch.Tensor, DecoderCache | None], tuple[torch.Tensor, DecoderCache]] | None
        ) = None
        initialize_taehv_prefix(self)
        restore_taehv_decoder(self, checkpoint_path, object_store_credential_path_pretrained)

    def clear_decoder_cache(self) -> None:
        """Reset state at an independent-video boundary.

        The explicit reset avoids temporal context leaking from one prompt/video to
        the next while allowing chunks of the same video to remain causal.
        """
        return clear_taehv_decoder_cache(self)

    def enable_decoder_compile(self) -> None:
        """Compile the cache-explicit steady-state Super decoder graph."""
        return enable_taehv_decoder_compile(self)

    _load_checkpoint = load_taehv_checkpoint

    def _append_decoder_stage(
        self,
        layers: list[nn.Module],
        in_channels: int,
        out_channels: int,
        temporal_upsample_factor: int,
    ) -> None:
        """Append one Super decoder stage in the same module order as upstream.

        ``nn.Sequential`` assigns parameter names from module position, such as
        ``decoder.1`` and ``decoder.2``. Keeping this order identical to the
        upstream decoder ensures every checkpoint tensor loads into its trained
        layer when ``load_state_dict(..., strict=True)`` runs.
        """
        return append_taehv_decoder_stage(self, layers, in_channels, out_channels, temporal_upsample_factor)

    def _build_decoder(self) -> nn.Sequential:
        """Build the exact upstream TAEHV Super decoder topology.

        It uses 2D spatial operators after time is folded into batch. Temporal
        behavior comes from memory blocks and ``_TGrow`` layers. The final 12
        channels encode four RGB frames through PixelShuffle: four temporal
        groups times three output color channels.
        """
        return build_taehv_decoder(self)

    def _decode_chunk(
        self,
        latent: torch.Tensor,
        decoder_cache: DecoderCache | None,
    ) -> tuple[
        torch.Tensor, DecoderCache
    ]:  # latent: [B,48,T,H,W], returns pixels: [B,3,4T,16H,16W], cache: [M][B,1,C,H,W]
        """Decode a chunk as a functional cache-in/cache-out operation.

        ``decoder_cache`` is ``None`` only for a new video. Passing a tensor
        tuple makes every temporal dependency visible to ``torch.compile`` and
        prevents Python cache mutation from becoming part of the compiled graph.
        """
        return decode_taehv_chunk(self, latent, decoder_cache)

    def forward(
        self,
        latent: torch.Tensor,
        clear_decoder_cache: bool = True,
    ) -> torch.Tensor:  # latent: [B,48,T,H,W], returns [B,3,T_out,16H,16W]
        """Decode one full latent video or the next compiled streamed chunk."""
        return forward_taehv_decoder(self, latent, clear_decoder_cache)


def load_taehv_super_decoder(
    *,
    bucket_name: str,
    object_store_credential_path_pretrained: str,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[TAEHVSuperToWan2pt2Decoder, str]:
    """Load an eval-mode TAEHV Super decoder for a Wan 2.2 tokenizer.

    The caller installs the returned decoder through the tokenizer's generic
    ``set_decoder`` API.
    """
    checkpoint_path = get_default_taehv_super_checkpoint(bucket_name)
    decoder = TAEHVSuperToWan2pt2Decoder(
        checkpoint_path=checkpoint_path,
        object_store_credential_path_pretrained=object_store_credential_path_pretrained,
    ).to(device=device, dtype=dtype)
    decoder.eval().requires_grad_(False)
    return decoder, checkpoint_path


class DCAEV(DCAEVCodec):
    # The original pretrained route reads and restores its checkpoint at the end of
    # construction; network, cache and codec state stay with the model-owned base.
    def __init__(self, cfg: DCAEVConfig):
        super().__init__(cfg)
        if cfg.pretrained_path is not None:
            self.load_model()

    # Preserve Python method binding and the original constructor call site.
    load_model = load_dcae_model


class DCAE4x32x32Interface(DCAE4x32x32Adapter, DCAE4x32x32Compile, VideoTokenizerInterface):
    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str = "",
        vae_path: str = "",
        checkpoint_path: str | None = None,
        chunk_duration: int = 16,
        model_name: str = DEFAULT_MODEL_NAME,
        spatial_compression_factor: int = 32,
        temporal_compression_factor: int = 4,
        encode_chunk_frames: int | Mapping[str, int] = 16,
        tile_buckets: Mapping[str, Sequence[int]] | None = None,
        no_tile_padding: bool = False,
        encode_bucket_multiple: int = 2,  # Placeholder
        device: str = "cuda",
        compilable: bool = True,
        causal: bool = True,
        encode_exact_durations: Optional[list[int]] = None,
        load_weights: bool = True,
    ) -> None:
        self._causal = causal
        assert self._causal, "DCAE4x32x32Interface is a causal tokenizer; causal must be True."
        assert encode_exact_durations is None, "DCAE4x32x32Interface does not support encode_exact_durations."
        if load_weights:
            if checkpoint_path is not None and (bucket_name or vae_path):
                raise ValueError("Pass either checkpoint_path or the S3 bucket_name/vae_path pair, not both.")
            if checkpoint_path is None and (not bucket_name or not vae_path):
                raise ValueError("Pass checkpoint_path or both bucket_name and vae_path.")
        self._spatial_compression_factor = spatial_compression_factor
        self._temporal_compression_factor = temporal_compression_factor
        self.chunk_duration = chunk_duration
        self.model_name = model_name
        self.resolutions = None
        if isinstance(encode_chunk_frames, int):
            encode_chunk_frames = {
                "256": encode_chunk_frames * 3,
                "480": encode_chunk_frames,
                "704": encode_chunk_frames,
                "720": encode_chunk_frames,
                "768": encode_chunk_frames,
            }
        if tile_buckets is None:
            tile_buckets = {
                "256": [4, 8, 12, 24, 36],
                "480": [4, 8, 12],
                "704": [4, 8, 12],
                "720": [4, 8, 12],
                "768": [4, 8, 12],
            }
        self.encode_chunk_frames = encode_chunk_frames
        self.tile_buckets = tile_buckets

        # Build config (without pretrained_path so DCAEV doesn't try to load itself).
        cfg: DCAEVConfig = dc_ae_v_f32t4_encoder_causal_decoder_chunk_causal_4(model_name, pretrained_path=None)
        cfg.compilable = compilable
        cfg.encode_temporal_tile_size = encode_chunk_frames
        cfg.encode_temporal_tile_latent_size = {
            resolution: tile_size // temporal_compression_factor
            for resolution, tile_size in encode_chunk_frames.items()
        }
        cfg.tile_buckets = tile_buckets
        cfg.no_tile_padding = no_tile_padding

        # Instantiate model on meta device to avoid double allocation.
        with torch.device("meta"):
            self.model = DCAEV(cfg)

        # Load checkpoint from S3 on rank 0 only, then broadcast.
        if not load_weights:
            # Runtime benchmarks only: the weight values do not affect how long
            # encode and decode take. 'to_empty' leaves uninitialized memory that
            # can hold NaNs, so seed the tensors instead of using them as-is.
            log.warning("Skipping checkpoint loading; the tokenizer runs on random weights.")
            self.model.to_empty(device=device)
            with torch.no_grad():
                for tensor in itertools.chain(self.model.parameters(), self.model.buffers()):
                    if tensor.is_floating_point():
                        tensor.normal_(std=0.02)
                    else:
                        tensor.zero_()
        elif get_rank() == 0:
            load_dcae4x32x32_checkpoint(
                self, checkpoint_path, bucket_name, vae_path, object_store_credential_path_pretrained, device
            )
        else:
            self.model.to_empty(device=device)

        self.model.eval().requires_grad_(False)
        self.model.to(dtype=torch.bfloat16)

        sync_model_states(self.model)
        self.model.encoder = self.model.encoder.to(memory_format=torch.channels_last_3d)
        self.is_compiled = False
        self.use_streaming_encode = False

    @torch.inference_mode()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        self._validate_warmup_spatial_shape(state)
        return self._encode_state(state)
