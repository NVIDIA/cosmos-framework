# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from collections.abc import Mapping

import torch
import torch.nn as nn

from cosmos_framework.checkpoint.tokenizer import load_wan2pt2_checkpoint
from cosmos_framework.configs.core.flags import DEVICE, TRAINING
from cosmos_framework.model.tokenizer.visual.wan_vae.adapters import (
    Wan2pt2Codec,
    Wan2pt2Decoder,
    Wan2pt2VAEAdapter,
)
from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt2 import WanVAE_
from cosmos_framework.parallelism.context import get_rank, sync_model_states
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_compile import Wan2pt2Compile
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface


def _video_vae(
    pretrained_path=None,
    device="cpu",
    object_store_credential_path_pretrained="",
    temporal_window: int | Mapping[str, int] = 4,
    encode_exact_durations: list[int] | None = None,
):
    """
    Autoencoder3d adapted from Wan 2.2.
    """
    # init model
    with torch.device("meta"):
        model = WanVAE_(
            temporal_window=temporal_window,
            encode_exact_durations=encode_exact_durations,
        )
    if not TRAINING:
        model.to_empty(device=device)

    if pretrained_path is None:
        model.to_empty(device=device)
    else:
        if get_rank() == 0:
            load_wan2pt2_checkpoint(model, pretrained_path, object_store_credential_path_pretrained, device)
        else:
            model.to_empty(device=device)

    # Ensure all params/buffers are contiguous on every rank before
    # `sync_model_states` performs its shape+stride verification.
    # `assign=TRAINING` on rank 0 replaces params with loaded tensor objects,
    # whose storage may have different strides than the `to_empty`-initialized
    # tensors on other ranks. Without this, `_verify_param_shape_across_processes`
    # raises: "params[N] ... appears not to match strides of the same param in process 0".
    # Singleton kernel dimensions can report contiguous with different strides.
    # Explicit .to(memory_format=...) canonicalizes those too; .contiguous() does not.
    for p in model.parameters():
        p.data = p.data.to(memory_format=torch.contiguous_format)  # same shape as p
    for b in model.buffers():
        b.data = b.data.to(memory_format=torch.contiguous_format)  # same shape as b
    sync_model_states(model)

    return model


class WanVAE(Wan2pt2Codec):
    def __init__(
        self,
        z_dim=48,
        vae_pth="",
        object_store_credential_path_pretrained="",
        dtype=torch.bfloat16,
        device=DEVICE,
        temporal_window: int | Mapping[str, int] = 4,
        encode_exact_durations: list[int] | None = None,
        offload_decoder: bool = False,
    ):
        self.dtype = dtype
        self.device = device

        # Wan 2.2 mean and std values (48 dimensions)
        mean = [
            -0.2289,
            -0.0052,
            -0.1323,
            -0.2339,
            -0.2799,
            0.0174,
            0.1838,
            0.1557,
            -0.1382,
            0.0542,
            0.2813,
            0.0891,
            0.1570,
            -0.0098,
            0.0375,
            -0.1825,
            -0.2246,
            -0.1207,
            -0.0698,
            0.5109,
            0.2665,
            -0.2108,
            -0.2158,
            0.2502,
            -0.2055,
            -0.0322,
            0.1109,
            0.1567,
            -0.0729,
            0.0899,
            -0.2799,
            -0.1230,
            -0.0313,
            -0.1649,
            0.0117,
            0.0723,
            -0.2839,
            -0.2083,
            -0.0520,
            0.3748,
            0.0152,
            0.1957,
            0.1433,
            -0.2944,
            0.3573,
            -0.0548,
            -0.1681,
            -0.0667,
        ]
        std = [
            0.4765,
            1.0364,
            0.4514,
            1.1677,
            0.5313,
            0.4990,
            0.4818,
            0.5013,
            0.8158,
            1.0344,
            0.5894,
            1.0901,
            0.6885,
            0.6165,
            0.8454,
            0.4978,
            0.5759,
            0.3523,
            0.7135,
            0.6804,
            0.5833,
            1.4146,
            0.8986,
            0.5659,
            0.7069,
            0.5338,
            0.4889,
            0.4917,
            0.4069,
            0.4999,
            0.6866,
            0.4093,
            0.5709,
            0.6065,
            0.6415,
            0.4944,
            0.5726,
            1.2042,
            0.5458,
            1.6887,
            0.3971,
            1.0600,
            0.3943,
            0.5537,
            0.5444,
            0.4089,
            0.7468,
            0.7744,
        ]

        mean = torch.tensor(mean, dtype=dtype, device=device)  # [z_dim]
        std = torch.tensor(std, dtype=dtype, device=device)  # [z_dim]
        self.scale = (mean, 1.0 / std)

        # init model
        self.model = _video_vae(
            pretrained_path=vae_pth,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            device=device,
            temporal_window=temporal_window,
            encode_exact_durations=encode_exact_durations,
        )

        self.model = self.model.eval().requires_grad_(False)
        # The encoder/decoder always run as a pure ``dtype`` (bf16 by default) forward
        # pass: weights and inputs are cast to ``dtype`` and no autocast is used.
        self.model = self.model.to(dtype=dtype)
        # Loading/synchronizing weights canonicalizes strides; restore the channels-last layouts afterwards.
        self.model.enable_channels_last_encoder()
        self.model.enable_channels_last_decoder()
        self.offload_decoder = offload_decoder
        if offload_decoder:
            self._move_decoder("cpu")

    @torch.inference_mode(False)  # Keep copied weights usable outside inference-mode sampling.
    def _move_decoder(self, device: str | torch.device) -> None:
        self.model.conv2.to(device=device)
        self.model.decoder.to(device=device)

    def decode(self, zs: torch.Tensor, clear_decoder_cache: bool = True) -> torch.Tensor:
        if not self.offload_decoder:
            return super().decode(zs, clear_decoder_cache)
        try:
            self._move_decoder(zs.device)
            return super().decode(zs, clear_decoder_cache)
        except BaseException:
            self.model.clear_decoder_cache()
            raise
        finally:
            self._move_decoder("cpu")


class Wan2pt2VAEInterface(Wan2pt2VAEAdapter, Wan2pt2Decoder, Wan2pt2Compile, VideoTokenizerInterface):
    """Set ``model.config.tokenizer.offload_decoder=true`` for encode-heavy training.

    The frozen native decoder and conv2 stay on CPU between calls. Each native
    decode temporarily restores them to the latent device and needs GPU headroom.
    Cached features stay on that device until the decoder cache is cleared.
    """

    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str = "",
        vae_path: str = "",
        chunk_duration: int = 93,
        keep_decoder_cache: bool = False,
        use_streaming_encode: bool = False,
        # Granularity of the encoding chunks. Larger values result in higher TensorCore utilization,
        # and lower values result in lower memory usage. To optimize for speed and memory usage,
        # use a dictionary of chunk frames, one for each resolution. If a single integer is provided,
        # it will be used for all resolutions.
        encode_chunk_frames: int | Mapping[str, int] = 4,
        # Exact frame durations that get encoded without padding. Useful for short-clip datasets
        # (e.g. robotics) where the standard bucketing would inflate the input by many multiples
        # (e.g. 17 frames → 69 with encode_chunk_frames=68). Must be a list of integers.
        encode_exact_durations: list[int] | None = None,
        # Compression factors for spatial and temporal dimensions (4x16x16 tokenizer).
        spatial_compression_factor: int = 16,
        temporal_compression_factor: int = 4,
        # Deprecated arguments. This is kept for backwards compatibility
        # with older configurations.
        temporal_window: int | None = None,
        encode_bucket_multiple: int | None = None,
        causal: bool = True,
        offload_decoder: bool = False,
    ):
        # Remove temporal_window and encode_bucket_multiple once they have been
        # removed from the uploaded HuggingFace checkpoint.
        if temporal_window is not None:
            log.warning("temporal_window is deprecated; remove it.")
        del temporal_window

        if encode_bucket_multiple is not None:
            log.warning("encode_bucket_multiple is deprecated; remove it.")
        del encode_bucket_multiple

        # Remove special handling for encode_chunk_frames once the uploaded
        # HuggingFace checkpoint has been updated to use a dictionary of chunk frames,
        # one for each resolution.
        if isinstance(encode_chunk_frames, int):
            encode_chunk_frames = {"256": 68, "480": 24, "720": 8}
        assert isinstance(encode_chunk_frames, Mapping)

        assert all(c % 4 == 0 for c in encode_chunk_frames.values()), "encode_chunk_frames must be a multiple of 4"

        self.chunk_duration = chunk_duration
        self.bucket_name = bucket_name
        self.object_store_credential_path_pretrained = object_store_credential_path_pretrained

        # Local-path support: skip the s3:// prefix when bucket_name is empty
        # so OSS users can point vae_path at an absolute local file.
        vae_path_full = f"s3://{bucket_name}/{vae_path}" if bucket_name else vae_path
        self.model = WanVAE(
            dtype=torch.bfloat16,
            vae_pth=vae_path_full,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            temporal_window=encode_chunk_frames,
            encode_exact_durations=encode_exact_durations,
            offload_decoder=offload_decoder,
        )
        # ``None`` selects Wan's native decoder. An installed replacement still
        # shares this Wan VAE instance for encoding model input video.
        self._decoder_override: nn.Module | None = None
        self.encode_chunk_frames = encode_chunk_frames
        self.encode_exact_durations = encode_exact_durations

        # When True, keep the decoder cache between decode calls.
        self._keep_decoder_cache = keep_decoder_cache
        self._decoder_scope_active: bool = False

        # Enabled only by ``use_cached_encoder`` for one condition stream.
        self._keep_encoder_cache: bool = False

        # When True, always use the streaming/chunked encode path (correct but typically slower).
        self.use_streaming_encode = use_streaming_encode

        self._spatial_compression_factor = spatial_compression_factor
        self._temporal_compression_factor = temporal_compression_factor
        self._causal = causal
        assert self._causal, "Wan2pt2VAEInterface is a causal tokenizer; causal must be True."
