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

"""Ported from https://invalid_url.

AVAE (Audio Variational AutoEncoder) Tokenizer for the internal repository.
"""

import os

import torch

from cosmos_framework.checkpoint import tokenizer_avae as _avae_checkpoint
from cosmos_framework.checkpoint.replicated import load_on_rank_zero
from cosmos_framework.configs.core.flags import DEVICE, INTERNAL, TRAINING
from cosmos_framework.model.tokenizer.audio import adapters as _adapters
from cosmos_framework.model.tokenizer.audio import codec as _codec
from cosmos_framework.model.tokenizer.audio.avae_utils.env import AttrDict
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_avae_generator import load_generator
from cosmos_framework.runtime.manifests.tokenizer_interfaces import AudioTokenizerInterface

# The source module's public top-level names (and so its star-import set) are kept exactly;
# the codec, adapter and checkpoint receivers are bound under private module aliases.


def _load_avae_model(
    pretrained_path: str | None = None,
    config_path: str | None = None,
    sample_rate: int = 44100,
    audio_channels: int = 2,
    io_channels: int = 64,
    hop_size: int = 2048,
    object_store_credential_path_pretrained: str = "",
    device: str = DEVICE,
) -> tuple:
    """
    Load AVAE model with default configuration.

    Args:
        pretrained_path: Path to checkpoint (S3 or local)
        config_path: Path to config JSON/YAML (S3 or local). If None, uses default config.
        sample_rate: Audio sample rate (Hz)
        audio_channels: Number of audio channels
        io_channels: Number of latent channels
        hop_size: Temporal downsampling factor
        object_store_credential_path_pretrained: S3 credentials path
        device: Device to load model on

    Returns:
        Tuple of (model, config_dict) where config_dict contains the loaded config
    """
    config_dict = None
    # Try to load config from file (checkpoint path with .json extension), otherwise use default
    config_path_derived = None
    if pretrained_path:
        # Derive config path by replacing checkpoint extension with .json
        for ext in [".ckpt", ".pth", ".pt"]:
            if pretrained_path.endswith(ext):
                config_path_derived = pretrained_path.replace(ext, ".json")
                break

    # Use explicit config_path if provided, otherwise use derived path
    config_path_to_use = config_path if (config_path is not None and config_path != "") else config_path_derived

    if config_path_to_use:
        try:
            if config_path_to_use.startswith("s3://"):
                backend_args = {
                    "backend": "s3",
                    "s3_credential_path": object_store_credential_path_pretrained,
                    "path_mapping": None,
                }
                config_dict = (
                    load_on_rank_zero(lambda: easy_io.load(config_path_to_use, backend_args=backend_args))
                    if TRAINING
                    else easy_io.load(config_path_to_use, backend_args=backend_args)
                )
            else:
                config_dict = (
                    load_on_rank_zero(lambda: easy_io.load(config_path_to_use))
                    if TRAINING
                    else easy_io.load(config_path_to_use)
                )
            config = AttrDict(config_dict)
            log.debug(f"Loaded AVAE config from {config_path_to_use}")
        except Exception as e:
            print(f"Could not load config from {config_path_to_use}: {e}, using default config")
            config_path_to_use = None
            config_dict = None

    if not config_path_to_use:
        # Build default configuration matching avae_latent64_2048x_44kstereo_eqvaemp3_finetune
        config = AttrDict(
            {
                "model_type": "autoencoder_v2",
                "sampling_rate": sample_rate,
                "stereo": audio_channels == 2,
                "use_wav_as_input": True,
                "normalize_volume": True,
                "hop_size": hop_size,
                # Input channels
                "input_channels": 1,
                # Encoder (SpecConvNeXt)
                "enc_type": "spec_convnext",
                "enc_dim": 192,
                "enc_intermediate_dim": 768,
                "enc_num_layers": 12,
                "enc_num_blocks": 2,
                "enc_n_fft": 64,
                "enc_hop_length": 16,
                "enc_latent_dim": 128,
                "enc_c_mults": [1, 2, 4],
                "enc_strides": [4, 4, 8],
                "enc_identity_init": False,
                "enc_use_snake": True,
                # Decoder (Oobleck)
                "dec_type": "oobleck",
                "dec_dim": 320,
                "dec_c_mults": [1, 2, 4, 8, 16],
                "dec_strides": [2, 4, 4, 8, 8],
                "dec_use_snake": True,
                "dec_final_tanh": False,
                "dec_out_channels": audio_channels,
                "dec_anti_aliasing": False,
                "dec_use_nearest_upsample": False,
                "dec_use_tanh_at_final": False,
                # Bottleneck (VAE)
                "bottleneck_type": "vae",
                "bottleneck": AttrDict({"type": "vae"}),
                # Common
                "activation": "snakebeta",
                "snake_logscale": True,
                "anti_aliasing": False,
                "use_cuda_kernel": False,
                "causal": False,
                "padding_mode": "zeros",
                # Vocoder
                "vocoder_input_dim": io_channels,
            }
        )

    # Create model directly on device (don't use meta device)

    # and SpectrogramConvNeXtEncoder. After loading the checkpoint, we must call
    # remove_weight_norm() which requires materialized tensors (not meta tensors).
    # Therefore, we create the model directly on the target device instead of using
    # the meta device optimization pattern.
    model = load_generator(config.model_type, config, device)

    _avae_checkpoint.load_avae_checkpoint(model, pretrained_path, object_store_credential_path_pretrained, device)

    return model, config_dict


class AVAEModel(_codec.AVAECodec):
    """
    AVAE model wrapper for audio tokenization.

    This class handles model loading, encoding, and decoding operations.
    """

    def __init__(
        self,
        vae_pth: str = "",
        config_path: str = "",
        object_store_credential_path_pretrained: str = "",
        sample_rate: int = 44100,
        audio_channels: int = 2,
        io_channels: int = 64,
        hop_size: int = 2048,
        dtype: torch.dtype = torch.bfloat16,
        device: str = DEVICE,
        normalize_volume: bool = True,
    ):
        self.dtype = dtype
        self.device = device
        self.sample_rate = sample_rate
        self.audio_channels = audio_channels
        self.io_channels = io_channels
        self.hop_size = hop_size
        self.normalize_volume = normalize_volume

        # Load model and config
        self.model, self.config_dict = _load_avae_model(
            pretrained_path=vae_pth,
            config_path=config_path,
            sample_rate=sample_rate,
            audio_channels=audio_channels,
            io_channels=io_channels,
            hop_size=hop_size,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            device=device,
        )

        # Set to eval mode and freeze
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Remove weight norm (must be done before dtype conversion)
        if hasattr(self.model, "remove_weight_norm"):
            self.model.remove_weight_norm()

        # Convert to target dtype
        self.model = self.model.to(dtype=dtype)


class AVAEInterface(_adapters.AVAEAdapter, AudioTokenizerInterface):
    """
    AVAE Interface for audio tokenization.

    Implements AudioTokenizerInterface for integration with the the internal repository framework.

    Supports two latent normalization methods:
    1. Tanh companding (normalization_type="tanh"): Soft-clips outliers using tanh function.
       Good for heavy-tailed distributions. Used in exp303.
    2. Mean-std normalization (normalization_type="mean_std"): Classic z-score normalization.
       Legacy method used in exp301.

    Normalization behavior:
    - normalization_type="none": No normalization applied (default)
    - normalization_type="tanh":
        - Encode: latent = tanh(raw_latent / tanh_input_scale) * tanh_output_scale
        - Decode: raw_latent = atanh(clamp(latent / tanh_output_scale)) * tanh_input_scale
    - normalization_type="mean_std":
        - Encode: latent = (raw_latent - latent_mean) / latent_std
        - Decode: raw_latent = latent * latent_std + latent_mean

    Args:
        bucket_name: S3 bucket name for pretrained weights
        object_store_credential_path_pretrained: Path to S3 credentials
        avae_path: Path to AVAE checkpoint within bucket
        avae_config_path: Path to AVAE config JSON/YAML within bucket (optional, uses default if empty)
        sample_rate: Audio sample rate in Hz
        audio_channels: Number of audio channels (1=mono, 2=stereo)
        io_channels: Number of latent channels
        hop_size: Temporal compression factor
        normalize_latents: Legacy flag - if True and normalization_type not set, uses "tanh".
        normalization_type: Type of normalization ("none", "tanh", "mean_std"). Default: "none".
        tanh_input_scale: Scale factor for tanh input (latent / scale before tanh).
                         Controls saturation point. Recommended: 1.0-1.5.
        tanh_output_scale: Scale factor for tanh output (tanh * scale).
                          Controls output range for rectified flow. Recommended: 3.0-3.5.
        tanh_clamp: Clamp value for atanh during decode (prevents inf). Default: 0.995.
        latent_mean: Mean value for mean-std normalization. Required if normalization_type="mean_std".
        latent_std: Std value for mean-std normalization. Required if normalization_type="mean_std".
    """

    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str | None = None,
        avae_path: str = "",
        avae_config_path: str = "",
        sample_rate: int = 44100,
        audio_channels: int = 2,
        io_channels: int = 64,
        hop_size: int = 2048,
        normalize_latents: bool = False,
        normalization_type: str = "none",
        tanh_input_scale: float = 1.5,
        tanh_output_scale: float = 3.5,
        tanh_clamp: float = 0.995,
        latent_mean: float | list[float] | None = None,
        latent_std: float | list[float] | None = None,
    ):
        # Construct full S3 paths
        vae_path_full = f"s3://{bucket_name}/{avae_path}" if bucket_name and avae_path else avae_path
        config_path_full = (
            f"s3://{bucket_name}/{avae_config_path}" if bucket_name and avae_config_path else avae_config_path
        )

        if not INTERNAL:
            from cosmos_framework.checkpoint.loading import download_checkpoint_v2

            use_object_store = False

            # Parent directory is registered in checkpoint_db.

            if vae_path_full:
                vae_dir, vae_name = os.path.split(vae_path_full)
                vae_dir = download_checkpoint_v2(vae_dir)
                vae_path_full = os.path.join(vae_dir, vae_name)
                if vae_path_full.startswith("s3://"):
                    use_object_store = True

            if config_path_full:
                config_dir, config_name = os.path.split(config_path_full)
                config_dir = download_checkpoint_v2(config_dir)
                config_path_full = os.path.join(config_dir, config_name)
                if config_path_full.startswith("s3://"):
                    use_object_store = True

            if not use_object_store:
                object_store_credential_path_pretrained = None

        super().__init__(object_store_credential_path_pretrained=object_store_credential_path_pretrained)

        # Initialize model wrapper
        self.model = AVAEModel(
            vae_pth=vae_path_full,
            config_path=config_path_full,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            sample_rate=sample_rate,
            audio_channels=audio_channels,
            io_channels=io_channels,
            hop_size=hop_size,
            dtype=torch.bfloat16,
            device=DEVICE,
        )

        self._sample_rate = sample_rate
        self._audio_channels = audio_channels
        self._io_channels = io_channels
        self._hop_size = hop_size

        # Determine normalization type
        # Handle legacy normalize_latents flag for backward compatibility
        if normalization_type == "none" and normalize_latents:
            # Legacy behavior: normalize_latents=True without explicit type means tanh
            normalization_type = "tanh"

        self._normalization_type = normalization_type
        self._normalize_latents = normalization_type != "none"

        # Tanh companding parameters
        self._tanh_input_scale = tanh_input_scale
        self._tanh_output_scale = tanh_output_scale
        self._tanh_clamp = tanh_clamp

        # Mean-std normalization parameters
        # Load from config file if not explicitly provided and using mean_std normalization
        if normalization_type == "mean_std":
            config_dict = self.model.config_dict
            if latent_mean is None:
                if config_dict is not None and "latent_mean" in config_dict:
                    latent_mean = config_dict["latent_mean"]
                    print("[AVAEInterface] Loaded latent_mean from config file")
                else:
                    raise ValueError(
                        "normalization_type='mean_std' requires latent_mean. "
                        "Either provide it explicitly or ensure it's in the AVAE config JSON file."
                    )
            if latent_std is None:
                if config_dict is not None and "latent_std" in config_dict:
                    latent_std = config_dict["latent_std"]
                    print("[AVAEInterface] Loaded latent_std from config file")
                else:
                    raise ValueError(
                        "normalization_type='mean_std' requires latent_std. "
                        "Either provide it explicitly or ensure it's in the AVAE config JSON file."
                    )

        # Convert to tensors for per-channel normalization support
        if latent_mean is not None:
            if isinstance(latent_mean, (list, tuple)):
                self._latent_mean = torch.tensor(latent_mean, dtype=torch.float32, device=DEVICE)  # [io_channels]
                # Reshape for broadcasting: [C] -> [1, C, 1]
                self._latent_mean = self._latent_mean.view(1, -1, 1)  # [1,io_channels,1]
            else:
                self._latent_mean = float(latent_mean)
        else:
            self._latent_mean = None

        if latent_std is not None:
            if isinstance(latent_std, (list, tuple)):
                self._latent_std = torch.tensor(latent_std, dtype=torch.float32, device=DEVICE)  # [io_channels]
                # Reshape for broadcasting: [C] -> [1, C, 1]
                self._latent_std = self._latent_std.view(1, -1, 1)  # [1,io_channels,1]
            else:
                self._latent_std = float(latent_std)
        else:
            self._latent_std = None

        # Log normalization settings
        if normalization_type == "tanh":
            print(
                f"[AVAEInterface] Tanh companding enabled: "
                f"input_scale={tanh_input_scale}, output_scale={tanh_output_scale}, "
                f"clamp={tanh_clamp}"
            )
        elif normalization_type == "mean_std":
            mean_info = (
                f"tensor shape {self._latent_mean.shape}"
                if isinstance(self._latent_mean, torch.Tensor)
                else self._latent_mean
            )
            std_info = (
                f"tensor shape {self._latent_std.shape}"
                if isinstance(self._latent_std, torch.Tensor)
                else self._latent_std
            )
            print(f"[AVAEInterface] Mean-std normalization enabled: mean={mean_info}, std={std_info}")
        else:
            log.debug("[AVAEInterface] No latent normalization applied")
