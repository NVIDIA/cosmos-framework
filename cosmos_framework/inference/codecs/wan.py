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

"""Inference adapter for published Wan 2.2 video autoencoder weights."""

from __future__ import annotations

import json
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open

from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt2 import WanVAE_
from cosmos_framework.runtime.manifests.wan import build_wan_vae


def _residual_suffix(suffix: str) -> str:
    head, separator, tail = suffix.partition(".")
    names = {
        "norm1": "residual.0",
        "conv1": "residual.2",
        "norm2": "residual.3",
        "conv2": "residual.6",
        "conv_shortcut": "shortcut",
    }
    if head not in names or not separator:
        raise ValueError(f"Unsupported Wan residual weight name: {suffix}")
    return f"{names[head]}.{tail}"


def native_wan_weight_name(name: str, num_res_blocks: int) -> str:
    """Map the published component names onto the unchanged native architecture."""
    for published, native in (("quant_conv.", "conv1."), ("post_quant_conv.", "conv2.")):
        if name.startswith(published):
            return native + name.removeprefix(published)
    root = re.fullmatch(r"(encoder|decoder)\.(conv_in|conv_out|norm_out)\.(.+)", name)
    if root:
        side, layer, suffix = root.groups()
        return f"{side}.{ {'conv_in': 'conv1', 'conv_out': 'head.2', 'norm_out': 'head.0'}[layer] }.{suffix}"
    middle = re.fullmatch(r"(encoder|decoder)\.mid_block\.(resnets|attentions)\.(\d+)\.(.+)", name)
    if middle:
        side, kind, index, suffix = middle.groups()
        if kind == "attentions" and index == "0":
            return f"{side}.middle.1.{suffix}"
        if kind == "resnets" and index in {"0", "1"}:
            return f"{side}.middle.{2 * int(index)}.{_residual_suffix(suffix)}"
        raise ValueError(f"Unsupported Wan middle block: {name}")
    block = re.fullmatch(r"(encoder|decoder)\.(down_blocks|up_blocks)\.(\d+)\.(.+)", name)
    if block:
        side, direction, stage, suffix = block.groups()
        expected_direction = "down_blocks" if side == "encoder" else "up_blocks"
        if direction != expected_direction:
            raise ValueError(f"Invalid Wan block direction: {name}")
        layers = "downsamples" if side == "encoder" else "upsamples"
        prefix = f"{side}.{layers}.{stage}.{layers}"
        residual = re.fullmatch(r"resnets\.(\d+)\.(.+)", suffix)
        if residual:
            index, parameter = residual.groups()
            return f"{prefix}.{index}.{_residual_suffix(parameter)}"
        sampler = "downsampler." if side == "encoder" else "upsampler."
        if suffix.startswith(sampler):
            index = num_res_blocks + (side == "decoder")
            return f"{prefix}.{index}.{suffix.removeprefix(sampler)}"
    raise ValueError(f"Unsupported published Wan weight name: {name}")


def load_wan_weights(model: torch.nn.Module, path: Path) -> None:
    """Load every component tensor with strict name, shape and completeness checks."""
    expected = model.state_dict()
    state = {}
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        for published_name in checkpoint.keys():
            name = native_wan_weight_name(published_name, model.num_res_blocks)
            if name in state:
                raise ValueError(f"Multiple published tensors map to {name}")
            if name not in expected:
                raise ValueError(f"Unexpected Wan tensor {published_name} -> {name}")
            tensor = checkpoint.get_tensor(published_name)
            if tensor.shape != expected[name].shape:
                raise ValueError(
                    f"Wan tensor shape mismatch for {published_name}: {tensor.shape} != {expected[name].shape}"
                )
            state[name] = tensor
    model.load_state_dict(state, strict=True, assign=True)


def _model_options(config: Mapping[str, Any]) -> dict[str, Any]:
    if config.get("_class_name") != "AutoencoderKLWan":
        raise ValueError("Expected an AutoencoderKLWan component config")
    fixed = {
        "in_channels": 12,
        "out_channels": 12,
        "patch_size": 2,
        "scale_factor_spatial": 16,
        "scale_factor_temporal": 4,
        "is_residual": True,
        "clip_output": False,
    }
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported Wan 2.2 component option {key}={config.get(key)!r}; expected {value!r}")
    return {
        "dim": config["base_dim"],
        "dec_dim": config["decoder_base_dim"],
        "z_dim": config["z_dim"],
        "dim_mult": list(config["dim_mult"]),
        "num_res_blocks": config["num_res_blocks"],
        "attn_scales": list(config["attn_scales"]),
        "temperal_downsample": list(config["temperal_downsample"]),
        "dropout": config["dropout"],
    }


@dataclass(frozen=True)
class CodecCacheState:
    """One stream's causal codec history and cache flags, as ``WanVideoCodec.cache_state`` saves them.

    The histories are held by reference, not copied. Encoding and TAEHV
    decoding replace them, but Wan decoding updates its history list in place,
    so a state is restored once and then replaced by the next ``cache_state``.
    """

    decoder: torch.nn.Module
    """The decoder whose history ``decoder_history`` is; restore requires the same one installed."""
    encoder_history: tuple[Any, Any]
    """The Wan encoder's ``_enc_cache`` and ``_enc_stream_shape``."""
    decoder_history: tuple[Any, ...]
    """The decoder's history attributes, in ``_decoder_history_names`` order."""
    keep_encoder_cache: bool
    keep_decoder_cache: bool
    decoder_scope_active: bool


class WanVideoCodec(torch.nn.Module):
    """Native Wan encode/decode with the original dtype and latent normalization."""

    scale_mean: torch.Tensor
    scale_inv_std: torch.Tensor
    is_causal: bool = True
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    # The native chunk policy the original Wan2pt2VAEInterface kept beside its model
    # (runtime/manifests/wan2pt2.py:273-274); set by ``from_pretrained``, read by the encoder AOT compile host.
    encode_chunk_frames: int | Mapping[str, int] = 4
    encode_exact_durations: list[int] | None = None

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        mean: list[float],
        std: list[float],
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if len(mean) != model.z_dim or len(std) != model.z_dim or any(value <= 0 for value in std):
            raise ValueError("Wan normalization must have one mean and positive standard deviation per latent channel")
        self.model = cast(WanVAE_, model.eval().requires_grad_(False).to(device=device, dtype=dtype))
        # Match WanVAE exactly: cast the statistics before computing 1/std.
        self.register_buffer("scale_mean", torch.tensor(mean, device=device, dtype=dtype), persistent=False)
        self.register_buffer("scale_inv_std", 1.0 / torch.tensor(std, device=device, dtype=dtype), persistent=False)
        self._keep_encoder_cache: bool = False
        self._keep_decoder_cache = False
        self._decoder_scope_active: bool = False
        # A child module: it follows the codec's device moves, and an installed
        # decoder's weights appear in state_dict() under "_decoder_override.".
        self._decoder_override: torch.nn.Module | None = None

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        encode_chunk_frames: int | Mapping[str, int] | None = None,
        encode_exact_durations: list[int] | None = None,
    ) -> WanVideoCodec:
        """Read a local published ``vae/`` directory without any training imports."""
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        options = _model_options(config)
        # The publication's root configuration carries the native temporal bucketing policy;
        # Diffusers' VAE config carries architecture and normalization values.
        tokenizer = {}
        root_config = directory.parent / "config.json"
        if root_config.is_file():
            root = json.loads(root_config.read_text())
            tokenizer = root.get("model", {}).get("config", {}).get("tokenizer", {})
        if encode_chunk_frames is None:
            encode_chunk_frames = tokenizer.get("encode_chunk_frames", 4)
        if encode_exact_durations is None:
            encode_exact_durations = tokenizer.get("encode_exact_durations")
        chunks = encode_chunk_frames.values() if isinstance(encode_chunk_frames, Mapping) else [encode_chunk_frames]
        if any(type(value) is not int or value <= 0 or value % 4 for value in chunks):
            raise ValueError("Wan encode chunk sizes must be positive multiples of four")
        with torch.device("meta"):
            model = build_wan_vae(
                **options,
                temporal_window=encode_chunk_frames,
                encode_exact_durations=encode_exact_durations,
            )
        load_wan_weights(model, directory / "diffusion_pytorch_model.safetensors")
        codec = cls(model, mean=config["latents_mean"], std=config["latents_std"], device=device, dtype=dtype)
        codec.encode_chunk_frames = encode_chunk_frames
        codec.encode_exact_durations = encode_exact_durations
        # The constructor stores conv weights channel-adjacent, loading the weights canonicalizes the strides, and
        # the original interface restored the layout after loading / moving its model (tokenizers/
        # wan2pt2_vae_4x16x16.py:831-832, :1384-1388; i4 #280). Eager results are the same either way; compiled
        # decoder / encoder kernels are not, so the route restores it at the same point.
        model.enable_channels_last_encoder()
        model.enable_channels_last_decoder()
        return codec

    @property
    def dtype(self) -> torch.dtype:
        return self.scale_mean.dtype

    @property
    def device(self) -> torch.device:
        return self.scale_mean.device

    @property
    def latent_ch(self) -> int:
        return self.model.z_dim

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // self.temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return (num_latent_frames - 1) * self.temporal_compression_factor + 1

    def get_output_range(self) -> str:
        return self.model.get_output_range()

    @property
    def active_decoder(self) -> torch.nn.Module:
        """The decoder ``decode`` runs: the Wan decoder unless ``set_decoder`` installed another."""
        return self.model if self._decoder_override is None else self._decoder_override

    def set_decoder(self, decoder: torch.nn.Module) -> None:
        """Decode model latents with ``decoder`` from now on; encoding stays with Wan.

        ``decoder(latent, clear_decoder_cache=...)`` receives the normalized model
        latents, not Wan's denormalized ones, as TAEHV Super expects, and keeps its
        own causal history between calls inside ``use_cached_decoder``. The decoder
        moves to the codec's device; its dtype stays the caller's. Passing
        ``self.model``, the codec's own Wan VAE, restores native Wan decoding.

        ``decode`` maps a ``"[0,1]"`` decoder's output onto Wan's ``"[-1,1]"``, so
        ``get_output_range()`` and every caller keep Wan's range. This differs
        from ``Wan2pt2Decoder.set_decoder``, whose ``get_output_range()`` reports
        the installed decoder's range. The mapped output is float32, which keeps
        the round trip to uint8 pixels exact for a bfloat16 or float16 decoder; a
        ``"[-1,1]"`` decoder's output keeps its dtype, and Wan's takes the latent's.

        Raises:
            RuntimeError: A cached-decoder scope is active.
            ValueError: ``decoder`` lacks ``clear_decoder_cache()``, or its
                ``get_output_range()`` is neither ``"[-1,1]"`` nor ``"[0,1]"``.
        """
        if self.decoder_scope_active:
            raise RuntimeError("Cannot replace the decoder while a cached decode scope is active.")
        if decoder is self.model:
            self._decoder_override = None
            self.model.clear_decoder_cache()
            return
        clear_decoder_cache = getattr(decoder, "clear_decoder_cache", None)
        if not callable(clear_decoder_cache):
            raise ValueError("A Wan decoder override must provide clear_decoder_cache().")
        get_output_range = getattr(decoder, "get_output_range", None)
        output_range = get_output_range() if callable(get_output_range) else None
        if output_range not in {"[-1,1]", "[0,1]"}:
            raise ValueError("Decoder override must provide get_output_range() returning '[-1,1]' or '[0,1]'.")
        self._decoder_override = decoder.to(device=self.device)
        clear_decoder_cache()

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError("Wan video input must have shape [B,3,T,H,W]")
        if video.shape[-2] % 16 or video.shape[-1] % 16:
            raise ValueError("Wan video height and width must be multiples of 16")
        pixels = video.to(device=self.device, dtype=self.dtype)
        scale = (self.scale_mean, self.scale_inv_std)
        result = (
            self.model.encode_streaming(pixels, scale) if self._keep_encoder_cache else self.model.encode(pixels, scale)
        )
        return result.to(video.dtype)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Wan latent input must have shape [B,{self.latent_ch},T,H,W]")
        override = self._decoder_override
        if override is not None:
            latent = latent.to(device=self.device)  # the override moves with the codec, like Wan
            try:
                video = override(latent, clear_decoder_cache=not self._keep_decoder_cache)  # [B,3,T,H,W]
            finally:
                # A standalone decode releases the history it built, as Wan's does.
                if not self._keep_decoder_cache:
                    override.clear_decoder_cache()
            if override.get_output_range() == "[-1,1]":
                return video
            # Callers assume Wan's [-1, 1] range. In float32, mapping a bfloat16 or float16 output back is exact.
            return video.float() * 2 - 1  # [B,3,T,H,W]
        result = self.model.decode(
            latent.to(device=self.device, dtype=self.dtype),
            (self.scale_mean, self.scale_inv_std),
            clear_decoder_cache=not self._keep_decoder_cache,
        )
        return result.to(latent.dtype)

    def supports_encoder_state(self, batch_size: int) -> bool:
        """Whether cached encodes of this batch size run eagerly, as encoder_state requires.

        AOT-compiled encode functions serve only batch size one; larger batches
        always take the eager path.
        """
        return getattr(self.model, "_aot_chunk_fns", None) is None or batch_size != 1

    def encoder_state(self) -> tuple[Any, Any]:
        """Return the cached encoder's causal state, for restore_encoder_state.

        The state is a reference, not a copy: eager encode calls build a new
        cache list instead of changing the tensors it holds.

        Raises:
            RuntimeError: The cached encode may use AOT-compiled functions, whose
                cache handling is not verified for restore.
        """
        stream_shape = self.model._enc_stream_shape  # (batch, H, W, device, dtype) or None
        if stream_shape is None or not self.supports_encoder_state(stream_shape[0]):
            raise RuntimeError("Encoder state restore requires an eager cached encode.")
        return self.model._enc_cache, stream_shape

    def restore_encoder_state(self, state: tuple[Any, Any]) -> None:
        """Make the next cached encode continue from a state returned by encoder_state."""
        self.model._enc_cache, self.model._enc_stream_shape = state

    def _decoder_history_names(self, decoder: torch.nn.Module) -> tuple[str, ...] | None:
        """The attributes holding ``decoder``'s causal history, or None for a decoder whose history is unknown."""
        if decoder is self.model:
            return ("_dec_cache",)
        if hasattr(decoder, "_decoder_cache") and hasattr(decoder, "_has_decoded_prefix"):  # TAEHV Super
            return ("_decoder_cache", "_has_decoded_prefix")
        return None

    def _known_history(self, decoder: torch.nn.Module) -> tuple[str, ...]:
        names = self._decoder_history_names(decoder)
        if names is None:
            raise RuntimeError(f"Cannot save the causal history of a {type(decoder).__name__} decoder.")
        return names

    def supports_cache_state(self, batch_size: int) -> bool:
        """Whether cache_state can save streams of this batch size with the installed decoder.

        It needs eager cached encodes (``supports_encoder_state``) and a Wan
        or TAEHV Super decoder, whose history it knows.
        """
        return self._decoder_history_names(self.active_decoder) is not None and self.supports_encoder_state(batch_size)

    def cache_state(self) -> CodecCacheState:
        """Return the encoder and decoder histories and the cache flags, for restore_cache_state.

        Unlike encoder_state, this also saves an unprimed or idle encoder. The
        state holds references, not copies; see ``CodecCacheState``.

        Raises:
            RuntimeError: The installed decoder override's history is unknown.
        """
        decoder = self.active_decoder
        return CodecCacheState(
            decoder=decoder,
            encoder_history=(self.model._enc_cache, self.model._enc_stream_shape),
            decoder_history=tuple(getattr(decoder, name) for name in self._known_history(decoder)),
            keep_encoder_cache=self._keep_encoder_cache,
            keep_decoder_cache=self._keep_decoder_cache,
            decoder_scope_active=self._decoder_scope_active,
        )

    def restore_cache_state(self, state: CodecCacheState) -> None:
        """Install a state returned by cache_state, replacing the current histories and flags.

        Raises:
            RuntimeError: A different decoder is installed than the one ``state`` came from.
        """
        decoder = self.active_decoder
        if decoder is not state.decoder:
            raise RuntimeError("The saved codec state belongs to a different decoder than the one installed.")
        self.model._enc_cache, self.model._enc_stream_shape = state.encoder_history
        for name, value in zip(self._known_history(decoder), state.decoder_history, strict=True):
            setattr(decoder, name, value)
        self._keep_encoder_cache = state.keep_encoder_cache
        self._keep_decoder_cache = state.keep_decoder_cache
        self._decoder_scope_active = state.decoder_scope_active

    def clear_cache_state(self) -> None:
        """Leave the codec idle: new empty encoder and decoder histories and no cached scope active.

        Histories a saved state holds are left as they are.
        """
        self.model.clear_encoder_cache()
        self.active_decoder.clear_decoder_cache()
        self._keep_encoder_cache = False
        self._keep_decoder_cache = False
        self._decoder_scope_active = False

    @property
    def encoder_cache_enabled(self) -> bool:
        """Whether causal encoder history is retained between encode calls."""
        return self._keep_encoder_cache

    @property
    def decoder_cache_enabled(self) -> bool:
        """Whether causal decoder history is retained between decode calls."""
        return self._keep_decoder_cache

    @property
    def decoder_scope_active(self) -> bool:
        """Whether a cached-decoder scope currently owns the decoder history."""
        return self._decoder_scope_active

    @contextmanager
    def use_cached_decoder(self) -> Generator[None, None, None]:
        """Own a fresh decoder history, restoring the prior caching setting on exit."""
        if self.decoder_scope_active:
            raise RuntimeError("A cached decoder scope is already active.")
        previous_setting = self.decoder_cache_enabled
        decoder = self.active_decoder
        decoder.clear_decoder_cache()
        self._decoder_scope_active = True
        self._keep_decoder_cache = True
        try:
            yield
        finally:
            try:
                decoder.clear_decoder_cache()
            finally:
                self._keep_decoder_cache = previous_setting
                self._decoder_scope_active = False

    @contextmanager
    def use_cached_encoder(self) -> Generator[None, None, None]:
        """Retain causal encoder history for one request's condition chunks."""
        if self._keep_encoder_cache:
            raise RuntimeError("A cached encoder scope is already active.")
        self.model.clear_encoder_cache()
        self._keep_encoder_cache = True
        try:
            yield
        finally:
            self.model.clear_encoder_cache()
            self._keep_encoder_cache = False
