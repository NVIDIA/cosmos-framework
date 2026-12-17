# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native AVAE sound codec from a published ``sound_tokenizer/`` directory, without the training / S3 loader.

Legacy (T ``f29a23915ed``): ``projects/cosmos3/cosmos3/tokenizers/audio/avae.py`` -- ``AVAEInterface`` wraps ``AVAEModel``, whose
``_load_avae_model`` reads ``avae_48k_noncausal_25hz_64ch.ckpt`` + ``.json`` resolved through the "AVAE" checkpoint-registry
entry (``packages/cosmos3/cosmos3/common/checkpoints.py:149-163``), never the snapshot's ``sound_tokenizer/``. The snapshot's
``diffusion_pytorch_model.safetensors`` is that checkpoint written in the exporter's diffusers layout
(``packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py::_remap_sound_tokenizer_state_dict``);
:func:`native_avae_state_dict` is its inverse, so the route loads the snapshot's own file. Declared loader-source deviation
(RF-032-7 D5): the inverse reproduces both legacy ``.ckpt`` variants tensor for tensor and the fixture encode / decode bit-exactly
(``task_records/RF-032-7.md``). The codec math itself is Area B's relocated model (``cosmos_framework.model.tokenizer.audio``), reached through
``runtime/manifests/avae_published.py`` and the adapter surface; Area B's files are untouched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load_file

from cosmos_framework.inference.loading.settings import published_inference_config
from cosmos_framework.model.tokenizer.audio.adapters import AVAEAdapter
from cosmos_framework.runtime.manifests.avae_published import PublishedAVAEModel, build_avae_generator

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot

WEIGHTS_FILE = "diffusion_pytorch_model.safetensors"
CONFIG_FILE = "config.json"

# The exporter's residual-unit attribute order (``_SOUND_TOKENIZER_RES_UNIT_INNER_NAMES``: 0 snake1, 1 conv1, 2 snake2, 3 conv2).
_RES_UNIT_INNER_INDEX = {"snake1": 0, "conv1": 1, "snake2": 2, "conv2": 3}
_BLOCK_KEY = re.compile(r"decoder\.block\.(\d+)\.(snake1|conv_t1|res_unit(\d+))\.(.+)")
_HEAD_TAIL_KEY = re.compile(r"decoder\.(conv1|snake1|conv2)\.(.+)")


def published_sound_tokenizer_settings(snapshot: DiffusersSnapshot) -> Mapping[str, Any] | None:
    """The original ``sound_tokenizer`` block of the published settings (``None`` when the family has no sound tokenizer).

    Same source as :func:`cosmos_framework.inference.loading.settings.published_codec_policy`: the snapshot root's embedded
    ``model.config``, else the packaged Edge document (whose block is ``null``).
    """
    config = published_inference_config(snapshot)["model"].get("config") or {}
    block = config.get("sound_tokenizer")
    return dict(block) if block else None


def _snake_native(leaf: str, value: torch.Tensor) -> torch.Tensor:
    """Undo the exporter's Snake1d reshape (``[C]`` -> ``[1, C, 1]``)."""
    if leaf in ("alpha", "beta") and value.ndim == 3 and value.shape[0] == 1 and value.shape[2] == 1:
        return value.reshape(-1)
    return value


def native_avae_state_dict(published: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Diffusers ``Cosmos3AVAEAudioTokenizer`` layout -> the flat ``nn.Sequential`` layout of ``LatentAutoEncoderV2``.

    Inverse of the exporter's ``_sound_tokenizer_remap_flat_layout`` + ``_sound_tokenizer_reshape_snake_params``: encoder keys keep
    their names (Snake parameters back to ``[C]``); the decoder's ``conv1`` / ``block.N`` / ``snake1`` / ``conv2`` become
    ``layers.0`` / ``layers.N+1`` / ``layers.B+1`` / ``layers.B+2`` for ``B`` blocks, each block ``[snake1, conv_t1, res_unit1..3]``
    and each residual unit ``[snake1, conv1, snake2, conv2]``. ``weight_g`` / ``weight_v`` stay as published: the native model has
    weight norm applied at construction and removes it after loading, as the original interface did.
    """
    blocks = [int(match.group(1)) for key in published if (match := _BLOCK_KEY.fullmatch(key))]
    if not blocks:
        raise ValueError("The published AVAE weights carry no `decoder.block.N.*` tensors.")
    num_blocks = max(blocks) + 1
    native: dict[str, torch.Tensor] = {}
    for key, value in published.items():
        if match := _BLOCK_KEY.fullmatch(key):
            block, head, res_unit, leaf = int(match.group(1)), match.group(2), match.group(3), match.group(4)
            if head == "snake1":
                native[f"decoder.layers.{block + 1}.layers.0.{leaf}"] = _snake_native(leaf, value)
            elif head == "conv_t1":
                native[f"decoder.layers.{block + 1}.layers.1.{leaf}"] = value
            else:
                inner, _, inner_leaf = leaf.partition(".")
                if inner not in _RES_UNIT_INNER_INDEX or not inner_leaf:
                    raise ValueError(f"Unexpected AVAE residual-unit tensor {key!r}.")
                position = _RES_UNIT_INNER_INDEX[inner]
                native[f"decoder.layers.{block + 1}.layers.{int(res_unit) + 1}.layers.{position}.{inner_leaf}"] = (
                    _snake_native(inner_leaf, value)
                )
        elif match := _HEAD_TAIL_KEY.fullmatch(key):
            name, leaf = match.groups()
            position = {"conv1": 0, "snake1": num_blocks + 1, "conv2": num_blocks + 2}[name]
            native[f"decoder.layers.{position}.{leaf}"] = _snake_native(leaf, value)
        elif key.startswith("encoder."):
            native[key] = _snake_native(key.rsplit(".", 1)[-1], value)
        else:
            raise ValueError(f"Unexpected AVAE tensor {key!r}: not an encoder or decoder weight.")
    return native


class _UnavailableEncoder(torch.nn.Module):
    """Decoder-only releases cannot condition on audio. Never expose an uninitialized encoder."""

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("This decoder-only AVAE checkpoint cannot encode audio. Use a full audio tokenizer.")

    def remove_weight_norm(self) -> None:
        """The generator calls this on both halves. This one has no parameters."""


def load_avae_weights(model: torch.nn.Module, path: str | Path) -> None:
    """Strictly load a full codec or a published decoder-only codec such as Super-Text2Image."""
    weights = native_avae_state_dict(load_file(str(path)))
    if not any(name.startswith("encoder.") for name in weights):
        # Remove the encoder itself, not just its keys from the strictness check. If even one
        # encoder weight was published, the full encoder must be present and loadable.
        model.encoder = _UnavailableEncoder()
    model.load_state_dict(weights, strict=True)


class AVAEAudioCodec(AVAEAdapter):
    """``AVAEInterface``'s port surface (encode / decode / sample bookkeeping / properties) over the published weights."""

    def __init__(self, model: PublishedAVAEModel, *, settings: Mapping[str, Any], causal: bool) -> None:
        self.model = model
        self._sample_rate = model.sample_rate
        self._audio_channels = model.audio_channels
        self._io_channels = model.io_channels
        self._hop_size = model.hop_size
        self._causal = causal
        # Latent normalization exactly as the original interface's constructor (tokenizer_avae.py:311-378).
        normalization_type = settings.get("normalization_type", "none")
        if normalization_type == "none" and settings.get("normalize_latents"):
            # The original interface's legacy flag: normalize_latents without an explicit type means tanh (tokenizer_avae.py:322-325).
            normalization_type = "tanh"
        if normalization_type not in ("none", "tanh", "mean_std"):
            raise ValueError(f"Unsupported AVAE normalization_type {normalization_type!r}.")
        self._normalization_type = normalization_type
        self._normalize_latents = normalization_type != "none"
        self._tanh_input_scale = float(settings.get("tanh_input_scale", 1.5))
        self._tanh_output_scale = float(settings.get("tanh_output_scale", 3.5))
        self._tanh_clamp = float(settings.get("tanh_clamp", 0.995))
        self._latent_mean = self._statistic(settings.get("latent_mean"), model.device)
        self._latent_std = self._statistic(settings.get("latent_std"), model.device)
        if normalization_type == "mean_std" and (self._latent_mean is None or self._latent_std is None):
            raise ValueError("AVAE mean_std normalization needs latent_mean and latent_std.")

    @staticmethod
    def _statistic(value: Any, device: torch.device | str) -> torch.Tensor | float | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return torch.tensor(value, dtype=torch.float32, device=device).view(1, -1, 1)  # [1,io_channels,1]
        return float(value)

    @property
    def is_causal(self) -> bool:
        return self._causal

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        settings: Mapping[str, Any],
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> AVAEAudioCodec:
        """Read a local published ``sound_tokenizer/`` directory with the original tokenizer settings block.

        ``settings`` is the published ``model.config.sound_tokenizer`` block (:func:`published_sound_tokenizer_settings`);
        the architecture comes from the directory's ``config.json`` (byte-identical to the original ``.json`` the registry
        checkpoint carried). The generator is built on the device, as the original did: ``remove_weight_norm`` needs
        materialized tensors.
        """
        directory = Path(directory)
        config = json.loads((directory / CONFIG_FILE).read_text())
        for key, expected in (
            ("hop_size", int(settings["hop_size"])),
            ("sampling_rate", int(settings["sample_rate"])),
            ("vocoder_input_dim", int(settings["io_channels"])),
        ):
            if int(config[key]) != expected:
                raise ValueError(f"Published AVAE {key} {config[key]} does not match the settings block ({expected}).")
        generator = build_avae_generator(config, device)
        load_avae_weights(generator, directory / WEIGHTS_FILE)
        model = PublishedAVAEModel(generator, config=config, settings=settings, device=device, dtype=dtype)
        return cls(model, settings=settings, causal=bool(config.get("causal", False)))
