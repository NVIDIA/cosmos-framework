# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Construct the native AVAE generator and its inference holder for the published ``sound_tokenizer/`` codec.

Keeps concrete tokenizer construction at the runtime assembly boundary, as ``runtime/manifests/wan.py`` does for the Wan
codec: ``cosmos_framework.inference.codecs.avae`` imports this module and the adapter surface only. The holder reproduces the original
``AVAEModel`` (``runtime/manifests/tokenizer_avae.py:159-212``) over a generator whose weights come from the snapshot.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.model.tokenizer.audio.avae_utils.env import AttrDict
from cosmos_framework.model.tokenizer.audio.codec import AVAECodec
from cosmos_framework.runtime.manifests.tokenizer_avae_generator import load_generator


def build_avae_generator(config: Mapping[str, Any], device: torch.device | str) -> torch.nn.Module:
    """The native ``LatentAutoEncoderV2`` for a published ``config.json``, built on the device (``remove_weight_norm`` needs
    materialized tensors, as the original loader noted)."""
    return load_generator(config["model_type"], AttrDict(dict(config)), torch.device(device))


class PublishedAVAEModel(AVAECodec):
    """The original ``AVAEModel`` holder over a generator loaded from the snapshot: eval, frozen, weight norm removed, compute dtype."""

    def __init__(
        self,
        generator: torch.nn.Module,
        *,
        config: Mapping[str, Any],
        settings: Mapping[str, Any],
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.dtype = dtype
        self.device = device
        self.sample_rate = int(settings["sample_rate"])
        self.audio_channels = int(settings["audio_channels"])
        self.io_channels = int(settings["io_channels"])
        self.hop_size = int(settings["hop_size"])
        self.normalize_volume = bool(config.get("normalize_volume", True))
        self.config_dict = dict(config)
        # The original order: eval, freeze, remove weight norm (before the dtype conversion), then the compute dtype.
        generator.eval()
        for parameter in generator.parameters():
            parameter.requires_grad = False
        if hasattr(generator, "remove_weight_norm"):
            generator.remove_weight_norm()
        self.model = generator.to(dtype=dtype)
