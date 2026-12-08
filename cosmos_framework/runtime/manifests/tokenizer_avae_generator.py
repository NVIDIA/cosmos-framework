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

"""AVAE generator construction: ``load_generator`` from AA ``tokenizers/audio/avae_utils/models.py``."""

import torch
from torch import nn

from cosmos_framework.model.tokenizer.audio.avae_utils.env import AttrDict
from cosmos_framework.model.tokenizer.audio.avae_utils.models import LatentAutoEncoderV2
from cosmos_framework.runtime.logging import log


def load_generator(model_type: str, h: AttrDict, device: torch.device | str) -> nn.Module:
    """
    Load generator model based on model_type.

    Cleaned version only supports 'autoencoder_v2' type.
    """
    log.debug(f"model_type is {model_type}")

    if model_type in ["autoencoder_v2"]:
        generator = LatentAutoEncoderV2(h).to(device)
        log.debug("Autoencoder params: {}".format(sum(p.numel() for p in generator.parameters())))
        log.debug("Encoder params: {}".format(sum(p.numel() for p in generator.encoder.parameters())))
        if generator.decoder is not None:
            log.debug("Decoder params: {}".format(sum(p.numel() for p in generator.decoder.parameters())))
    else:
        raise NotImplementedError(
            f"Model type '{model_type}' not supported in cleaned AVAE. Only 'autoencoder_v2' is supported."
        )

    return generator
