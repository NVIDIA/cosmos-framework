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

"""UniAE text-decoder activation-checkpoint flag application (RF-021 U2 parallelism block)."""

import torch.nn as nn
from loguru import logger as logging


def apply_text_decoder_gradient_checkpointing(self: nn.Module, gradient_checkpointing: bool) -> bool:
    """Apply the TextDecoderWrapper constructor's native or manual activation-checkpoint flags."""
    self._manual_gradient_checkpointing_enabled = False
    gradient_checkpointing_enabled = False
    if gradient_checkpointing:
        try:
            self.text_decoder.gradient_checkpointing_enable()
            gradient_checkpointing_enabled = True
        except ValueError as exc:
            if "does not support gradient checkpointing" in str(exc).lower():
                if not self.spec.supports_inputs_embeds_forward:
                    self._manual_gradient_checkpointing_enabled = True
                    gradient_checkpointing_enabled = True
                    logging.warning(
                        f"Text decoder {self.text_decoder.__class__.__name__} does not support native "
                        "gradient checkpointing; using manual activation checkpointing in the decoder "
                        "layer loop"
                    )
                else:
                    logging.warning(
                        f"Text decoder {self.text_decoder.__class__.__name__} does not support "
                        "gradient checkpointing; continuing without it"
                    )
            else:
                raise
    elif hasattr(self.text_decoder, "gradient_checkpointing_disable"):
        self.text_decoder.gradient_checkpointing_disable()
    return gradient_checkpointing_enabled
