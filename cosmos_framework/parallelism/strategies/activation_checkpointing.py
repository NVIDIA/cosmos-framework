# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
