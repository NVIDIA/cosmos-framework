# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any


def _build_parakeet_processor() -> Any:
    from cosmos_framework.data.reasoner.processors.parakeet_audio_processor import (
        ParakeetAudioProcessor,
    )

    return ParakeetAudioProcessor()


def _build_qwen3_omni_thinking_processor() -> Any:
    from cosmos_framework.data.reasoner.processors.qwen3_omni_audio_processor import (
        Qwen3OmniAudioProcessor,
    )

    return Qwen3OmniAudioProcessor()
