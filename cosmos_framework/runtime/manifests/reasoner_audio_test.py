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

import pytest

from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.data.reasoner.processors.parakeet_audio_processor import ParakeetAudioProcessor
from cosmos_framework.data.reasoner.processors.qwen3_omni_audio_processor import (
    Qwen3OmniAudioProcessor,
)
from cosmos_framework.runtime.manifests.reasoner_audio import (
    build_audio_processor,
    validate_sound_understanding_config,
)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("audio_encoder_type", "expected_processor_type"),
    [
        ("parakeet", ParakeetAudioProcessor),
        ("qwen3_omni_thinking", Qwen3OmniAudioProcessor),
    ],
    ids=["parakeet", "qwen3-omni"],
)
def test_audio_processor_uses_selected_backend(
    audio_encoder_type: str,
    expected_processor_type: type[object],
) -> None:
    assert isinstance(build_audio_processor(audio_encoder_type), expected_processor_type)


@pytest.mark.L0
@pytest.mark.CPU
def test_sound_understanding_config_rejects_unknown_audio_backend() -> None:
    config = SoundUnderstandingConfig(audio_encoder_type="unknown")

    validate_sound_understanding_config(config, sound_und=False)
    with pytest.raises(ValueError, match="Unsupported audio encoder type: 'unknown'"):
        validate_sound_understanding_config(config, sound_und=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_audio_encoder_cannot_be_excluded_from_checkpoints() -> None:
    config = SoundUnderstandingConfig(
        freeze_encoder=False,
        encoder_checkpoint_enabled=True,
        encoder_checkpoint_path="/encoder",
        exclude_frozen_encoder_from_training_checkpoint=True,
    )
    with pytest.raises(ValueError, match="trainable audio encoder must be included"):
        validate_sound_understanding_config(config, sound_und=True)
