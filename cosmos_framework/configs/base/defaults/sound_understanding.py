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

import attrs


@attrs.define(slots=False)
class SoundUnderstandingConfig:
    """Optional audio-understanding pathway for standalone Reasoner/VLM models.

    The encoder artifact initializes the optional trainable modality encoder independently
    of the Reasoner checkpoint. The audio projector is trainable by default and
    may be frozen explicitly after alignment.
    """

    # These strings are registered in the target tokenizer only when the
    # standalone Reasoner ``sound_und`` gate is enabled. The model embedding
    # table is not resized; the resolved IDs must fit its reserved capacity.
    # Qwen-based Nano/Super have spare preallocated rows for the defaults below.
    # Edge's 131072-row vocabulary is full, so model setup reuses its existing
    # <SPECIAL_23>/<SPECIAL_24>/<SPECIAL_25> reserved slots.
    audio_start_token: str = "<audio_start>"
    audio_pad_token: str = "<audio_pad>"
    audio_end_token: str = "<audio_end>"
    audio_encoder_type: str = "parakeet"
    projection_hidden_size: int = 4096
    # Virtual video FPS used only to synthesize timestamp anchors for audio-only
    # samples. This is neither the waveform sample rate nor the audio-token rate.
    # Paired audio/video samples ignore this value and reuse the video timestamps.
    audio_timestamp_fps: float = 4.0
    # Keep the separate timestamped sequence as the compatibility default.
    # ``separate_no_timestamps`` omits only audio-side timestamps, while
    # ``interleaved_av`` inserts each audio segment after its native video chunk.
    audio_layout: str = "separate_with_timestamps"
    # Standalone audio remains enabled independently of video soundtrack extraction.
    extract_audio_from_video: bool = False
    freeze_encoder: bool = True
    freeze_projector: bool = False
    # Keep the full input embedding table as an optimizer parameter while
    # allowing gradients only through the audio start/end token positions.
    train_boundary_token_embeddings_only: bool = False

    encoder_checkpoint_enabled: bool = False
    encoder_checkpoint_path: str = ""
    encoder_checkpoint_credentials_path: str = ""
    exclude_frozen_encoder_from_training_checkpoint: bool = False
