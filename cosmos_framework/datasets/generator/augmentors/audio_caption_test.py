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

from cosmos_framework.datasets.generator.augmentors.audio_caption import AudioCaptionAppender

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_normalizes_background_recording_conditions_label() -> None:
    augmentor = AudioCaptionAppender(
        input_keys=["metas", "ai_caption"],
        args={"separator": "\n\nAudio description:\n\n"},
    )
    data = {
        "ai_caption": "A person speaks to the camera.",
        "metas": {
            "caption_audio": (
                "Speech: A person speaks.\n\nBackground and recording conditions: Quiet indoor room tone."
            )
        },
        "sound": object(),
    }

    assert augmentor(data) == {
        "ai_caption": (
            "A person speaks to the camera.\n\n"
            "Audio description:\n\nSpeech: A person speaks.\n\n"
            "Background audio and recording conditions: Quiet indoor room tone."
        ),
        "sound": data["sound"],
    }
