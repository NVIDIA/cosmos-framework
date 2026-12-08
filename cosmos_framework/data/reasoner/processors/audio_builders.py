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
