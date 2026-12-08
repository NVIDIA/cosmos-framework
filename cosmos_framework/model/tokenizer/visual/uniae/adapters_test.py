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

"""The request facade retains one frame-math implementation and identity."""

import pytest

from cosmos_framework.model.tokenizer.visual.uniae import adapters, frame_math

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_frame_rounding_facade_preserves_canonical_identity() -> None:
    assert adapters.ceil_uniae_num_video_frames is frame_math.ceil_uniae_num_video_frames
