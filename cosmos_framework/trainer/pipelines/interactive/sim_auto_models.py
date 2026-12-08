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

"""Models for the standard three-stage driving recipe."""

from __future__ import annotations

from typing import Any

from cosmos_framework.data.generator.causal.multiview_negative_prompt import (
    multiview_negative_captions,
)
from cosmos_framework.trainer.pipelines.interactive.tf_dcm_joint import TeacherForcingJointDCMExecutor


class SimAutoTeacherForcingDCMExecutor(TeacherForcingJointDCMExecutor):
    """Retain endpoint losses and enable matched camera metadata for CFG."""

    def _make_teacher_negative_captions(self, batch_size: int, data_batch: dict[str, Any]) -> list[str]:
        if not self.pipeline.config.teacher_forcing_dcm_teacher_negative_prompt_keep_metadata:
            return super()._make_teacher_negative_captions(batch_size, data_batch)
        return multiview_negative_captions(
            data_batch,
            batch_size,
            self.pipeline.config.teacher_forcing_dcm_teacher_negative_prompt,
            video_key=self.pipeline.input_video_key,
        )
