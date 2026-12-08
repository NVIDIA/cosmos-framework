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

"""High-level entry points for VFM sequence packing."""

from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import (
    PackedSequence,
    SequencePlan,
    build_sequence_plans_from_data_batch,
)
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence

__all__ = [
    "ModalityData",
    "PackedSequence",
    "SequencePlan",
    "build_sequence_plans_from_data_batch",
    "pack_input_sequence",
]
