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

"""Framework-native Cosmos3-Edge VLM (renewed ``nvidia/Cosmos3-Edge``, no remote code).

Importing this package registers ``model_type="cosmos3_edge"`` with the transformers
Auto classes, so ``AutoConfig.from_pretrained``/``AutoModelForImageTextToText`` resolve
the renewed HF snapshot without ``trust_remote_code`` (HFModel imports this package).
"""

from transformers import AutoConfig, AutoModelForImageTextToText

from cosmos_framework.model.reasoner.edge.configuration_cosmos3_edge import (
    Cosmos3EdgeConfig,
    Cosmos3EdgeProjectorConfig,
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVisionConfig,
)
from cosmos_framework.model.reasoner.edge.modeling_cosmos3_edge import (
    Cosmos3EdgeForConditionalGeneration,
    Cosmos3EdgeModel,
    Cosmos3EdgePreTrainedModel,
    Cosmos3EdgeTextModel,
)

AutoConfig.register("cosmos3_edge", Cosmos3EdgeConfig, exist_ok=True)
AutoModelForImageTextToText.register(Cosmos3EdgeConfig, Cosmos3EdgeForConditionalGeneration, exist_ok=True)

__all__ = [
    "Cosmos3EdgeConfig",
    "Cosmos3EdgeForConditionalGeneration",
    "Cosmos3EdgeModel",
    "Cosmos3EdgePreTrainedModel",
    "Cosmos3EdgeProjectorConfig",
    "Cosmos3EdgeTextConfig",
    "Cosmos3EdgeTextModel",
    "Cosmos3EdgeVisionConfig",
]
