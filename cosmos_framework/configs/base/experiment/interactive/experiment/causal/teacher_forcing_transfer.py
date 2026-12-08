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

"""Historical registry for the shared four-modality Transfer teacher-forcing recipes."""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.interactive.shared.teacher_forcing_model import (
    _MODEL_VIDEO as _MODEL_VIDEO,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _ACTIVATION_CHECKPOINTING_MODE as _ACTIVATION_CHECKPOINTING_MODE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CAUSAL_CONTROL_DROPOUT_RATE as _CAUSAL_CONTROL_DROPOUT_RATE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CAUSAL_CONTROL_VISIBILITY as _CAUSAL_CONTROL_VISIBILITY,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CHECKPOINT as _CHECKPOINT,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CHECKPOINT_SAVE_ITER as _CHECKPOINT_SAVE_ITER,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CONDITIONING_CONFIG as _CONDITIONING_CONFIG,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _CONTROL_INPUT_TYPE as _CONTROL_INPUT_TYPE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _DEFAULT_TEXT_DROPOUT_RATE as _DEFAULT_TEXT_DROPOUT_RATE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _DISABLED_WALL_CLOCK_CHECKPOINT_INTERVAL_MINUTES as _DISABLED_WALL_CLOCK_CHECKPOINT_INTERVAL_MINUTES,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _GLOBAL_CONTROL_DROPOUT_RATE as _GLOBAL_CONTROL_DROPOUT_RATE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _GLOBAL_CONTROL_VISIBILITY as _GLOBAL_CONTROL_VISIBILITY,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _LEGACY_MAX_NUM_TOKENS_AFTER_PACKING as _LEGACY_MAX_NUM_TOKENS_AFTER_PACKING,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _LEGACY_MIN_NUM_FRAMES as _LEGACY_MIN_NUM_FRAMES,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _LEGACY_TEACHER_FORCING_FRAMES_PER_CHUNK as _LEGACY_TEACHER_FORCING_FRAMES_PER_CHUNK,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _LEGACY_TRANSFER_JOB_GROUP as _LEGACY_TRANSFER_JOB_GROUP,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _LEGACY_TRANSFER_RESOLUTION_CONFIGS as _LEGACY_TRANSFER_RESOLUTION_CONFIGS,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _MAX_NUM_TOKENS_AFTER_PACKING as _MAX_NUM_TOKENS_AFTER_PACKING,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _MIN_NUM_FRAMES as _MIN_NUM_FRAMES,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _TEACHER_FORCING_FRAMES_PER_CHUNK as _TEACHER_FORCING_FRAMES_PER_CHUNK,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _TRANSFER_RESOLUTION_CONFIGS as _TRANSFER_RESOLUTION_CONFIGS,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _ZERO_TEXT_DROPOUT_RATE as _ZERO_TEXT_DROPOUT_RATE,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_recipes import (
    _make_experiment as _make_experiment,
)

# Historical internal experiments; the public stages compose on the shared transfer profiles.
