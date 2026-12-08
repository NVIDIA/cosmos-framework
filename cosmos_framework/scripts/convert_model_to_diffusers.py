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

"""Public entry point kept at its documented name: forwards to tools.export.convert_model_to_diffusers.

The public repository documents python -m cosmos_framework.scripts.convert_model_to_diffusers; the implementation lives in
cosmos_framework.tools.export.
"""

from cosmos_framework.tools.export.convert_model_to_diffusers import (
    _copy_bundled_lidar_vae,
    _refuse_existing_weights,
    _write_bimanual_transformer_metadata,
    main,
)
from cosmos_framework.tools.export.multiview_export import carry_exported_caption_metadata
from cosmos_framework.tools.export.public_model_config import (
    build_public_export_model_config as _build_public_export_model_config,
)

__all__ = [
    "_build_public_export_model_config",
    "_carry_export_metadata",
    "_copy_bundled_lidar_vae",
    "_refuse_existing_weights",
    "_write_bimanual_transformer_metadata",
    "main",
]


def _carry_export_metadata(source_config: dict, config_dict: dict) -> None:
    carry_exported_caption_metadata(config_dict, source_config)


if __name__ == "__main__":
    main()
