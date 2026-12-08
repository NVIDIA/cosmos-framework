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

"""Resolve staged VLM training checkpoints without changing converter downloads."""

from pathlib import Path

from cosmos_framework.checkpoint.formats.huggingface import maybe_download_hf_model_from_s3


def resolve_hf_model_path(
    model_name_or_path: str,
    credentials: str,
    bucket: str,
    *,
    include_model_weights: bool,
    require_s3_exists: bool = False,
) -> str:
    """Use a staged local directory or retain the normal remote download contract."""
    local_path = Path(model_name_or_path).expanduser()
    if local_path.is_dir():
        return str(local_path.resolve())
    return maybe_download_hf_model_from_s3(
        model_name_or_path,
        credentials,
        bucket,
        include_model_weights=include_model_weights,
        require_s3_exists=require_s3_exists,
    )
