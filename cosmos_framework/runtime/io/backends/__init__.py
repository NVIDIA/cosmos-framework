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

from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.runtime.io.backends.base_backend import BaseStorageBackend
from cosmos_framework.runtime.io.backends.http_backend import HTTPBackend
from cosmos_framework.runtime.io.backends.local_backend import LocalBackend
from cosmos_framework.runtime.io.backends.registry_utils import (
    backends,
    prefix_to_backends,
    register_backend,
)

__all__ = [
    "BaseStorageBackend",
    "LocalBackend",
    "HTTPBackend",
    "register_backend",
    "backends",
    "prefix_to_backends",
]

if TRAINING:
    try:
        from cosmos_framework.runtime.io.backends.boto3_backend import Boto3Backend
    except ModuleNotFoundError as error:
        # Only a missing optional S3 client is tolerated; any other import failure surfaces here.
        if (error.name or "").split(".")[0] not in {"boto3", "botocore", "multistorageclient"}:
            raise
    else:
        __all__.append("Boto3Backend")
    try:
        from cosmos_framework.runtime.io.backends.msc_backend import MSCBackend
    except ModuleNotFoundError as error:
        # Only a missing optional S3 client is tolerated; any other import failure surfaces here.
        if (error.name or "").split(".")[0] not in {"boto3", "botocore", "multistorageclient"}:
            raise
    else:
        __all__.append("MSCBackend")
