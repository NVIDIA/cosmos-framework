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

"""Storage selection shared by internal distillation and strict checkpoint loading."""

from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader


def get_storage_reader(checkpoint_path: str, credential_path: str | None = None) -> FileSystemReader:
    if "s3://" in checkpoint_path and credential_path:
        storage_reader = S3StorageReader(credential_path=credential_path, path=checkpoint_path)
    else:
        storage_reader = FileSystemReader(checkpoint_path)
    return storage_reader
