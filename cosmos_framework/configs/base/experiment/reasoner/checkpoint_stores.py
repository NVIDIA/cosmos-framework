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

from cosmos_framework.configs.core import config

# Permanent store for initial HF model weights on AWS (different bucket from training checkpoints).
# Used by train.py to download pretrained weights; NOT used by the checkpointer for auto-resume.
aws_load_from_object_store_permanent = config.ObjectStoreConfig(
    enabled=True,
    credentials="credentials/s3_checkpoint.secret",
    bucket="nv-cosmos-vlm",
)

# Permanent store for initial HF model weights on GCP (different bucket from training checkpoints).
# Used by train.py to download pretrained weights; NOT used by the checkpointer for auto-resume.
gcp_load_from_object_store_permanent = config.ObjectStoreConfig(
    enabled=True,
    credentials="credentials/gcp_checkpoint.secret",
    bucket="bucket",
)
