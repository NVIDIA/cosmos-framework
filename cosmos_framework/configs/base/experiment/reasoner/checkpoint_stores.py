# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
