# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical camera field names shared by Action training and captioning.

Keep only storage-level camera identities here. Dataset loaders own selection
and composition; teacher captioning consumes the same keys without importing
the heavyweight loader classes or inferring semantics from provider names.
"""

BRIDGE_IMAGE_VIEW: str = "observation.images.image_0"
FRACTAL_IMAGE_VIEW: str = "observation.images.image"
HAND_POSE_MAIN_VIEW: str = "observation.images.main"
LIBERO_IMAGE_VIEW: str = "observation.images.image"
LIBERO_WRIST_VIEW: str = "observation.images.wrist_image"
AGIBOT_BETA_HEAD_VIEW: str = "observation.images.head"
