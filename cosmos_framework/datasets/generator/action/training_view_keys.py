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
