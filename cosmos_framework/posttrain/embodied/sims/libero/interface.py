# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lightweight raw camera, state and action interface shared with policy bindings."""

from cosmos_framework.posttrain.embodied.embodiment import EmbodimentMap, register_embodiment

LIBERO_SIM = register_embodiment(
    EmbodimentMap(
        name="libero_sim",
        cameras={"image": "image", "wrist_image": "wrist_image"},
        proprio_key="state",
        action_dim=7,
        state_dim=8,
    )
)
