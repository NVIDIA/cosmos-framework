# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""data.datasets — concrete dataset implementations (storage/decode/snap/shuffle/
pack). The data layer: pipeline-agnostic sample producers, consumed by
the `roles/env/` source nodes. No `Trajectory`/role/placement semantics here."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cosmos_framework.posttrain.data.datasets.dpo_preference import DPOPreferenceDataset
    from cosmos_framework.posttrain.data.datasets.nft_prompt import NFTPromptImageDataLoader

__all__ = ["DPOPreferenceDataset", "NFTPromptImageDataLoader"]


def __getattr__(name: str) -> type:
    # Offline SFT row validation must not load the training datasets or Torch.
    if name == "DPOPreferenceDataset":
        from cosmos_framework.posttrain.data.datasets.dpo_preference import DPOPreferenceDataset

        return DPOPreferenceDataset
    if name == "NFTPromptImageDataLoader":
        from cosmos_framework.posttrain.data.datasets.nft_prompt import NFTPromptImageDataLoader

        return NFTPromptImageDataLoader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
