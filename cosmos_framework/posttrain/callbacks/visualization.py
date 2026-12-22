# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Control-plane visualization observer for native NFT training."""

from __future__ import annotations

from typing import Any

from cosmos_framework.posttrain.utils.log import logger


class ImageVisualizationCallback:
    """Stage decoded rollout previews on reporters that support media."""

    def __init__(self, reporters: list[Any], failed_reporters: set[int]) -> None:
        self.reporters = reporters
        self.failed_reporters = failed_reporters

    def on_train_step(self, previews: tuple[Any, ...], step: int) -> None:
        if not previews:
            return
        for reporter in self.reporters:
            if id(reporter) in self.failed_reporters:
                continue
            stage = getattr(reporter, "stage_image_previews", None)
            if not callable(stage):
                continue
            try:
                stage(previews, step)
            except Exception as error:  # noqa: BLE001 -- visualization is a best-effort observer
                self.failed_reporters.add(id(reporter))
                logger.warning(
                    "visualization callback failed for %s at step %d (%s); disabling that reporter",
                    type(reporter).__name__,
                    step,
                    error,
                )


__all__ = ["ImageVisualizationCallback"]
