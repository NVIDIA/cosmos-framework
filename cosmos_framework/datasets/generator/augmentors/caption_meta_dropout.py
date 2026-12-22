# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Random removal of the trailing "Meta:" paragraph from natural-language captions.

The duration/FPS and resolution sentences that ``DurationFPSTextTimeStamps`` and ``ResolutionTextInfo`` append form one
final "\\n\\nMeta: " paragraph. Dropping it from some samples trains the model on prompts written without it. Only the
caption text changes; ``conditioning_fps`` and ``conditioning_duration`` still describe the clip.
"""

import random

from cosmos_framework.data.augmentors.augmentor import Augmentor

CAPTION_META_SEPARATOR = "\n\nMeta: "
# Unseeded, unlike the per-sample seeded augmentation RNG, so a sample drawn again can take the other choice.
_RNG = random.SystemRandom()


def drop_meta_paragraph(caption: str) -> str:
    """``caption`` without its last "Meta:" paragraph, or unchanged when it has none."""
    index = caption.rfind(CAPTION_META_SEPARATOR)
    return caption if index < 0 else caption[:index]


class CaptionMetaDropout(Augmentor):
    """Drops the trailing "Meta:" paragraph of the caption with probability ``prob``.

    Runs after the "Meta:" paragraph is complete and before tokenization.

    Args:
        input_keys: Unused; the caption is read from ``args["caption_key"]``.
        output_keys: Unused.
        args: Dictionary with:
            - caption_key: Caption field to edit (default: "ai_caption").
            - prob: Probability of dropping the paragraph (default: 0.1).
    """

    def __init__(self, input_keys: list, output_keys: list | None = None, args: dict | None = None) -> None:
        super().__init__(input_keys, output_keys, args)
        args = dict(args or {})
        self.caption_key: str = args.get("caption_key", "ai_caption")
        self.prob: float = float(args.get("prob", 0.1))
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {self.prob}.")

    def __call__(self, data_dict: dict) -> dict:
        caption = data_dict.get(self.caption_key)
        if isinstance(caption, str) and caption and _RNG.random() < self.prob:
            data_dict[self.caption_key] = drop_meta_paragraph(caption)
        return data_dict
