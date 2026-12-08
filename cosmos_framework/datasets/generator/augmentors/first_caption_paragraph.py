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

"""Keep the opening temporal paragraph for a short clip at the caption chunk's start."""

from typing import Any

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.datasets.generator.multiview.caption_format import first_caption_paragraph
from cosmos_framework.runtime.logging import log


class FirstCaptionParagraph(Augmentor):
    """Retain the first timestamped paragraph of a plain-text Tier-1 caption.

    Timestamp boundaries also handle consecutive paragraphs separated by only
    one newline. Untimestamped captions keep their first blank-line paragraph.
    Run before duration/resolution metadata is appended and before CFG dropout.
    """

    def __init__(self) -> None:
        super().__init__(input_keys=["ai_caption"], output_keys=["ai_caption"])

    def __call__(self, data: dict[str, Any]) -> dict[str, Any] | None:
        caption = data["ai_caption"]
        if not isinstance(caption, str):
            log.warning(
                f"FirstCaptionParagraph: dropping non-text caption ({type(caption).__name__}); "
                f"sample_key={data.get('__key__')}, url={data.get('__url__')}",
                rank0_only=False,
            )
            return None
        data["ai_caption"] = first_caption_paragraph(caption)
        return data
