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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

import numpy as np
import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class TestImageNetAccuracy:
    """Test ImageNet zero-shot accuracy computation."""

    def test_resolve_imagenet_label_indices_accepts_exact_casefolded_and_numeric_labels(self) -> None:
        """ImageNet labels should resolve deterministically without changing their class identity."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
            resolve_imagenet_label_indices,
        )

        assert resolve_imagenet_label_indices(["tench", "GOLDFISH", 2, np.int64(3)]) == [0, 1, 2, 3]

    def test_imagenet_prompt_labels_are_unique_and_preserve_colliding_synsets(self) -> None:
        """Text labels must not collapse distinct ImageNet-1K target indices."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
            imagenet_classes,
            resolve_imagenet_label_indices,
        )

        assert len(imagenet_classes) == len(set(imagenet_classes)) == 1_000
        assert resolve_imagenet_label_indices(["missile", "projectile", "sunglass", "sunglasses"]) == [
            657,
            744,
            836,
            837,
        ]

    @pytest.mark.parametrize("label", ["not-an-imagenet-class", -1, 1000, True, 1.5, None])
    def test_resolve_imagenet_label_indices_rejects_invalid_labels(self, label: object) -> None:
        """Unknown labels must not silently count as the first ImageNet class."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
            resolve_imagenet_label_indices,
        )

        with pytest.raises(ValueError):
            resolve_imagenet_label_indices([label])


class TestImageNetUtils:
    """Tests for ImageNet utilities."""

    def test_imagenet_classes_count(self):
        """ImageNet should have 1000 classes."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import imagenet_classes

        assert len(imagenet_classes) == 1000

    def test_imagenet_templates_not_empty(self):
        """Templates list should not be empty."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import imagenet_templates

        assert len(imagenet_templates) > 0

    def test_template_formatting(self):
        """Templates should be formattable with class names."""
        from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
            imagenet_classes,
            imagenet_templates,
        )

        # Test formatting first template with first class
        result = imagenet_templates[0].format(imagenet_classes[0])
        assert imagenet_classes[0] in result
