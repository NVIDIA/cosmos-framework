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

"""Interactive-only FlexAttention configuration."""

import copy
from collections.abc import Mapping
from typing import Any

import attrs
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.multiview_attention import (
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
    upgrade_saved_multiview_attention,
)

#: The maskless cross-view band settings main 4eb6d6044f6 removed from ``MultiviewAttentionConfig`` (the schema's
#: ``_SAVED_CROSS_VIEW_BAND_SETTINGS``); inert in a saved ``flex_attention`` block, which the original never reads at inference.
_INERT_SAVED_BAND_SETTINGS: frozenset[str] = frozenset(
    {"maskless_cross_view_band_keys", "maskless_cross_view_band_radius", "maskless_cross_view_include_frame_zero"}
)


@attrs.define(slots=False)
class CausalFlexAttentionMaskConfig(MultiviewAttentionMaskConfig):
    """Keep interactive Flex mask defaults separate from replay policy."""


@attrs.define(slots=False)
class CausalFlexAttentionConfig(MultiviewAttentionConfig):
    """Interactive FlexAttention config; replay connectivity is backend-neutral."""

    mask: CausalFlexAttentionMaskConfig = CausalFlexAttentionMaskConfig()


def upgrade_saved_flex_attention(block: Mapping[str, Any]) -> dict[str, Any]:
    """Return a saved ``flex_attention`` block as plain data at the current multiview-attention schema.

    The inert band settings are dropped whatever their values, then the block takes
    ``upgrade_saved_multiview_attention``, the translation every saved ``multiview_attention`` block takes.
    """
    saved = OmegaConf.create({key: value for key, value in block.items() if key not in _INERT_SAVED_BAND_SETTINGS})
    upgrade_saved_multiview_attention(saved)
    values = OmegaConf.to_container(saved, resolve=True)
    assert isinstance(values, dict)
    return values


def upgrade_saved_model_flex_attention(model: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a saved ``model`` mapping with a causal ``config.flex_attention`` at the current schema.

    The counterpart of ``upgrade_saved_model_multiview_attention`` for the block only a causal document carries:
    its mask repeats the multiview mask schema, removed nodes included.
    A mapping without a ``flex_attention`` block comes back as an unchanged copy.
    """
    upgraded = copy.deepcopy(dict(model))
    config = upgraded.get("config")
    if isinstance(config, dict) and isinstance(config.get("flex_attention"), dict):
        config["flex_attention"] = upgrade_saved_flex_attention(config["flex_attention"])
    return upgraded
