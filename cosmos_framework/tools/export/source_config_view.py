# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Attribute view of an exported ``model.config`` block with the configuration class's defaults for absent fields.

Legacy read the source architecture's configuration off the instantiated model: ``Cosmos3OmniModel.__init__``
(packages/cosmos3/cosmos3/model.py:579-600, main 1e411d46cb9) structured the document into ``OmniMoTModelConfig``
(projects/cosmos3/cosmos3/configs/base/defaults/model_config.py:218 -- ``lidar_state_ch`` :247 ``None``, ``max_action_dim``
:460 ``32``; ``DiffusionExpertConfig`` :44 -- ``unified_3d_mrope_reset_spatial_ids`` :95 ``True``,
``unified_3d_mrope_temporal_modality_margin`` :97 ``0``), and the converter reads those attributes directly
(``_convert_model_to_diffusers.py`` :1465, :1492-1495): a field the document leaves out is the class default. The route
derives the architecture from the document without instantiating anything (``source_model.source_architecture``); this view
reads the document's explicit values and, for an absent field, the default of the shadow's class (``MoTPipelineConfig`` /
``DiffusionExpertConfig``, the relocated legacy classes), nested attrs-typed blocks viewed the same way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import attrs


class LegacyDefaultsView:
    """``block`` read by attribute; an absent field is ``config_class``'s default; nested attrs fields are viewed alike."""

    __slots__ = ("_block", "_class", "_fields")

    def __init__(self, block: Mapping[str, Any], config_class: type) -> None:
        if not attrs.has(config_class):
            raise TypeError(f"{config_class!r} is not an attrs configuration class.")
        object.__setattr__(self, "_block", block)
        object.__setattr__(self, "_class", config_class)
        object.__setattr__(self, "_fields", attrs.fields_dict(config_class))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        field = self._fields.get(name)
        if name in self._block:
            value = self._block[name]
            nested = _nested_class(field)
            return LegacyDefaultsView(value, nested) if nested is not None and isinstance(value, Mapping) else value
        if field is None:
            raise AttributeError(f"{name!r} is neither in the document block nor a field of {self._class.__name__}.")
        if field.default is attrs.NOTHING:
            raise AttributeError(
                f"{name!r} is absent from the document block and {self._class.__name__} has no default for it."
            )
        return field.default.factory() if isinstance(field.default, attrs.Factory) else field.default

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("The source configuration view is read-only.")

    def __repr__(self) -> str:
        return f"LegacyDefaultsView({self._class.__name__}, {sorted(self._block)})"


def _nested_class(field: attrs.Attribute | None) -> type | None:
    """The attrs class a field's default constructs (``attrs.field(factory=Cls)``), when there is one."""
    if field is None or field.default is attrs.NOTHING:
        return None
    candidate = field.default.factory if isinstance(field.default, attrs.Factory) else type(field.default)
    return candidate if isinstance(candidate, type) and attrs.has(candidate) else None
