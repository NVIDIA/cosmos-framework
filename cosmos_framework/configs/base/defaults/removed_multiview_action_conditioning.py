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

"""Saved-config handling for the removed separate-camera multiview action conditioning layout.

The layout -- one RGB item per camera beside replicated full-rate actions, opted into through
``model.config.multiview_action_conditioning`` and, for its causal students, selected by
``teacher_forcing_kv_implementation="multiview_threeway_kv"`` -- served only the bimanual multiview
sim recipes and was removed with them. Configurations saved or published before the removal still
carry the key: every other model writes it as ``null``, and those documents keep loading with the
key dropped. A document that sets the layout cannot be served by any remaining code path, so it is
refused with a message naming the removal rather than a generic unknown-field or Literal error.

Dependency-free so that the saved-document and published-snapshot loaders can call it without
importing the training schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The removed ``model.config`` field that opted a recipe into the separate-camera layout.
REMOVED_MULTIVIEW_ACTION_CONDITIONING_FIELD = "multiview_action_conditioning"
#: The removed teacher-forcing K/V implementation of that layout's causal students.
REMOVED_MULTIVIEW_THREEWAY_KV_IMPLEMENTATION = "multiview_threeway_kv"


def drop_removed_multiview_action_conditioning(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of a saved ``model.config`` mapping without the removed layout's settings.

    A ``multiview_action_conditioning`` key whose value is ``None`` is dropped: it is how every
    model other than the removed bimanual multiview recipes saved the field. The input is left
    unchanged.

    Raises:
        ValueError: when the mapping sets ``multiview_action_conditioning`` or selects
            ``teacher_forcing_kv_implementation="multiview_threeway_kv"``; both describe the removed
            layout, whose checkpoints no longer load.
    """
    upgraded = dict(settings)
    if upgraded.get(REMOVED_MULTIVIEW_ACTION_CONDITIONING_FIELD) is not None:
        raise ValueError(
            f"model.config.{REMOVED_MULTIVIEW_ACTION_CONDITIONING_FIELD} is set, but the separate-camera multiview "
            "action conditioning layout (the bimanual multiview sim recipes) was removed; configurations and "
            "checkpoints that use it can no longer be loaded."
        )
    upgraded.pop(REMOVED_MULTIVIEW_ACTION_CONDITIONING_FIELD, None)
    if upgraded.get("teacher_forcing_kv_implementation") == REMOVED_MULTIVIEW_THREEWAY_KV_IMPLEMENTATION:
        raise ValueError(
            f"teacher_forcing_kv_implementation={REMOVED_MULTIVIEW_THREEWAY_KV_IMPLEMENTATION!r} was removed with the "
            "separate-camera multiview action conditioning layout (the bimanual multiview sim recipes); configurations "
            "and checkpoints that use it can no longer be loaded."
        )
    return upgraded


def drop_removed_model_multiview_action_conditioning(model: Mapping[str, Any]) -> dict[str, Any]:
    """Apply :func:`drop_removed_multiview_action_conditioning` to a saved ``model`` mapping's ``config``.

    The counterpart of ``upgrade_saved_model_multiview_attention`` for the same plain-data documents.
    A mapping without a ``config`` mapping comes back as an unchanged shallow copy.
    """
    upgraded = dict(model)
    config = upgraded.get("config")
    if isinstance(config, Mapping):
        upgraded["config"] = drop_removed_multiview_action_conditioning(config)
    return upgraded
