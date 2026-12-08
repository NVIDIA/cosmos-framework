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

"""Saved configs keep loading with the removed layout's null key dropped; configs that use the layout are refused."""

from typing import Any

import pytest

from cosmos_framework.configs.base.defaults.removed_multiview_action_conditioning import (
    drop_removed_model_multiview_action_conditioning,
    drop_removed_multiview_action_conditioning,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_a_null_conditioning_key_is_dropped_and_the_input_is_left_unchanged() -> None:
    settings: dict[str, Any] = {"multiview_action_conditioning": None, "precision": "bfloat16"}
    assert drop_removed_multiview_action_conditioning(settings) == {"precision": "bfloat16"}
    assert settings == {"multiview_action_conditioning": None, "precision": "bfloat16"}
    # a config saved after the removal carries no key at all
    assert drop_removed_multiview_action_conditioning({"precision": "bfloat16"}) == {"precision": "bfloat16"}


@pytest.mark.parametrize("value", [{"view_code_start": 59, "view_codes": [[0.0, 0.0], [1.0, 0.0]]}, {}])
def test_a_set_conditioning_is_refused(value: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="multiview_action_conditioning is set.*was removed"):
        drop_removed_multiview_action_conditioning({"multiview_action_conditioning": value})


def test_the_removed_threeway_kv_implementation_is_refused() -> None:
    settings = {"multiview_action_conditioning": None, "teacher_forcing_kv_implementation": "multiview_threeway_kv"}
    with pytest.raises(ValueError, match="'multiview_threeway_kv' was removed"):
        drop_removed_multiview_action_conditioning(settings)
    kept = {"teacher_forcing_kv_implementation": "multiview_maskless_kv"}
    assert drop_removed_multiview_action_conditioning(kept) == kept


def test_the_model_mapping_form_applies_to_its_config() -> None:
    model = {"_target_": "Pipeline", "config": {"multiview_action_conditioning": None, "state_t": 3}}
    assert drop_removed_model_multiview_action_conditioning(model) == {"_target_": "Pipeline", "config": {"state_t": 3}}
    assert model["config"] == {"multiview_action_conditioning": None, "state_t": 3}
    assert drop_removed_model_multiview_action_conditioning({"_target_": "Pipeline"}) == {"_target_": "Pipeline"}
    with pytest.raises(ValueError, match="multiview_action_conditioning is set"):
        drop_removed_model_multiview_action_conditioning(
            {"config": {"multiview_action_conditioning": {"view_codes": []}}}
        )
