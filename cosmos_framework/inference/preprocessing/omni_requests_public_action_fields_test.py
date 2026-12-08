# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""The public action request spellings ``action_chunk_size`` / ``image_size`` (``inputs/omni/action_*.json`` on
NVIDIA/cosmos-framework main, ``docs/inference.md`` "Action") keep working on the framework request schema, which
names them ``num_frames`` / ``resolution`` and otherwise forbids unknown fields."""

import pydantic
import pytest

from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

PUBLIC_FORWARD_DYNAMICS_REQUEST = {
    "action_chunk_size": 16,
    "domain_name": "bridge_orig_lerobot",
    "guidance": 0.0,
    "image_size": 480,
    "model_mode": "forward_dynamics",
    "view_point": "ego_view",
}


def test_public_action_spellings_map_onto_the_canonical_fields() -> None:
    overrides = OmniSampleOverrides.model_validate(PUBLIC_FORWARD_DYNAMICS_REQUEST)
    assert overrides.num_frames == 17  # the loader reads action_chunk_size + 1 observation frames
    assert overrides.resolution == "480"
    # The public spellings stay on the request (and therefore in sample_args.json), as on public main.
    assert overrides.action_chunk_size == 16 and overrides.image_size == 480


@pytest.mark.parametrize("field", ["action_chunk_size", "image_size"])
def test_public_action_spellings_require_the_canonical_meaning(field: str) -> None:
    request = {**PUBLIC_FORWARD_DYNAMICS_REQUEST, "num_frames": 17, "resolution": "480"}
    OmniSampleOverrides.model_validate(request)  # consistent duplicates are fine
    conflicting = {**request, "num_frames": 33} if field == "action_chunk_size" else {**request, "resolution": "256"}
    with pytest.raises(pydantic.ValidationError, match="conflicts with"):
        OmniSampleOverrides.model_validate(conflicting)


def test_public_action_spellings_accept_null_and_reject_garbage() -> None:
    overrides = OmniSampleOverrides.model_validate({"action_chunk_size": None, "image_size": None})
    assert overrides.num_frames is None and overrides.resolution is None
    with pytest.raises(pydantic.ValidationError):
        OmniSampleOverrides.model_validate({"action_chunk_size": 0})


def test_public_action_spellings_are_cli_flags() -> None:
    """``docs/inference_bimanual.md`` passes ``--image-size=480`` on the command line."""
    fields = OmniSampleOverrides.model_fields
    assert "action_chunk_size" in fields and "image_size" in fields


def test_canonical_requests_are_untouched_and_unknown_fields_still_refused() -> None:
    overrides = OmniSampleOverrides.model_validate({"num_frames": 61, "resolution": "480"})
    assert overrides.num_frames == 61 and overrides.resolution == "480"
    with pytest.raises(pydantic.ValidationError):
        OmniSampleOverrides.model_validate({"image_sizes": 480})
