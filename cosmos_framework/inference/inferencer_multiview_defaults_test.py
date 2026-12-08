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

"""D21 (RF-032-MV MV2a): ``_validate_request`` merges the ``multiview`` defaults file for a multiview request, as the
request layer's ``build_sample`` does (``omni_requests.py:2255-2256``, legacy ``args.py:2330-2331``), while ``multiview``
itself stays refused at the field gate until MV2b admits it."""

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.inference import inferencer
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


# RF-032-MV MV2a (D21) pinned the defaults-key merge while the field gate still refused `multiview`; since MV2b admits it,
# the node pins the same merge with the admitted gate (multiview_plan.md §7.2, RF-032-MV-VTC-042): `multiview` and `wsm`
# pass through MV2b's allowlist, not the generic one.
def test_validate_request_merges_the_multiview_defaults_now_that_the_field_gate_admits_multiview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = tmp_path / "c0.mp4"
    control.write_bytes(b"")
    request = OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "mv",
        model_mode="text2video",
        prompt="A road.",
        wsm={},
        multiview={"views": [{"camera_key": "camera_front_wide_120fov", "control_path": str(control)}]},
    )
    assert "multiview" not in inferencer._SUPPORTED_FIELDS and "wsm" not in inferencer._SUPPORTED_FIELDS
    inferencer._validate_supported(
        request
    )  # admitted: MV2b's multiview allowlist carries `multiview` and T1's hint set

    seen: list[OmniSampleOverrides] = []
    resolved: list[bool] = []

    def spy(overrides: OmniSampleOverrides, *, defaults_resolved: bool = True, **_: Any) -> None:
        seen.append(overrides)
        resolved.append(defaults_resolved)

    monkeypatch.setattr(inferencer, "_validate_supported", spy)
    settings = OmegaConf.create({"vlm_config": {"model_name": "Qwen/Qwen3-VL-8B-Instruct"}})
    inferencer._validate_request(request, settings)
    assert len(seen) == 2 and seen[0] is request
    # the raw request may still lack hints that defaults_file supplies; only the merged one gets the cross-field checks
    assert resolved == [False, True]
    effective = seen[1]
    # defaults/multiview/sample_args.json, not text2video's (fps 24, 189 frames, no resolution)
    assert (
        effective.fps,
        effective.num_frames,
        effective.guidance,
        effective.num_steps,
        effective.shift,
        effective.resolution,
    ) == (10, 93, 6.0, 35, 10.0, "720")
    assert effective.multiview is not None and effective.multiview.views[0].camera_key == "camera_front_wide_120fov"
