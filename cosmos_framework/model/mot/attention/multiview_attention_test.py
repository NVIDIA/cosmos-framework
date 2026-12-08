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

"""Which multiview attention a config and a host resolve to between them.

The decision is a config-level one taken once per run, so these are CPU tests: the only thing
the device is consulted for is whether FA4 is usable, and a CPU device stands in for any host
where it is not. What each backend then computes is covered by ``flex_attention_test`` for the
mask and ``attention_test`` for the folds.
"""

import pytest
import torch

from cosmos_framework.configs.base.defaults.multiview_attention import (
    RADAR_VISIBLE_CAMERAS,
    AttentionScope,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    TemporalWindow,
)
from cosmos_framework.configs.base.defaults.multiview_attention_test import _config
from cosmos_framework.data.sequence_packing.common.sequence import ModalityData, PackedSequence
from cosmos_framework.model.attention.flex.torch_backend import FlexBackend, triton_backend_block_size
from cosmos_framework.model.mot.attention import multiview_attention as multiview_module
from cosmos_framework.model.mot.attention.multiview_attention import (
    resolve_multiview_backend,
    validate_multiview_pack,
)
from cosmos_framework.model.mot.attention.multiview_maskless_attention import (
    MASKLESS_ATTENTION_SCOPES,
    maskless_unavailable_reason,
)

pytestmark = pytest.mark.CPU


@pytest.mark.L0
@pytest.mark.parametrize("sensor", ["vision", "lidar", "radar"])
@pytest.mark.parametrize("counts", [[-1, 1], [3, 1], [], [2], [1, 0]])
def test_multiview_pack_rejects_invalid_sensor_item_counts(sensor: str, counts: list[int]) -> None:
    pack = PackedSequence(sample_lens=[1, 1])
    setattr(pack, sensor, ModalityData(token_shapes=[(1, 1, 1)] * 2))
    field = f"num_{sensor}_items_per_sample"
    setattr(pack, field, counts)

    with pytest.raises(ValueError, match=field):
        validate_multiview_pack(pack)


@pytest.mark.L0
def test_multiview_pack_accepts_mixed_missing_target_and_transfer_streams() -> None:
    pack = PackedSequence(
        sample_lens=[1, 1, 1],
        vision=ModalityData(token_shapes=[(1, 1, 1)] * 3),
        lidar=ModalityData(token_shapes=[(1, 1, 1)] * 3),
        radar=ModalityData(token_shapes=[(1, 1, 1)] * 3),
        num_vision_items_per_sample=[2, 1, 0],
        num_lidar_items_per_sample=[0, 2, 1],
        num_radar_items_per_sample=[1, 0, 2],
    )

    validate_multiview_pack(pack)


@pytest.mark.L0
@pytest.mark.parametrize("counts", [None, [1]])
def test_multiview_pack_accepts_default_counts_and_explicit_absent_streams(counts: list[int] | None) -> None:
    pack = PackedSequence(
        sample_lens=[1],
        vision=ModalityData(token_shapes=[(1, 1, 1)]),
        num_vision_items_per_sample=counts,
        num_lidar_items_per_sample=[0],
        num_radar_items_per_sample=[0],
    )

    validate_multiview_pack(pack)


@pytest.mark.L0
@pytest.mark.parametrize("sensor", ["vision", "lidar", "radar"])
def test_multiview_pack_rejects_counts_for_an_absent_stream(sensor: str) -> None:
    pack = PackedSequence(sample_lens=[1])
    other_sensor = "lidar" if sensor == "vision" else "vision"
    setattr(pack, other_sensor, ModalityData(token_shapes=[(1, 1, 1)]))
    field = f"num_{sensor}_items_per_sample"
    setattr(pack, field, [1])

    with pytest.raises(ValueError, match=field):
        validate_multiview_pack(pack)


@pytest.mark.L0
def test_multiview_pack_rejects_a_sample_without_sensor_items() -> None:
    pack = PackedSequence(
        sample_lens=[1, 1],
        vision=ModalityData(token_shapes=[(1, 1, 1)]),
        num_vision_items_per_sample=[1, 0],
    )

    with pytest.raises(ValueError, match="sensor"):
        validate_multiview_pack(pack)


@pytest.mark.L0
@pytest.mark.parametrize("view_counts", [[], [1, 1]])
def test_multiview_pack_rejects_misaligned_vision_view_counts(view_counts: list[int]) -> None:
    pack = PackedSequence(
        sample_lens=[1],
        vision=ModalityData(token_shapes=[(1, 1, 1)]),
        num_views_per_vision_item=view_counts,
    )

    with pytest.raises(ValueError, match="num_views_per_vision_item"):
        validate_multiview_pack(pack)


@pytest.mark.L0
@pytest.mark.parametrize("scope", MASKLESS_ATTENTION_SCOPES)
@pytest.mark.parametrize("window", [None, (-0.4, 0.0)])
def test_resolve_multiview_backend_auto_prefers_maskless(
    monkeypatch: pytest.MonkeyPatch, scope: AttentionScope, window: TemporalWindow | None
) -> None:
    """A supported config uses exact maskless attention even when FA4 is available."""
    monkeypatch.setattr(multiview_module, "flash_backend_unavailable_reason", lambda device: None)
    backend, geometry = resolve_multiview_backend(
        torch.device("cpu"),
        "auto",
        config=_config(scope, cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=window)),
    )

    assert backend == "maskless"
    assert geometry is None


@pytest.mark.L0
@pytest.mark.parametrize("flash_available", [True, False])
def test_resolve_multiview_backend_auto_falls_back_to_flex(
    monkeypatch: pytest.MonkeyPatch, flash_available: bool
) -> None:
    """Unsupported scopes prefer FA4, then Triton."""
    monkeypatch.setattr(
        multiview_module, "flash_backend_unavailable_reason", lambda device: None if flash_available else "no FA4"
    )
    resolved_preferences: list[str] = []
    geometry = multiview_module.resolve_flex_backend(torch.device("cpu"), "flex_triton")

    def resolve_geometry(device: torch.device, preference: str) -> FlexBackend:
        resolved_preferences.append(preference)
        return geometry

    monkeypatch.setattr(multiview_module, "resolve_flex_backend", resolve_geometry)
    backend, actual_geometry = resolve_multiview_backend(torch.device("cpu"), "auto", config=_config("all_views"))
    expected = "flex_flash" if flash_available else "flex_triton"
    assert backend == expected
    assert resolved_preferences == [expected]
    assert actual_geometry is geometry


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("window", [(0.0, 0.0), (-0.1, 0.0), (-0.4, 0.0), (-1.0, 0.0), (-0.4, 0.4), (-0.4, 0.2)])
def test_maskless_accepts_temporal_window(window: TemporalWindow) -> None:
    """Pinning maskless preserves the requested temporal window without a fallback."""
    config = _config("decomposed", cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=window))
    assert maskless_unavailable_reason(config) is None
    backend, geometry = resolve_multiview_backend(torch.device("cpu"), "maskless", config=config)
    assert backend == "maskless"
    assert geometry is None


@pytest.mark.L0
def test_resolve_multiview_backend_demanding_flash_reports_why_it_is_unavailable() -> None:
    """Availability of FA4 is the host's answer, and pinning it wants the reason."""
    with pytest.raises(ValueError, match="FlashAttention-4 backend, but .*CUDA device"):
        resolve_multiview_backend(torch.device("cpu"), "flex_flash", config=_config("all_views"))


@pytest.mark.L0
def test_resolve_multiview_backend_pins_a_mask_even_where_maskless_is_available() -> None:
    """An explicit flex backend remains honored when maskless supports the same config."""
    backend, geometry = resolve_multiview_backend(torch.device("cpu"), "flex_triton", config=_config("decomposed"))

    assert backend == "flex_triton"
    # A mask does need its geometry: the block it is built at, and the padding that block wants.
    assert geometry is not None
    assert geometry.block_size == triton_backend_block_size()


@pytest.mark.L0
def test_resolve_multiview_backend_rejects_an_unknown_preference() -> None:
    with pytest.raises(ValueError, match="Unknown multiview attention backend 'MASKLESS'"):
        resolve_multiview_backend(torch.device("cpu"), "MASKLESS", config=_config("decomposed"))


@pytest.mark.L0
@pytest.mark.parametrize("scope", MASKLESS_ATTENTION_SCOPES)
def test_maskless_is_available_for_the_scopes_the_folds_express(scope: AttentionScope) -> None:
    """Both are a partition of the GEN stream, which is what an unmasked pass needs."""
    assert maskless_unavailable_reason(_config(scope)) is None


@pytest.mark.L0
def test_maskless_is_unavailable_for_all_views() -> None:
    """The default scope, and the one a "maskless" config is most likely to land on by accident.

    Without this the folds would run and quietly ignore the scope, training the decomposed
    pattern under a config that asked for the full square -- the silent substitution every other
    condition here refuses.
    """
    reason = maskless_unavailable_reason(_config("all_views"))

    assert reason is not None
    assert "all_views" in reason


@pytest.mark.L0
def test_auto_takes_a_mask_for_a_scope_the_folds_do_not_express() -> None:
    """The all_views scope uses a Flex mask because maskless cannot express it."""
    backend, _ = resolve_multiview_backend(torch.device("cpu"), "auto", config=_config("all_views"))

    assert backend == "flex_triton"


@pytest.mark.L0
def test_demanding_maskless_under_all_views_reports_the_scope_as_the_reason() -> None:
    with pytest.raises(ValueError, match="all_views"):
        resolve_multiview_backend(torch.device("cpu"), "maskless", config=_config("all_views"))


@pytest.mark.L0
@pytest.mark.parametrize("scope", MASKLESS_ATTENTION_SCOPES)
def test_maskless_serves_a_control_stream(scope: AttentionScope) -> None:
    """A control stream does not rule the folds out, at either scope.

    A control item shares its target's view group, and a control query reaches that whole group
    as a sensor query does, so one varlen segment over the group is an unmasked pass for both.
    See ``build_multiview_maskless_plan``.
    """
    config = _config(scope)

    assert maskless_unavailable_reason(config) is None


@pytest.mark.L0
def test_auto_keeps_a_mask_for_the_default_config() -> None:
    """The default config -- all_views -- requires a Flex mask, its scope being what keeps it one."""
    backend, _ = resolve_multiview_backend(
        torch.device("cpu"),
        "auto",
        config=MultiviewAttentionConfig(),
    )

    assert backend == "flex_triton"


@pytest.mark.L0
def test_demanding_maskless_under_decomposed_is_served() -> None:
    """Pinning "maskless" under the decomposed scope is a config the folds express, not a refusal."""
    backend, geometry = resolve_multiview_backend(
        torch.device("cpu"),
        "maskless",
        config=_config("decomposed"),
    )

    assert backend == "maskless"
    # The folds build no mask, so they carry no block geometry.
    assert geometry is None


@pytest.mark.L0
def test_auto_serves_first_frame_temporal_window() -> None:
    config = _config(
        "decomposed",
        cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.4, 0.0), attends_first_frame=True),
    )

    assert resolve_multiview_backend(torch.device("cpu"), "auto", config=config) == ("maskless", None)


@pytest.mark.L0
def test_radar_visible_cameras_rules_out_maskless_and_keeps_the_flex_backends() -> None:
    """The folds cannot carve one sensor's pairs out of some cameras, so only a mask serves the rule."""
    config = _config(
        "decomposed",
        cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.4, 0.0), attends_first_frame=True),
        radar_visible_cameras=RADAR_VISIBLE_CAMERAS,
    )

    assert "radar_visible_cameras" in str(maskless_unavailable_reason(config))
    with pytest.raises(ValueError, match="radar_visible_cameras"):
        resolve_multiview_backend(torch.device("cpu"), "maskless", config=config)
    # "auto" no longer takes the folds; without FA4 on this host it takes Triton.
    assert resolve_multiview_backend(torch.device("cpu"), "auto", config=config)[0] == "flex_triton"
    assert resolve_multiview_backend(torch.device("cpu"), "flex_triton", config=config)[0] == "flex_triton"
