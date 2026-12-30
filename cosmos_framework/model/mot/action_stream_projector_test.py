# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import math

import attrs
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from cosmos_framework.model.mot.action_stream_projector import (
    ActionStreamProjectorConfig,
    SharedSlotActionLinear,
    resolve_action_stream_projector_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

HIDDEN = 8
PADDED = 9
CAMERA, GRIPPER, ALIAS, UNKNOWN = 0, 1, 2, 7


def _pair() -> tuple[SharedSlotActionLinear, SharedSlotActionLinear]:
    torch.manual_seed(0)
    streams = ActionStreamProjectorConfig(type_id_aliases={ALIAS: "camera_pose"})
    return (
        SharedSlotActionLinear(streams, HIDDEN, PADDED, to_hidden=True),
        SharedSlotActionLinear(streams, HIDDEN, PADDED, to_hidden=False),
    )


def test_one_bias_free_weight_over_ten_slots_at_the_fan_in_init() -> None:
    encoder, decoder = _pair()
    assert {name: tuple(p.shape) for name, p in encoder.named_parameters()} == {"weight": (HIDDEN, 10)}
    assert {name: tuple(p.shape) for name, p in decoder.named_parameters()} == {"weight": (10, HIDDEN)}
    # Truncated at 3 x 1/sqrt(fan_in), whatever std the network passes; the decoder is not zeroed.
    for layer in (encoder, decoder):
        layer.initialize_action_parameters(std=123.0)
        bound = 3.0 / math.sqrt(layer.weight.shape[1])
        assert 0 < layer.weight.abs().max() <= bound


def test_each_row_writes_and_reads_its_own_types_slots() -> None:
    encoder, decoder = _pair()
    rows = torch.randn(4, PADDED)  # [4,9]
    rows[1, 1:] = 0  # a gripper row: its width in channel 0, zeros after it
    type_id = torch.tensor([CAMERA, GRIPPER, ALIAS, UNKNOWN])

    hidden = encoder(rows, type_id)  # [4,HIDDEN]
    weight = encoder.weight  # [HIDDEN,10]
    torch.testing.assert_close(hidden[0], weight[:, :9] @ rows[0])
    torch.testing.assert_close(hidden[1], weight[:, 9] * rows[1, 0])
    torch.testing.assert_close(hidden[2], weight[:, :9] @ rows[2])
    torch.testing.assert_close(hidden[3], torch.zeros(HIDDEN))

    states = torch.randn(4, HIDDEN)  # [4,HIDDEN]
    actions = decoder(states, type_id)  # [4,9]
    slots = F.linear(states, decoder.weight)  # [4,10]
    torch.testing.assert_close(actions[0], slots[0, :9])
    torch.testing.assert_close(actions[1], F.pad(slots[1, 9:], (0, 8)))
    torch.testing.assert_close(actions[2], slots[2, :9])
    torch.testing.assert_close(actions[3], torch.zeros(PADDED))


def test_one_id_for_all_rows_routes_every_row() -> None:
    encoder, decoder = _pair()
    rows = torch.randn(3, PADDED)  # [3,9]
    torch.testing.assert_close(
        encoder(rows, torch.tensor([GRIPPER])), encoder(rows, torch.full((3,), GRIPPER, dtype=torch.long))
    )
    states = torch.randn(3, HIDDEN)  # [3,HIDDEN]
    torch.testing.assert_close(
        decoder(states, torch.tensor([CAMERA])), decoder(states, torch.zeros(3, dtype=torch.long))
    )


@pytest.mark.parametrize(
    ("config", "padded", "match"),
    [
        (dict(stream_input_widths={}), PADDED, "at least one stream type"),
        (dict(), 8, "narrower than the widest stream"),
        (dict(type_id_aliases={1: "camera_pose"}), PADDED, "stream type ids already"),
        (dict(type_id_aliases={2: "lidar"}), PADDED, "are not stream types"),
    ],
)
def test_inconsistent_stream_tables_are_refused(config: dict, padded: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SharedSlotActionLinear(ActionStreamProjectorConfig(**config), HIDDEN, padded, to_hidden=True)


def test_rows_of_the_wrong_width_or_id_count_are_refused() -> None:
    encoder, _ = _pair()
    with pytest.raises(ValueError, match="expected rows of width 9"):
        encoder(torch.randn(2, 8), torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="one id per row"):
        encoder(torch.randn(3, 9), torch.tensor([0, 1]))


def test_the_config_resolves_from_its_omegaconf_and_json_forms() -> None:
    expected = ActionStreamProjectorConfig(type_id_aliases={ALIAS: "camera_pose"})
    stored = OmegaConf.create(
        {"stream_input_widths": {"camera_pose": 9, "gripper": 1}, "type_id_aliases": {ALIAS: "camera_pose"}}
    )
    assert resolve_action_stream_projector_config(stored) == expected
    # The network config holds it as a plain mapping, and its saved config.json turns the alias keys into strings.
    saved = json.loads(json.dumps(attrs.asdict(expected)))
    assert saved["type_id_aliases"] == {str(ALIAS): "camera_pose"}
    assert resolve_action_stream_projector_config(saved) == expected
    with pytest.raises(ValueError, match="needs action_stream_projector"):
        resolve_action_stream_projector_config(None)
