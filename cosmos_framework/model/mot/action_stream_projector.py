# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""One shared bias-free Linear over the action streams' slots (``action_io_projector_type="shared_slot_linear"``).

An action item can hold several action STREAMS of different widths: CAM UVA writes one camera-major block of ``T`` steps
per stream (``num_views_per_action_item`` = streams), every row zero-padded to ``max_action_dim``, and the stream TYPE in the
per-row ``domain_id`` (0: camera trajectory, 9 values per step; 1: gripper width, 1 value). :class:`SharedSlotActionLinear`
is ``action2llm`` (``to_hidden=True``) or ``llm2action``: ONE bias-free Linear for every stream type over the types'
concatenated slots (camera trajectory slots 0-8, gripper width slot 9), the ``shared_weight_no_bias`` layer at that width
with its fan-in initialisation. A row enters its type's slots with every other slot zero, and its prediction is read from
its type's slots, zero-padded to ``max_action_dim``. Without a bias or an inner layer no parameter is shared between the
types. The interface is the other projectors' (``forward(x, type_id)``, ``initialize_action_parameters(std)``), so the
network's encode / decode (its dummy forward included), pack and unpack run unchanged.

Every row goes through the layer and ``torch.where`` keeps the row's own type: no data-dependent shapes (``torch.compile``
``fullgraph``), and the weight is in the graph on every call, which the dummy decode (type 0 only) needs. A row whose type
id matches no stream type (nor an alias) comes out as zeros. A narrower stream's padding channels are dead on input
(sliced away) and on output (exact zeros).

Parameter keys are the other projectors': ``action2llm.weight`` [hidden, 10] and ``llm2action.weight`` [10, hidden], as the
legacy CAM UVA network's ``shared_slot_linear`` layout writes them.
"""

import math
from collections.abc import Mapping
from itertools import accumulate
from typing import Any, Protocol

import attrs
import torch
import torch.nn.functional as F
from torch import nn


def _stream_widths(value: Any) -> dict[str, int]:
    return {str(name): int(width) for name, width in dict(value).items()}


def _type_id_aliases(value: Any) -> dict[int, str]:
    return {int(alias): str(name) for alias, name in dict(value).items()}


@attrs.define(slots=False)
class ActionStreamProjectorConfig:
    """The action stream types the slots hold (defaults: CAM UVA's)."""

    stream_input_widths: dict[str, int] = attrs.field(
        factory=lambda: {"camera_pose": 9, "gripper": 1}, converter=_stream_widths
    )
    """Per stream type, in ``domain_id`` order (type id = position), the values one step carries; its slots follow the
    previous types'. The widest equals ``max_action_dim``; narrower rows are zero-padded to it."""
    type_id_aliases: dict[int, str] = attrs.field(factory=dict, converter=_type_id_aliases)
    """More ``domain_id`` values routed to a stream type's slots, by stream name: a pack from another loader keeps its own ids
    (the multiview child's camera-pose actions carry ``domain_id`` 2) and reaches the slots of the stream whose values it
    carries. An alias may not be a stream type id itself."""


def resolve_action_stream_projector_config(value: Any) -> ActionStreamProjectorConfig:
    """The config as the attrs class: the instance itself, or the mapping Hydra / OmegaConf made of it."""
    if isinstance(value, ActionStreamProjectorConfig):
        return value
    if value is None:
        raise ValueError(
            "action_io_projector_type='shared_slot_linear' needs action_stream_projector (an ActionStreamProjectorConfig)"
        )
    return ActionStreamProjectorConfig(**{str(key): item for key, item in dict(value).items()})


class SharedSlotActionStreams(Protocol):
    """The two stream-table fields consumed by the native projector."""

    @property
    def stream_input_widths(self) -> Mapping[str, int]: ...

    @property
    def type_id_aliases(self) -> Mapping[int, str]: ...


class SharedSlotActionLinear(nn.Module):
    """``action2llm`` (``to_hidden=True``: padded action rows -> hidden) or ``llm2action`` (hidden -> padded action rows) as
    ONE bias-free Linear (``weight``) over the stream types' concatenated slots; a row's ``type_id`` (its stream type's
    position in ``stream_input_widths``, or an alias of it) selects the slots it writes or reads."""

    def __init__(
        self, streams: SharedSlotActionStreams, hidden_size: int, padded_width: int, *, to_hidden: bool
    ) -> None:
        super().__init__()
        widths = dict(streams.stream_input_widths)
        if not widths or any(width <= 0 for width in widths.values()):
            raise ValueError(
                f"stream_input_widths must name at least one stream type with a positive width, got {widths}"
            )
        if max(widths.values()) > padded_width:
            raise ValueError(
                f"the padded action width {padded_width} is narrower than the widest stream ({max(widths.values())})"
            )
        aliases = _type_id_aliases(streams.type_id_aliases)
        unknown = sorted({name for name in aliases.values() if name not in widths})
        shadowing = sorted(alias for alias in aliases if 0 <= alias < len(widths))
        if unknown or shadowing:
            raise ValueError(
                f"type_id_aliases {aliases}: names {unknown} are not stream types {list(widths)}, ids {shadowing} are "
                "stream type ids already"
            )
        self.stream_widths = widths
        # Per stream type (in type-id order), every domain_id its slots serve: the type id, then its aliases.
        self.stream_type_ids = [
            (index, *sorted(alias for alias, target in aliases.items() if target == name))
            for index, name in enumerate(widths)
        ]
        # Per stream type, its first slot (CAM UVA: camera 0, gripper 9).
        self.slot_offsets = list(accumulate(widths.values(), initial=0))[:-1]
        self.padded_width = padded_width
        self.to_hidden = to_hidden
        self.input_width = padded_width if to_hidden else hidden_size
        slot_width = sum(widths.values())
        in_width, out_width = (slot_width, hidden_size) if to_hidden else (hidden_size, slot_width)
        self.weight = nn.Parameter(torch.empty(out_width, in_width))  # [O,I]
        self.initialize_action_parameters(1.0 / math.sqrt(in_width))

    def initialize_action_parameters(self, std: float) -> None:
        """The action-layer rule at the slot width: truncated normal with std 1/sqrt(fan_in), cut at 3 std (1/sqrt(10) into
        the hidden size, 1/sqrt(hidden) out of it). ``std`` is unused: for ``action2llm`` the network passes
        1/sqrt(max_action_dim), the padded row width's, not the slot width's."""
        del std
        fan_in_std = 1.0 / math.sqrt(self.weight.shape[1])
        nn.init.trunc_normal_(self.weight, std=fan_in_std, a=-3 * fan_in_std, b=3 * fan_in_std)  # [O,I]

    def forward(
        self, x: torch.Tensor, type_id: torch.Tensor
    ) -> torch.Tensor:  # [N,input_width], [N] or [1] -> [N,output]
        if x.ndim != 2 or x.shape[1] != self.input_width:
            raise ValueError(
                f"expected rows of width {self.input_width} as [N,{self.input_width}], got {tuple(x.shape)}"
            )
        type_column = type_id.reshape(-1, 1)  # [N,1] or [1,1]
        if type_column.shape[0] not in (1, x.shape[0]):
            raise ValueError(
                f"type_id must hold one id per row or one id for all rows, got {type_id.numel()} ids for {x.shape[0]} rows"
            )
        selections = []
        for type_ids in self.stream_type_ids:
            selected = type_column == type_ids[0]  # [N,1] or [1,1]
            for alias in type_ids[1:]:
                selected = selected | (type_column == alias)  # [N,1] or [1,1]
            selections.append(selected)
        widths = list(self.stream_widths.values())
        if self.to_hidden:
            slots = torch.cat(
                [
                    torch.where(selected, x[:, :width], torch.zeros_like(x[:, :width]))  # [N,width]
                    for selected, width in zip(selections, widths, strict=True)
                ],
                dim=1,
            )  # [N,slot_width]: each row in its own type's slots, every other slot zero
            return F.linear(slots, self.weight)  # [N,hidden_size]
        y = F.linear(x, self.weight)  # [N,slot_width]
        out: torch.Tensor | None = None
        for selected, offset, width in zip(selections, self.slot_offsets, widths, strict=True):
            own = F.pad(y[:, offset : offset + width], (0, self.padded_width - width))  # [N,padded_width]
            out = torch.where(selected, own, torch.zeros_like(own) if out is None else out)  # [N,padded_width]
        if out is None:
            raise AssertionError("a stream projector without stream types")
        return out
