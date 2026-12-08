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

"""Hand a large packed forward input past FSDP2's root pre-forward walk."""

import dataclasses
import functools
from typing import Any

import torch

# Leaves the grad check skips without visiting: nothing below them can hold a tensor.
_LEAF_TYPES = frozenset((int, float, bool, str, bytes, type(None)))


@functools.cache
def _dataclass_field_names(cls: type) -> frozenset[str]:
    """The field names FSDP2's walk visits on a dataclass of type ``cls``."""
    return frozenset(field.name for field in dataclasses.fields(cls))


class FSDPOpaqueInput:
    """A forward argument FSDP2's pre-forward walk stops at, unwrapped before ``forward`` runs.

    Before every forward with grad enabled, FSDP2 visits each argument recursively --
    dataclasses, dicts, lists, tuples -- to register post-backward hooks on tensors that
    require grad. A ``PackedSequence`` of a few hundred samples holds tens of thousands of
    per-item entries, and that walk took up to a few hundred milliseconds of host time per
    training step on the root module. This holder is none of those containers, so the walk
    ends at it; ``unwrap_fsdp_opaque_inputs``, registered on the module after ``fully_shard``
    prepended its own hook, then passes the value itself to ``forward``.

    Wrap only a value in which no tensor requires grad (``holds_grad_tensors``): FSDP2 would
    have registered nothing for it, so its backward is unchanged.
    """

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


def holds_grad_tensors(value: Any) -> bool:
    """Whether a tensor that requires grad is reachable from ``value``.

    Visits everything FSDP2's walk would -- every field of a dataclass, as it does -- plus a
    dataclass's other instance attributes, so a ``False`` here means the walk would have found
    nothing. Iterative, skips scalar leaves without visiting them, and visits each container once.
    """
    stack = [value]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if isinstance(node, torch.Tensor):
            if node.requires_grad:
                return True
            continue
        if id(node) in seen:
            continue
        if isinstance(node, (list, tuple)):
            seen.add(id(node))
            stack.extend(item for item in node if type(item) not in _LEAF_TYPES)
        elif isinstance(node, dict):
            seen.add(id(node))
            stack.extend(item for item in node.values() if type(item) not in _LEAF_TYPES)
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            seen.add(id(node))
            # Every field, as FSDP2's walk visits them: a field inherited from a slotted dataclass
            # lives in a slot, not in __dict__. Then any other instance attribute.
            names = _dataclass_field_names(type(node))
            for name in names:
                item = getattr(node, name)
                if type(item) not in _LEAF_TYPES:
                    stack.append(item)
            extra = getattr(node, "__dict__", None)
            if extra:
                stack.extend(item for key, item in extra.items() if key not in names and type(item) not in _LEAF_TYPES)
    return False


def unwrap_fsdp_opaque_inputs(
    module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Forward pre-hook (``with_kwargs=True``) replacing each ``FSDPOpaqueInput`` with its value."""
    del module
    if not any(isinstance(arg, FSDPOpaqueInput) for arg in args) and not any(
        isinstance(arg, FSDPOpaqueInput) for arg in kwargs.values()
    ):
        return None
    return (
        tuple(arg.value if isinstance(arg, FSDPOpaqueInput) else arg for arg in args),
        {key: arg.value if isinstance(arg, FSDPOpaqueInput) else arg for key, arg in kwargs.items()},
    )
