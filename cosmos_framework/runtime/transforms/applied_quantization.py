# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Applied-quantization marker: which quantization a loaded network really runs with.

``config.quantization`` is not the source of truth: runtime PTQ, published ModelOpt FP8 checkpoints, the interactive NVFP4
conversion and the NVFP4 MoE experts all quantize a network without writing back to it. Each of those transforms calls
:func:`mark_applied_quantization` on the module it changed, after the change succeeded. A reader (the FLOP/MFU accounting)
asks :func:`applied_quantization_labels` and gets only what was applied, never what was merely requested.

This module imports nothing from the framework, so any transform or model file can use it without a cycle.
"""

from __future__ import annotations

from torch import nn

_ATTRIBUTE = "_applied_quantization"


def mark_applied_quantization(module: nn.Module, label: str) -> None:
    """Record that ``module`` (or a network it belongs to) now runs with the quantization ``label``."""
    labels = set(getattr(module, _ATTRIBUTE, ()))
    labels.add(label)
    setattr(module, _ATTRIBUTE, tuple(sorted(labels)))


def applied_quantization_labels(root: object) -> tuple[str, ...]:
    """Return the sorted labels marked on ``root``, on its ``net`` and on every submodule of the network."""
    labels: set[str] = set()
    holders: list[object] = [root]
    net = getattr(root, "net", None)
    if net is not None:
        holders.append(net)
    for holder in holders:
        labels.update(getattr(holder, _ATTRIBUTE, ()))
        if isinstance(holder, nn.Module):
            for module in holder.modules():
                labels.update(module.__dict__.get(_ATTRIBUTE, ()))
    return tuple(sorted(labels))
