# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.serialization import Checkpointer as Checkpointer

__all__ = ["Checkpointer"]


def __getattr__(name: str) -> Any:
    # Format readers do not need the storage-backed training checkpoint service.
    # Keep its public export bound to the same class when a caller requests it.
    if name == "Checkpointer":
        from cosmos_framework.checkpoint.serialization import Checkpointer

        globals()[name] = Checkpointer
        return Checkpointer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
