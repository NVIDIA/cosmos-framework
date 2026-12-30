# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""VPP2 history binding for the shared ordered session state machine."""

from cosmos_framework.posttrain.model.serving import SessionError as SessionError
from cosmos_framework.posttrain.model.sessions import Session as Session
from cosmos_framework.posttrain.model.sessions import Sessions as OrderedSessions
from cosmos_framework.posttrain.model.vpp2.serving.history import History


class Sessions(OrderedSessions):
    def __init__(self, metadata: dict, *, capacity: int = 64, ttl: float = 1800) -> None:
        super().__init__(metadata, history_factory=History, capacity=capacity, ttl=ttl)
