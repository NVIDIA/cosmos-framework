# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Connect TransferQueue clients to one SimpleStorage unit per controller shard."""

from __future__ import annotations

import os
from typing import Any
from uuid import uuid4


def _server_info(raw: dict[str, Any]) -> Any:
    from transfer_queue.utils.enum_utils import Role
    from transfer_queue.utils.zmq_utils import ZMQServerInfo

    return ZMQServerInfo(role=Role(raw["role"]), id=raw["id"], ip=raw["ip"], ports=raw["ports"])


def connect_shards(shards: list[dict[str, Any]], tag: str) -> list[Any]:
    """Connect in shard order and close partial connections on failure."""
    from transfer_queue.client import TransferQueueClient

    clients = []
    try:
        for shard in shards:
            client = TransferQueueClient(
                client_id=f"router_{tag}_{os.getpid()}_{uuid4().hex[:6]}_s{shard['shard_id']}",
                controller_info=_server_info(shard["controller_zmq_info"]),
                zmq_io_threads=1,
            )
            clients.append(client)
            unit = _server_info(shard["storage_unit_zmq_info"])
            config = {"total_storage_size": None, "num_data_storage_units": 1, "zmq_info": {unit.id: unit}}
            client.initialize_storage_manager(manager_type="SimpleStorage", config=config)
        return clients
    except BaseException:
        for client in clients:
            client.close()
        raise
