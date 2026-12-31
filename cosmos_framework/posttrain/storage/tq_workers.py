# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Subprocess entrypoint for TQ controllers and SimpleStorage units."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import threading
from pathlib import Path
from typing import Any


def unwrap_ray_cls(cls_or_actor: Any) -> type[Any]:
    meta = getattr(cls_or_actor, "__ray_metadata__", None)
    if meta is not None and hasattr(meta, "modified_class"):
        return meta.modified_class
    return cls_or_actor


def advertise_node(advertise_host: str, module: Any) -> None:
    import transfer_queue.utils.zmq_utils as zmq_utils

    # Each worker has a separate process. Patch the local import as well as the utility module.
    zmq_utils.get_node_ip_address = lambda: advertise_host
    module.get_node_ip_address = zmq_utils.get_node_ip_address


def serve_worker(worker: Any, advertise_host: str, shard_id: int, ready_file: Path) -> None:
    from cosmos_framework.posttrain.checkpoint.io import atomic_write_json

    info = worker.get_zmq_server_info().to_dict()
    info["role"] = str(getattr(info["role"], "value", info["role"]))
    atomic_write_json(
        str(ready_file),
        {
            "shard_id": shard_id,
            "host": advertise_host,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "zmq_info": info,
        },
    )
    _wait_until_signaled()


def _wait_until_signaled() -> None:
    stop_ev = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _s, _f: stop_ev.set())
    stop_ev.wait()


def run_controller_subprocess(advertise_host: str, shard_id: int, ready_file: Path) -> None:
    import transfer_queue.controller as controller

    advertise_node(advertise_host, controller)
    worker = unwrap_ray_cls(controller.TransferQueueController)(polling_mode=False)
    serve_worker(worker, advertise_host, shard_id, ready_file)


def run_simple_storage_subprocess(advertise_host: str, shard_id: int, ready_file: Path) -> None:
    import transfer_queue.storage.simple_storage as simple_storage

    advertise_node(advertise_host, simple_storage)
    config = {"total_storage_size": None, "num_data_storage_units": 1}
    unit = unwrap_ray_cls(simple_storage.SimpleStorageUnit)(config=config)
    try:
        serve_worker(unit, advertise_host, shard_id, ready_file)
    finally:
        unit.shutdown()


def _cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["controller", "simple_storage"], required=True)
    p.add_argument("--advertise-host", required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--ready-file", type=Path, required=True)
    args = p.parse_args()

    if args.role == "controller":
        run_controller_subprocess(args.advertise_host, args.shard_id, args.ready_file)
    else:
        run_simple_storage_subprocess(args.advertise_host, args.shard_id, args.ready_file)


if __name__ == "__main__":
    _cli()
