# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One proxy worker process of a service (``processes.run_node``): the proxy app for the sessions worker ``--index``
owns (``sharding``), on a free loopback port it records in ``--ready`` for the node to hand to the forwarder.

    python -m cosmos_framework.posttrain.roles.rollout.serving.proxy_worker \\
        --config resolved-serving.json --index K --ready proxy-K.json
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
from pathlib import Path

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.processes import _SERVER_KEEPALIVE_SECONDS
from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedAdmission, SharedEngineLoad


def main() -> None:
    import uvicorn

    from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="The node's resolved serving configuration")
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--ready", required=True, help="Where this worker records its endpoint")
    parser.add_argument("--socket", help="Optional Unix domain socket path instead of a loopback TCP port")
    parser.add_argument("--admission-fd", type=int, help="Inherited gate for a multi-process training service")
    parser.add_argument("--load-fd", type=int, help="Inherited shared engine load table for single-turn routing")
    args = parser.parse_args()
    config = ServingConfig.load(args.config)
    gate = SharedAdmission(args.admission_fd) if args.admission_fd is not None else None
    load_table = (
        SharedEngineLoad(args.load_fd, len(config.worker_urls), config.engine_max_num_seqs or 128)
        if args.load_fd is not None
        else None
    )
    app = create_app(config, args.index, shared_admission=gate, shared_load=load_table)
    if args.socket:
        sock_path = Path(args.socket)
        if len(str(sock_path).encode("utf-8")) >= 100:
            raise ValueError(f"Unix socket path too long for sockaddr_un: {sock_path}")
        sock_path.unlink(missing_ok=True)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(sock_path))
        listener.listen(4096)
        ready_record: dict[str, object] = {"index": args.index, "socket": str(sock_path), "pid": os.getpid()}
    else:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        ready_record = {"index": args.index, "port": listener.getsockname()[1], "pid": os.getpid()}
    atomic_write_json(args.ready, ready_record)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=_SERVER_KEEPALIVE_SECONDS,
        )
    )
    try:
        asyncio.run(server.serve(sockets=[listener]))
    finally:
        if args.socket:
            Path(args.socket).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
