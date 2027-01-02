# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Start a simulator pool or worker, or check pool status.

By default, start the pool alone. Add --root DIR to run a local worker too.
Use --root DIR --join URL to start a worker for an existing pool.
For remote access, set the same SIMULATOR_POOL_TOKEN on the pool, workers, and clients.
"""

import argparse
import os
import signal
import threading
from pathlib import Path

from cosmos_framework.posttrain.simulator_pool import client
from cosmos_framework.posttrain.simulator_pool.client import call, say
from cosmos_framework.posttrain.simulator_pool.pool import Pool
from cosmos_framework.posttrain.simulator_pool.transport import (
    keep_registered,
    pool_api,
    registration,
    serve,
    worker_api,
)
from cosmos_framework.posttrain.simulator_pool.worker import Worker, address_toward, free_port


def _terminate(signum: int, _frame: object) -> None:
    # Unwind through worker.close() without letting a second SIGTERM interrupt cleanup.
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", metavar="URL", help="print the status of the pool at URL and exit")
    parser.add_argument("--join", metavar="URL", help="run this machine's worker for the pool at URL, and no pool")
    parser.add_argument("--root", type=Path, help="directory for the simulators' files; given, a worker runs here")
    parser.add_argument(
        "--worker-group", default="", help="the group this worker belongs to; it gets only the requests of that group"
    )
    parser.add_argument("--port", type=int, default=8099, help="the port of the pool, or with --join of the worker")
    parser.add_argument(
        "--first-port",
        type=int,
        help="the simulators' ports start here; each gets the lowest free one (default: port + 1)",
    )
    parser.add_argument(
        "--free-ports",
        action="store_true",
        help="if --port is taken (a job that shares the machine's network), use a free port instead; "
        "the simulators' ports follow it",
    )
    parser.add_argument(
        "--host",
        help="the name callers reach this machine by (default: with --join, this machine's address on its route "
        "to the pool; otherwise its hostname)",
    )
    parser.add_argument("--release-timeout", type=float, default=7200, help="seconds a simulator may be held")
    parser.add_argument(
        "--start-timeout", type=float, default=1800, help="seconds to wait for the simulator's health check"
    )
    parser.add_argument(
        "--starts-at-once", type=int, help="simulators that may be starting at the same time (default: all)"
    )
    parser.add_argument(
        "--start-attempts", type=int, default=2, help="times a simulator is started before its request fails"
    )
    arguments = parser.parse_args()
    token = os.environ.get("SIMULATOR_POOL_TOKEN") or None
    if arguments.status:
        print(client.table(client.status(arguments.status.rstrip("/"), token=token)))
        return
    if arguments.start_attempts < 1:
        parser.error("--start-attempts must be at least 1")
    if token is None:
        say("SIMULATOR_POOL_TOKEN is not set: listening on 127.0.0.1 only")
    if not arguments.root:
        if arguments.join:
            parser.error("a worker needs --root")
        say(f"pool on port {arguments.port}; it has no GPUs until a worker joins")
        serve(pool_api(Pool(), token), arguments.port, token).serve_forever()
        return

    port = arguments.port
    if arguments.free_ports:
        if arguments.first_port is not None:
            parser.error("--free-ports moves --port and the simulators' ports together; leave out --first-port")
        port = free_port(port)
    worker = Worker(
        root=arguments.root,
        first_port=port + 1 if arguments.first_port is None else arguments.first_port,
        host=arguments.host or (address_toward(arguments.join) if arguments.join else None),
        release_timeout=arguments.release_timeout,
        start_timeout=arguments.start_timeout,
        start_attempts=arguments.start_attempts,
        starts_at_once=arguments.starts_at_once,
        worker_group=arguments.worker_group,
    )
    say(
        f"worker on {worker.host}, port {port}, simulators from port {worker.first_port}; GPU memory in MiB: "
        f"{worker.total_mib}; CPU memory in MiB: {worker.cpu_memory_mib}"
        + (f"; {arguments.starts_at_once} starting at once" if arguments.starts_at_once else "")
        + (
            f"; {arguments.start_attempts} start attempts"
            if arguments.start_attempts != parser.get_default("start_attempts")
            else ""
        )
    )
    try:
        if arguments.join:  # the pool is elsewhere: serve the worker to it, and stop when it is gone
            threading.Thread(target=serve(worker_api(worker), port, token).serve_forever, daemon=True).start()
            own, url = f"http://{worker.host}:{port}", f"{arguments.join.rstrip('/')}/workers"
            keep_registered(lambda: call("POST", url, token, registration(worker, own), timeout=10))
            say("the pool is gone; stopping")
        else:  # the pool is here: it asks this worker directly, and other machines' workers may still join it
            pool = Pool()

            def register() -> None:
                own = registration(worker, "this process")
                pool.register(own["url"], worker, own["gpus"], worker_group=own["worker_group"], held=own["held"], readings=own["readings"], cpu_memory_mib=own["cpu_memory_mib"], held_cpu_memory_mib=own["held_cpu_memory_mib"])  # fmt: skip

            threading.Thread(target=keep_registered, args=(register,), name="register", daemon=True).start()
            serve(pool_api(pool, token), port, token).serve_forever()
    finally:
        worker.close()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    main()
