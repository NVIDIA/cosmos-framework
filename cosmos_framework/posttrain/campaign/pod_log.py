# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A worker's pod log, kept in the campaign store so the fleet can read it after Lepton reaps the pod.

:func:`main` runs the worker as its child, forwards stop signals to it, and appends the log's new
bytes to the store as immutable segments, one directory per boot::

    _work/logs/<job>/<host>-<boot epoch>/<seq:06d>-<offset:012d>.log
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence

from cosmos_framework.posttrain.embodied.campaign_store import CampaignStore

PREFIX = "_work/logs"
TAIL = 65536
_SEGMENT = re.compile(r"^(\d{6})-(\d{12})\.log$")
_MAX_SEGMENT = 8 << 20
_FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


class LogShipper:
    """Appends the new bytes of ``path`` to ``store`` under ``key`` on each :meth:`ship`."""

    def __init__(self, store: CampaignStore, path: str, key: str, *, log: Callable[[str], None] = print) -> None:
        self.store, self.path, self.key, self.log = store, path, key.rstrip("/"), log
        self.offset = 0
        self.seq = 0
        self._failing = False

    def ship(self) -> bool:
        """Upload what the log gained since the last call. ``False`` when an upload failed."""
        while True:
            try:
                with open(self.path, "rb") as f:
                    f.seek(self.offset)
                    body = f.read(_MAX_SEGMENT)
            except FileNotFoundError:
                return True
            if not body:
                return True
            try:
                self.store.put(f"{self.key}/{self.seq:06d}-{self.offset:012d}.log", body)
            except Exception as exc:  # noqa: BLE001 -- retried from the same offset next tick
                if not self._failing:  # once per outage: the message lands in the log being shipped
                    self.log(f"[pod-log] upload to {self.key} failed, retrying: {exc!r}")
                self._failing = True
                return False
            self._failing = False
            self.offset += len(body)
            self.seq += 1


def read_log(store: CampaignStore, job: str, *, tail: int = TAIL) -> str | None:
    """The last ``tail`` bytes of ``job``'s latest boot, or ``None`` when it shipped nothing."""
    boots: dict[str, list[tuple[int, int, str]]] = {}
    root = f"{PREFIX}/{job}/"
    for key, _ in store.list(root):
        boot, _, name = key[len(root) :].partition("/")
        if (found := _SEGMENT.match(name)) and boot.rpartition("-")[2].isdigit():
            boots.setdefault(boot, []).append((int(found[1]), int(found[2]), key))
    if not boots:
        return None
    segments = sorted(boots[max(boots, key=lambda boot: int(boot.rpartition("-")[2]))])
    parts: list[bytes] = []
    size = 0
    for _, _, key in reversed(segments):
        body = store.read(key) or b""
        parts.append(body)
        size += len(body)
        if size >= tail:
            break
    return b"".join(reversed(parts))[-tail:].decode("utf-8", errors="replace")


def run(
    command: Sequence[str], shipper: LogShipper, *, interval_s: float, settle_s: float = 1.0, final_s: float = 60.0
) -> int:
    """Run ``command`` while shipping the log; return its exit code at most ``settle_s + final_s`` after it exits."""
    child = subprocess.Popen(list(command))
    exited = threading.Event()

    def ship() -> None:
        signal.pthread_sigmask(signal.SIG_BLOCK, _FORWARDED)  # stop signals go to the thread that forwards them
        while not exited.wait(interval_s):
            shipper.ship()
        time.sleep(settle_s)  # the child's last lines pass through the pod's tee before they reach the file
        deadline = time.monotonic() + final_s
        while not shipper.ship() and time.monotonic() < deadline:
            time.sleep(min(5.0, interval_s))

    def forward(signum, _frame) -> None:
        child.send_signal(signum)

    shipping = threading.Thread(target=ship, name="pod-log", daemon=True)
    previous = {signum: signal.signal(signum, forward) for signum in _FORWARDED}
    try:
        shipping.start()
        code = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    exited.set()
    shipping.join(settle_s + final_s)  # an upload still in flight past the budget is abandoned with the process
    return code if code >= 0 else 128 - code


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", required=True, help="the pod log file, as the pod's tee writes it")
    ap.add_argument("--store", required=True, help="the campaign store's s3:// URI")
    ap.add_argument("--credentials", default=None, help="the store's credential file")
    ap.add_argument("--job", required=True, help="the platform's job name")
    ap.add_argument("--interval-s", type=float, default=15.0)
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- the worker command")
    args = ap.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("no worker command after --")

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        from cosmos_framework.posttrain.roles.env.campaign_store import build_campaign_store

        store = build_campaign_store(uri=args.store, credentials=args.credentials)
    except Exception as exc:  # noqa: BLE001 -- shipping the log must not be why the worker did not run
        log(f"[pod-log] cannot reach the store ({exc!r}); running the worker without shipping its log")
        os.execvp(command[0], command)
    key = f"{PREFIX}/{args.job}/{os.uname().nodename}-{int(time.time())}"
    log(f"[pod-log] shipping {args.log} -> {store.uri(key)}/")
    return run(command, LogShipper(store, args.log, key, log=log), interval_s=args.interval_s)


if __name__ == "__main__":
    sys.exit(main())
