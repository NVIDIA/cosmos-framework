#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Patch PyTriton 0.7.x for the Generator runtime.

1. Wait up to 60 seconds, not one, for the multi-instance handshake: concurrent
   model instances can take longer to publish the shared configuration socket.
2. Bound the captured tritonserver log and stop reading it byte by byte. PyTriton
   reads stdout one byte per callback and appends each to an ever-growing
   string, so per-request cost grows with uptime and throughput decays.

Each patch is skipped once applied and fails if its source anchors moved. Remove
them once nvidia-pytriton fixes both upstream.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(importlib.util.find_spec("pytriton").origin).parent
LOG_CHUNKS = 20000  # Tail kept for fatal-error reporting.

PATCHES = {
    "proxy/model.py": (
        "timeout_s=60.0",
        [
            (
                "                inference_handler_config = get_config_from_handshake_server(handshake_socket)\n",
                "                inference_handler_config = get_config_from_handshake_server(handshake_socket, timeout_s=60.0)\n",
            ),
        ],
    ),
    "server/triton_server.py": (
        "_tritonserver_log_chunks",
        [
            ("import ctypes.util\n", "import collections\nimport ctypes.util\n"),
            # Leading newlines keep the 8-space anchor from matching the 12-space line.
            (
                '\n        self._tritonserver_logs = ""\n',
                f"\n        self._tritonserver_log_chunks = collections.deque(maxlen={LOG_CHUNKS})\n",
            ),
            (
                '\n            self._tritonserver_logs = ""\n',
                f"\n            self._tritonserver_log_chunks = collections.deque(maxlen={LOG_CHUNKS})\n",
            ),
            (
                "                _out_bufsize=0,\n                _err_bufsize=0,\n",
                "                _out_bufsize=1,\n                _err_bufsize=1,\n",
            ),
            ("        return self._tritonserver_logs\n", '        return "".join(self._tritonserver_log_chunks)\n'),
            ("        self._tritonserver_logs += line\n", "        self._tritonserver_log_chunks.append(line)\n"),
            # Keep `_tritonserver_logs` readable for callers outside PyTriton.
            (
                "    def _record_logs(self, line: Union[bytes, str]) -> None:\n",
                "    @property\n"
                "    def _tritonserver_logs(self) -> str:\n"
                '        """Tail of the captured tritonserver output."""\n'
                '        return "".join(self._tritonserver_log_chunks)\n'
                "\n"
                "    def _record_logs(self, line: Union[bytes, str]) -> None:\n",
            ),
        ],
    ),
}


def apply(relative_path: str, sentinel: str, replacements: list[tuple[str, str]]) -> None:
    target = ROOT / relative_path
    source = target.read_text()
    if sentinel in source:
        print(f"pytriton patch: already applied to {target}")
        return
    for anchor, replacement in replacements:
        if source.count(anchor) != 1:
            sys.exit(f"pytriton patch: anchor {anchor!r} is not unique in {target}; update the patch.")
        source = source.replace(anchor, replacement, 1)
    target.write_text(source)
    print(f"pytriton patch: applied to {target}")


if __name__ == "__main__":
    for path, (sentinel, replacements) in PATCHES.items():
        apply(path, sentinel, replacements)
