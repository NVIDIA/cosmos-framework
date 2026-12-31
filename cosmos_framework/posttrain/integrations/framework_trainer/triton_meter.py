# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Count Triton 3.7 disk lookups, including child processes. No changes to lookup or writes."""

from __future__ import annotations

import os

from triton import knobs
from triton.runtime.cache import FileCacheManager


class ObservedFileCache(FileCacheManager):
    def get_group(self, filename: str) -> dict[str, str] | None:
        group = super().get_group(filename)
        stream = os.getenv("POSTTRAIN_TRITON_LOOKUPS")
        if stream and filename.endswith(".json"):
            # Match the pinned compiler's metadata test; JIT memory hits never get here.
            outcome = b"B" if knobs.compilation.always_compile else b"H" if (group or {}).get(filename) else b"M"
            try:
                fd = os.open(stream, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
                try:
                    os.write(fd, outcome)
                finally:
                    os.close(fd)
            except OSError:
                # Telemetry must not turn a valid lookup into a compilation failure.
                pass
        return group
