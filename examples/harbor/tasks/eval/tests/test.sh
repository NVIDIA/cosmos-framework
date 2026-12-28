#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor discovers test.sh by name. This executable uses only Python."""

import json
import os
import stat
from pathlib import Path


def read(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("invalid grading input")
        return stream.read(limit + 1)


def action(name):
    value = read(name, 2)
    if value not in (b"A\n", b"B\n"):
        raise ValueError("missing or invalid decision")
    return value[:1].decode()


expected = read(Path(__file__).with_name("expected.json"), 256)
if read("records.json", 256) != expected:
    raise ValueError("task data changed")
records = json.loads(expected)
key = action("lookup.txt")
code = action("submit.txt")
success = key == records["target"] and code == records["rows"][key]
destination = Path(os.environ.get("HARBOR_GRADE_DIR", "/logs/verifier"))
with (destination / "reward.txt").open("x") as output:
    print(int(success), file=output)
