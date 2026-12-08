# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Serving stack entrypoint for the Reasoner and Generator.

Run after installation: cosmos3-serve (or python -m cosmos3_serving.main).
"""

import logging
import os
import sys

from cosmos3_serving.configs import parse_config
from cosmos3_serving.launcher import build_launcher


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("COSMOS3_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )
    return build_launcher(parse_config(prepare_checkpoints=True)).run()


if __name__ == "__main__":
    sys.exit(main())
