# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import os
import sys

import uvicorn

from ...commands.generator import load_config
from .app import create_app

logging.basicConfig(
    level=os.environ.get("COSMOS3_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
    force=True,
)
config = load_config()
uvicorn.run(
    create_app(config),
    host="0.0.0.0",
    port=config.server.http_api_port,
    # uvicorn's default keep-alive is 5 s.
    timeout_keep_alive=config.server.keep_alive_timeout_s or 5,
)
