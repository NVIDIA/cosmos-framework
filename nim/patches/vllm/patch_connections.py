# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Patch vllm/connections.py to reuse connections for multimodal URL fetches.

Without this, every image/video fetch opens a fresh socket and reads with the
aiohttp default buffer, which adds measurable latency at scale.
"""

from importlib.util import find_spec
from pathlib import Path
import sys


def _vllm_root() -> Path:
    spec = find_spec("vllm")
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        raise RuntimeError("Installed vLLM package was not found")
    return Path(next(iter(locations)))


PATH = _vllm_root() / "connections.py"
if not PATH.exists():
    raise RuntimeError(f"[patch_connections] target not found: {PATH}")

text = PATH.read_text()

OLD = (
    "    async def get_async_client(self) -> aiohttp.ClientSession:\n"
    "        if self._async_client is None or not self.reuse_client:\n"
    "            self._async_client = aiohttp.ClientSession(trust_env=True)\n"
    "\n"
    "        return self._async_client"
)

NEW = (
    "    async def get_async_client(self) -> aiohttp.ClientSession:\n"
    "        if self._async_client is None or not self.reuse_client:\n"
    "            self._async_client = aiohttp.ClientSession(\n"
    "                trust_env=True,\n"
    "                connector=aiohttp.TCPConnector(\n"
    "                    ttl_dns_cache=300,\n"
    "                    limit=0,\n"
    "                    keepalive_timeout=30,\n"
    "                    enable_cleanup_closed=True,\n"
    "                ),\n"
    "                read_bufsize=4 * 1024 * 1024,\n"
    "            )\n"
    "\n"
    "        return self._async_client"
)

if NEW in text:
    print("[patch_connections] already patched, skipping")
    sys.exit(0)

if OLD not in text:
    raise RuntimeError(
        "[patch_connections] expected vLLM pattern was not found in "
        f"{PATH}"
    )

text = text.replace(OLD, NEW)
PATH.write_text(text)
print("[patch_connections] installed connection reuse")
