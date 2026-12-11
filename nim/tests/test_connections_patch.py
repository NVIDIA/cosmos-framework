# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""The connection patch installs once and makes multimodal fetches reuse connections."""

import asyncio
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

PATCH = Path(__file__).resolve().parents[1] / "patches/vllm/patch_connections.py"
UPSTREAM = '''class HTTPConnection:
    async def get_async_client(self) -> aiohttp.ClientSession:
        if self._async_client is None or not self.reuse_client:
            self._async_client = aiohttp.ClientSession(trust_env=True)

        return self._async_client
'''


@pytest.fixture
def patched(tmp_path, monkeypatch):
    target = tmp_path / "connections.py"
    target.write_text(UPSTREAM)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path)]),
    )
    runpy.run_path(str(PATCH), run_name="__main__")
    return target


def test_patch_installs_once_and_rejects_changed_upstream(patched):
    text = patched.read_text()
    with pytest.raises(SystemExit) as already_patched:
        runpy.run_path(str(PATCH), run_name="__main__")
    assert already_patched.value.code == 0
    assert patched.read_text() == text

    patched.write_text("class ChangedUpstream: pass\n")
    with pytest.raises(RuntimeError, match="expected vLLM pattern"):
        runpy.run_path(str(PATCH), run_name="__main__")


def test_patched_client_reuses_connections(patched):
    # Constructing the HTTP client is the only fake; no request is made.
    aiohttp = SimpleNamespace(
        ClientSession=lambda **kwargs: kwargs, TCPConnector=lambda **kwargs: kwargs
    )
    connection = runpy.run_path(str(patched), init_globals={"aiohttp": aiohttp})[
        "HTTPConnection"
    ]()
    connection._async_client, connection.reuse_client = None, True
    client = asyncio.run(connection.get_async_client())
    assert client["trust_env"] is True
    assert client["connector"]["keepalive_timeout"] == 30
    assert client["read_bufsize"] == 4 * 1024 * 1024
    assert asyncio.run(connection.get_async_client()) is client
