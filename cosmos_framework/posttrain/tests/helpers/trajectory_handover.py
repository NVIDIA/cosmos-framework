# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Connect a real SessionClient to a real Session at the blocking HTTP boundary, in process."""

from __future__ import annotations

import asyncio
import io
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import client
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import ContinuationFamily
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes


def handover_session(
    metadata: dict, *, session_id: str | None = None, routed_experts: bool = False, call_ids: bool = False
) -> Session:
    # The family supplies append_roles and consistent_kwargs as class attributes; TITO only reads them.
    family = cast(ContinuationFamily, QwenBytes((0,)))
    return Session(
        metadata,
        family,
        "wire",
        credentials=(session_id, "token") if session_id else None,
        routed_experts=routed_experts,
        call_ids=call_ids,
    )


class SessionTransport:
    def __init__(self, session: Session, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.session: Session = session
        self.calls: list[tuple[str | tuple[str, ...], float]] = []
        self.faults: list[Exception | None] = []
        self.lose_confirmation: bool = False
        self.elapsed: float = 0.0
        self.block_seconds: float = 0.0
        directory.mkdir(parents=True, exist_ok=True)
        token = directory / "admin.token"
        token.write_text("session-transport-test")
        self.client: client.SessionClient = client.SessionClient("http://proxy.invalid", str(token))
        monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: self.elapsed))
        monkeypatch.setattr(urllib.request, "urlopen", self._open)

    async def _archive(self, parts: tuple[str, ...]) -> bytes:
        return b"".join([chunk async for chunk in self.session.trajectory(parts)])

    def _open(self, request: urllib.request.Request, *, timeout: float) -> io.BytesIO:
        session = self.session
        session_id, _, action = request.selector.removeprefix("/admin/sessions").strip("/").partition("/")
        data = request.data
        assert data is None or isinstance(data, bytes)
        body = json.loads(data or b"{}")
        self.elapsed += 1
        if not session_id:
            self.calls.append(("open", timeout))
            return io.BytesIO(json.dumps({"session_id": session.id, "access_token": session.access_token}).encode())
        assert session_id == session.id
        if action == "trajectory":
            parts = tuple(body["parts"])
            self.calls.append((parts, timeout))
            if self.faults and (error := self.faults.pop(0)) is not None:
                raise error
            transport = self

            class Blocks(io.BytesIO):
                def read(self, size: int | None = -1) -> bytes:
                    transport.elapsed += transport.block_seconds
                    return super().read(1024 if size is None or size < 0 else min(1024, size))

            return Blocks(asyncio.run(self._archive(parts)))
        self.calls.append((action or request.get_method(), timeout))
        if action == "tq-trajectory":
            receipt = asyncio.run(session.publish_tq(tuple(body["parts"])))
            return io.BytesIO(json.dumps(receipt).encode())
        if action == "events":
            asyncio.run(session.update_events(body["events"]))
        elif action in ("seal", "abort", "release"):
            asyncio.run(getattr(session, action)())
        elif self.lose_confirmation and session.state == "RELEASED":
            self.lose_confirmation = False
            raise TimeoutError("release confirmation lost")
        else:
            assert request.get_method() == "GET"
        return io.BytesIO(json.dumps(session.summary()).encode())
