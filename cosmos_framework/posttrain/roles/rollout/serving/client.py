# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Session transport shared by direct sampling and Harbor integration."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import ssl
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache
from http.client import HTTPResponse
from pathlib import Path

from cosmos_framework.posttrain.roles.rollout.serving.types import (
    DIRECT_GROUPS,
    SINGLE_TURN_PROMPTS,
    SINGLE_TURN_SIBLINGS_HEADER,
    JsonObject,
)

# A trajectory fetch streams every selected part; requests/segments of a long Terminus-2 session
# are gigabytes. Fetch, and release waiting behind a fetch that holds the session lock, use this
# per-read bound.
TRAJECTORY_TIMEOUT_SECONDS = 300
USER_AGENT = "posttrain-agent/1"


@lru_cache(maxsize=1)
def _registration_tls() -> ssl.SSLContext:
    return ssl.create_default_context()


class SessionClient:
    """``base_url`` is the proxy as sandboxes reach it, handed to agents; this client's own requests go to
    ``internal_url`` (``ServiceHandle.internal_url``), which is ``base_url`` when not given. Without arguments both
    come from the controller environment (``evaluation/agent/native._controller_environment``)."""

    def __init__(
        self,
        base_url: str | None = None,
        admin_token_file: str | None = None,
        internal_url: str | None = None,
        *,
        request_timeout: float | None = None,
    ) -> None:
        if base_url is None:
            base_url = os.environ["POSTTRAIN_PROXY_URL"]
            internal_url = internal_url or os.environ.get("POSTTRAIN_PROXY_INTERNAL_URL")
        self.base_url = base_url.rstrip("/")
        self.internal_url = (internal_url or base_url).rstrip("/")
        self.request_timeout = 900.0 if request_timeout is None else request_timeout
        # A registration may first wait for publication, then upload/prepare on its assigned renderer.
        # The proxy bounds each stage separately. Leave time for its final HTTP response.
        self.registration_timeout = 2 * self.request_timeout + 30
        self._registered_identity: dict | None = None
        self._token = Path(admin_token_file or os.environ["POSTTRAIN_ADMIN_TOKEN_FILE"]).read_text().strip()
        if not self._token:
            raise ValueError("POSTTRAIN_ADMIN_TOKEN_FILE is empty")

    @property
    def admin_token(self) -> str:
        return self._token

    def _health(self, timeout: float) -> dict:
        request = urllib.request.Request(self.internal_url + "/health", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def bind_trial_identity(self, identity: dict) -> None:
        """Bind only the immutable portion of a Harbor registration to its dedicated client."""
        if not isinstance(identity, dict) or not identity:
            raise ValueError("Proxy returned an invalid backend identity")
        self._registered_identity = copy.deepcopy(identity)

    def backend_identity(self) -> dict:
        if self._registered_identity is not None:
            # An external adapter can customize its copy without changing later validations.
            return copy.deepcopy(self._registered_identity)
        health = self._health(30)
        if health.get("status") != "ok" or not isinstance(health.get("identity"), dict):
            raise ValueError("Proxy did not publish a ready backend identity")
        return health["identity"]

    def wait_for_admission(
        self, model: str, revision: str, deadline: float, stop_reason: Callable[[], str | None]
    ) -> dict:
        """Verify controller-side model readiness before Harbor registers any attempts."""
        last = "no health response"
        while True:
            if reason := stop_reason():
                raise InterruptedError(reason)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Rollout proxy {self.internal_url} did not become ready: {last}")
            try:
                health = self._health(min(10, remaining))
            except urllib.error.HTTPError as error:
                error.close()
                if error.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                last = f"HTTP {error.code}"
            except (OSError, json.JSONDecodeError) as error:
                last = str(error)
            else:
                if health.get("status") == "ok":
                    identity = health["identity"]
                    proxy = identity["proxy_configuration"]
                    if (proxy.get("model"), proxy.get("revision")) != (model, revision):
                        raise ValueError(f"Rollout proxy {self.internal_url} does not serve {model}@{revision}")
                    if health.get("admission", {}).get("open") is True:
                        return identity
                    last = "session admission is closed"
                else:
                    last = f"health status {health.get('status')!r}"
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    def admission(self) -> dict:
        """The proxy's last verified serving version and admission gate."""
        with self._open("", None, "GET", 120, prefix="/admin/admission") as response:
            return json.load(response)

    @contextmanager
    def _open(
        self,
        path: str,
        payload: dict | bytes | None,
        method: str,
        timeout: float,
        *,
        prefix: str = "/admin/sessions",
        headers: dict[str, str] | None = None,
    ) -> Iterator[HTTPResponse]:
        # The runner owns this process-local deadline. It also bounds clients created
        # by verifier hooks, including new requests from existing handover threads.
        if deadline := os.environ.get("POSTTRAIN_AGENT_SHUTDOWN_DEADLINE"):
            timeout = min(timeout, float(deadline) - time.monotonic())
            if timeout <= 0:
                raise TimeoutError("session handover exceeded the runner shutdown budget")
        data = None
        if method == "POST":
            data = payload if isinstance(payload, bytes) else json.dumps(payload or {}, allow_nan=False).encode()
        request = urllib.request.Request(
            self.internal_url + prefix + path,
            data=data,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                **(headers or {}),
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                yield response
        except urllib.error.HTTPError as error:
            with error:
                detail = error.read(65536).decode(errors="replace")
            error.msg = f"{error.msg}; {method} {prefix}{path}: {detail}"
            raise

    async def registration_request(self, path: str, payload: dict, *, timeout: float) -> dict:
        """Open or confirm a provisional Harbor session, closing the socket on cancellation."""
        import httpx

        # A cancelled POST must close its socket even when the proxy is waiting
        # for a weight publication. Never automatically retry a session creation.
        headers = {"Authorization": f"Bearer {self._token}", "User-Agent": USER_AGENT}
        if not path:
            headers["X-Posttrain-Registration"] = "pending"
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(timeout=timeout, trust_env=False, verify=_registration_tls()) as client:
                response = await client.post(
                    self.internal_url + "/admin/sessions" + path, json=payload, headers=headers
                )
                response.raise_for_status()
                return response.json()

    def request(
        self, path: str, payload: dict | None = None, *, method: str = "POST", timeout: float | None = None
    ) -> dict:
        if timeout is None:
            timeout = self.registration_timeout if not path and method == "POST" else 120
        # The worker that registered the prepared input or Direct group owns all of its sibling sessions.
        headers = None
        if not path and method == "POST" and payload:
            if "prepared_prompt_id" in payload:
                headers = {"X-Posttrain-Prompt-Id": payload["prepared_prompt_id"]}
            elif "direct_group_id" in payload:
                headers = {"X-Posttrain-Prompt-Id": payload["direct_group_id"]}
        with self._open(path, payload, method, timeout, headers=headers) as response:
            return json.load(response)

    @asynccontextmanager
    async def single_turn_session(self, metadata: dict, *, inline: bool) -> AsyncIterator[tuple[str, str]]:
        """Hold the session until its inline sample or trajectory export reaches the caller."""
        opening = asyncio.create_task(asyncio.to_thread(self.request, "", metadata))
        try:
            # Cancelling the caller cannot interrupt the admin client's blocking HTTP call.
            opened = await asyncio.shield(opening)
            yield opened["session_id"], opened["access_token"]
        finally:
            # Even a session opened during cancellation must be reclaimed. Both actions abort
            # unfinished inference. Only an exported session leaves a released summary behind.
            session_id = (await opening)["session_id"]
            action = "discard" if inline else "release"
            await asyncio.to_thread(self.request, f"/{session_id}/{action}", timeout=30)

    def prepare_prompt_detail(
        self, prompt_id: str, payload: bytes, *, replica: int | None = None, siblings: int = 1
    ) -> tuple[list[int], JsonObject | None]:
        """Register one packer-shaped input and obtain its engine-expanded prefix and media placeholders."""
        headers = {
            "Content-Type": "application/msgpack",
            "X-Posttrain-Prompt-Id": prompt_id,
            SINGLE_TURN_SIBLINGS_HEADER: str(siblings),
        }
        if replica is not None:
            headers["X-Posttrain-Replica"] = str(replica)
        with self._open(
            "", payload, "POST", self.registration_timeout, prefix=SINGLE_TURN_PROMPTS, headers=headers
        ) as response:
            prepared = json.load(response)
        ids = prepared["prompt_token_ids"]
        if prepared["prompt_id"] != prompt_id or not isinstance(ids, list) or not ids:
            raise ValueError("service prepared a different or empty single-turn prompt")
        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("service returned invalid expanded prompt token IDs")
        placeholders = prepared.get("mm_placeholders")
        return ids, placeholders if isinstance(placeholders, dict) else None

    def prepare_prompt(
        self, prompt_id: str, payload: bytes, *, replica: int | None = None, siblings: int = 1
    ) -> list[int]:
        """Register one packer-shaped input and obtain its engine-expanded prefix."""
        ids, _ = self.prepare_prompt_detail(prompt_id, payload, replica=replica, siblings=siblings)
        return ids

    def discard_prompt(self, prompt_id: str) -> None:
        """Release the group's processed input after every sibling has finished."""
        with self._open("/" + prompt_id, None, "DELETE", 120, prefix=SINGLE_TURN_PROMPTS):
            pass

    def acquire_direct_group(self, group_id: str, *, siblings: int) -> int:
        """Reserve ``siblings`` slots on the least-loaded healthy engine for one Direct prompt group."""
        headers = {"X-Posttrain-Prompt-Id": group_id, SINGLE_TURN_SIBLINGS_HEADER: str(siblings)}
        payload = {"siblings": siblings}
        with self._open(
            "", payload, "POST", self.registration_timeout, prefix=DIRECT_GROUPS, headers=headers
        ) as response:
            assigned = json.load(response)
        replica = assigned.get("replica")
        if assigned.get("group_id") != group_id or type(replica) is not int or replica < 0:
            raise ValueError(f"service returned invalid Direct group assignment: {assigned!r}")
        return replica

    def release_direct_group(self, group_id: str) -> None:
        """Release any remaining engine-load reservation held for one Direct prompt group."""
        with self._open("/" + group_id, None, "DELETE", 30, prefix=DIRECT_GROUPS):
            pass

    def fetch_trajectory(
        self,
        session_id: str,
        parts: tuple[str, ...],
        destination: Path,
        *,
        timeout: float = TRAJECTORY_TIMEOUT_SECONDS,
    ) -> None:
        """Stream a sealed or aborted session's trajectory; destination appears only once complete."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as staging:
            extracted = Path(staging) / "trajectory"
            with (
                self._open(f"/{session_id}/trajectory", {"parts": list(parts)}, "POST", timeout) as response,
                tarfile.open(fileobj=response, mode="r|") as archive,
            ):
                archive.extractall(extracted, filter="data")
            # trace.json is the last member; a stream cut at a member boundary otherwise reads as complete.
            if not (extracted / "trace.json").is_file():
                raise tarfile.ReadError(f"incomplete trajectory archive for session {session_id}")
            extracted.rename(destination)
