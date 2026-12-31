# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU-side single-turn production for fixed-version batches and independently published ``retract`` rollouts.

A fixed-version draw exposes each verified response for scoring and retains the original draw order for reward.
The async GRPO pool streams each prompt group (1 prompt x ``group_size`` siblings) independently on a persistent
background ``asyncio`` loop with one shared concurrency semaphore, scores each completed prompt group immediately via
the colocated ``RewardWorker`` without blocking other in-flight prompts, and keeps all bulk trajectories
in worker memory until ``take_groups`` hands the selected update's trajectories straight to ``replay``.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from traceback import format_tb
from typing import Any

import httpx

from cosmos_framework.posttrain.checkpoint.single_turn import pack_stream_shard, unpack_stream_shard
from cosmos_framework.posttrain.config.build import replica_coords
from cosmos_framework.posttrain.control.termination import CollectionPreempted, TerminationWatch
from cosmos_framework.posttrain.data.packer.agent import served_single_turn_trajectory
from cosmos_framework.posttrain.data.packer.base import DataPacker
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig, ServiceHandle
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.sampling import SingleTurnSamplingContract
from cosmos_framework.posttrain.roles.rollout.serving.single_turn import (
    _plan_draw,
    _stream_single_turn,
    encode_single_turn_prompt,
    row_versions,
    sample_version_bounds,
)
from cosmos_framework.posttrain.roles.rollout.serving.types import SINGLE_TURN_ENDPOINT, JsonObject
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    TokenVersionBounds,
    merge_version_bounds,
)
from cosmos_framework.posttrain.roles.rollout.validation import rollout_packer_semantics_identity
from cosmos_framework.posttrain.schema import FINAL_REWARD_KEY, ObsBundle, Trajectory
from cosmos_framework.posttrain.utils.batch_stats import IdleRewardReport, RewardBatchStats
from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

_TRANSIENT_HTTP_STATUSES = frozenset({500, 502, 503, 504})
_FATAL_PUBLICATION_MARKERS = ("publication_failed", "publication_timeout")
_TRANSIENT_RETRY_DELAYS_S = (0.5, 1.5, 3.0)


def _is_transient_sibling_error(error: BaseException) -> bool:
    """True when one stateless single-turn HTTP request hit a retryable transport or 5xx blip (never fatal publication failure)."""
    if isinstance(error, httpx.TransportError):
        return True
    if isinstance(error, httpx.HTTPStatusError) and error.response.status_code in _TRANSIENT_HTTP_STATUSES:
        detail = " ".join(getattr(error, "__notes__", ())) + " " + str(error)
        return not any(marker in detail for marker in _FATAL_PUBLICATION_MARKERS)
    return False


def _detach_draw_error(error: BaseException) -> BaseException:
    """Preserve worker diagnostics without letting a retained future pin gather results or prompt closures."""
    pending = [error]
    while pending:
        current = pending.pop()
        if current.__traceback__ is not None:
            current.add_note("Single-turn worker traceback:\n" + "".join(format_tb(current.__traceback__)))
            current.__traceback__ = None
            pending.extend(cause for cause in (current.__cause__, current.__context__) if cause is not None)
    return error


def member_summaries(
    rows: list[Trajectory], *, mask_truncated_completions: bool, fallback: tuple[int, int]
) -> list[dict[str, Any]]:
    """One version summary per answer of a scored prompt group, in answer order: its sampled bounds and the bounds of
    the tokens it trains (``TokenVersionBounds`` as JSON, ``None`` when it trains none).

    Both are read from the rows alone, so the summaries rebuilt from a checkpoint shard equal the live ones. An answer
    without versioned spans (nothing sampled) takes the group's ``fallback`` bounds, which leaves them unchanged."""
    summaries = []
    for index, row in enumerate(rows):
        sampled, trained_versions = row_versions(row, mask_truncated_completions=mask_truncated_completions)
        oldest, newest = sampled or fallback
        summaries.append(
            {
                "index": index,
                "oldest_version": oldest,
                "newest_version": newest,
                "trained_versions": None if trained_versions is None else trained_versions.to_json(),
            }
        )
    return summaries


def group_trained_versions(members: list[dict[str, Any]]) -> TokenVersionBounds | None:
    """The bounds of the tokens a prompt group trains on: over its answers that train any; ``None`` when none does."""
    return merge_version_bounds(TokenVersionBounds.from_json(member["trained_versions"]) for member in members)


@dataclass
class _ReadyPromptGroup:
    rows: list[Trajectory]
    report: RewardBatchStats
    oldest_version: int
    newest_version: int
    obs: ObsBundle | None = None
    trained_versions: TokenVersionBounds | None = None


def _scalar_reward(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, dict):
        val = raw.get(FINAL_REWARD_KEY)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _extract_group_rewards(rows: list[Trajectory]) -> list[float]:
    return [
        val for traj in rows if traj.transitions and (val := _scalar_reward(traj.transitions[0].reward)) is not None
    ]


def _sample_version_token_counts(sample: JsonObject) -> dict[int, int]:
    counts: dict[int, int] = {}
    spans = sample.get("weight_version_spans")
    if isinstance(spans, list):
        for span in spans:
            if not isinstance(span, dict):
                continue
            ver = span.get("weight_version")
            start, end = span.get("start"), span.get("end")
            if type(ver) is int and type(start) is int and type(end) is int and end > start:
                counts[ver] = counts.get(ver, 0) + (end - start)
    return counts


class SingleTurnProducer:
    """One background thread per producer: a synchronous draw or the persistent async GRPO pool."""

    def __init__(
        self,
        service_path: str,
        rollout_packer: DataPacker | None,
        reward_worker: Any | None = None,
    ) -> None:
        payload = json.loads(Path(service_path).read_text())
        self.proxy = payload["proxy"]
        self.runtime = RuntimeConfig(**payload["runtime"])
        self.rollout_packer = rollout_packer
        self.reward_worker = reward_worker

        self._state_lock = threading.Lock()
        self._batch: Future[list[Trajectory]] | None = None
        self._responses: list[Trajectory] = []
        self._ready: dict[str, _ReadyPromptGroup] = {}
        self._inflight_obs: dict[str, ObsBundle] = {}
        self._inflight_tasks: dict[str, asyncio.Task[None]] = {}
        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._last_report: RewardBatchStats | IdleRewardReport | None = None

        self._pool_running = False
        self._stopping = False
        self._group_size = 1
        self._mask_truncated_completions = False
        self._watch: TerminationWatch | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._http: httpx.AsyncClient | None = None
        self._client: SessionClient | None = None
        self._identity: JsonObject | None = None
        self._collect_routes = False
        self._limit: asyncio.Semaphore | None = None
        self._resident: asyncio.Semaphore | None = None
        self._uploading: asyncio.Semaphore | None = None
        self._packer_exec: ThreadPoolExecutor | None = None
        self._upload_exec: ThreadPoolExecutor | None = None
        self._score_exec: ThreadPoolExecutor | None = None
        self._generate_url = ""
        self._contract: SingleTurnSamplingContract | None = None
        self._sampler_top_k = int(self.proxy.get("sampler_top_k", 0))
        self._expected_logprobs_mode = SingleTurn.logprobs_mode(self._sampler_top_k)

    # ------------------------------------------------------------------ fixed-version draw

    @property
    def batch_active(self) -> bool:
        return self._batch is not None

    def start_batch(self, draw: Callable[..., list[Trajectory]]) -> None:
        """Run the role's pinned ``generate_single_turn`` without occupying its serial RPC thread."""
        if self._thread is not None:
            raise RuntimeError("single-turn producer already running")
        self._stopping = False
        self._watch = None  # synchronous preemption remains at the committed step boundary
        batch: Future[list[Trajectory]] = Future()

        def publish(row: Trajectory) -> None:
            with self._state_lock:
                self._responses.append(row)

        def run() -> None:
            try:
                batch.set_result(draw(on_response=publish, check_cancelled=self._check_running))
            except BaseException as error:
                if self._stopping and isinstance(error, asyncio.CancelledError):
                    batch.cancel()
                else:
                    batch.set_exception(_detach_draw_error(error))

        thread = threading.Thread(target=run, name="single-turn-draw", daemon=True)
        thread.start()
        self._thread, self._batch = thread, batch

    def poll_batch(self) -> tuple[bool, bool]:
        """Report (responses available, draw complete), surfacing draw failures before collection."""
        if self._batch is None:
            raise RuntimeError("no active single-turn draw")
        # Read completion first: a terminal poll must see the final response, even if it just arrived.
        done = self._batch.done()
        if done:
            self._batch.result()
        with self._state_lock:
            return bool(self._responses), done

    def take_ready(self) -> list[Trajectory]:
        """Drain only the completion queue. The ordered result retains the materialized rows."""
        with self._state_lock:
            rows, self._responses = self._responses, []
        return rows

    def collect_batch(self) -> list[Trajectory]:
        """A second actor return packs independent bulk references for whole-group reward."""
        if self._batch is None or not self._batch.done() or self._responses:
            raise RuntimeError("single-turn draw has unfinished or unsubmitted responses")
        try:
            return self._batch.result()
        finally:
            self.cancel_batch()

    def cancel_batch(self) -> None:
        """Drain live requests and prepared inputs before the role can reuse the packer or stop the service."""
        if self._batch is not None:
            self._stopping = True
            assert self._thread is not None
            self._thread.join()
            self._thread = None
            self._batch = None
            self._responses.clear()

    # ------------------------------------------------------------------ streaming pool lifecycle

    def start_pool(
        self,
        connection: ServiceHandle,
        *,
        group: int,
        max_concurrent: int | None = None,
        cancel_on_preemption: bool = False,
        mask_truncated_completions: bool = False,
    ) -> None:
        """Start the persistent background event loop and HTTP/scoring pools for per-prompt streaming.

        ``mask_truncated_completions`` (``rl.mask_truncated_completions``) only shapes the training-version evidence:
        a truncated answer the loss masks trains no token."""
        if self._pool_running:
            return
        if self.batch_active:
            raise RuntimeError("single-turn producer already running")
        if self.rollout_packer is None:
            raise ValueError("async streaming single-turn producer requires a recipe rollout_packer")
        if type(group) is not int or group < 1:
            raise ValueError(f"group must be a positive integer, got {group!r}")

        concurrency = max(
            1,
            int(max_concurrent) if max_concurrent is not None else (self.runtime.max_num_seqs or max(32, group * 8)),
        )
        upload_workers = max(1, min(32, concurrency))

        self._group_size = group
        self._mask_truncated_completions = bool(mask_truncated_completions)
        self._stopping = False
        self._watch = TerminationWatch() if cancel_on_preemption else None
        self._contract = SingleTurnSamplingContract.from_recipe(self.proxy["sampling"])
        self._generate_url = connection.internal_url + SINGLE_TURN_ENDPOINT
        self._client = SessionClient(
            connection.proxy_url,
            connection.admin_token_file,
            connection.internal_url,
            request_timeout=connection.request_timeout,
        )
        self._identity = self._client.backend_identity()
        self._collect_routes = bool(self._identity.get("return_routed_experts"))
        self._packer_exec = ThreadPoolExecutor(max_workers=1)
        self._upload_exec = ThreadPoolExecutor(max_workers=upload_workers)
        self._score_exec = ThreadPoolExecutor(max_workers=1)

        ready_event = threading.Event()
        init_error: list[BaseException] = []

        def run_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            async def setup() -> None:
                self._limit = asyncio.Semaphore(concurrency)
                self._resident = asyncio.Semaphore((concurrency + group - 1) // group + 1)
                self._uploading = asyncio.Semaphore(upload_workers)
                self._http = httpx.AsyncClient(
                    timeout=httpx.Timeout(connection.request_timeout, read=None),
                    limits=httpx.Limits(
                        max_connections=concurrency,
                        max_keepalive_connections=concurrency,
                        # Keep client-side idle expiry strictly below uvicorn's 5s default so reused sockets
                        # never race server-side keep-alive teardown under high 64N-128N concurrency.
                        keepalive_expiry=3.0,
                    ),
                )

            try:
                loop.run_until_complete(setup())
            except BaseException as error:  # noqa: BLE001
                init_error.append(error)
                ready_event.set()
                loop.close()
                return
            ready_event.set()
            try:
                loop.run_forever()
            finally:
                loop.close()

        self._thread = threading.Thread(target=run_loop, name="single-turn-stream-pool", daemon=True)
        self._thread.start()
        ready_event.wait()
        if init_error:
            self._shutdown_executors()
            raise init_error[0]
        self._pool_running = True

    def _shutdown_executors(self) -> None:
        for attr in ("_packer_exec", "_upload_exec", "_score_exec"):
            executor = getattr(self, attr)
            setattr(self, attr, None)
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    def stop_pool(self) -> None:
        """Cancel all in-flight prompt tasks, close HTTP connections, and join the background loop."""
        if not self._pool_running:
            return
        self._stopping = True
        self._pool_running = False
        loop = self._loop
        thread = self._thread
        if loop is not None and loop.is_running():

            async def drain_and_close() -> None:
                with self._state_lock:
                    tasks = list(self._inflight_tasks.values())
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if self._http is not None:
                    await self._http.aclose()
                    self._http = None

            future: Future[None] = asyncio.run_coroutine_threadsafe(drain_and_close(), loop)
            try:
                future.result(timeout=30.0)
            finally:
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=15.0)
        self._loop = None
        self._thread = None
        self._shutdown_executors()

    # ------------------------------------------------------------------ per-prompt generation & scoring

    def _check_running(self) -> None:
        if self._stopping:
            raise asyncio.CancelledError("single-turn streaming pool stopping")
        if self._watch is not None and (reason := self._watch.local_reason()):
            raise CollectionPreempted(reason)

    @asynccontextmanager
    async def _prepared_prompt(
        self, native_prompts: dict[str, ObsBundle]
    ) -> AsyncIterator[tuple[str | None, list[int] | None, tuple[str, ...], JsonObject | None]]:
        """Upload one multimodal prompt once for all siblings and release its server cache immediately after generation."""
        if not native_prompts:
            yield None, None, (), None
            return
        assert self._loop is not None
        assert self._client is not None
        assert self._resident is not None
        assert self._uploading is not None
        assert self._packer_exec is not None
        assert self._upload_exec is not None
        assert self.rollout_packer is not None

        prepared_key, native_obs = next(iter(native_prompts.items()))
        await self._resident.acquire()
        uploaded = False
        try:
            async with self._uploading:
                self._check_running()
                payload, videos = await self._loop.run_in_executor(
                    self._packer_exec,
                    lambda: encode_single_turn_prompt(
                        native_obs,
                        self.rollout_packer,
                        require_media_uuids=self.runtime.tensor_parallel_size > 1,
                    ),
                )
                self._check_running()
                uploaded = True
                expected_ids, expected_placeholders = await self._loop.run_in_executor(
                    self._upload_exec,
                    lambda: self._client.prepare_prompt_detail(
                        prepared_key, payload, replica=None, siblings=self._group_size
                    ),
                )
            yield prepared_key, expected_ids, videos, expected_placeholders
        finally:
            try:
                if uploaded:
                    await asyncio.to_thread(self._client.discard_prompt, prepared_key)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._resident.release()

    async def _generate_sibling(
        self,
        obs: ObsBundle,
        index: int,
        request: JsonObject,
        *,
        prepared_key: str | None,
        expected_ids: list[int] | None,
        videos: tuple[str, ...],
        expected_placeholders: JsonObject | None,
        launch_version: int,
        min_weight_version: int,
        check_running: Callable[[], None],
    ) -> tuple[Trajectory, int | None, int | None, dict[int, int]]:
        assert self._http is not None
        assert self._client is not None
        assert self._identity is not None
        assert self._limit is not None
        assert self._contract is not None

        sibling_expected_ids = expected_ids if prepared_key is not None else request.get("prompt_token_ids")
        async with self._limit:
            # Omit exact "weight_version" under retract so siblings admitted after a publication
            # advance cleanly instead of failing with HTTP 409 on stateless_relay.
            one_shot_body: JsonObject = {**request, "purpose": "training"}
            for attempt_idx in range(len(_TRANSIENT_RETRY_DELAYS_S) + 1):
                check_running()
                try:
                    request_id, sample = await _stream_single_turn(
                        self._http,
                        self._generate_url,
                        one_shot_body,
                        admin_token=self._client.admin_token,
                        obs_id=obs.id,
                        index=index,
                        prompt_key=prepared_key,
                        expected_ids=sibling_expected_ids,
                        expected_placeholders=expected_placeholders,
                        identity=self._identity,
                        collect_routes=self._collect_routes,
                        sampler_top_k=self._sampler_top_k,
                        check_running=check_running,
                    )
                    break
                except Exception as error:
                    if attempt_idx >= len(_TRANSIENT_RETRY_DELAYS_S) or not _is_transient_sibling_error(error):
                        raise
                    await asyncio.sleep(_TRANSIENT_RETRY_DELAYS_S[attempt_idx])
            check_running()
            oldest, newest = sample_version_bounds(sample)
            token_counts = _sample_version_token_counts(sample)
            upper = newest if newest is not None else launch_version
            traj = await asyncio.to_thread(
                served_single_turn_trajectory,
                obs,
                sample,
                submitted_prompt_ids=sibling_expected_ids,
                sample_index=index,
                session_id=request_id,
                weight_version=upper,
                min_weight_version=min_weight_version,
                sampling=self._contract,
                max_model_len=self.proxy["max_model_len"],
                expected_logprobs_mode=self._expected_logprobs_mode,
                prepared_prompt_id=prepared_key,
                sampler_top_k=self._sampler_top_k,
                frozen_video_uuids=videos,
            )
            return traj, oldest, newest, token_counts

    def _score_group_sync(self, trajs: list[Trajectory]) -> tuple[list[Trajectory], RewardBatchStats]:
        if self.reward_worker is None:
            raise RuntimeError("SingleTurnProducer streaming pool requires reward_worker to score completed prompts")
        scored = self.reward_worker.score_with_report(trajs)
        report = self.reward_worker.batch_stats()
        if not isinstance(report, RewardBatchStats):
            raise TypeError(f"expected RewardBatchStats for scored prompt group, got {type(report).__name__}")
        return scored, report

    async def _run_prompt_group(
        self,
        group_id: str,
        obs: ObsBundle,
        *,
        launch_version: int,
        min_weight_version: int,
    ) -> None:
        assert self._loop is not None
        assert self._score_exec is not None

        try:
            self._check_running()
            attempts, native_prompts, _ = _plan_draw(
                self.proxy["model"],
                [obs],
                group=self._group_size,
                sampling=self.proxy["sampling"],
                weight_version=launch_version,
                chunks=None,
                rollout_packer=self.rollout_packer,
            )
            async with self._prepared_prompt(native_prompts) as (
                prepared_key,
                expected_ids,
                videos,
                expected_placeholders,
            ):
                sibling_tasks = [
                    asyncio.create_task(
                        self._generate_sibling(
                            sibling_obs,
                            index,
                            request,
                            prepared_key=prepared_key,
                            expected_ids=expected_ids,
                            videos=videos,
                            expected_placeholders=expected_placeholders,
                            launch_version=launch_version,
                            min_weight_version=min_weight_version,
                            check_running=self._check_running,
                        )
                    )
                    for sibling_obs, index, request in attempts
                ]
                try:
                    sibling_results = await asyncio.gather(*sibling_tasks)
                except BaseException:
                    for task in sibling_tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*sibling_tasks, return_exceptions=True)
                    raise
            trajs = [item[0] for item in sibling_results]
            oldest_vals = [item[1] for item in sibling_results if item[1] is not None]
            newest_vals = [item[2] for item in sibling_results if item[2] is not None]
            oldest = min(oldest_vals) if oldest_vals else launch_version
            newest = max(newest_vals) if newest_vals else launch_version
            version_token_counts: dict[int, int] = {}
            for item in sibling_results:
                for ver, cnt in item[3].items():
                    version_token_counts[ver] = version_token_counts.get(ver, 0) + cnt

            self._check_running()
            scored, report = await self._loop.run_in_executor(self._score_exec, self._score_group_sync, trajs)
            if [row.id for row in scored] != [traj.id for traj in trajs]:
                raise RuntimeError(f"prompt group {group_id}: scoring returned rows out of answer order")
            # The reward stage's prefix filter changes what trains, so the evidence follows scoring.
            members = member_summaries(
                scored, mask_truncated_completions=self._mask_truncated_completions, fallback=(oldest, newest)
            )
            trained_versions = group_trained_versions(members)
            rewards = _extract_group_rewards(scored)
            completed_at = time.time()
            with self._state_lock:
                self._ready[group_id] = _ReadyPromptGroup(
                    rows=scored,
                    report=report,
                    oldest_version=oldest,
                    newest_version=newest,
                    obs=obs,
                    trained_versions=trained_versions,
                )
                self._inflight_obs.pop(group_id, None)
            self._events.put(
                {
                    "group_id": group_id,
                    "status": "completed",
                    "oldest_version": oldest,
                    "newest_version": newest,
                    "launch_version": launch_version,
                    "rewards": rewards,
                    "version_token_counts": version_token_counts,
                    "trained_versions": None if trained_versions is None else trained_versions.to_json(),
                    "members": members,
                    "completed_at": completed_at,
                }
            )
        except CollectionPreempted as error:
            self._events.put({"group_id": group_id, "status": "preempted", "preemption_reason": str(error)})
        except asyncio.CancelledError:
            pass
        except Exception as error:  # noqa: BLE001
            self._events.put({"group_id": group_id, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        finally:
            with self._state_lock:
                self._inflight_tasks.pop(group_id, None)

    # ------------------------------------------------------------------ driver RPC surface

    def _schedule_group(self, group_id: str, obs: ObsBundle, *, launch_version: int, min_weight_version: int) -> None:
        if not self._pool_running or self._loop is None:
            raise RuntimeError("SingleTurnProducer streaming pool is not running; call start_pool first")
        with self._state_lock:
            self._inflight_obs[group_id] = obs

        def start_task() -> None:
            assert self._loop is not None
            task = self._loop.create_task(
                self._run_prompt_group(
                    group_id, obs, launch_version=launch_version, min_weight_version=min_weight_version
                )
            )
            with self._state_lock:
                self._inflight_tasks[group_id] = task

        self._loop.call_soon_threadsafe(start_task)

    def submit_prompts(
        self,
        prompts: list[ObsBundle],
        group_ids: list[str],
        *,
        launch_version: int,
        min_weight_version: int = 0,
    ) -> None:
        """Schedule each ``(group_id, obs)`` independently on the background streaming pool without blocking."""
        if len(prompts) != len(group_ids):
            raise ValueError(f"prompts ({len(prompts)}) and group_ids ({len(group_ids)}) length mismatch")
        for obs, group_id in zip(prompts, group_ids, strict=True):
            self._schedule_group(group_id, obs, launch_version=launch_version, min_weight_version=min_weight_version)

    def resubmit_inflight(
        self,
        group_ids: list[str],
        *,
        launch_version: int,
        min_weight_version: int = 0,
    ) -> None:
        """Resubmit restored in-flight prompt observations after checkpoint recovery."""
        for group_id in group_ids:
            with self._state_lock:
                obs = self._inflight_obs.get(group_id)
            if obs is None:
                raise KeyError(f"restored in-flight prompt observation missing for {group_id}")
            self._schedule_group(group_id, obs, launch_version=launch_version, min_weight_version=min_weight_version)

    def poll_events(self, timeout_s: float = 0.0) -> list[dict[str, Any]]:
        """Drain lightweight completion/failure/preemption metadata events without blocking on tensors."""
        events: list[dict[str, Any]] = []
        if timeout_s > 0.0:
            try:
                events.append(self._events.get(timeout=timeout_s))
            except queue.Empty:
                return events
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break
        return events

    def take_groups(
        self,
        group_ids: list[str],
        *,
        consume_version: int,
        min_weight_version: int,
    ) -> list[Trajectory]:
        """Pop selected ready prompt groups, verify ``[min_weight_version, consume_version]``, and return scored rows."""
        self._last_report = None
        if not group_ids:
            self._last_report = IdleRewardReport()
            return []
        with self._state_lock:
            entries = []
            for gid in group_ids:
                entry = self._ready.pop(gid, None)
                if entry is None:
                    raise RuntimeError(f"selected single-turn prompt group {gid!r} is not ready on replica")
                entries.append((gid, entry))
        rows: list[Trajectory] = []
        reports: list[RewardBatchStats] = []
        for gid, entry in entries:
            # Aged by its oldest sampled answer, masked ones included (``rollout_buffer.version_drop_reason``), and
            # every sampled token must predate the consuming version.
            if not min_weight_version <= entry.oldest_version <= entry.newest_version <= consume_version:
                raise RuntimeError(
                    f"single-turn prompt group {gid!r} versions [{entry.oldest_version}, {entry.newest_version}] "
                    f"fall outside trainable window [{min_weight_version}, {consume_version}]"
                )
            for traj in entry.rows:
                for transition in traj.transitions:
                    transition.policy_info["weight_version"] = consume_version
            rows.extend(entry.rows)
            reports.append(entry.report)
        self._last_report = RewardBatchStats.merge(reports)
        return rows

    def last_report(self) -> RewardBatchStats | IdleRewardReport:
        """Consume the merged ``RewardBatchStats`` (or ``IdleRewardReport``) from the latest ``take_groups`` call."""
        if self._last_report is None:
            raise RuntimeError("no completed single-turn group report; take_groups must run first")
        report, self._last_report = self._last_report, None
        return report

    def requeue_groups(
        self,
        pairs: list[tuple[str, str]],
        *,
        launch_version: int,
        min_weight_version: int = 0,
    ) -> list[str]:
        """Re-submit stale ready prompt groups under fresh ``new_gid`` values; returns IDs actually requeued."""
        requeued: list[str] = []
        to_schedule: list[tuple[str, ObsBundle]] = []
        with self._state_lock:
            for old_gid, new_gid in pairs:
                entry = self._ready.pop(old_gid, None)
                obs = entry.obs if entry is not None else self._inflight_obs.pop(old_gid, None)
                if obs is not None:
                    to_schedule.append((new_gid, obs))
                    requeued.append(new_gid)
        for new_gid, obs in to_schedule:
            self._schedule_group(new_gid, obs, launch_version=launch_version, min_weight_version=min_weight_version)
        return requeued

    def discard_groups(self, group_ids: list[str]) -> None:
        """Drop evicted or stale prompt groups from worker memory and cancel any running tasks for them."""
        if not group_ids:
            return
        to_cancel: list[asyncio.Task[None]] = []
        with self._state_lock:
            for gid in group_ids:
                self._ready.pop(gid, None)
                self._inflight_obs.pop(gid, None)
                if (task := self._inflight_tasks.get(gid)) is not None:
                    to_cancel.append(task)
        if to_cancel and self._loop is not None and self._loop.is_running():
            for task in to_cancel:
                self._loop.call_soon_threadsafe(task.cancel)

    def checkpoint_stream_state(self, unconsumed_ids: list[str], *, group: int) -> tuple[str, bytes]:
        """Snapshot ready scored prompt groups and in-flight observations without stalling live tasks."""
        ready_snapshot: dict[str, tuple[list[Trajectory], RewardBatchStats, int, int]] = {}
        inflight_snapshot: dict[str, ObsBundle] = {}
        with self._state_lock:
            for gid in unconsumed_ids:
                if gid in self._ready:
                    entry = self._ready[gid]
                    ready_snapshot[gid] = (entry.rows, entry.report, entry.oldest_version, entry.newest_version)
                elif gid in self._inflight_obs:
                    inflight_snapshot[gid] = self._inflight_obs[gid]
        return pack_stream_shard(ready_snapshot, inflight_snapshot, replica=replica_coords()[0], group=group)

    def restore_stream_state(
        self, shard: tuple[str, bytes], *, mask_truncated_completions: bool = False
    ) -> tuple[dict[str, tuple[int, int, list[float], dict[str, int] | None]], list[str]]:
        """Restore ready scored prompt groups and in-flight observations; return lightweight metadata to the driver:
        each ready group's sampled bounds, its per-row rewards and its trained versions, rebuilt from the saved rows
        (the shard keeps no more)."""
        ready_map, inflight_map = unpack_stream_shard(shard, replica=replica_coords()[0])
        ready_meta: dict[str, tuple[int, int, list[float], dict[str, int] | None]] = {}
        with self._state_lock:
            for gid, (rows, report, oldest, newest) in ready_map.items():
                members = member_summaries(
                    rows, mask_truncated_completions=mask_truncated_completions, fallback=(oldest, newest)
                )
                trained_versions = group_trained_versions(members)
                obs = rows[0].transitions[0].obs if rows and rows[0].transitions else None
                self._ready[gid] = _ReadyPromptGroup(
                    rows=rows,
                    report=report,
                    oldest_version=oldest,
                    newest_version=newest,
                    obs=obs,
                    trained_versions=trained_versions,
                )
                ready_meta[gid] = (
                    oldest,
                    newest,
                    _extract_group_rewards(rows),
                    None if trained_versions is None else trained_versions.to_json(),
                )
            self._inflight_obs.update(inflight_map)
        return ready_meta, sorted(inflight_map)

    def checkpoint_packer_identity(self) -> str | None:
        """Bind pending VL prompt groups to their live processor. Text queues need no packer key."""
        if self.rollout_packer is None or isinstance(self.rollout_packer, DecoderOnlyLLMDataPacker):
            return None
        return canonical_json_sha256(
            rollout_packer_semantics_identity(self.rollout_packer), context="pending GRPO packer"
        )
