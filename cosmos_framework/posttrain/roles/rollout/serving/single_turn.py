# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Collect independent single-turn sessions through the shared rollout service."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar
from uuid import uuid4

import httpx

try:
    import orjson

    _loads = orjson.loads
except ImportError:
    _loads = json.loads

from cosmos_framework.posttrain.control.termination import CollectionPreempted, TerminationWatch
from cosmos_framework.posttrain.data.packer.agent import (
    agent_request,
    served_single_turn_trajectory,
    single_turn_trajectory,
)
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk
from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
from cosmos_framework.posttrain.roles.rollout.serving.config import ServiceHandle
from cosmos_framework.posttrain.roles.rollout.serving.packed_prompt import encode_packed_prompt
from cosmos_framework.posttrain.roles.rollout.serving.proxy import engine_records, extract_choice_evidence
from cosmos_framework.posttrain.roles.rollout.serving.sampling import (
    TRAINING_LOGPROBS_MODE,
    SamplingContract,
    SingleTurnSamplingContract,
)
from cosmos_framework.posttrain.roles.rollout.serving.sessions import EvidenceError
from cosmos_framework.posttrain.roles.rollout.serving.types import (
    DIRECT_AGENT,
    SINGLE_TURN_ENDPOINT,
    SINGLE_TURN_STREAM_HEADER,
    JsonObject,
)
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    TokenVersionBounds,
    check_weight_version_spans,
    span_version_bounds,
)
from cosmos_framework.posttrain.roles.rollout.validation import (
    isolated_validation_rng,
    seed_validation_rng,
    validation_generation_seed,
    validation_prompt_seed,
)
from cosmos_framework.posttrain.roles.vllm_request import pretokenize_validation_request, vllm_request_media_identity
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.schema.trajectory import is_length_truncated

if TYPE_CHECKING:
    from cosmos_framework.posttrain.data.packer.base import DataPacker
    from cosmos_framework.posttrain.roles.rollout.validation import ValidationRolloutContext


_Prepared = tuple[list[int], tuple[str, ...], JsonObject | None]
_Encode = Callable[[ObsBundle], tuple[bytes, tuple[str, ...]]]
_MEDIA_BLOCK_TYPES = frozenset(
    {"image", "image_url", "input_image", "video", "video_url", "input_video", "video_frames"}
)


def _is_media_free_obs(obs: ObsBundle) -> bool:
    """Fast check that an observation carries no image/video handles or multimodal message blocks."""
    reps = obs.representations
    if reps.get("image") or reps.get("images") or reps.get("video") or reps.get("videos"):
        return False
    raw_messages = reps.get("messages")
    if raw_messages is None:
        raw_messages = reps.get("prompt")
    if isinstance(raw_messages, dict):
        raw_messages = raw_messages.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, dict):
                if content.get("type") in _MEDIA_BLOCK_TYPES:
                    return False
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") in _MEDIA_BLOCK_TYPES:
                        return False
    return True


def _try_inline_tokenize(
    obs: ObsBundle,
    rollout_packer: DataPacker,
    validation: ValidationRolloutContext | None,
) -> list[int] | None:
    """Tokenize pure-text inputs locally (including text-only VLM rows) to avoid prepared-prompt uploads."""
    if isinstance(rollout_packer, DecoderOnlyLLMDataPacker):
        text = rollout_packer.get_rollout_input(obs)
        return list(rollout_packer.tokenizer.encode(text, add_special_tokens=True))
    if validation is not None or not _is_media_free_obs(obs):
        return None
    tokenizer = getattr(rollout_packer, "tokenizer", None)
    if tokenizer is None:
        return None
    shaped = rollout_packer.get_rollout_input(obs)
    if isinstance(shaped, str):
        return list(tokenizer.encode(shaped, add_special_tokens=True))
    if isinstance(shaped, dict) and not shaped.get("multi_modal_data") and not shaped.get("mm_processor_kwargs"):
        raw_ids = shaped.get("prompt_token_ids")
        if isinstance(raw_ids, list) and raw_ids and all(type(t) is int and t >= 0 for t in raw_ids):
            return list(raw_ids)
        prompt = shaped.get("prompt")
        if isinstance(prompt, str):
            return list(tokenizer.encode(prompt, add_special_tokens=True))
    return None


@asynccontextmanager
async def _registered_inputs(
    client: SessionClient,
    prompts: dict[str, ObsBundle],
    encode: _Encode,
    remaining: Counter[str],
    max_concurrent: int,
    replica: int | None,
    check_running: Callable[[], None],
) -> AsyncIterator[tuple[dict[str, asyncio.Task[_Prepared]], Callable[[str], Awaitable[None]]]]:
    """Upload each draw once and release its processed media as soon as the last sibling exits."""
    upload_workers = max(1, min(32, max_concurrent, len(prompts)))
    uploading = asyncio.Semaphore(upload_workers)
    loop = asyncio.get_running_loop()
    registrations: dict[str, asyncio.Task[_Prepared]] = {}
    submitted: set[str] = set()
    admitted: set[str] = set()
    # Fill the configured generation lanes and prefetch one more group. These permits cover
    # engine tensor residency from the start of preparation to the last sibling's DELETE.
    siblings = min(remaining.values(), default=1)
    resident = asyncio.Semaphore((max_concurrent + siblings - 1) // siblings + 1)

    async def release(key: str) -> None:
        # A group without a waiting sibling can abandon local work. Once the HTTP call starts
        # it can outlive cancellation, so wait for it before deleting the remote prompt.
        task = registrations[key]
        if key not in submitted:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        try:
            if key in submitted:
                await asyncio.to_thread(client.discard_prompt, key)
            del registrations[key]
        finally:
            if key in admitted:
                admitted.remove(key)
                resident.release()

    async def finish_sibling(key: str) -> None:
        remaining[key] -= 1
        if remaining[key] == 0:
            await release(key)

    if not prompts:
        yield registrations, finish_sibling
        return

    sibling_counts = dict(remaining)
    # One recipe packer and validation RNG per actor. Preserve the draw's packing order. A separate
    # upload pool bounds raw media residency and leaves the session control pool free during long uploads.
    with ThreadPoolExecutor(max_workers=1) as packer, ThreadPoolExecutor(max_workers=upload_workers) as uploads:

        async def register(key: str, obs: ObsBundle) -> _Prepared:
            await resident.acquire()
            admitted.add(key)
            async with uploading:
                check_running()
                payload, videos = await loop.run_in_executor(packer, encode, obs)
                check_running()
                submitted.add(key)
                ids, placeholders = await loop.run_in_executor(
                    uploads,
                    lambda: client.prepare_prompt_detail(
                        key, payload, replica=replica, siblings=sibling_counts.get(key, 1)
                    ),
                )
                return ids, videos, placeholders

        registrations.update({key: asyncio.create_task(register(key, obs)) for key, obs in prompts.items()})
        try:
            yield registrations, finish_sibling
        finally:
            # On shutdown a group that never acquired a permit has no server resources. Cancelling
            # those waiters also prevents additional uploads while draining the already held groups.
            for key, task in registrations.items():
                if key not in admitted:
                    task.cancel()
            released = await asyncio.gather(*(release(key) for key in tuple(registrations)), return_exceptions=True)
            for result in released:
                if isinstance(result, BaseException):
                    raise result


def _plan_draw(
    model: str,
    prompts: list[ObsBundle],
    *,
    group: int,
    sampling: JsonObject,
    weight_version: int | None,
    chunks: list[SampleChunk] | None,
    rollout_packer: DataPacker | None,
    validation: ValidationRolloutContext | None = None,
) -> tuple[list[tuple[ObsBundle, int, JsonObject]], dict[str, ObsBundle], Counter[str]]:
    """Assign sibling indexes, seeds and one prepared input per logical multimodal draw."""
    # Complete structural validation before any request creates a remote session.
    spans = chunks if chunks is not None else [SampleChunk(obs.id, 0, group, weight_version or 0) for obs in prompts]
    attempts: list[tuple[ObsBundle, int, JsonObject]] = []
    seen: set[tuple[str, int]] = set()
    native_prompts: dict[str, ObsBundle] = {}
    prompt_keys: dict[str, str] = {}
    inline_cache: dict[str, list[int] | None] = {}
    remaining: Counter[str] = Counter()
    for obs, chunk in zip(prompts, spans, strict=True):
        if not obs.id:
            raise ValueError("single-turn generation requires a nonempty ObsBundle.id")
        if chunk.prompt_id != obs.id or chunks is not None and chunk.version != weight_version:
            raise ValueError(f"prompt or weight version mismatch for {chunk}")
        if not 0 <= chunk.start < chunk.start + chunk.count <= group:
            raise ValueError(f"invalid sibling range for group of size {group}: {chunk}")
        if rollout_packer is None:
            request = agent_request(obs, model, sampling)
        else:
            # Only the recipe's packer interprets the observation. Reward can use other fields,
            # including raw media or metadata that never forms part of the model input.
            request = {
                "model": model,
                "messages": [{"role": "user", "content": ""}],
                **sampling,
                "stream": False,
                "n": 1,
            }
            if obs.id not in inline_cache:
                inline_cache[obs.id] = _try_inline_tokenize(obs, rollout_packer, validation)
            inline_tokens = inline_cache[obs.id]
            if inline_tokens is not None:
                request["prompt_token_ids"] = inline_tokens
            else:
                # Ray materializes distinct Python objects for chunks of the same source draw.
                # The spread dispatcher checks that the logical prompt ID is unique before it fans out.
                if obs.id not in prompt_keys:
                    key = prompt_keys[obs.id] = uuid4().hex
                    native_prompts[key] = obs
                remaining[prompt_keys[obs.id]] += chunk.count
                # The renderer receives the recipe's actual prompt, pixels and processor settings once per group.
                request["prepared_prompt_id"] = prompt_keys[obs.id]
        for index in range(chunk.start, chunk.start + chunk.count):
            key = (obs.id, index)
            if key in seen:
                raise ValueError(f"duplicate sibling assignment {key!r}")
            seen.add(key)
            parameters = request
            if validation is not None:
                parameters = request | {"seed": validation_generation_seed(validation.seed, obs.id, index)}
            elif "seed" in sampling and (group > 1 or chunks is not None):
                # vLLM expands SamplingParams(n=count, seed=s) into children seeded s + local_index.
                # Native spread generation first derives s from the entire assigned SampleChunk.
                base_seed = int(sampling["seed"])
                parent_seed = chunk.seed(base_seed) if chunks is not None else base_seed
                parameters = request | {"seed": parent_seed + index - chunk.start}
            attempts.append((obs, index, parameters))
    return attempts, native_prompts, remaining


_T = TypeVar("_T")


async def _await_while_running(coro: Awaitable[_T], check_running: Callable[[], None]) -> _T:
    """Await ``coro`` while polling ``check_running`` every 0.25 s and cancelling cleanly on exit."""
    pending: asyncio.Task[_T] = asyncio.create_task(coro)  # type: ignore[arg-type]
    try:
        while not pending.done():
            check_running()
            await asyncio.wait((pending,), timeout=0.25)
        return await pending
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


async def _stream_single_turn(
    http: httpx.AsyncClient,
    url: str,
    body: JsonObject,
    *,
    admin_token: str,
    obs_id: str,
    index: int,
    prompt_key: str | None,
    expected_ids: list[int] | None,
    expected_placeholders: JsonObject | None,
    identity: JsonObject,
    collect_routes: bool,
    sampler_top_k: int,
    check_running: Callable[[], None],
) -> tuple[str, JsonObject]:
    """Run one stateless inline single-turn generation over raw SSE pass-through and verify evidence locally."""
    headers = {
        "Authorization": "Bearer " + admin_token,
        SINGLE_TURN_STREAM_HEADER: "stream",
    }
    if prompt_key is not None:
        headers["X-Posttrain-Prompt-Id"] = prompt_key

    async def execute() -> tuple[str, JsonObject]:
        ids: list[int] = []
        probabilities: list[float | None] = []
        weight_version_spans: list[JsonObject] = []
        parts: list[str] = []
        finish_reason: str | None = None
        actual_prompt: list[int] | None = None
        sample_evidence: JsonObject = {}

        async with http.stream("POST", url, json=body, headers=headers) as response:
            if response.is_error:
                detail = (await response.aread()).decode("utf-8", errors="replace")
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as error:
                    error.add_note(f"Rollout {obs_id} sibling {index}: {detail[:1024]}")
                    raise
            request_id = response.headers.get("x-posttrain-request-id") or uuid4().hex
            raw_version = response.headers.get("x-posttrain-weight-version", "")
            admitted_version = int(raw_version) if raw_version else None
            weight_update_mode = response.headers.get("x-posttrain-weight-update-mode", "session_drain")
            expected_worker_id = response.headers.get("x-posttrain-engine-worker-id", "")
            raw_sampling = response.headers.get("x-posttrain-effective-sampling", "{}")
            effective_sampling = _loads(raw_sampling)
            upstream_streaming = response.headers.get("x-posttrain-upstream-streaming", "1") == "1"

            async for data in engine_records(response, streaming=upstream_streaming):
                chunk = _loads(data)
                if "error" in chunk:
                    raise RuntimeError(f"Engine error: {chunk['error']}")
                if not expected_worker_id or chunk.get("worker_id") != expected_worker_id:
                    raise EvidenceError("generation came from an unqualified Engine worker or unexpected replica")
                if chunk.get("prompt_token_ids") is not None:
                    actual_prompt = chunk["prompt_token_ids"]
                    if expected_ids is not None and actual_prompt != expected_ids:
                        raise EvidenceError("Engine actual prompt differs from submitted single-turn tokens")
                    if expected_placeholders and chunk.get("mm_placeholders") != expected_placeholders:
                        raise EvidenceError("Engine media positions differ from prepared features")
                for choice in chunk.get("choices", []):
                    if actual_prompt is None:
                        raise EvidenceError("Engine emitted output before actual prompt metadata")
                    _, ended = extract_choice_evidence(
                        choice,
                        ids,
                        probabilities,
                        weight_version_spans,
                        collect_routes=collect_routes,
                        sampler_top_k=sampler_top_k,
                        sample_evidence=sample_evidence,
                    )
                    parts.append(choice["text"])
                    if ended is not None:
                        finish_reason = ended

        if finish_reason is None or actual_prompt is None:
            raise RuntimeError(f"Rollout {obs_id} sibling {index}: engine stream ended without a terminal record")
        try:
            # The relay keeps no session: the versions are checked here, as Session.check does on the session path.
            check_weight_version_spans(weight_version_spans, len(ids), admitted_version)
        except ValueError as error:
            raise EvidenceError(f"Rollout {obs_id} sibling {index}: {error}") from error
        sample: JsonObject = {
            "session_id": request_id,
            "request_id": request_id,
            "task_id": obs_id,
            "sample_index": index,
            "prepared_prompt_id": prompt_key,
            "prompt_token_ids": actual_prompt,
            "output_token_ids": ids,
            "output_logprobs": probabilities,
            "weight_version_spans": weight_version_spans,
            "completion_text": "".join(parts),
            "finish_reason": finish_reason,
            "effective_sampling": effective_sampling,
            "resource_identity": identity,
            "weight_version": admitted_version,
            "weight_update_mode": weight_update_mode,
            **sample_evidence,
        }
        return request_id, sample

    return await _await_while_running(execute(), check_running)


@dataclass(frozen=True)
class RecordedDraw:
    """One non-inline chat request. The caller owns delivery while its session is still open."""

    obs_id: str
    index: int
    request: JsonObject
    purpose: Literal["training", "evaluation"]
    attempt_id: str

    @classmethod
    def training(
        cls,
        model: str,
        obs: ObsBundle,
        *,
        index: int,
        attempt_id: str,
        weight_version: int,
        sampling: SamplingContract,
        max_tokens: int,
        chat_template_kwargs: JsonObject,
    ) -> RecordedDraw:
        """Plan just this sibling. The service owns sampling defaults and engine RNG, never a request seed."""
        if type(weight_version) is not int or weight_version < 0:
            raise ValueError("recorded training requires a committed weight_version")
        [(_, _, request)], _, _ = _plan_draw(
            model,
            [obs],
            group=index + 1,
            sampling={
                "temperature": sampling.temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": chat_template_kwargs,
                "tool_choice": "none",
            },
            weight_version=weight_version,
            chunks=[SampleChunk(obs.id, index, 1, weight_version)],
            rollout_packer=None,
            validation=None,
        )
        return cls(obs.id, index, request, "training", attempt_id)

    @classmethod
    def evaluation(
        cls,
        model: str,
        obs: ObsBundle,
        *,
        index: int,
        attempt_id: str,
        max_tokens: int,
        chat_template_kwargs: JsonObject,
    ) -> RecordedDraw:
        """The proxy applies evaluation sampling, including for held-out draws at a committed version."""
        request = agent_request(
            obs, model, {"max_tokens": max_tokens, "chat_template_kwargs": chat_template_kwargs, "tool_choice": "none"}
        )
        return cls(obs.id, index, request, "evaluation", attempt_id)

    @property
    def metadata(self) -> JsonObject:
        return {
            "agent": DIRECT_AGENT,
            "purpose": self.purpose,
            "task_id": self.obs_id,
            "sample_index": self.index,
            "attempt_id": self.attempt_id,
        }

    async def post(
        self,
        http: httpx.AsyncClient,
        url: str,
        *,
        token: str,
        check_running: Callable[[], None],
    ) -> httpx.Response:
        """Submit one generation call while polling the shared failure/preemption watch."""
        response = await _await_while_running(
            http.post(url, json=self.request, headers={"Authorization": "Bearer " + token}),
            check_running,
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            error.add_note(f"Rollout {self.obs_id} sibling {self.index}: {response.text[:1024]}")
            raise
        check_running()
        return response


async def _materialize_single_turn(
    client: SessionClient,
    obs: ObsBundle,
    *,
    output: Path,
    sample_index: int,
    session_id: str,
    weight_version: int | None,
    contract: SamplingContract | None,
    max_model_len: int | None,
) -> Trajectory:
    await asyncio.to_thread(client.request, f"/{session_id}/seal")
    destination = output / session_id
    await asyncio.to_thread(client.fetch_trajectory, session_id, ("segments", "requests"), destination)
    return await asyncio.to_thread(
        single_turn_trajectory,
        obs,
        destination,
        sample_index=sample_index,
        weight_version=weight_version,
        sampling=contract,
        max_model_len=max_model_len,
    )


def encode_single_turn_prompt(
    obs: ObsBundle,
    rollout_packer: DataPacker,
    *,
    require_media_uuids: bool = False,
    validation: ValidationRolloutContext | None = None,
) -> tuple[bytes, tuple[str, ...]]:
    """Pack one single-turn observation for proxy prompt preparation and return ``(payload, video_uuids)``."""
    with isolated_validation_rng(enabled=validation is not None):
        if validation is not None:
            seed_validation_rng(validation_prompt_seed(validation.seed, obs.id))
        shaped = rollout_packer.get_rollout_input(obs)
        if validation is not None:
            shaped = pretokenize_validation_request(shaped, rollout_packer.tokenizer)
    if isinstance(shaped, str):
        shaped = {"prompt": shaped}
    identity = vllm_request_media_identity(
        shaped, context="single-turn serving", require_all_content_uuids=require_media_uuids
    )
    videos = tuple(identity["multi_modal_uuids"].get("video", ()))
    return encode_packed_prompt(shaped), videos


def row_versions(
    row: Trajectory, *, mask_truncated_completions: bool
) -> tuple[tuple[int, int] | None, TokenVersionBounds | None]:
    """A scored single-turn row's sampled bounds (``None`` without versioned spans) and the bounds of the tokens its
    loss trains: the completion after the reward stage's ignored prefix (the packer's mask), none at all for an empty
    completion or, under ``rl.mask_truncated_completions``, one the engine cut at its token budget."""
    transition = row.transitions[0]
    spans = transition.policy_info.get("weight_version_spans") or []
    versions = [span["weight_version"] for span in spans if type(span.get("weight_version")) is int]
    sampled = (min(versions), max(versions)) if versions else None
    if mask_truncated_completions and is_length_truncated(transition.policy_info):
        return sampled, None
    completion = spans[-1]["end"] if spans else 0
    ignored = int(transition.algo_extra.get("n_ignore_prefix_tokens", 0))
    return sampled, span_version_bounds(spans, [(ignored, completion)])


def sample_version_bounds(sample: JsonObject) -> tuple[int | None, int | None]:
    """Return ``(oldest, newest)`` integer weight versions from one inline single-turn sample."""
    oldest: int | None = None
    newest: int | None = None
    spans = sample.get("weight_version_spans")
    if isinstance(spans, list):
        for span in spans:
            ver = span.get("weight_version") if isinstance(span, dict) else None
            if type(ver) is int:
                oldest = ver if oldest is None else min(oldest, ver)
                newest = ver if newest is None else max(newest, ver)
    admitted = sample.get("weight_version")
    if oldest is None and type(admitted) is int:
        oldest = admitted
    if newest is None and type(admitted) is int:
        newest = admitted
    return oldest, newest


def generate_single_turn(
    connection: ServiceHandle,
    prompts: list[ObsBundle],
    *,
    group: int,
    output: Path,
    sampling: JsonObject,
    weight_version: int | None,
    min_weight_version: int | None = None,
    watch: TerminationWatch | None,
    max_concurrent: int = 32,
    max_model_len: int | None = None,
    rollout_packer: DataPacker | None = None,
    require_media_uuids: bool = False,
    sampler_top_k: int = 0,
    replica: int | None = None,
    expected_logprobs_mode: str = TRAINING_LOGPROBS_MODE,
    chunks: list[SampleChunk] | None = None,
    validation: ValidationRolloutContext | None = None,
    on_response: Callable[[Trajectory], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> list[Trajectory]:
    """Return siblings in input/range order, preserving dataset observations for reward providers.

    A committed version selects training evidence. Held-out validation verifies its pinned version
    too, but uses evaluation sessions so each sample can use its declared validation sampling.
    ``on_response`` sees each verified inline training row before sibling or media cleanup barriers.
    """
    if type(group) is not int or group < 1 or max_concurrent < 1:
        raise ValueError("group and max_concurrent must be positive integers")
    if chunks is None and len({obs.id for obs in prompts}) != len(prompts):
        raise ValueError("generate requires distinct ObsBundle.id values within the batch")
    training = weight_version is not None and validation is None
    if on_response is not None and (not training or min_weight_version is not None or rollout_packer is None):
        raise ValueError("response streaming requires an exact-version single-turn training draw")
    contract = None
    if training:
        if sampler_top_k:
            expected_logprobs_mode = TRAINING_LOGPROBS_MODE
        contract = (
            SingleTurnSamplingContract.from_recipe(sampling)
            if rollout_packer is not None or expected_logprobs_mode == "raw_logprobs"
            else SamplingContract.from_service(sampling)
        )
    if training and (max_model_len is None or max_model_len < 1):
        raise ValueError("training requires a positive max_model_len")
    attempts, native_prompts, remaining = _plan_draw(
        connection.model,
        prompts,
        group=group,
        sampling=sampling,
        weight_version=weight_version,
        chunks=chunks,
        rollout_packer=rollout_packer,
        validation=validation,
    )
    if not attempts:
        return []

    if native_prompts and connection.max_num_seqs is not None:
        max_concurrent = min(max_concurrent, connection.max_num_seqs)
    client = SessionClient(
        connection.proxy_url,
        connection.admin_token_file,
        connection.internal_url,
        request_timeout=connection.request_timeout,
    )

    def encode(obs: ObsBundle) -> tuple[bytes, tuple[str, ...]]:
        assert rollout_packer is not None
        return encode_single_turn_prompt(
            obs, rollout_packer, require_media_uuids=require_media_uuids, validation=validation
        )

    # The recipe's packer delivers live samples; generic direct clients retain the session archive.
    inline = rollout_packer is not None
    generate_url = connection.internal_url + (SINGLE_TURN_ENDPOINT if inline else "/v1/chat/completions")

    async def collect() -> list[Trajectory]:
        limit = asyncio.Semaphore(max_concurrent)
        failures: list[Exception] = []

        def check_running() -> None:
            if failures:
                raise asyncio.CancelledError("another single-turn session failed")
            if check_cancelled is not None:
                check_cancelled()
            if watch is not None and (reason := watch.local_reason()):
                raise CollectionPreempted(reason)

        identity: JsonObject | None = None
        collect_routes = False
        if inline:
            identity = await asyncio.to_thread(client.backend_identity)
            collect_routes = training and bool(identity.get("return_routed_experts"))

        async with (
            _registered_inputs(client, native_prompts, encode, remaining, max_concurrent, replica, check_running) as (
                registrations,
                finish_sibling,
            ),
            # The proxy enforces the backend timeout and the termination watch cancels this request.
            # Keep persistent connections equal to max_concurrent to eliminate per-request TCP churn.
            httpx.AsyncClient(
                timeout=httpx.Timeout(connection.request_timeout, read=None),
                limits=httpx.Limits(
                    max_connections=max_concurrent,
                    max_keepalive_connections=max_concurrent,
                    keepalive_expiry=20.0,
                ),
            ) as http,
        ):

            async def run(obs: ObsBundle, index: int, request: JsonObject) -> Trajectory:
                prompt_key = request.get("prepared_prompt_id")
                try:
                    expected_ids, videos, expected_placeholders = (
                        await asyncio.shield(registrations[prompt_key])
                        if prompt_key is not None
                        else (request.get("prompt_token_ids"), (), None)
                    )
                    async with limit:
                        check_running()
                        if inline:
                            assert identity is not None
                            one_shot_body: JsonObject = {
                                **request,
                                "purpose": "training" if training else "evaluation",
                            }
                            # Exact-version sync generation pins weight_version on the proxy (HTTP 409 on drift);
                            # retract window mode omits it so siblings stay admitted across weight publications.
                            if weight_version is not None and min_weight_version is None:
                                one_shot_body["weight_version"] = weight_version
                            if prompt_key is None and replica is not None:
                                one_shot_body["rollout_replica"] = replica
                            request_id, sample = await _stream_single_turn(
                                http,
                                generate_url,
                                one_shot_body,
                                admin_token=client.admin_token,
                                obs_id=obs.id,
                                index=index,
                                prompt_key=prompt_key,
                                expected_ids=expected_ids,
                                expected_placeholders=expected_placeholders,
                                identity=identity,
                                collect_routes=collect_routes,
                                sampler_top_k=sampler_top_k if training else 0,
                                check_running=check_running,
                            )
                            check_running()
                            row = await asyncio.to_thread(
                                served_single_turn_trajectory,
                                obs,
                                sample,
                                submitted_prompt_ids=expected_ids,
                                sample_index=index,
                                session_id=request_id,
                                weight_version=weight_version,
                                min_weight_version=min_weight_version,
                                sampling=contract,
                                max_model_len=max_model_len,
                                expected_logprobs_mode=expected_logprobs_mode,
                                prepared_prompt_id=prompt_key,
                                sampler_top_k=sampler_top_k if training else 0,
                                frozen_video_uuids=videos,
                            )
                            if on_response is not None:
                                check_running()
                                on_response(row)
                            return row
                        draw = RecordedDraw(
                            obs.id, index, request, "training" if training else "evaluation", uuid4().hex
                        )
                        async with client.single_turn_session(draw.metadata, inline=False) as (session_id, token):
                            await draw.post(http, generate_url, token=token, check_running=check_running)
                            return await _materialize_single_turn(
                                client,
                                obs,
                                output=output,
                                sample_index=index,
                                session_id=session_id,
                                weight_version=weight_version,
                                contract=contract,
                                max_model_len=max_model_len,
                            )
                except Exception as error:
                    failures.append(error)
                    raise
                finally:
                    if prompt_key is not None:
                        try:
                            await finish_sibling(prompt_key)
                        except Exception as error:
                            failures.append(error)
                            raise

            # Let every open session release its resources before returning a worker to the publisher.
            results = await asyncio.gather(*(run(*attempt) for attempt in attempts), return_exceptions=True)
        if failures:
            # Concurrent SIGTERM should not convert an actual inference or delivery failure into a clean stop.
            raise next((error for error in failures if not isinstance(error, CollectionPreempted)), failures[0])
        trajectories = []
        for result in results:
            if isinstance(result, BaseException):
                raise result
            if validation is not None:
                result.transitions[0].policy_info["validation_step"] = validation.model_step
            trajectories.append(result)
        return trajectories

    return asyncio.run(collect())
