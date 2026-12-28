# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU contracts for the rank-local decoded-image HPSv3 adapter."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.posttrain.algorithm.reward import BoundRewardProvider, RewardProviderResult
from cosmos_framework.posttrain.config.rl import (
    ImageRewardConfig,
    ImageRewardGatewayConfig,
    NFTVisualizationConfig,
    RewardRequestSchedulingConfig,
)
from cosmos_framework.posttrain.roles.reward.image import (
    HTTPImageRewardClient,
    ImageRewardProvider,
    ImageRewardRequest,
    build_image_reward_provider,
)
from cosmos_framework.posttrain.roles.reward.image_gateway import ChatImageRewardClient, build_image_reward_client
from cosmos_framework.posttrain.roles.reward.scheduling import RequestScheduler
from cosmos_framework.posttrain.roles.reward.video import (
    VideoRewardError,
    VideoRewardResult,
    _HTTPResponse,
    reward_scoring_identity,
)
from cosmos_framework.posttrain.roles.reward.worker import RewardWorker
from cosmos_framework.posttrain.schema import (
    WFM_CONDITIONING_KEY,
    MetricContribution,
    ObsBundle,
    Status,
    Trajectory,
    Transition,
    WFMConditioningInput,
)


def _config(**overrides: object) -> ImageRewardConfig:
    values: dict[str, object] = {
        "provider_revision": "hpsv3-model-2026-08",
        "poll_interval_s": 0.001,
    }
    values.update(overrides)
    return ImageRewardConfig(**values)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("response_model", [None, 1, " pickscore", "pickscore "])
def test_image_gateway_response_model_rejects_invalid_names(response_model: object) -> None:
    with pytest.raises(ValueError, match="trimmed string"):
        ImageRewardGatewayConfig(model="PickScore", response_model=cast(str, response_model))
    with pytest.raises(ValueError, match="requires a request model"):
        ImageRewardGatewayConfig(response_model="pickscore")


def _trajectory(*, modality: str = "image") -> Trajectory:
    conditioning = WFMConditioningInput(
        id="prompt-a",
        template_identity="image-reward-test-template-a",
        model_batch={"images": [[torch.zeros((3, 720, 720))]]},
        prompt="a red cube",
        modality=cast(Literal["image", "video"], modality),
    )
    return Trajectory(
        transitions=[
            Transition(
                obs=ObsBundle(
                    representations={WFM_CONDITIONING_KEY: conditioning},
                    id=conditioning.id,
                ),
                action=torch.zeros((1, 4, 1, 2, 2)),  # [1,C,T,H,W]
                policy_info={"seed": 7, "weight_version": 3},
                done=True,
            )
        ],
        id="sample-a",
        group_id=conditioning.id,
        status=Status.COMPLETED,
    )


class _PixelDecoder:
    output_range: str = "neg_one_to_one"

    def __init__(self, *, frames: int = 1, values: tuple[float, float, float] = (-1.0, 0.0, 1.0)) -> None:
        self.frames = frames
        self.values = values
        self.calls = 0

    def __call__(self, latents: list[torch.Tensor]) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        assert len(latents) == 1
        self.calls += 1
        values = torch.tensor(self.values).reshape(1, 1, 1, 1, 3)  # [1,1,1,1,W=3]
        return values.expand(1, 3, self.frames, 1, 3).clone()


def _image_group(count: int) -> list[Trajectory]:
    """Share immutable conditioning, not reward-owned transition state."""
    base = _trajectory()
    return [
        replace(base, id=f"sample-{index}", transitions=[replace(base.transitions[0], algo_extra={})])
        for index in range(count)
    ]


class _CaptureClient:
    poll_attempts: int = 1
    transport_retries: int = 0

    def __init__(self, score: float = 2.0) -> None:
        self.score_value = score
        self.requests: list[ImageRewardRequest] = []

    def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
        assert deadline_monotonic > time.monotonic()
        self.requests.append(request)
        return VideoRewardResult(
            score=self.score_value,
            service_id="service-a",
        )


class _FaultClient:
    poll_attempts: int = 1
    transport_retries: int = 0

    def __init__(self, failure: str) -> None:
        self.failure = failure

    def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
        assert deadline_monotonic > time.monotonic()
        del request
        return VideoRewardResult(
            score=cast(float, True if self.failure == "bool" else float("nan")),
            service_id="service-a",
        )


def _evaluate(provider: BoundRewardProvider, trajectory: Trajectory) -> RewardProviderResult:
    request = provider.prepare_group([trajectory])
    result = provider.evaluate_prepared_group(request)
    [item] = result.items
    return item.result


@pytest.mark.L0
@pytest.mark.CPU
def test_hpsv3_image_reward_decodes_once_and_sends_exact_uint8_payload() -> None:
    decoder = _PixelDecoder()
    client = _CaptureClient(score=100.0)
    provider = build_image_reward_provider(_config(), client, decoder, run_id="run-a")

    result = _evaluate(provider, _trajectory())

    assert result.terms == {"task": 50.0}
    assert provider.provider_revision == "hpsv3-model-2026-08"
    assert decoder.calls == 1
    [request] = client.requests
    assert request.image.dtype is torch.uint8
    assert request.image.device.type == "cpu"
    assert tuple(request.image.shape) == (1, 1, 3, 3)
    assert request.image[0, 0, 0].tolist() == [0, 0, 0]
    assert request.image[0, 0, 1].tolist() == [128, 128, 128]
    assert request.image[0, 0, 2].tolist() == [255, 255, 255]

    assert "image_gateway" not in provider.semantic_identity
    identities = []
    for quantization, expected_midpoint in (("round", 128), ("truncate", 127)):
        gateway_client = _CaptureClient(score=0.0)
        gateway_provider = build_image_reward_provider(
            _config(image_gateway=ImageRewardGatewayConfig(model="pickscore", pixel_quantization=quantization)),
            gateway_client,
            _PixelDecoder(),
            run_id="run-a",
        )
        assert _evaluate(gateway_provider, _trajectory()).terms == {"task": 0.0}
        [gateway_request] = gateway_client.requests
        assert gateway_request.image[0, 0, 1].tolist() == [expected_midpoint] * 3  # [RGB]
        assert gateway_provider.semantic_identity["image_gateway"] == {
            "model": "pickscore",
            "pixel_quantization": quantization,
            "score_divisor": 1.0,
        }
        identities.append(gateway_provider.identity_hash)
    assert identities[0] != identities[1]


@pytest.mark.L0
@pytest.mark.CPU
def test_image_reward_visualization_captures_bounded_best_and_worst_jpegs() -> None:
    class _ScoredClient(_CaptureClient):
        def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
            assert deadline_monotonic > time.monotonic()
            score = {"sample-0": 18.0, "sample-1": 22.0, "sample-2": 20.0}[request.sample_id]
            return VideoRewardResult(score=score, service_id=request.sample_id)

    trajectories = _image_group(3)
    for trajectory in trajectories:
        trajectory.transitions[-1].policy_info["weight_version"] = 0
    provider = build_image_reward_provider(
        _config(image_gateway=ImageRewardGatewayConfig(model="PickScore", response_model="pickscore")),
        _ScoredClient(),
        _PixelDecoder(),
        run_id="visualization-test",
        visualization=NFTVisualizationConfig(
            enabled=True,
            every_n=10,
            prompt_groups=1,
            samples_per_prompt=2,
            jpeg_quality=90,
        ),
    )

    provider.evaluate_prepared_group(provider.prepare_group(trajectories))
    previews = provider.pop_visualization_previews()

    assert [(preview.selection, preview.sample_id, preview.raw_score) for preview in previews] == [
        ("worst", "sample-0", 18.0),
        ("best", "sample-1", 22.0),
    ]
    assert all(preview.model_step == 1 and preview.rank == 0 and preview.prompt_group == 0 for preview in previews)
    assert all(Image.open(io.BytesIO(preview.jpeg)).size == (3, 1) for preview in previews)
    assert provider.pop_visualization_previews() == ()


@pytest.mark.L0
@pytest.mark.CPU
def test_image_gateway_response_alias_changes_provider_resume_identity() -> None:
    identities: set[str] = set()
    unchanged_identity: dict[str, object] | None = None
    for response_model in ("", "pickscore", "pickscore-v2"):
        provider = build_image_reward_provider(
            _config(
                provider_name="pickscore",
                score_key="pickscore",
                provider_revision="pickscore-test-pinned-revision",
                image_gateway=ImageRewardGatewayConfig(model="PickScore", response_model=response_model),
            ),
            _CaptureClient(),
            _PixelDecoder(),
            run_id="run-a",
        )
        identity = dict(provider.semantic_identity)
        gateway_record = identity["image_gateway"]
        assert isinstance(gateway_record, Mapping)
        gateway_identity = dict(gateway_record)
        if response_model:
            assert gateway_identity.pop("response_model") == response_model
        else:
            assert "response_model" not in gateway_identity
        identity["image_gateway"] = gateway_identity
        scoring = reward_scoring_identity(provider)
        assert type(scoring["image_gateway"]) is dict
        assert "request_scheduling" not in scoring
        if unchanged_identity is None:
            unchanged_identity = identity
        else:
            assert identity == unchanged_identity
        identities.add(provider.identity_hash)
    assert len(identities) == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_hpsv3_image_reward_clamps_finite_decoder_overshoot() -> None:
    client = _CaptureClient()
    provider = build_image_reward_provider(
        _config(),
        client,
        _PixelDecoder(values=(-1.5, 0.0, 1.5)),
        run_id="run-a",
    )

    _evaluate(provider, _trajectory())

    [request] = client.requests
    assert request.image[0, 0, 0].tolist() == [0, 0, 0]
    assert request.image[0, 0, 1].tolist() == [128, 128, 128]
    assert request.image[0, 0, 2].tolist() == [255, 255, 255]


@pytest.mark.L0
@pytest.mark.CPU
def test_grouped_image_gateway_correlates_concurrent_scores_and_divides_in_fp32() -> None:
    barrier = threading.Barrier(2)
    completed: list[str] = []

    class _ConcurrentClient:
        poll_attempts: int = 0
        transport_retries: int = 0

        def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
            assert time.monotonic() < deadline_monotonic
            barrier.wait(timeout=5)
            completed.append(request.sample_id)
            score = 26.0031 if request.sample_id == "sample-a" else 26.0067
            return VideoRewardResult(score=score, service_id=request.sample_id)

    trajectories = [_trajectory(), _trajectory()]
    trajectories[1].id = "sample-b"
    provider = build_image_reward_provider(
        _config(
            image_gateway=ImageRewardGatewayConfig(model="PickScore", score_divisor=26),
            request_scheduling=RewardRequestSchedulingConfig(max_concurrency=2),
        ),
        _ConcurrentClient(),
        _PixelDecoder(),
        run_id="concurrent-test",
    )
    result = provider.evaluate_prepared_group(provider.prepare_group(trajectories))
    assert set(completed) == {"sample-a", "sample-b"}
    assert [item.trajectory_id for item in result.items] == ["sample-a", "sample-b"]
    for item, raw in zip(result.items, (26.0031, 26.0067), strict=True):
        expected = float(torch.tensor(raw, dtype=torch.float32) / 26)  # []
        assert item.result.terms["task"] == expected


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("count", "concurrency"), [(7, 2), (5000, 32)])
def test_image_gateway_rolling_admission_bounds_payloads_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch, count: int, concurrency: int
) -> None:
    actor_thread = threading.get_ident()
    live: weakref.WeakValueDictionary[int, torch.Tensor] = weakref.WeakValueDictionary()
    starts: dict[str, float] = {}
    completed: list[str] = []
    second_completed = threading.Event()
    original_request = ImageRewardProvider._request
    original_submit = ThreadPoolExecutor.submit
    retained_work_items: list[tuple[object, ...]] = []
    deadline_s = 10.0

    def retain_submit_arguments(
        executor: ThreadPoolExecutor,
        function: Callable[..., RewardProviderResult],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[RewardProviderResult]:
        # Model an executor that keeps completed work items alive after Future.done().
        retained_work_items.append((function, args, kwargs))
        return original_submit(executor, function, *args, **kwargs)

    def tracked_request(provider: ImageRewardProvider, trajectory: Trajectory) -> ImageRewardRequest:
        assert threading.get_ident() == actor_thread
        assert len(live) < concurrency
        starts[trajectory.id] = time.monotonic()
        request = original_request(provider, trajectory)
        live[len(starts)] = request.image
        return request

    monkeypatch.setattr(ImageRewardProvider, "_request", tracked_request)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", retain_submit_arguments)

    class _RollingClient:
        poll_attempts: int = 0
        transport_retries: int = 0

        def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
            assert threading.get_ident() != actor_thread
            # Every candidate gets its own decode-inclusive deadline, not the
            # group's start time or the time its worker begins HTTP work.
            assert deadline_monotonic <= starts[request.sample_id] + deadline_s
            assert deadline_monotonic > starts[request.sample_id] + deadline_s - 1.0
            if request.sample_id == "sample-0":
                assert second_completed.wait(timeout=5)
            completed.append(request.sample_id)
            if request.sample_id == "sample-1":
                second_completed.set()
            return VideoRewardResult(score=float(int(request.sample_id.split("-")[1]) % 10), service_id="rolling")

    decoder = _PixelDecoder()
    provider = build_image_reward_provider(
        _config(
            operation_timeout_s=deadline_s,
            total_deadline_s=deadline_s,
            image_gateway=ImageRewardGatewayConfig(model="PickScore"),
            request_scheduling=RewardRequestSchedulingConfig(max_concurrency=concurrency),
        ),
        _RollingClient(),
        decoder,
        run_id="rolling-test",
    )
    trajectories = _image_group(count)
    result = provider.evaluate_prepared_group(provider.prepare_group(trajectories))
    assert len(starts) == decoder.calls == count
    assert completed.index("sample-1") < completed.index("sample-0")
    assert [item.trajectory_id for item in result.items] == [trajectory.id for trajectory in trajectories]
    assert [item.result.terms["task"] for item in result.items] == [float(index % 10) for index in range(count)]
    assert not live
    assert len(retained_work_items) == count


@pytest.mark.L0
@pytest.mark.CPU
def test_image_gateway_admission_deadlines_preserve_scores_across_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def complete_inline(
        executor: ThreadPoolExecutor,
        function: Callable[..., RewardProviderResult],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[RewardProviderResult]:
        del executor
        future: Future[RewardProviderResult] = Future()
        future.set_result(function(*args, **kwargs))
        return future

    # Real concurrency is covered by the stress/failure tests. Keep this clock-law
    # proof independent of worker scheduling, which could otherwise create fake expiry.
    monkeypatch.setattr(ThreadPoolExecutor, "submit", complete_inline)

    class _Clock:
        value: float = 0.0

        def monotonic(self) -> float:
            return self.value

    original_request = ImageRewardProvider._request
    trajectories = _image_group(13)
    expected = [{"task": float(index % 10)} for index in range(13)]
    for concurrency in (1, 2, 6):
        clock = _Clock()
        starts: dict[str, float] = {}

        # Inject the scheduler clock and replace only the adapter clock binding,
        # not the process-wide clock used by thread synchronization or pytest.
        # Only actor-thread decode advances it.
        def scheduler(max_concurrency: int, total_deadline_s: float) -> RequestScheduler:
            return RequestScheduler(max_concurrency, total_deadline_s, clock=clock.monotonic)

        monkeypatch.setattr("cosmos_framework.posttrain.roles.reward.image.RequestScheduler", scheduler)
        monkeypatch.setattr("cosmos_framework.posttrain.roles.reward.video.time", clock)

        def decode(provider: ImageRewardProvider, trajectory: Trajectory) -> ImageRewardRequest:
            starts[trajectory.id] = clock.value
            request = original_request(provider, trajectory)
            clock.value += 2.0
            return request

        class _DeadlineClient:
            poll_attempts: int = 0
            transport_retries: int = 0

            def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
                assert deadline_monotonic == starts[request.sample_id] + 20.0
                assert clock.value >= starts[request.sample_id] + 2.0
                return VideoRewardResult(score=float(int(request.sample_id.split("-")[1]) % 10), service_id="clock")

        monkeypatch.setattr(ImageRewardProvider, "_request", decode)
        provider = build_image_reward_provider(
            _config(
                operation_timeout_s=10.0,
                total_deadline_s=20.0,
                image_gateway=ImageRewardGatewayConfig(model="PickScore"),
                request_scheduling=RewardRequestSchedulingConfig(max_concurrency=concurrency),
            ),
            _DeadlineClient(),
            _PixelDecoder(),
            run_id="deadline-test",
        )
        result = provider.evaluate_prepared_group(provider.prepare_group(trajectories))
        assert [item.trajectory_id for item in result.items] == [trajectory.id for trajectory in trajectories]
        assert [item.result.terms for item in result.items] == expected
        assert clock.value == 26.0  # The group outlives one candidate's deadline.


@pytest.mark.L0
@pytest.mark.CPU
def test_image_gateway_failure_during_decode_stops_admission_and_preserves_rewards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    third_decode = threading.Event()
    failure_published = threading.Event()
    decode_finished = threading.Event()
    peer_started = threading.Event()
    peer_settled = threading.Event()
    submitted: list[str] = []
    original_set_exception = Future.set_exception
    original_request = ImageRewardProvider._request

    def publish_failure(future: Future[RewardProviderResult], exception: BaseException) -> None:
        original_set_exception(future, exception)
        failure_published.set()

    def decode(provider: ImageRewardProvider, trajectory: Trajectory) -> ImageRewardRequest:
        if trajectory.id == "sample-2":
            assert peer_started.wait(timeout=5)
            third_decode.set()
            assert failure_published.wait(timeout=5)
        request = original_request(provider, trajectory)
        if trajectory.id == "sample-2":
            decode_finished.set()
        return request

    monkeypatch.setattr(Future, "set_exception", publish_failure)
    monkeypatch.setattr(ImageRewardProvider, "_request", decode)

    class _FailingClient:
        poll_attempts: int = 0
        transport_retries: int = 0

        def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
            assert time.monotonic() < deadline_monotonic
            submitted.append(request.sample_id)
            if request.sample_id == "sample-0":
                assert third_decode.wait(timeout=5)
                raise VideoRewardError("protocol", "injected rolling failure")
            assert request.sample_id == "sample-1"
            peer_started.set()
            assert decode_finished.wait(timeout=5)
            peer_settled.set()
            return VideoRewardResult(score=1.0, service_id="peer")

    decoder = _PixelDecoder()
    provider = build_image_reward_provider(
        _config(
            image_gateway=ImageRewardGatewayConfig(model="PickScore"),
            request_scheduling=RewardRequestSchedulingConfig(max_concurrency=3),
        ),
        _FailingClient(),
        decoder,
        run_id="failure-test",
    )
    trajectories = _image_group(7)
    prior_rewards: list[dict[str, float]] = []
    for trajectory in trajectories:
        transition = trajectory.transitions[0]
        transition.reward = {"prior": 7.0}
        transition.advantage = 0.25
        transition.algo_extra["prior"] = "unchanged"
        prior_rewards.append(transition.reward)
    worker = RewardWorker([provider], training_group_size=7)
    with pytest.raises(VideoRewardError, match="injected rolling failure"):
        worker.score(trajectories)
    assert set(submitted) == {"sample-0", "sample-1"}
    assert decoder.calls == 3
    assert peer_settled.is_set()
    for trajectory, prior in zip(trajectories, prior_rewards, strict=True):
        transition = trajectory.transitions[0]
        assert transition.reward is prior
        assert transition.reward == {"prior": 7.0}
        assert transition.advantage == 0.25
        assert transition.algo_extra == {"prior": "unchanged"}


@pytest.mark.L0
@pytest.mark.CPU
def test_image_gateway_concurrency_remains_in_resume_identity() -> None:
    identities = {
        build_image_reward_provider(
            _config(
                image_gateway=ImageRewardGatewayConfig(model="PickScore"),
                request_scheduling=RewardRequestSchedulingConfig(max_concurrency=concurrency),
            ),
            _CaptureClient(),
            _PixelDecoder(),
            run_id="identity-test",
        ).identity_hash
        for concurrency in (1, 2, 6, 32)
    }
    assert len(identities) == 4


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("trajectory", "decoder", "message"),
    [
        pytest.param(
            _trajectory(modality="video"),
            _PixelDecoder(),
            "requires image conditioning",
            id="wrong-modality",
        ),
        pytest.param(
            _trajectory(),
            _PixelDecoder(frames=2),
            "temporal length T=1",
            id="temporal-shape",
        ),
    ],
)
def test_hpsv3_image_reward_rejects_wrong_modality_or_temporal_shape_before_client(
    trajectory: Trajectory,
    decoder: _PixelDecoder,
    message: str,
) -> None:
    client = _CaptureClient()
    provider = build_image_reward_provider(_config(), client, decoder, run_id="run-a")

    with pytest.raises(VideoRewardError, match=message):
        _evaluate(provider, trajectory)

    assert not client.requests


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("failure", "message"),
    [
        pytest.param("bool", "numeric and non-bool", id="bool-score"),
        pytest.param("nonfinite", "non-finite", id="nonfinite-score"),
    ],
)
def test_hpsv3_image_reward_rejects_invalid_scores(
    failure: str,
    message: str,
) -> None:
    provider = build_image_reward_provider(_config(), _FaultClient(failure), _PixelDecoder(), run_id="run-a")

    with pytest.raises(VideoRewardError, match=message):
        _evaluate(provider, _trajectory())


@pytest.mark.L0
@pytest.mark.CPU
def test_hpsv3_http_image_wire_omits_video_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMOTE_REWARD_ENQUEUE_URL", "https://reward.invalid/enqueue")
    monkeypatch.setenv("REMOTE_REWARD_FETCH_URL", "https://reward.invalid/fetch")
    monkeypatch.setenv("REMOTE_REWARD_TOKEN", "secret")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/curl")
    client = HTTPImageRewardClient(_config())
    payloads: list[bytes] = []

    def fake_post(
        _url: str,
        *,
        payload: bytes | Path,
        content_type: str,
        deadline_monotonic: float,
        headers: dict[str, str] | None = None,
    ) -> _HTTPResponse:
        del content_type, deadline_monotonic, headers
        payloads.append(payload if isinstance(payload, bytes) else payload.read_bytes())
        return _HTTPResponse(200, b'{"uuid":"service-a"}')

    monkeypatch.setattr(client, "_post", fake_post)
    monkeypatch.setattr(
        client,
        "_pull",
        lambda **_kwargs: _HTTPResponse(200, b'{"scores":{"hpsv3":[1.25]}}'),
    )
    image = torch.tensor([0, 128, 255], dtype=torch.uint8).reshape(1, 1, 1, 3)

    result = client.score(
        ImageRewardRequest("request-a", "sample-a", "a red cube", image, 7, 3),
        deadline_monotonic=time.monotonic() + 10.0,
    )

    assert result.score == 1.25
    metadata_raw, array_raw = payloads[0].split(b"\n", 1)
    metadata = json.loads(metadata_raw)
    assert metadata == {
        "media_type": "image",
        "prompts": ["a red cube"],
        "reward_fn": {"hpsv3": 1.0},
    }
    assert "video_infos" not in metadata
    loaded = np.load(io.BytesIO(array_raw), allow_pickle=False)
    np.testing.assert_array_equal(loaded, image.numpy())

    # The alternative protocol must exercise the real bounded curl operation.
    _check_chat_gateway_contract(monkeypatch, image)


def _check_chat_gateway_contract(monkeypatch: pytest.MonkeyPatch, image: torch.Tensor) -> None:
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            requests.append(request)
            if request["model"] == "slow":
                time.sleep(3)
            body: dict[str, Any] = {
                "id": "reward-123",
                "model": "pickscore" if request["model"] == "PickScore" else request["model"],
                "choices": [{"message": {"role": "assistant", "content": "0.000000"}, "finish_reason": "stop"}],
            }
            if request["model"] == "nonfinite":
                body["choices"][0]["message"]["content"] = "nan"
            elif request["model"] == "wrong_model":
                body["model"] = "different"
            elif request["model"] == "extra_choice":
                body["choices"] *= 2
            elif request["model"] == "malformed":
                body["choices"][0]["message"]["content"] = "no score"
            elif request["model"] == "refusal":
                body["choices"][0]["message"]["refusal"] = "unavailable"
            payload = json.dumps(body).encode()
            status_code = {"outage": 504, "unauthorized": 401}.get(request["model"], 200)
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass  # The bounded client has already terminated the slow request.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("REMOTE_REWARD_CHAT_URL", f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    monkeypatch.delenv("REMOTE_REWARD_ENQUEUE_URL")
    monkeypatch.delenv("REMOTE_REWARD_FETCH_URL")
    try:
        config = _config(image_gateway=ImageRewardGatewayConfig(model="pickscore"))
        client = build_image_reward_client(config)
        request = ImageRewardRequest("request-a", "sample-a", "a red cube", image, 7, 3)
        result = client.score(request, deadline_monotonic=time.monotonic() + 5)
        assert result == VideoRewardResult(score=0.0, service_id="reward-123", poll_attempts=0, transport_retries=0)
        assert client.poll_attempts == client.transport_retries == 0
        wire = requests[0]
        assert wire["stream"] is False
        content = wire["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "a red cube"}
        image_url = content[1]["image_url"]["url"]
        decoded = Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1])))
        np.testing.assert_array_equal(np.asarray(decoded), image[0].numpy())  # [H,W,3]
        # The deployed PickScore service uses a case-sensitive request selector
        # and a different response identity. Only its explicit alias is accepted.
        for response_model in ("", "pickscore", "different"):
            aliased = build_image_reward_client(
                _config(image_gateway=ImageRewardGatewayConfig(model="PickScore", response_model=response_model))
            )
            if response_model == "pickscore":
                assert aliased.score(request, deadline_monotonic=time.monotonic() + 5) == result
            else:
                with pytest.raises(VideoRewardError, match="expected response model"):
                    aliased.score(request, deadline_monotonic=time.monotonic() + 5)
            assert requests[-1]["model"] == "PickScore"
        for model, category in (
            ("nonfinite", "nonfinite"),
            ("wrong_model", "protocol"),
            ("extra_choice", "protocol"),
            ("malformed", "protocol"),
            ("refusal", "protocol"),
            ("unauthorized", "protocol"),
            ("outage", "timeout"),
            ("slow", "timeout"),
        ):
            # Only "slow" needs a bound shorter than its handler. The others must fail on the server's
            # response; a tight bound would let curl's startup under CI load end them as unsent timeouts.
            failing = build_image_reward_client(
                _config(
                    image_gateway=ImageRewardGatewayConfig(model=model),
                    connect_timeout_s=1.0,
                    operation_timeout_s=1.0 if model == "slow" else 10.0,
                )
            )
            before = len(requests)
            with pytest.raises(VideoRewardError) as raised:
                failing.score(request, deadline_monotonic=time.monotonic() + 15)
            assert raised.value.category == category, raised.value
            # A 504 or a read timeout may already have been scored, so nothing is resent.
            assert len(requests) == before + 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.L0
@pytest.mark.CPU
def test_chat_image_gateway_resends_only_unscored_requests_with_identical_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REMOTE_REWARD_CHAT_URL", "https://reward.invalid/v1/chat/completions")
    monkeypatch.setenv("REMOTE_REWARD_TOKEN", "secret")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/curl")
    request = ImageRewardRequest(
        "request-a",
        "sample-a",
        "a red cube",
        torch.zeros((1, 1, 1, 3), dtype=torch.uint8),
        7,
        3,
    )
    success = _HTTPResponse(
        200,
        b'{"id":"reward-123","model":"pickscore","choices":'
        b'[{"message":{"role":"assistant","content":"21.25"},"finish_reason":"stop"}]}',
    )

    def client_with(
        outcomes: tuple[VideoRewardError | _HTTPResponse, ...],
    ) -> tuple[ChatImageRewardClient, list[bytes]]:
        client = ChatImageRewardClient(
            _config(
                image_gateway=ImageRewardGatewayConfig(model="PickScore", response_model="pickscore"),
                poll_interval_s=0.001,
                pull_max_attempts=3,
            )
        )
        payloads: list[bytes] = []
        responses = iter(outcomes)

        def post(
            _url: str,
            *,
            payload: bytes | Path,
            content_type: str,
            deadline_monotonic: float,
            headers: dict[str, str] | None = None,
        ) -> _HTTPResponse:
            assert isinstance(payload, bytes)
            assert content_type == "application/json"
            assert deadline_monotonic > time.monotonic()
            assert headers is None
            payloads.append(payload)
            response = next(responses)
            if isinstance(response, VideoRewardError):
                raise response
            return response

        monkeypatch.setattr(client, "_post", post)
        return client, payloads

    # DNS and connection refusal precede sending the request, so identical bytes are safe to resend.
    client, payloads = client_with(
        (
            VideoRewardError("transport", "connection refused", transport_exit_code=7),
            VideoRewardError("transport", "DNS failure", transport_exit_code=6),
            success,
        )
    )
    assert client.score(request, deadline_monotonic=time.monotonic() + 10) == VideoRewardResult(
        score=21.25, service_id="reward-123", poll_attempts=0, transport_retries=2
    )
    assert len(payloads) == 3
    assert payloads[0] == payloads[1] == payloads[2]
    assert client.poll_attempts == 0
    assert client.transport_retries == 0  # Shared clients never hold an individual request's retries.

    # These may already have been scored, and the payload carries no idempotency key.
    for ambiguous in (
        VideoRewardError("timeout", "operation timed out", transport_exit_code=28),
        VideoRewardError("transport", "connection reset", transport_exit_code=56),
        _HTTPResponse(429, b"too many requests"),
        _HTTPResponse(503, b"temporarily unavailable"),
        _HTTPResponse(504, b"gateway timeout"),
        _HTTPResponse(500, b"internal error"),
    ):
        client, payloads = client_with((ambiguous, success))
        with pytest.raises(VideoRewardError):
            client.score(request, deadline_monotonic=time.monotonic() + 10)
        assert len(payloads) == 1
        assert client.transport_retries == 0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("overlap", [False, True])
def test_chat_image_gateway_attributes_retries_to_each_candidate(
    monkeypatch: pytest.MonkeyPatch, overlap: bool
) -> None:
    monkeypatch.setenv("REMOTE_REWARD_CHAT_URL", "https://reward.invalid/v1/chat/completions")
    monkeypatch.setenv("REMOTE_REWARD_TOKEN", "secret")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/curl")
    config = _config(image_gateway=ImageRewardGatewayConfig(model="pickscore"))
    client = ChatImageRewardClient(config)
    provider = ImageRewardProvider(config, client, _PixelDecoder(), run_id="retry-attribution")
    retry_waiting = threading.Event()
    clean_finished = threading.Event()
    attempts: dict[str, int] = {"retry": 0, "clean": 0}

    def post(
        _url: str,
        *,
        payload: bytes | Path,
        content_type: str,
        deadline_monotonic: float,
    ) -> _HTTPResponse:
        assert isinstance(payload, bytes)
        assert content_type == "application/json"
        assert deadline_monotonic > time.monotonic()
        prompt = json.loads(payload)["messages"][0]["content"][0]["text"]
        attempts[prompt] += 1
        if prompt == "retry":
            if attempts[prompt] == 1:
                raise VideoRewardError("transport", "connection refused", transport_exit_code=7)
            if overlap:
                # Finish the clean request while the retried request is still active.
                # This catches both cumulative counters and shared per-call resets.
                retry_waiting.set()
                assert clean_finished.wait(timeout=5)
        return _HTTPResponse(
            200,
            json.dumps(
                {
                    "id": prompt,
                    "model": "pickscore",
                    "choices": [{"message": {"role": "assistant", "content": "21"}, "finish_reason": "stop"}],
                }
            ).encode(),
        )

    monkeypatch.setattr(client, "_post", post)

    def evaluate(prompt: str) -> RewardProviderResult:
        request = ImageRewardRequest(
            prompt,
            prompt,
            prompt,
            torch.zeros((1, 1, 1, 3), dtype=torch.uint8),  # [1,H,W,3]
            7,
            3,
        )
        return provider.evaluate_prepared(request, started=time.monotonic())

    if overlap:
        with ThreadPoolExecutor(max_workers=1) as executor:
            retried_future = executor.submit(evaluate, "retry")
            try:
                assert retry_waiting.wait(timeout=5)
                clean = evaluate("clean")
            finally:
                clean_finished.set()
            retried = retried_future.result(timeout=5)
    else:
        retried = evaluate("retry")
        clean = evaluate("clean")

    assert attempts == {"retry": 2, "clean": 1}
    assert retried.diagnostics["transport_retries"] == MetricContribution.sum(1)
    assert clean.diagnostics["transport_retries"] == MetricContribution.sum(0)
    assert retried.diagnostics["poll_attempts"] == clean.diagnostics["poll_attempts"] == MetricContribution.sum(0)


@pytest.mark.L0
@pytest.mark.CPU
def test_hpsv3_http_image_accepts_correlated_pending_then_exact_singleton_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REMOTE_REWARD_ENQUEUE_URL", "https://reward.invalid/enqueue")
    monkeypatch.setenv("REMOTE_REWARD_FETCH_URL", "https://reward.invalid/fetch")
    monkeypatch.setenv("REMOTE_REWARD_TOKEN", "secret")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/curl")
    client = HTTPImageRewardClient(_config())
    responses = iter(
        (
            _HTTPResponse(200, b'{"uuid":"service-a"}'),
            _HTTPResponse(202, b'{"uuid":"service-a","status":"pending"}'),
            _HTTPResponse(400, b'{"message":"Not found scores for service-a"}'),
            _HTTPResponse(200, b'{"scores":{"hpsv3":[1.25]}}'),
        )
    )
    monkeypatch.setattr(client, "_post", lambda *_args, **_kwargs: next(responses))
    image = torch.tensor([0, 128, 255], dtype=torch.uint8).reshape(1, 1, 1, 3)

    result = client.score(
        ImageRewardRequest("request-a", "sample-a", "a red cube", image, 7, 3),
        deadline_monotonic=time.monotonic() + 2.0,
    )

    assert result == VideoRewardResult(score=1.25, service_id="service-a")
    assert client.poll_attempts == 3
    assert client.transport_retries == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_hpsv3_http_image_pending_result_obeys_absolute_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMOTE_REWARD_ENQUEUE_URL", "https://reward.invalid/enqueue")
    monkeypatch.setenv("REMOTE_REWARD_FETCH_URL", "https://reward.invalid/fetch")
    monkeypatch.setenv("REMOTE_REWARD_TOKEN", "secret")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/curl")
    client = HTTPImageRewardClient(_config())
    responses = iter(
        (
            _HTTPResponse(200, b'{"uuid":"service-a"}'),
            _HTTPResponse(202, b'{"uuid":"service-a","status":"pending"}'),
        )
    )
    monkeypatch.setattr(client, "_post", lambda *_args, **_kwargs: next(responses))
    image = torch.tensor([0, 128, 255], dtype=torch.uint8).reshape(1, 1, 1, 3)

    with pytest.raises(VideoRewardError, match="absolute result deadline expired") as error_info:
        client.score(
            ImageRewardRequest("request-a", "sample-a", "a red cube", image, 7, 3),
            deadline_monotonic=0.0,
        )

    assert error_info.value.category == "timeout"
