# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Hard-bounded decoded-image reward adapter for rank-local online WFM."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol, cast

import torch
import torch.distributed as dist
from PIL import Image

from cosmos_framework.posttrain.algorithm.reward import (
    BoundRewardProvider,
    RewardCandidate,
    RewardCandidateResult,
    RewardContractError,
    RewardGroupRequest,
    RewardGroupResult,
    RewardProviderResult,
    RewardProviderSpec,
)
from cosmos_framework.posttrain.config.rl import ImageRewardConfig, NFTVisualizationConfig
from cosmos_framework.posttrain.roles.reward.scheduling import (
    RequestDeadline,
    RequestDeadlineExceeded,
    RequestScheduler,
)
from cosmos_framework.posttrain.roles.reward.video import (
    DECODED_MEDIA_REWARD_DIAGNOSTICS,
    HTTPVideoRewardClient,
    VideoDecoder,
    VideoRewardClient,
    VideoRewardError,
    VideoRewardProvider,
    VideoRewardResult,
    _request_id,
)
from cosmos_framework.posttrain.schema import Status, Trajectory
from cosmos_framework.posttrain.schema.metrics import MetricContribution, WeightedMean


@dataclass(frozen=True)
class ImageRewardRequest:
    """One decoded image submitted by one model rank."""

    request_id: str
    sample_id: str
    prompt: str
    image: torch.Tensor
    seed: int
    weight_version: int


@dataclass(frozen=True)
class ImageRewardPreview:
    """One bounded JPEG preview from a scored training rollout."""

    model_step: int
    rank: int
    prompt_group: int
    selection: str
    sample_id: str
    prompt: str
    raw_score: float
    jpeg: bytes


class ImageRewardClient(Protocol):
    """Singular image client contract matching one trajectory per WFM rank.

    Injected scalar gateway clients must support concurrent ``score`` calls when
    the adapter opts into C>1 scheduling, including isolated request diagnostics.
    The native chat client has no mutable per-request counters.
    """

    poll_attempts: int
    transport_retries: int

    def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
        """Return one exact result before the supplied absolute deadline."""
        ...


class HTTPImageRewardClient(HTTPVideoRewardClient):
    """Use the bounded decoded-media transport with an exact T=1 image payload."""

    def __init__(self, config: ImageRewardConfig) -> None:
        super().__init__(config)
        self.config = config

    def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
        if request.image.dtype is not torch.uint8 or request.image.device.type != "cpu":
            raise VideoRewardError("protocol", "image reward wire tensor must be CPU uint8")
        if request.image.ndim != 4 or request.image.shape[0] != 1 or request.image.shape[-1] != 3:
            raise VideoRewardError(
                "protocol",
                f"image reward wire tensor must be [1,H,W,3], got {tuple(request.image.shape)}",
            )
        metadata = {
            "media_type": "image",
            "prompts": [request.prompt],
            "reward_fn": {self.config.provider_name: 1.0},
        }
        return self._score_payload(
            metadata=metadata,
            media=request.image.numpy(),
            deadline_monotonic=deadline_monotonic,
            media_type="image",
        )


class ImageRewardProvider(VideoRewardProvider):
    """Decode and score one rank-local T2I trajectory through its selected client."""

    def __init__(
        self,
        config: ImageRewardConfig,
        client: ImageRewardClient,
        decoder: VideoDecoder,
        *,
        run_id: str,
        visualization: NFTVisualizationConfig | None = None,
    ) -> None:
        # The inherited evaluator is request-shape agnostic; this subclass replaces
        # ``_request`` and the concrete client consumes that exact image request.
        super().__init__(config, cast(VideoRewardClient, client), decoder, run_id=run_id)
        self.config = config
        self.visualization = visualization or NFTVisualizationConfig()
        self._visualization_previews: list[ImageRewardPreview] = []

    @staticmethod
    def _raw_score(result: RewardProviderResult) -> float:
        contribution = result.diagnostics.get("raw_score")
        if not isinstance(contribution, MetricContribution) or not isinstance(contribution.payload, WeightedMean):
            raise VideoRewardError("protocol", "image reward preview requires a weighted raw_score diagnostic")
        return contribution.payload.value

    def capture_visualizations(
        self,
        requests: Sequence[ImageRewardRequest],
        results: Sequence[RewardProviderResult],
    ) -> None:
        """Retain bounded best/worst JPEGs on selected prompt-group ranks."""
        if not requests:
            return
        if len(requests) != len(results):
            raise ValueError("image visualization requests and results must have equal lengths")
        model_steps = {request.weight_version + 1 for request in requests}
        if len(model_steps) != 1:
            raise ValueError(f"image visualization received mixed model steps {sorted(model_steps)}")
        model_step = next(iter(model_steps))
        rank = dist.get_rank() if dist.is_initialized() else 0
        prompt_group = rank // 2

        scored = sorted(
            zip(requests, results, strict=True),
            key=lambda pair: self._raw_score(pair[1]),
        )
        selected = [("best", scored[-1])]
        if self.visualization.samples_per_prompt == 2 and len(scored) > 1:
            selected.insert(0, ("worst", scored[0]))
        for selection, (request, result) in selected:
            image_array = request.image.squeeze(0).numpy()  # [H,W,3]
            buffer = io.BytesIO()
            Image.fromarray(image_array).save(buffer, format="JPEG", quality=self.visualization.jpeg_quality)
            self._visualization_previews.append(
                ImageRewardPreview(
                    model_step=model_step,
                    rank=rank,
                    prompt_group=prompt_group,
                    selection=selection,
                    sample_id=request.sample_id,
                    prompt=request.prompt,
                    raw_score=self._raw_score(result),
                    jpeg=buffer.getvalue(),
                )
            )

    def visualization_due(self, weight_version: int) -> bool:
        model_step = weight_version + 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        return (
            self.visualization.enabled
            and (model_step == 1 or model_step % self.visualization.every_n == 0)
            and rank % 2 == 0
            and rank // 2 < self.visualization.prompt_groups
        )

    def pop_visualization_previews(self) -> tuple[ImageRewardPreview, ...]:
        previews = tuple(self._visualization_previews)
        self._visualization_previews.clear()
        return previews

    def _request(self, trajectory: Trajectory) -> ImageRewardRequest:
        conditioning, latent, seed, weight_version = self._request_inputs(trajectory)
        if conditioning.modality != "image":
            raise VideoRewardError(
                "protocol",
                f"image reward provider requires image conditioning, got {conditioning.modality!r}",
            )
        # The production VAE can overshoot its nominal [-1,1] range slightly.
        # Image wire conversion below owns the exact saturation semantics.
        decoded = self._decode(latent, enforce_output_range=False)
        if decoded.shape[2] != 1:
            raise VideoRewardError(
                "protocol",
                f"image reward decoder requires temporal length T=1, got {decoded.shape[2]}",
            )
        image = (decoded.detach().to(device="cpu", dtype=torch.float32).clamp(-1.0, 1.0) + 1.0) * 127.5  # [1,3,1,H,W]
        gateway = self.config.image_gateway
        if gateway.pixel_quantization == "round":
            image = image.round()  # [1,3,1,H,W]
        image = image.to(dtype=torch.uint8).squeeze(2).permute(0, 2, 3, 1).contiguous()  # [1,H,W,3]
        return ImageRewardRequest(
            request_id=_request_id(
                self.run_id,
                self.config.provider_name,
                trajectory,
                seed,
                weight_version,
            ),
            sample_id=trajectory.id,
            prompt=conditioning.prompt,
            image=image,
            seed=seed,
            weight_version=weight_version,
        )


@dataclass(frozen=True)
class _PreparedImageRewardGroupRequest(RewardGroupRequest):
    """Canonical group envelope plus the local image trajectories to decode."""

    trajectories: tuple[Trajectory, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.trajectories) != len(self.candidates) or any(
            not isinstance(trajectory, Trajectory) for trajectory in self.trajectories
        ):
            raise RewardContractError(
                "decoded-image reward request must retain one trajectory per candidate, "
                f"got {len(self.trajectories)} trajectories and {len(self.candidates)} candidates"
            )
        trajectory_ids = tuple(trajectory.id for trajectory in self.trajectories)
        candidate_ids = tuple(candidate.trajectory_id for candidate in self.candidates)
        if trajectory_ids != candidate_ids:
            raise RewardContractError(
                "decoded-image reward request trajectory identities must match its candidate envelope, "
                f"got trajectories={trajectory_ids!r}, candidates={candidate_ids!r}"
            )


class _ImageGroupProvider:
    """Adapt the specialized image decoder to the canonical group result boundary."""

    def __init__(self, provider: ImageRewardProvider) -> None:
        self.provider = provider
        # The scalar chat transport returns request-local counters with its result.
        # The enqueue/poll image client retains its serial behavior until supplied
        # with a per-request client lifecycle, as the video adapter is.
        if provider.config.request_scheduling.max_concurrency > 1 and not provider.config.image_gateway.model:
            raise ValueError("concurrent image reward requires the stateless scalar gateway adapter")

    def evaluate(self, request: RewardGroupRequest) -> RewardGroupResult:
        if not isinstance(request, _PreparedImageRewardGroupRequest):
            raise RewardContractError("decoded-image reward provider requires its prepared trajectory group request")

        prepared_requests: list[ImageRewardRequest] = []

        def prepare(trajectory: Trajectory, deadline: RequestDeadline) -> ImageRewardRequest:
            del deadline  # The scheduler includes actor-thread decode in the deadline.
            prepared = self.provider._request(trajectory)
            if self.provider.visualization_due(prepared.weight_version):
                prepared_requests.append(prepared)
            return prepared

        def evaluate(prepared: ImageRewardRequest, deadline: RequestDeadline) -> RewardProviderResult:
            return self.provider.evaluate_prepared(prepared, started=deadline.started_monotonic)

        try:
            results = RequestScheduler(
                self.provider.config.request_scheduling.max_concurrency, self.provider.config.total_deadline_s
            ).run(request.trajectories, prepare=prepare, evaluate=evaluate)
        except RequestDeadlineExceeded as error:
            raise VideoRewardError("timeout", "image reward request exceeded its absolute deadline") from error
        if prepared_requests:
            self.provider.capture_visualizations(prepared_requests, results)
        return RewardGroupResult(
            group_id=request.group_id,
            items=tuple(
                RewardCandidateResult(trajectory_id=candidate.trajectory_id, result=result)
                for candidate, result in zip(request.candidates, results, strict=True)
            ),
        )

    def pop_visualization_previews(self) -> tuple[ImageRewardPreview, ...]:
        return self.provider.pop_visualization_previews()


class _BoundImageRewardProvider(BoundRewardProvider):
    """Bind latent-bearing image trajectories without widening the public group request schema."""

    def __init__(
        self,
        provider_name: str,
        spec: RewardProviderSpec,
        provider: _ImageGroupProvider,
    ) -> None:
        super().__init__(provider_name, spec, provider)
        self._image_group_provider = provider

    def pop_visualization_previews(self) -> tuple[ImageRewardPreview, ...]:
        return self._image_group_provider.pop_visualization_previews()

    def prepare_group(self, trajectories: Sequence[Trajectory]) -> RewardGroupRequest:
        group = tuple(trajectories)
        if not group:
            raise RewardContractError("decoded-image reward requires at least one trajectory")
        group_id: str | None = None
        for trajectory in group:
            if not isinstance(trajectory, Trajectory):
                raise RewardContractError(
                    f"decoded-image reward candidate must be a Trajectory, got {type(trajectory).__name__}"
                )
            if trajectory.status != Status.COMPLETED:
                raise RewardContractError(
                    f"decoded-image reward trajectory must be completed, got status={trajectory.status!r}"
                )
            if not trajectory.transitions or not trajectory.transitions[-1].done:
                raise RewardContractError("decoded-image reward trajectory must have a done terminal transition")
            if not isinstance(trajectory.id, str) or not trajectory.id.strip():
                raise RewardContractError(
                    f"decoded-image reward trajectory id must be a non-empty string, got {trajectory.id!r}"
                )
            if not isinstance(trajectory.group_id, str) or not trajectory.group_id.strip():
                raise RewardContractError(
                    f"decoded-image reward group_id must be a non-empty string, got {trajectory.group_id!r}"
                )
            if group_id is None:
                group_id = trajectory.group_id
            elif trajectory.group_id != group_id:
                raise RewardContractError(
                    f"decoded-image reward received mixed group_ids {group_id!r} and {trajectory.group_id!r}"
                )
            if trajectory.transitions[-1].obs.id != trajectory.group_id:
                raise RewardContractError("decoded-image reward terminal obs.id must match the trajectory group_id")
        if group_id is None:
            raise AssertionError("non-empty decoded-image group did not establish a group_id")
        return _PreparedImageRewardGroupRequest(
            group_id=group_id,
            candidates=tuple(RewardCandidate(trajectory_id=trajectory.id, completion="") for trajectory in group),
            trajectories=group,
        )


def build_image_reward_provider(
    config: ImageRewardConfig,
    client: ImageRewardClient,
    decoder: VideoDecoder,
    *,
    run_id: str,
    visualization: NFTVisualizationConfig | None = None,
) -> BoundRewardProvider:
    """Bind the T2I adapter to the canonical catalog result/provenance contract."""
    image_provider = ImageRewardProvider(config, client, decoder, run_id=run_id, visualization=visualization)
    group_provider = _ImageGroupProvider(image_provider)
    spec = RewardProviderSpec(
        factory=lambda: group_provider,
        revision=config.provider_revision,
        diagnostic_names=DECODED_MEDIA_REWARD_DIAGNOSTICS,
        term_names=("task",),
        semantic_identity={
            "adapter": "decoded_image_v1",
            "provider_name": config.provider_name,
            "provider_revision": config.provider_revision,
            "score_key": config.score_key,
            "connect_timeout_s": config.connect_timeout_s,
            "operation_timeout_s": config.operation_timeout_s,
            "total_deadline_s": config.total_deadline_s,
            "request_scheduling": asdict(config.request_scheduling),
            "poll_interval_s": config.poll_interval_s,
            "pull_max_attempts": config.pull_max_attempts,
            "reward_clip_min": config.reward_clip_min,
            "reward_clip_max": config.reward_clip_max,
            "scale": config.scale,
            **(
                {
                    "image_gateway": {
                        key: value
                        for key, value in asdict(config.image_gateway).items()
                        if key != "response_model" or value
                    }
                }
                if config.image_gateway.model
                else {}
            ),
        },
        is_remote=True,
    )
    return _BoundImageRewardProvider(config.provider_name, spec, spec.factory())


__all__ = [
    "HTTPImageRewardClient",
    "ImageRewardClient",
    "ImageRewardPreview",
    "ImageRewardProvider",
    "ImageRewardRequest",
    "build_image_reward_provider",
]
