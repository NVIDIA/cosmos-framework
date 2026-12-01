# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Distributed Cosmos3 transfer preserves rank lifecycle across chunks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_omni")
import torch  # noqa: E402
from torch import nn  # noqa: E402

from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3  # noqa: E402
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (  # noqa: E402
    Cosmos3OmniDiffusersPipeline,
)
from vllm_omni.diffusion.models.cosmos3.transfer import (  # noqa: E402
    Cosmos3TransferConfig,
    Cosmos3TransferHint,
)


class _DistributedExecutor:
    def __init__(self, rank: int, source_overlap: torch.Tensor | None = None) -> None:
        self.rank = rank
        self.source_overlap = source_overlap
        self.broadcast_inputs: list[torch.Tensor] = []

    def broadcast_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        self.broadcast_inputs.append(tensor.detach().clone())
        if self.rank != 0:
            assert self.source_overlap is not None
            tensor.copy_(self.source_overlap)
        return tensor


class _DistributedVAE:
    dtype = torch.float32

    def __init__(self, executor: _DistributedExecutor) -> None:
        self.distributed_executor = executor

    @staticmethod
    def is_distributed_enabled() -> bool:
        return True


class _Scheduler:
    def __init__(self) -> None:
        self.timesteps = torch.tensor([1])

    def set_timesteps(self, _steps: int, *, device: torch.device) -> None:
        self.timesteps = self.timesteps.to(device)


def _decoded_chunk(values: list[float]) -> torch.Tensor:
    return torch.tensor(values).view(1, 1, len(values), 1, 1).expand(1, 3, len(values), 2, 2).clone()


def _make_pipeline(
    *,
    executor: _DistributedExecutor,
    decoded_chunks: list[torch.Tensor],
) -> tuple[Cosmos3OmniDiffusersPipeline, list[torch.Tensor]]:
    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.float32
    pipeline.is_distilled_model = False
    pipeline.vae = _DistributedVAE(executor)
    pipeline.vae_scale_factor_temporal = 4
    pipeline.scheduler = _Scheduler()
    pipeline._transfer_bucket_size = lambda _sp, _source_hw: (2, 2, "1:1")
    pipeline._set_flow_shift = lambda flow_shift: setattr(
        pipeline, "_current_flow_shift", flow_shift
    )
    pipeline._set_timesteps = lambda steps, *, device, shift: (
        pipeline.scheduler.set_timesteps(steps, device=device)
    )
    pipeline._format_and_tokenize_prompts = lambda *_args, **_kwargs: (
        torch.ones(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.long),
    )
    pipeline._encode_video_tensor = lambda video: torch.zeros(
        1,
        2,
        (video.shape[2] - 1) // pipeline.vae_scale_factor_temporal + 1,
        1,
        1,
    )

    prepared_targets: list[torch.Tensor] = []

    def prepare_transfer_latents(target, _conditional_frames, _generator):
        prepared_targets.append(target.detach().clone())
        latents = pipeline._encode_video_tensor(target)
        velocity_mask = torch.ones(1, 1, latents.shape[2], 1, 1)
        return latents, velocity_mask, torch.zeros_like(latents)

    pipeline._prepare_transfer_latents = prepare_transfer_latents
    pipeline.diffuse_transfer = lambda **kwargs: kwargs["latents"]
    remaining_decodes = list(decoded_chunks)
    pipeline._decode_latents = lambda _latents: remaining_decodes.pop(0).clone()
    return pipeline, prepared_targets


def _run_transfer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pipeline: Cosmos3OmniDiffusersPipeline,
    total_frames: int,
    conditional_frames: int = 1,
):
    controls = torch.zeros(3, total_frames, 2, 2, dtype=torch.uint8)
    monkeypatch.setattr(
        pipeline_cosmos3,
        "load_or_compute_control_frames",
        lambda *_args, **_kwargs: controls,
    )
    transfer_config = Cosmos3TransferConfig(
        hints={"edge": Cosmos3TransferHint(key="edge", control=controls)},
        guidance_scale=1.0,
        control_guidance=1.0,
        num_video_frames_per_chunk=5,
        num_conditional_frames=conditional_frames,
        max_frames=total_frames,
    )
    sampling_params = SimpleNamespace(
        generator=torch.Generator(device="cpu").manual_seed(7),
        seed=7,
        num_inference_steps=1,
        guidance_scale=1.0,
        extra_args={},
    )
    return pipeline._forward_transfer(
        prompt="transfer",
        negative_prompt="",
        sp=sampling_params,
        transfer_config=transfer_config,
        transfer_video_tensor=torch.zeros(1, 3, total_frames, 2, 2),
        transfer_input_fps=8.0,
    )


def test_single_chunk_non_output_rank_returns_empty_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _DistributedExecutor(rank=1)
    pipeline, prepared_targets = _make_pipeline(
        executor=executor,
        decoded_chunks=[torch.empty(0)],
    )

    output = _run_transfer(monkeypatch, pipeline=pipeline, total_frames=5)

    assert output.output["payload"]["video"].numel() == 0
    assert len(prepared_targets) == 1
    assert executor.broadcast_inputs == []


def test_multichunk_non_output_rank_receives_overlap_before_next_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_overlap = torch.full((1, 3, 1, 2, 2), -0.2)
    executor = _DistributedExecutor(rank=1, source_overlap=source_overlap)
    pipeline, prepared_targets = _make_pipeline(
        executor=executor,
        decoded_chunks=[torch.empty(0), torch.empty(0)],
    )

    output = _run_transfer(monkeypatch, pipeline=pipeline, total_frames=8)

    assert output.output["payload"]["video"].numel() == 0
    assert len(prepared_targets) == 2
    torch.testing.assert_close(prepared_targets[1], source_overlap.expand(-1, -1, 5, -1, -1))
    assert [tuple(tensor.shape) for tensor in executor.broadcast_inputs] == [(1, 3, 1, 2, 2)]


def test_multichunk_zero_overlap_needs_no_broadcast_on_non_output_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _DistributedExecutor(rank=1)
    pipeline, prepared_targets = _make_pipeline(
        executor=executor,
        decoded_chunks=[torch.empty(0), torch.empty(0)],
    )

    output = _run_transfer(
        monkeypatch,
        pipeline=pipeline,
        total_frames=8,
        conditional_frames=0,
    )

    assert output.output["payload"]["video"].numel() == 0
    assert len(prepared_targets) == 2
    assert executor.broadcast_inputs == []


def test_local_transfer_overlap_keeps_only_requested_tail() -> None:
    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.vae = SimpleNamespace(dtype=torch.float32)
    decoded = _decoded_chunk([-0.6, -0.5, -0.4, -0.3, -0.2])

    overlap = pipeline._sync_transfer_overlap(
        decoded,
        overlap_frames=2,
        reference_video=torch.zeros_like(decoded),
        vae_executor=None,
    )

    assert overlap is not None
    assert overlap.shape == (1, 3, 2, 2, 2)
    torch.testing.assert_close(
        overlap[0, 0, :, 0, 0],
        torch.tensor([-0.3, -0.2]),
    )


def test_multichunk_output_rank_broadcasts_only_overlap_and_assembles_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _DistributedExecutor(rank=0)
    pipeline, prepared_targets = _make_pipeline(
        executor=executor,
        decoded_chunks=[
            _decoded_chunk([-0.6, -0.5, -0.4, -0.3, -0.2]),
            _decoded_chunk([0.1, 0.2, 0.3, 0.4, 0.5]),
        ],
    )

    output = _run_transfer(monkeypatch, pipeline=pipeline, total_frames=8)

    assert len(prepared_targets) == 2
    assert [tuple(tensor.shape) for tensor in executor.broadcast_inputs] == [(1, 3, 1, 2, 2)]
    torch.testing.assert_close(executor.broadcast_inputs[0], torch.full((1, 3, 1, 2, 2), -0.2))
    video = output.output["payload"]["video"]
    assert video.shape == (1, 3, 8, 2, 2)
    torch.testing.assert_close(
        video[0, 0, :, 0, 0],
        torch.tensor([-0.6, -0.5, -0.4, -0.3, -0.2, 0.2, 0.3, 0.4]),
    )
