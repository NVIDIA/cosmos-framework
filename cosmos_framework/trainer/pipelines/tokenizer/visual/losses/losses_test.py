# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for loss functions."""

import importlib.util
import multiprocessing as mp
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint


class MockPosterior:
    """Mock posterior distribution for testing."""

    def __init__(self, batch_size: int = 2, latent_dim: int = 16):
        self.mean = torch.randn(batch_size, latent_dim)
        self.logvar = torch.zeros(batch_size, latent_dim)
        self.std = torch.exp(0.5 * self.logvar)

    def kl(self) -> torch.Tensor:
        """Compute KL divergence."""
        return 0.5 * torch.sum(
            self.mean.pow(2) + self.logvar.exp() - 1 - self.logvar,
            dim=-1,
        )

    def sample(self) -> torch.Tensor:
        """Sample from the posterior."""
        eps = torch.randn_like(self.std)
        return self.mean + self.std * eps


class MockAccelerator:
    """Mock accelerator for testing."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.num_processes = 1
        self.process_index = 0

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Mock gather - just return the tensor as-is for single process."""
        return tensor


def _require_gloo_available(preflight_path: Path) -> None:
    """Check Gloo support without replacing a process group owned by another test."""
    if torch.distributed.is_initialized():
        return

    try:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"file://{preflight_path}",
            rank=0,
            world_size=1,
        )
    except RuntimeError as exc:
        message = str(exc)
        if "Operation not permitted" in message or "Cannot resolve" in message:
            pytest.skip(f"gloo unavailable in this environment: {message}")
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.L1
def test_gloo_preflight_preserves_an_existing_process_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A preflight must not initialize or destroy a process group another test owns."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("preflight modified an existing process group")

    monkeypatch.setattr(torch.distributed, "init_process_group", fail_if_called)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", fail_if_called)

    _require_gloo_available(tmp_path / "unused_gloo_preflight")


def _distributed_commitment_loss_worker(
    rank: int,
    world_size: int,
    init_method: str,
    use_prefetch: bool,
) -> None:
    """Verify RQ commitment gradients with unequal token counts on real Gloo DDP."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
        LPIPSWithDiscriminator,
    )

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:

        class _CommitmentMean(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.value = nn.Parameter(torch.tensor(0.0))  # []

            def forward(self, targets: torch.Tensor) -> torch.Tensor:  # targets: [N], returns: []
                return (self.value - targets).square().mean()  # []

        model = torch.nn.parallel.DistributedDataParallel(_CommitmentMean())
        targets = torch.tensor([1.0]) if rank == 0 else torch.tensor([3.0, 3.0, 3.0])  # [N]
        local_commitment_mean = model(targets)  # []
        loss_model = LPIPSWithDiscriminator(
            discrete_weight=1.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_rec_loss=False,
            use_reg_loss=False,
            prefetch_distributed_normalizers_with_gloo=use_prefetch,
        )
        if use_prefetch:
            loss_model.set_distributed_normalizer_process_group(torch.distributed.group.WORLD)
        commitment_distributed_normalizer = loss_model.prepare_commitment_distributed_normalizer(int(targets.shape[0]))
        loss, _ = loss_model(  # [], dict
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=None,
            commit_loss=local_commitment_mean,
            commitment_token_count=int(targets.shape[0]),
            commitment_distributed_normalizer=commitment_distributed_normalizer,
            task_type="image_rec_p16",
            accelerator=MockAccelerator(),
        )
        loss.backward()

        # Global objective is mean((0 - [1, 3, 3, 3]) ** 2), whose derivative is -5.
        expected_gradient = torch.tensor(-5.0)  # []
        torch.testing.assert_close(model.module.value.grad, expected_gradient)
    finally:
        torch.distributed.destroy_process_group()


def _distributed_nccl_normalizer_worker(rank: int, world_size: int, init_method: str) -> None:
    """Exercise dedicated-stream normalizer prefetch on a real NCCL group."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
        LPIPSWithDiscriminator,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.distributed.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        loss_model = LPIPSWithDiscriminator(
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_rec_loss=False,
            use_reg_loss=False,
            use_itg_loss=True,
            prefetch_distributed_normalizers_with_nccl=True,
        )
        text_targets = torch.tensor([[0, 1, -100]]) if rank == 0 else torch.tensor([[0, 1, 2]])  # [B,S]
        normalizer = loss_model.prepare_itg_distributed_normalizer(
            text_targets,
            None,
            target_device=device,
        )
        assert normalizer is not None

        # Queue unrelated default-stream compute before waiting, matching the
        # training overlap between prefetched normalizers and model forward.
        activations = torch.ones((128, 128), device=device)  # [M,K]
        activations = activations @ activations  # [M,K]
        global_stats = normalizer.wait()  # [3]

        assert global_stats.device == device
        torch.testing.assert_close(global_stats.cpu(), torch.tensor([3.0, 3.0, 2.0]))
        torch.testing.assert_close(activations[0, 0].cpu(), torch.tensor(128.0))
    finally:
        torch.distributed.destroy_process_group()


def _distributed_adaptive_lcr_worker(rank: int, world_size: int, init_method: str) -> None:
    """Verify real LCR collectives and rank-local adaptive weights under Gloo DDP."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
        LPIPSWithDiscriminator,
    )

    class _LatentProjection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection: nn.Linear = nn.Linear(5, 5, bias=False)
            initial_weight = torch.tensor(
                [
                    [1.0, 0.2, -0.1, 0.0, 0.3],
                    [-0.2, 0.9, 0.1, 0.4, 0.0],
                    [0.3, -0.1, 1.1, 0.2, -0.2],
                    [0.0, 0.4, -0.3, 0.8, 0.1],
                    [0.2, 0.0, 0.3, -0.1, 0.9],
                ],
                dtype=torch.float32,
            )  # [C,C]
            with torch.no_grad():
                self.projection.weight.copy_(initial_weight)  # [C,C]

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [N,C], returns: [N,C]
            return self.projection(inputs)  # [N,C]

    def _build_loss_model() -> LPIPSWithDiscriminator:
        return LPIPSWithDiscriminator(
            kl_weight=0.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            gen_weight=1.0,
            use_rec_loss=True,
            use_reg_loss=True,
            normalize_loss=True,
            lcr_loss_weight=0.1,
            lcr_loss_threshold=1.0,
            lcr_loss_adaptive_weight=True,
            lcr_loss_adaptive_multiplier=0.1,
            globally_reduce_loss_metrics=False,
        )

    def _compute_adaptive_lcr(
        projection: nn.Module,
        encoder_last_layer: torch.Tensor,  # [C,C]
        loss_model: LPIPSWithDiscriminator,
        inputs: torch.Tensor,  # [N,C]
        coords: torch.Tensor,  # [N,D]
        local_sample_count: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:  # returns loss: [], log
        latent_mean = projection(inputs)  # [N,C]
        target = torch.linspace(-0.7, 0.9, steps=latent_mean.numel(), dtype=latent_mean.dtype).reshape_as(
            latent_mean
        )  # [N,C]
        reconstruction_sample_losses = [
            (latent_mean[sample_index * 4 : (sample_index + 1) * 4] - target[sample_index * 4 : (sample_index + 1) * 4])
            .square()
            .mean()
            for sample_index in range(local_sample_count)
        ]  # local B * []
        reconstruction_loss = loss_model._distributed_mean_over_local_samples(
            reconstruction_sample_losses,
            global_count=latent_mean.new_tensor(3.0),
        )  # []
        posterior = SimpleNamespace(
            mean=latent_mean,
            logvar=torch.zeros_like(latent_mean),
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(latent_mean.shape[0], dtype=latent_mean.dtype),
        )
        return loss_model.compute_reg_loss(
            posterior,
            {},
            "train-image_rec",
            kl_values=latent_mean.new_zeros((latent_mean.shape[0],)),
            global_kl_count=latent_mean.new_tensor(12.0),
            reconstruction_loss=reconstruction_loss,
            encoder_last_layer=encoder_last_layer,
        )  # [], dict

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        local_sample_count = rank + 1
        generator = torch.Generator().manual_seed(810 + rank)
        inputs = torch.randn(local_sample_count * 4, 5, generator=generator)  # [N,C]
        coords = torch.tensor(
            [
                [sample_index, 0, height_index, width_index, 0]
                for sample_index in range(local_sample_count)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]

        candidate = torch.nn.parallel.DistributedDataParallel(_LatentProjection())
        candidate_loss_model = _build_loss_model()
        candidate_loss, candidate_log = _compute_adaptive_lcr(
            candidate,
            candidate.module.projection.weight,
            candidate_loss_model,
            inputs,
            coords,
            local_sample_count,
        )  # [], dict

        reference = _LatentProjection()
        reference.load_state_dict(candidate.module.state_dict())
        reference_loss_model = _build_loss_model()
        reference_loss, reference_log = _compute_adaptive_lcr(
            reference,
            reference.projection.weight,
            reference_loss_model,
            inputs,
            coords,
            local_sample_count,
        )  # [], dict
        torch.testing.assert_close(candidate_loss.detach(), reference_loss.detach())
        torch.testing.assert_close(
            candidate_log["train-image_rec/lcr_adaptive_ratio"],
            reference_log["train-image_rec/lcr_adaptive_ratio"],
        )

        expected_gradient = torch.autograd.grad(reference_loss, reference.projection.weight)[0].detach()  # [C,C]
        torch.distributed.all_reduce(expected_gradient)  # [C,C]
        expected_gradient /= world_size  # [C,C]

        candidate_loss.backward()
        actual_gradient = candidate.module.projection.weight.grad  # [C,C] or None
        assert actual_gradient is not None
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1.0e-5, atol=1.0e-6)

        local_diagnostics = torch.stack(
            [
                candidate_log["train-image_rec/lcr_loss"],
                candidate_log["train-image_rec/lcr_adaptive_ratio"],
                candidate_log["train-image_rec/lcr_image_window_count"],
            ]
        )  # [3]
        gathered_diagnostics = [torch.zeros_like(local_diagnostics) for _ in range(world_size)]  # W * [3]
        torch.distributed.all_gather(gathered_diagnostics, local_diagnostics)  # W * [3]
        torch.testing.assert_close(gathered_diagnostics[0][0], gathered_diagnostics[1][0])
        torch.testing.assert_close(gathered_diagnostics[0][2], torch.tensor(1.0))
        torch.testing.assert_close(gathered_diagnostics[1][2], torch.tensor(2.0))
        assert not torch.isclose(gathered_diagnostics[0][1], gathered_diagnostics[1][1])
    finally:
        torch.distributed.destroy_process_group()


def _distributed_image_text_loss_worker(rank: int, world_size: int, init_method: str) -> None:
    """Compare distributed image-text loss values and gradients with a global reference."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import (
        ClipLoss,
        SiglipDistilLoss,
        SigLipLoss,
    )

    class _Accelerator:
        def __init__(self) -> None:
            self.num_processes: int = world_size
            self.process_index: int = rank

        def gather(self, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [...], returns: [W*...]
            gathered = [torch.zeros_like(tensor) for _ in range(world_size)]  # W * [...]
            torch.distributed.all_gather(gathered, tensor)  # W * [...]
            return torch.cat(gathered, dim=0)  # [W*...]

    class _Projection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear: nn.Linear = nn.Linear(2, 2, bias=False)
            weight = torch.tensor([[1.1, 0.2], [-0.3, 0.8]])  # [D,D]
            with torch.no_grad():
                self.linear.weight.copy_(weight)  # [D,D]

        def forward(
            self,
            image_inputs: torch.Tensor,
            text_inputs: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:  # inputs: [B,D], returns: [B,D], [B,D]
            return self.linear(image_inputs), self.linear(text_inputs)  # [B,D], [B,D]

    def _evaluate_loss(
        loss_kind: str,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        teacher_features: torch.Tensor,
        accelerator: object | None,
    ) -> torch.Tensor:  # features: [B,D], returns: []
        logit_scale = image_features.new_tensor(1.2)  # []
        logit_bias = image_features.new_tensor(-0.1)  # []
        if loss_kind == "clip":
            return ClipLoss()(image_features, text_features, logit_scale, logit_bias, accelerator)  # []
        if loss_kind == "siglip":
            return SigLipLoss()(image_features, text_features, logit_scale, logit_bias, accelerator)  # []
        if loss_kind == "distil":
            teacher_logit_scale = image_features.new_tensor(1.1)  # []
            teacher_logit_bias = image_features.new_tensor(-0.05)  # []
            return SiglipDistilLoss(temperature=1.3)(
                image_features,
                text_features,
                logit_scale,
                logit_bias,
                teacher_features,
                teacher_logit_scale,
                teacher_logit_bias,
                accelerator,
            )  # []
        raise ValueError(f"Unknown image-text loss kind: {loss_kind}")

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        images = torch.tensor([[1.0, 0.2], [0.1, 1.1], [-0.7, 0.5], [0.3, -0.8]])  # [N,D]
        texts = torch.tensor([[0.9, 0.1], [0.2, 1.0], [-0.5, 0.4], [0.4, -0.6]])  # [N,D]
        teachers = torch.tensor([[0.8, 0.3], [0.15, 0.9], [-0.6, 0.6], [0.35, -0.55]])  # [N,D]
        partitions = {
            "unequal": ((0, 1), (1, 4)),
            "empty-rank": ((0, 0), (0, 4)),
        }

        for bounds_by_rank in partitions.values():
            start, end = bounds_by_rank[rank]
            for loss_kind in ("clip", "siglip", "distil"):
                model = torch.nn.parallel.DistributedDataParallel(_Projection())
                local_image_features, local_text_features = model(images[start:end], texts[start:end])  # [B,D], [B,D]
                distributed_loss = _evaluate_loss(
                    loss_kind,
                    local_image_features,
                    local_text_features,
                    teachers[start:end],
                    _Accelerator(),
                )  # []
                distributed_loss.backward()
                actual_gradient = model.module.linear.weight.grad  # [D,D] or None
                assert actual_gradient is not None
                actual_gradient = actual_gradient.detach().clone()  # [D,D]

                reference_model = _Projection()
                global_image_features, global_text_features = reference_model(images, texts)  # [N,D], [N,D]
                reference_loss = _evaluate_loss(
                    loss_kind,
                    global_image_features,
                    global_text_features,
                    teachers,
                    None,
                )  # []
                reference_loss.backward()
                expected_gradient = reference_model.linear.weight.grad  # [D,D] or None
                assert expected_gradient is not None

                torch.testing.assert_close(distributed_loss.detach(), reference_loss.detach(), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-6)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.L1
@pytest.mark.parametrize("use_prefetch", [False, True], ids=["synchronous", "gloo-prefetch"])
def test_commitment_loss_real_ddp_uses_global_unequal_token_mean(tmp_path: Path, use_prefetch: bool) -> None:
    """Real DDP gradient averaging should match one global unequal-token batch."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    _require_gloo_available(tmp_path / "commitment_gloo_preflight")

    init_method = f"file://{tmp_path / 'commitment_dist_init'}"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_commitment_loss_worker,
            args=(rank, world_size, init_method, use_prefetch),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.L1
@pytest.mark.GPU
def test_nccl_prefetched_normalizer_uses_dedicated_stream(tmp_path: Path) -> None:
    """NCCL prefetch should reduce exact values without serializing default-stream compute."""
    if not torch.distributed.is_nccl_available() or torch.cuda.device_count() < 2:
        pytest.skip("NCCL normalizer prefetch requires at least two CUDA devices.")

    world_size = 2
    init_method = f"file://{tmp_path / 'normalizer_nccl_dist_init'}"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_nccl_normalizer_worker,
            args=(rank, world_size, init_method),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.L1
@pytest.mark.CPU
def test_adaptive_lcr_real_ddp_matches_rank_local_reference_with_unequal_windows(tmp_path: Path) -> None:
    """Real LCR collectives and DDP averaging must preserve rank-local adaptive balancing."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    _require_gloo_available(tmp_path / "lcr_gloo_preflight")

    init_method = f"file://{tmp_path / 'lcr_dist_init'}"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_adaptive_lcr_worker,
            args=(rank, world_size, init_method),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=90)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.L1
def test_image_text_losses_real_ddp_match_global_values_and_gradients(tmp_path: Path) -> None:
    """Image-text local means should match global values and gradients under real DDP."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    _require_gloo_available(tmp_path / "image_text_gloo_preflight")

    init_method = f"file://{tmp_path / 'image_text_dist_init'}"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_image_text_loss_worker,
            args=(rank, world_size, init_method),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=90)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.L1
def test_frozen_loss_cudnn_override_covers_forward_and_backward() -> None:
    """A loss-local cuDNN policy should span autograd and restore the process setting."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.cudnn import (
        run_frozen_loss_with_cudnn_benchmark,
    )

    observations: list[tuple[str, bool]] = []

    class CaptureBenchmark(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [B,C,H,W], returns: [B,C,H,W]
            observations.append(("forward", torch.backends.cudnn.benchmark))
            ctx.save_for_backward(tensor)
            return tensor.square()  # [B,C,H,W]

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:  # returns: [B,C,H,W]
            observations.append(("backward", torch.backends.cudnn.benchmark))
            (tensor,) = ctx.saved_tensors
            return grad_output * 2.0 * tensor  # [B,C,H,W]

    def capture_loss(
        input_tensor: torch.Tensor,  # [B,C,H,W]
        target_tensor: torch.Tensor,  # [B,C,H,W]
    ) -> torch.Tensor:  # returns: [B,C,H,W]
        difference = input_tensor - target_tensor  # [B,C,H,W]
        return CaptureBenchmark.apply(difference)  # [B,C,H,W]

    input_tensor = torch.tensor([[[[2.0]]]], requires_grad=True)  # [B,C,H,W]
    target_tensor = torch.tensor([[[[0.5]]]], requires_grad=True)  # [B,C,H,W]
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = True
        loss = run_frozen_loss_with_cudnn_benchmark(  # [B,C,H,W]
            capture_loss,
            input_tensor,
            target_tensor,
            cudnn_benchmark=False,
        )
        assert torch.backends.cudnn.benchmark is True
        loss.sum().backward()
        assert torch.backends.cudnn.benchmark is True
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark

    assert observations == [("forward", False), ("backward", False)]
    torch.testing.assert_close(input_tensor.grad, torch.tensor([[[[3.0]]]]))
    torch.testing.assert_close(target_tensor.grad, torch.tensor([[[[-3.0]]]]))


@pytest.mark.L1
class TestLPIPS:
    """Tests for LPIPS perceptual loss."""

    @pytest.fixture
    def lpips_model(self):
        """Create LPIPS model without external checkpoint dependencies."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.lpips import LPIPS

        return LPIPS(pretrained=False).eval()

    def test_lpips_init(self, lpips_model):
        """Test LPIPS initialization."""
        assert lpips_model is not None
        assert hasattr(lpips_model, "scaling_layer")
        assert hasattr(lpips_model, "net")
        assert lpips_model.channels_last is False
        assert lpips_model.cudnn_benchmark is None
        assert lpips_model.validate_nonnegative_once is False
        assert lpips_model._validated_nonnegative_distance is False
        # Check linear layers exist
        assert hasattr(lpips_model, "lin0")
        assert hasattr(lpips_model, "lin4")

    @pytest.mark.GPU
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for convolution-layout coverage")
    def test_lpips_channels_last_matches_contiguous_with_tolerance(self) -> None:
        """Eager channels-last LPIPS should preserve losses and reconstruction gradients."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals import (
            lpips as lpips_module,
        )

        if lpips_module._is_git_lfs_pointer(lpips_module._DEFAULT_LPIPS_WEIGHTS):
            pytest.skip("Bundled LPIPS checkpoint is a Git LFS pointer in this environment")

        reference = lpips_module.LPIPS(pretrained=True, channels_last=False).eval().cuda()
        candidate = lpips_module.LPIPS(pretrained=True, channels_last=True).eval().cuda()
        candidate.load_state_dict(reference.state_dict())

        four_dimensional_weights = [parameter for parameter in candidate.parameters() if parameter.ndim == 4]
        assert four_dimensional_weights
        assert all(weight.is_contiguous(memory_format=torch.channels_last) for weight in four_dimensional_weights)

        generator = torch.Generator(device="cuda").manual_seed(20260823)
        geometries = ((64, 64), (48, 80), (80, 48))
        for dtype in (torch.float32, torch.bfloat16):
            for height, width in geometries:
                original = torch.randn(  # [B,3,H,W]
                    1, 3, height, width, device="cuda", dtype=dtype, generator=generator
                ).clamp(-1, 1)
                reconstruction = torch.randn(  # [B,3,H,W]
                    1, 3, height, width, device="cuda", dtype=dtype, generator=generator
                ).clamp(-1, 1)
                reference_reconstruction = reconstruction.detach().clone().requires_grad_(True)  # [B,3,H,W]
                candidate_reconstruction = reconstruction.detach().clone().requires_grad_(True)  # [B,3,H,W]

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                    reference_loss = reference(reference_reconstruction, original).mean()  # []
                    candidate_loss = candidate(candidate_reconstruction, original).mean()  # []
                reference_loss.backward()
                candidate_loss.backward()

                assert reference_reconstruction.grad is not None
                assert candidate_reconstruction.grad is not None
                gradient_difference = (
                    candidate_reconstruction.grad.float() - reference_reconstruction.grad.float()
                )  # [B,3,H,W]
                gradient_absolute_max = gradient_difference.abs().max()  # []
                gradient_relative_l2 = (
                    gradient_difference.norm()
                    / reference_reconstruction.grad.float()
                    .norm()
                    .clamp_min(  # []
                        1e-12
                    )
                )

                torch.testing.assert_close(candidate_loss, reference_loss, rtol=5e-5, atol=5e-7)
                assert gradient_absolute_max.item() <= 2e-4
                assert gradient_relative_l2.item() <= 0.025

    def test_lpips_forward(self, lpips_model):
        """Test LPIPS forward pass."""
        batch_size = 2
        x = torch.randn(batch_size, 3, 64, 64)
        y = torch.randn(batch_size, 3, 64, 64)

        loss = lpips_model(x, y)

        assert loss.shape == (batch_size, 1, 1, 1)
        assert torch.isfinite(loss).all()

    def test_lpips_same_input(self, lpips_model):
        """Test LPIPS with identical inputs."""
        x = torch.randn(2, 3, 64, 64)
        loss = lpips_model(x, x.clone())

        # Loss should be very small (near zero) for identical inputs
        assert torch.all(loss < 0.01)

    def test_lpips_pretrained_weights_load(self):
        """Test that bundled pretrained weights are loadable when present as real bytes."""
        import os

        module_path = Path(__file__).resolve().parents[1] / "losses" / "perceptuals" / "lpips.py"
        spec = importlib.util.spec_from_file_location("tokenizer_lpips", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        weights_path = module._DEFAULT_LPIPS_WEIGHTS

        assert os.path.exists(weights_path), f"Pretrained LPIPS weights not found at {weights_path}"
        if module._is_git_lfs_pointer(weights_path):
            pytest.skip("Bundled LPIPS checkpoint is a Git LFS pointer in this environment")
        state_dict = load_torch_checkpoint(weights_path, map_location="cpu")
        assert isinstance(state_dict, dict)
        assert "lin0.model.1.weight" in state_dict

    def test_lpips_pretrained_weights_must_exist(self, lpips_model, tmp_path: Path) -> None:
        """Missing pretrained weights must fail instead of using random LPIPS heads."""
        missing_weights_path = tmp_path / "missing_lpips.pt"

        with pytest.raises(FileNotFoundError, match="TOKENIZER_LPIPS_WEIGHTS_PATH"):
            lpips_model.load_from_pretrained(str(missing_weights_path))

    def test_lpips_pretrained_linear_weights_must_be_nonnegative(self) -> None:
        """Signed LPIPS linear heads are invalid for distance-like training losses."""
        module_path = Path(__file__).resolve().parents[1] / "losses" / "perceptuals" / "lpips.py"
        spec = importlib.util.spec_from_file_location("tokenizer_lpips", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        weights_path = module._DEFAULT_LPIPS_WEIGHTS

        if module._is_git_lfs_pointer(weights_path):
            pytest.skip("Bundled LPIPS checkpoint is a Git LFS pointer in this environment")

        state_dict = load_torch_checkpoint(weights_path, map_location="cpu")
        module._validate_lpips_state_dict(state_dict, weights_path)

        bad_state_dict = dict(state_dict)
        bad_weight = state_dict["lin0.model.1.weight"].clone()  # [1,C,1,1]
        bad_weight[0, 0, 0, 0] = -0.1
        bad_state_dict["lin0.model.1.weight"] = bad_weight

        with pytest.raises(ValueError, match="negative linear weights"):
            module._validate_lpips_state_dict(bad_state_dict, weights_path)

    def test_lpips_runtime_rejects_negative_pretrained_distance(self, lpips_model) -> None:
        """Pretrained LPIPS should fail loudly if its linear heads produce a negative distance."""

        class FakeFeatureNet(nn.Module):
            """Feature extractor that makes input-target differences deterministic."""

            def __init__(self, channels: list[int]) -> None:
                super().__init__()
                self.channels: list[int] = channels

            def forward(self, tensor: torch.Tensor) -> list[torch.Tensor]:  # tensor: [B,3,H,W]
                features = []  # list of [B,C,H,W]
                for channel_count in self.channels:
                    repeat_count = (channel_count + tensor.shape[1] - 1) // tensor.shape[1]
                    repeated = tensor.repeat(1, repeat_count, 1, 1)  # [B,C*,H,W]
                    features.append(repeated[:, :channel_count, :, :])  # [B,C,H,W]
                return features

        lpips_model.net = FakeFeatureNet(lpips_model.chns)
        lpips_model._expects_nonnegative_distance = True

        with torch.no_grad():
            for linear_layer in [
                lpips_model.lin0,
                lpips_model.lin1,
                lpips_model.lin2,
                lpips_model.lin3,
                lpips_model.lin4,
            ]:
                linear_layer.model[-1].weight.zero_()  # [1,C,1,1]
            lpips_model.lin0.model[-1].weight.fill_(-1.0)  # [1,C,1,1]

        input_tensor = torch.zeros(1, 3, 4, 4)  # [B,3,H,W]
        target_tensor = torch.ones(1, 3, 4, 4)  # [B,3,H,W]

        with pytest.raises(RuntimeError, match=r"negative distance \(min="):
            lpips_model(input_tensor, target_tensor)

    def test_lpips_native_training_validates_nonnegative_distance_once(
        self,
        lpips_model,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The native-training opt-in should retain one stable diagnostic without per-chunk synchronization."""
        original_any = torch.any
        validation_count = 0

        def counting_any(input_tensor: torch.Tensor) -> torch.Tensor:  # input: [B,1,1,1], returns: []
            nonlocal validation_count
            validation_count += 1
            return original_any(input_tensor)  # []

        monkeypatch.setattr(torch, "any", counting_any)
        lpips_model._expects_nonnegative_distance = True
        lpips_model.validate_nonnegative_once = True
        input_tensor = torch.zeros(1, 3, 32, 32)  # [B,3,H,W]

        first_distance = lpips_model(input_tensor, input_tensor.clone())  # [B,1,1,1]
        second_distance = lpips_model(input_tensor, input_tensor.clone())  # [B,1,1,1]

        assert torch.all(first_distance == 0)
        assert torch.all(second_distance == 0)
        assert lpips_model._validated_nonnegative_distance is True
        assert validation_count == 1


@pytest.mark.L1
class TestGramMatrixLoss:
    """Tests for Gram matrix style loss."""

    @pytest.fixture
    def gram_model(self):
        """Create GramMatrixLoss model."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.gram import (
            GramMatrixLoss,
        )

        return GramMatrixLoss()

    def test_gram_init(self, gram_model):
        """Test GramMatrixLoss initialization."""
        assert gram_model is not None
        assert hasattr(gram_model, "vgg")
        assert hasattr(gram_model, "feature_layers")
        assert gram_model.feature_layers == [2, 7, 12, 21]
        assert gram_model.channels_last is False
        assert gram_model.cudnn_benchmark is None

    @pytest.mark.GPU
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for convolution-layout coverage")
    def test_gram_channels_last_matches_contiguous_with_tolerance(self) -> None:
        """Eager channels-last Gram should preserve losses and reconstruction gradients."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.gram import (
            GramMatrixLoss,
        )

        reference = GramMatrixLoss(channels_last=False).eval().cuda()
        candidate = GramMatrixLoss(channels_last=True).eval().cuda()
        candidate.load_state_dict(reference.state_dict())

        four_dimensional_weights = [parameter for parameter in candidate.parameters() if parameter.ndim == 4]
        assert four_dimensional_weights
        assert all(weight.is_contiguous(memory_format=torch.channels_last) for weight in four_dimensional_weights)

        generator = torch.Generator(device="cuda").manual_seed(20260823)
        geometries = ((64, 64), (48, 80), (80, 48))
        for dtype in (torch.float32, torch.bfloat16):
            for height, width in geometries:
                original = torch.randn(  # [B,3,H,W]
                    1, 3, height, width, device="cuda", dtype=dtype, generator=generator
                ).clamp(-1, 1)
                reconstruction = torch.randn(  # [B,3,H,W]
                    1, 3, height, width, device="cuda", dtype=dtype, generator=generator
                ).clamp(-1, 1)
                reference_reconstruction = reconstruction.detach().clone().requires_grad_(True)  # [B,3,H,W]
                candidate_reconstruction = reconstruction.detach().clone().requires_grad_(True)  # [B,3,H,W]

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                    reference_loss = reference(reference_reconstruction, original).mean()  # []
                    candidate_loss = candidate(candidate_reconstruction, original).mean()  # []
                reference_loss.backward()
                candidate_loss.backward()

                assert reference_reconstruction.grad is not None
                assert candidate_reconstruction.grad is not None
                gradient_difference = (
                    candidate_reconstruction.grad.float() - reference_reconstruction.grad.float()
                )  # [B,3,H,W]
                gradient_absolute_max = gradient_difference.abs().max()  # []
                gradient_relative_l2 = (
                    gradient_difference.norm()
                    / reference_reconstruction.grad.float()
                    .norm()
                    .clamp_min(  # []
                        1e-12
                    )
                )

                torch.testing.assert_close(candidate_loss, reference_loss, rtol=5e-4, atol=5e-7)
                assert gradient_absolute_max.item() <= 1e-5
                assert gradient_relative_l2.item() <= 0.025

    def test_gram_channels_last_rejects_trainable_vgg(self) -> None:
        """Weight-layout conversion must remain restricted to frozen loss modules."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.gram import (
            GramMatrixLoss,
        )

        with pytest.raises(ValueError, match="requires frozen VGG weights"):
            GramMatrixLoss(requires_grad=True, channels_last=True)

        with pytest.raises(ValueError, match="requires frozen VGG weights"):
            GramMatrixLoss(requires_grad=True, cudnn_benchmark=False)

    def test_gram_feature_extraction_stops_after_last_requested_layer(self, gram_model) -> None:
        """Unused VGG19 tail layers should not run after all Gram features exist."""

        class AddOne(nn.Module):
            def forward(self, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [B,C,H,W]
                return tensor + 1.0  # [B,C,H,W]

        class ForbiddenTail(nn.Module):
            def forward(self, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [B,C,H,W]
                del tensor
                raise AssertionError("VGG tail ran after the final requested Gram feature")

        gram_model.vgg = nn.Sequential(AddOne(), AddOne(), ForbiddenTail())
        gram_model.feature_layers = [0, 1]
        input_tensor = torch.zeros(1, 3, 2, 2)  # [B,C,H,W]

        features = gram_model.get_features(input_tensor)  # list[[B,C,H,W]]

        assert len(features) == 2
        expected_first_feature = torch.ones_like(input_tensor)  # [B,C,H,W]
        expected_second_feature = torch.full_like(input_tensor, 2.0)  # [B,C,H,W]
        torch.testing.assert_close(features[0], expected_first_feature)
        torch.testing.assert_close(features[1], expected_second_feature)

    def test_gram_legacy_feature_layers_match_historical_inplace_features(self, gram_model) -> None:
        """Legacy convolution taps should retain their historical in-place-mutated values."""

        class Shift(nn.Module):
            def __init__(self, offset: float) -> None:
                super().__init__()
                self.offset: float = offset

            def forward(self, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [B,C,H,W]
                return tensor + self.offset  # [B,C,H,W]

        def make_feature_stack() -> nn.Sequential:
            return nn.Sequential(
                Shift(-1.0),
                nn.ReLU(inplace=True),
                Shift(-2.0),
                nn.ReLU(inplace=True),
            )

        input_tensor = torch.full((1, 1, 1, 2), 2.0)  # [B,C,H,W]
        input_tensor[..., 0] = 0.0  # [B,C,H,W]
        historical_features: list[torch.Tensor] = []
        historical_output = input_tensor.clone()  # [B,C,H,W]
        for layer_index, layer in enumerate(make_feature_stack()):
            historical_output = layer(historical_output)  # [B,C,H,W]
            if layer_index in (0, 2):
                historical_features.append(historical_output)

        gram_model.vgg = make_feature_stack()
        gram_model.feature_layers = [0, 2]
        extracted_features = gram_model.get_features(input_tensor.clone())  # list[[B,C,H,W]]

        assert len(extracted_features) == len(historical_features) == 2
        for extracted_feature, historical_feature in zip(extracted_features, historical_features, strict=True):
            torch.testing.assert_close(extracted_feature, historical_feature)

    def test_gram_forward(self, gram_model):
        """Test GramMatrixLoss forward pass."""
        batch_size = 2
        # Input in [-1, 1] range
        x_recon = torch.randn(batch_size, 3, 64, 64).clamp(-1, 1)
        x_orig = torch.randn(batch_size, 3, 64, 64).clamp(-1, 1)

        loss = gram_model(x_recon, x_orig)

        assert loss.shape == (batch_size,)
        assert torch.all(loss >= 0)

    def test_gram_same_input(self, gram_model):
        """Test GramMatrixLoss with identical inputs."""
        x = torch.randn(2, 3, 64, 64).clamp(-1, 1)
        loss = gram_model(x, x.clone())

        # Loss should be zero for identical inputs
        assert torch.allclose(loss, torch.zeros(2), atol=1e-6)


@pytest.mark.L0
class TestI3DVideoFeatureLoss:
    """Tests for I3D video Gram and feature loss."""

    @pytest.fixture
    def video_i3d_loss(self):
        """Create I3DVideoFeatureLoss with a small fake feature extractor."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.video_i3d import (
            I3DVideoFeatureLoss,
        )

        class FakeFeatureExtractor(nn.Module):
            def forward(self, videos: torch.Tensor) -> list[torch.Tensor]:  # videos: [B,3,T,H,W]
                pooled = videos.mean(dim=(3, 4), keepdim=True)  # [B,3,T,1,1]
                return [videos, pooled]

        return I3DVideoFeatureLoss(
            checkpoint_path=None,
            crop_num_frames=2,
            crop_size=2,
            feature_layers=[0, 1],
            feature_extractor=FakeFeatureExtractor(),
        )

    def test_i3d_video_feature_loss_forward(self, video_i3d_loss):
        """Video I3D loss should return per-sample non-negative penalties."""
        original = [torch.zeros(3, 3, 2, 2)]  # list[[T,C,H,W]]
        reconstructed = [torch.ones(3, 3, 2, 2)]  # list[[T,C,H,W]]

        gram_loss, feature_loss = video_i3d_loss(original, reconstructed)

        assert gram_loss.shape == (1,)
        assert feature_loss.shape == (1,)
        assert torch.all(gram_loss >= 0)
        assert torch.all(feature_loss > 0)

    def test_i3d_video_feature_loss_identical_inputs_are_zero(self, video_i3d_loss):
        """Video I3D loss should be zero when comparing a clip to itself."""
        video = [torch.randn(3, 3, 2, 2)]  # list[[T,C,H,W]]

        gram_loss, feature_loss = video_i3d_loss(video, [video[0].clone()])

        torch.testing.assert_close(gram_loss, torch.zeros(1))
        torch.testing.assert_close(feature_loss, torch.zeros(1))

    def test_i3d_temporal_padding_two_frame_clip_uses_both_frames(self) -> None:
        """Two-frame clips should not pad by repeating only the first frame."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.video_i3d import (
            I3DVideoFeatureLoss,
        )

        video = torch.arange(2, dtype=torch.float32).view(2, 1, 1, 1)  # [T,C,H,W]

        padded = I3DVideoFeatureLoss._pad_temporal(video, target_frames=6)  # [T',C,H,W]

        torch.testing.assert_close(padded[:, 0, 0, 0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))

    def test_i3d_feature_extractor_uses_safe_checkpoint_loader(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """I3D checkpoint loading should use the tokenizer safe checkpoint helper."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals import (
            video_i3d as video_i3d_module,
        )

        calls: dict[str, object] = {}

        def fake_load_torch_checkpoint(checkpoint_path: str, *, map_location: str) -> dict[str, torch.Tensor]:
            calls["checkpoint_path"] = checkpoint_path
            calls["map_location"] = map_location
            return {"weight": torch.tensor([1.0])}  # [1]

        def fake_load_state_dict(_module: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
            calls["state_dict"] = state_dict

        monkeypatch.setattr(video_i3d_module, "load_torch_checkpoint", fake_load_torch_checkpoint)
        monkeypatch.setattr(video_i3d_module.InceptionI3d, "load_state_dict", fake_load_state_dict)

        video_i3d_module._I3DIntermediateFeatureExtractor(checkpoint_path="s3://bucket/video_gpt.pt")

        assert calls["checkpoint_path"] == "s3://bucket/video_gpt.pt"
        assert calls["map_location"] == "cpu"
        state_dict = calls["state_dict"]
        assert isinstance(state_dict, dict)
        torch.testing.assert_close(state_dict["weight"], torch.tensor([1.0]))


@pytest.mark.L1
class TestI3DIntermediateFeatureExtractor:
    """Tests for the real I3D feature tap wiring without checkpoint IO."""

    def test_random_init_extractor_feature_shapes(self) -> None:
        """Random-init I3D should expose the expected AToken-style feature taps."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.video_i3d import (
            _I3DIntermediateFeatureExtractor,
        )

        extractor = _I3DIntermediateFeatureExtractor(checkpoint_path=None).eval()
        video = torch.randn(1, 3, 16, 224, 224)  # [B,3,T,H,W]

        with torch.no_grad():
            features = extractor(video)  # list[[B,C,T,H,W]]

        assert len(features) == 5
        assert [feature.shape[1] for feature in features] == [64, 256, 512, 832, 1024]
        for feature in features:
            assert feature.ndim == 5
            assert feature.shape[0] == 1


@pytest.mark.L0
class TestImageTextLoss:
    """Tests for image-text losses."""

    @pytest.fixture
    def siglip_distil_loss(self):
        """Create SiglipDistilLoss."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import (
            SiglipDistilLoss,
        )

        return SiglipDistilLoss(temperature=1.0)

    @pytest.fixture
    def clip_loss(self):
        """Create ClipLoss."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import ClipLoss

        return ClipLoss()

    @pytest.fixture
    def siglip_loss(self):
        """Create SigLipLoss."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import (
            SigLipLoss,
        )

        return SigLipLoss()

    def test_siglip_distil_init(self, siglip_distil_loss):
        """Test SiglipDistilLoss initialization."""
        assert siglip_distil_loss is not None
        assert siglip_distil_loss.temperature == 1.0

    def test_siglip_distil_loss_forward_without_accelerator(self, siglip_distil_loss):
        """SiglipDistilLoss should fall back to single-process mode when accelerator is None."""
        batch_size = 4
        feat_dim = 512
        image_features = torch.randn(batch_size, feat_dim)
        text_features = torch.randn(batch_size, feat_dim)
        teacher_image_features = torch.randn(batch_size, feat_dim)
        logit_scale = nn.Parameter(torch.ones([]) * 2.6592)
        logit_bias = nn.Parameter(torch.zeros([]))
        teacher_logit_scale = torch.ones([]) * 2.6592
        teacher_logit_bias = torch.zeros([])

        loss = siglip_distil_loss(
            image_features=image_features,
            text_features=text_features,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            teacher_image_features=teacher_image_features,
            teacher_logit_scale=teacher_logit_scale,
            teacher_logit_bias=teacher_logit_bias,
            accelerator=None,
        )

        assert loss.numel() == 1
        assert torch.isfinite(loss)

    def test_distributed_global_mean_compensates_for_ddp_gradient_average(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The forward value should be globally weighted while the local gradient includes world size."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            image_text_loss as image_text_loss_module,
        )

        def fake_all_reduce(value: torch.Tensor, op: object) -> None:  # value: []
            assert op == torch.distributed.ReduceOp.SUM
            value.add_(2.25)  # []

        monkeypatch.setattr(image_text_loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(image_text_loss_module.dist, "get_world_size", lambda: 4)
        monkeypatch.setattr(image_text_loss_module.dist, "all_reduce", fake_all_reduce)

        local_mean = torch.tensor(3.0, requires_grad=True)  # []
        local_count = torch.tensor(2)  # []
        global_count = torch.tensor(8)  # []
        global_mean = image_text_loss_module._DistributedGlobalMean.apply(  # []
            local_mean,
            local_count,
            global_count,
        )
        global_mean.backward()

        # This rank contributes 3 * 2/8 = 0.75; the fake peers contribute 2.25.
        expected_global_mean = torch.tensor(3.0)  # []
        torch.testing.assert_close(global_mean, expected_global_mean)
        assert local_mean.grad is not None
        # DDP will divide this local gradient by four, so compensate by 4 * 2/8 = 1.
        expected_local_gradient = torch.tensor(1.0)  # []
        torch.testing.assert_close(local_mean.grad, expected_local_gradient)

    def test_distributed_global_mean_uses_saved_tensor_hooks_for_backward_scale(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Autograd must save the scale and skip a world-size-one collective."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            image_text_loss as image_text_loss_module,
        )

        saved_tensors: list[torch.Tensor] = []

        def pack(tensor: torch.Tensor) -> torch.Tensor:  # tensor: []
            saved_tensors.append(tensor)
            return tensor

        def unpack(tensor: torch.Tensor) -> torch.Tensor:  # tensor: []
            return tensor

        monkeypatch.setattr(image_text_loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(image_text_loss_module.dist, "get_world_size", lambda: 1)

        def unexpected_all_reduce(_value: torch.Tensor, op: object) -> None:  # value: []
            raise AssertionError(f"world-size-one mean unexpectedly issued {op}")

        monkeypatch.setattr(image_text_loss_module.dist, "all_reduce", unexpected_all_reduce)

        local_mean = torch.tensor(3.0, requires_grad=True)  # []
        local_count = torch.tensor(2)  # []
        global_count = torch.tensor(8)  # []
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            global_mean = image_text_loss_module._DistributedGlobalMean.apply(  # []
                local_mean,
                local_count,
                global_count,
            )
            global_mean.backward()

        assert len(saved_tensors) == 1
        torch.testing.assert_close(saved_tensors[0], torch.tensor(0.25))

    def test_clip_perceptual_dependency_is_lazy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Importing loss configs must not require the optional OpenAI CLIP package."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals import (
            clip as clip_module,
        )

        monkeypatch.setitem(sys.modules, "clip", None)

        with pytest.raises(ModuleNotFoundError, match="optional OpenAI CLIP package"):
            clip_module.load_clip_vision_model_with_activations()

    def test_siglip_distil_loss_applies_distributed_local_loss_scaling(
        self,
        siglip_distil_loss,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Local SigLIP distillation should pass local and global counts to its reducer."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            image_text_loss as image_text_loss_module,
        )

        class FakeDistributedAccelerator(MockAccelerator):
            def __init__(self) -> None:
                super().__init__()
                self.num_processes = 4
                self.process_index = 1

        student_logits = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 4.0  # [B,N]
        teacher_logits = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 5.0  # [B,N]
        all_masks = torch.ones(8, dtype=torch.bool)  # [N]
        local_masks = torch.ones(2, dtype=torch.bool)  # [B]
        captured: dict[str, object] = {}

        def fake_get_logits(*_args: object, **_kwargs: object) -> tuple[object, ...]:
            return student_logits, student_logits, teacher_logits, teacher_logits, all_masks, local_masks, 2

        def fake_apply(
            value: torch.Tensor,
            local_count: torch.Tensor,
            global_count: torch.Tensor,
        ) -> torch.Tensor:  # value/local_count/global_count: [], returns: []
            captured["local_count"] = local_count.item()
            captured["global_count"] = global_count.item()
            captured["value"] = value.detach().clone()
            return value  # []

        monkeypatch.setattr(siglip_distil_loss, "get_logits", fake_get_logits)
        monkeypatch.setattr(image_text_loss_module._DistributedGlobalMean, "apply", staticmethod(fake_apply))

        features = torch.zeros(2, 4)  # [B,D]
        scalar = torch.ones(())  # []
        loss = siglip_distil_loss(
            image_features=features,
            text_features=features,
            logit_scale=scalar,
            logit_bias=scalar,
            teacher_image_features=features,
            teacher_logit_scale=scalar,
            teacher_logit_bias=scalar,
            accelerator=FakeDistributedAccelerator(),
        )

        assert captured["local_count"] == 2
        assert captured["global_count"] == 8
        assert isinstance(captured["value"], torch.Tensor)
        torch.testing.assert_close(loss, captured["value"])

    def test_clip_loss_forward(self, clip_loss):
        """Test ClipLoss forward pass."""
        batch_size = 4
        feat_dim = 512
        image_features = torch.randn(batch_size, feat_dim)
        text_features = torch.randn(batch_size, feat_dim)
        logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

        loss = clip_loss(
            image_features=image_features,
            text_features=text_features,
            logit_scale=logit_scale,
            logit_bias=None,
            accelerator=MockAccelerator(),
        )

        assert loss.numel() == 1
        assert loss >= 0

    def test_siglip_loss_forward(self, siglip_loss):
        """Test SigLipLoss forward pass."""
        batch_size = 4
        feat_dim = 512
        image_features = torch.randn(batch_size, feat_dim)
        text_features = torch.randn(batch_size, feat_dim)
        logit_scale = nn.Parameter(torch.ones([]) * 2.6592)
        logit_bias = nn.Parameter(torch.zeros([]))

        loss = siglip_loss(
            image_features=image_features,
            text_features=text_features,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            accelerator=MockAccelerator(),
        )

        assert loss.numel() == 1
        assert loss >= 0

    def test_siglip_loss_distributed_path_uses_gathered_features(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SigLipLoss should include cross-rank negatives when distributed is initialized."""
        # Declared test adaptation (SPEC MR-O Q-50, RF-024T P3 D-P3-1): the subject is located from this file, so the
        # lookup holds for any working directory and in the assembled layout; the legacy literal is repository-root relative.
        module_path = Path(__file__).resolve().parents[0] / "image_text_loss.py"
        spec = importlib.util.spec_from_file_location("image_text_loss_under_test", module_path)
        assert spec is not None
        assert spec.loader is not None
        image_text_loss_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(image_text_loss_module)
        SigLipLoss = image_text_loss_module.SigLipLoss

        class FakeDistributedAccelerator(MockAccelerator):
            def __init__(self) -> None:
                super().__init__()
                self.num_processes = 2
                self.process_index = 1

        captured: dict[str, object] = {}

        def fake_gather_features(
            image_features: torch.Tensor,
            text_features: torch.Tensor,
            accelerator: object,
            local_loss: bool = False,
            gather_with_grad: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
            del accelerator
            captured["local_loss"] = local_loss
            captured["gather_with_grad"] = gather_with_grad
            zeros = torch.zeros_like(image_features)  # [B,D]
            all_image_features = torch.cat([zeros, image_features], dim=0)  # [A,D]
            all_text_features = torch.cat([zeros, text_features], dim=0)  # [A,D]
            all_masks = torch.ones(all_image_features.shape[0], dtype=torch.bool)  # [A]
            local_mask = torch.ones(image_features.shape[0], dtype=torch.bool)  # [B]
            return all_image_features, all_text_features, all_masks, local_mask, image_features.shape[0]

        def fake_apply(
            value: torch.Tensor,
            local_count: torch.Tensor,
            global_count: torch.Tensor,
        ) -> torch.Tensor:  # value/local_count/global_count: [], returns: []
            captured["local_count"] = local_count.item()
            captured["global_count"] = global_count.item()
            return value  # []

        monkeypatch.setattr(image_text_loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(image_text_loss_module, "gather_features", fake_gather_features)
        monkeypatch.setattr(image_text_loss_module._DistributedGlobalMean, "apply", staticmethod(fake_apply))

        siglip_loss = SigLipLoss()
        image_features = torch.randn(2, 4)  # [B,D]
        text_features = torch.randn(2, 4)  # [B,D]
        loss = siglip_loss(
            image_features=image_features,
            text_features=text_features,
            logit_scale=torch.ones(()),  # []
            logit_bias=torch.zeros(()),  # []
            accelerator=FakeDistributedAccelerator(),
        )

        assert captured["local_loss"] is True
        assert captured["gather_with_grad"] is True
        assert captured["local_count"] == 2
        assert captured["global_count"] == 4
        assert torch.isfinite(loss)


@pytest.mark.L0
class TestLPIPSWithDiscriminator:
    """Tests for combined LPIPSWithDiscriminator loss."""

    @pytest.fixture(autouse=True)
    def _force_single_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep these unit tests off any leaked distributed code path."""
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    @pytest.fixture
    def loss_model(self):
        """Create LPIPSWithDiscriminator model with minimal config."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        return LPIPSWithDiscriminator(
            kl_weight=1e-6,
            pixel_weight=1.0,
            perceptual_weight=0.0,  # Disable for faster tests
            clip_weight=0.0,  # Disable for faster tests
            gram_weight=0.0,
            use_disc_loss=False,
            use_itc_loss=False,
            use_itd_loss=False,
            use_post_itd_loss=False,
            normalize_loss=True,
        )

    def test_lpips_with_disc_init(self, loss_model):
        """Test LPIPSWithDiscriminator initialization."""
        assert loss_model is not None
        assert loss_model.kl_weight == 1e-6
        assert loss_model.pixel_weight == 1.0
        assert loss_model.use_disc_loss is False
        assert loss_model.perceptual_validate_nonnegative_once is False

    def test_commitment_loss_uses_global_token_count_scaling_under_ddp(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Uneven RQ token counts should produce a global rather than rank-local mean."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            sparse_gan_loss as loss_module,
        )

        def _fake_all_reduce(value: torch.Tensor) -> None:
            assert value.shape == ()
            value.add_(6.0)  # []

        monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(loss_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(loss_module.dist, "all_reduce", _fake_all_reduce)

        loss_model = loss_module.LPIPSWithDiscriminator(
            discrete_weight=1.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_rec_loss=False,
            use_reg_loss=False,
        )
        local_commitment_mean = torch.tensor(4.0, requires_grad=True)  # []

        loss, log = loss_model(  # [], dict
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=None,
            commit_loss=local_commitment_mean,
            commitment_token_count=2,
            task_type="image_rec_p16",
            accelerator=MockAccelerator(),
        )
        loss.backward()

        # world_size * local_count / global_count = 2 * 2 / (2 + 6) = 0.5.
        expected_loss = torch.tensor(2.0)  # []
        expected_gradient = torch.tensor(0.5)  # []
        expected_logged_mean = torch.tensor(4.0)  # []
        torch.testing.assert_close(loss.detach(), expected_loss)
        torch.testing.assert_close(local_commitment_mean.grad, expected_gradient)
        torch.testing.assert_close(log["train-image_rec_p16/commit_loss"], expected_logged_mean)

    def test_prefetched_commitment_count_preserves_single_rank_loss_and_gradient(self) -> None:
        """CPU-prefetched RQ counts should preserve exact single-rank semantics."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        loss_model = LPIPSWithDiscriminator(
            discrete_weight=1.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_rec_loss=False,
            use_reg_loss=False,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        normalizer = loss_model.prepare_commitment_distributed_normalizer(5)
        assert normalizer is not None
        commitment_mean = torch.tensor(3.0, requires_grad=True)  # []

        loss, _ = loss_model(  # [], dict
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=None,
            commit_loss=commitment_mean,
            commitment_token_count=5,
            commitment_distributed_normalizer=normalizer,
            task_type="image_rec_p16",
            accelerator=MockAccelerator(),
        )
        loss.backward()

        expected_loss = torch.tensor(3.0)  # []
        expected_gradient = torch.tensor(1.0)  # []
        torch.testing.assert_close(loss.detach(), expected_loss)
        torch.testing.assert_close(commitment_mean.grad, expected_gradient)

    def test_prefetched_commitment_count_rejects_quantizer_token_count_drift(self) -> None:
        """A stale input-side prefetch must not silently normalize a changed encoder token count."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        loss_model = LPIPSWithDiscriminator(
            discrete_weight=1.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_rec_loss=False,
            use_reg_loss=False,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        normalizer = loss_model.prepare_commitment_distributed_normalizer(7)
        assert normalizer is not None

        class MockWork:
            def __init__(self) -> None:
                self.waited = False

            def wait(self) -> None:
                self.waited = True

        work = MockWork()
        normalizer.work = work
        commitment_mean = torch.tensor(3.0, requires_grad=True)  # []

        with pytest.raises(ValueError, match="prefetched 7, actual 5"):
            loss_model(  # [], dict
                img_list=[],
                rec_list=None,
                img_resize=[],
                rec_resize=None,
                posteriors=None,
                commit_loss=commitment_mean,
                commitment_token_count=5,
                commitment_distributed_normalizer=normalizer,
                task_type="image_rec_p16",
                accelerator=MockAccelerator(),
            )
        assert work.waited

    def test_compute_reg_loss_uses_global_count_scaling_under_ddp(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Uneven local KL counts should be weighted by global element count."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            sparse_gan_loss as loss_module,
        )

        class _FixedPosterior:
            def __init__(self) -> None:
                self.kl_values = torch.tensor([1.0, 3.0], dtype=torch.float32, requires_grad=True)  # [N]
                self.logvar = torch.tensor([[1.0, 4.0], [2.0, 3.0]], dtype=torch.float32)  # [N,C]

            def kl(self) -> torch.Tensor:
                return self.kl_values  # [N]

        packed_all_reduce_payloads = [(12.0, 6.0), (0.0, 6.0)]

        def _fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            if op == loss_module.dist.ReduceOp.MAX:
                tensor.fill_(max(float(tensor.item()), 5.0))  # []
                return
            if op == loss_module.dist.ReduceOp.MIN:
                tensor.fill_(min(float(tensor.item()), -1.0))  # []
                return
            if tensor.ndim == 0:
                tensor.add_(6.0)  # []
                return
            remote_sum, remote_count = packed_all_reduce_payloads.pop(0)
            tensor.add_(tensor.new_tensor([remote_sum, remote_count]))  # [2]

        monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(loss_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(loss_module.dist, "all_reduce", _fake_all_reduce)

        loss_model = loss_module.LPIPSWithDiscriminator(
            kl_weight=1.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            gen_weight=1.0,
            use_rec_loss=False,
            normalize_loss=False,
        )
        posterior = _FixedPosterior()

        loss, log = loss_model.compute_reg_loss(posterior, {}, "train")

        expected_local_ddp_loss = torch.tensor(1.0, dtype=torch.float32)  # []
        expected_global_log = torch.tensor(2.0, dtype=torch.float32)  # []
        expected_logvar_max = torch.tensor(5.0, dtype=torch.float32)  # []
        expected_logvar_min = torch.tensor(-1.0, dtype=torch.float32)  # []
        torch.testing.assert_close(loss, expected_local_ddp_loss)
        torch.testing.assert_close(log["train/kl_loss"], expected_global_log)
        torch.testing.assert_close(log["train/logvar_max"], expected_logvar_max)
        torch.testing.assert_close(log["train/logvar_min"], expected_logvar_min)

        loss.backward()

        expected_grad = torch.full((2,), 0.25, dtype=torch.float32)  # [N]
        torch.testing.assert_close(posterior.kl_values.grad, expected_grad)

    def test_packed_reconstruction_counts_preserve_loss_and_gradients(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """One packed count reduction should match three scalar normalizations."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            sparse_gan_loss as loss_module,
        )

        remote_counts = [1.0, 3.0, 1.0]
        scalar_reduction_index = 0
        reduction_shapes: list[tuple[int, ...]] = []

        def _fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            nonlocal scalar_reduction_index
            del op
            reduction_shapes.append(tuple(tensor.shape))
            if tensor.numel() == 3:
                tensor += tensor.new_tensor(remote_counts)  # [3]
                return
            tensor += tensor.new_tensor(remote_counts[scalar_reduction_index])  # []
            scalar_reduction_index += 1

        monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(loss_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(loss_module.dist, "all_reduce", _fake_all_reduce)

        common_loss_kwargs = {
            "kl_weight": 1.0,
            "pixel_weight": 1.0,
            "perceptual_weight": 0.0,
            "clip_weight": 0.0,
            "gram_weight": 0.0,
            "gen_weight": 1.0,
            "use_rec_loss": True,
            "use_reg_loss": True,
            "normalize_loss": True,
            "outlier_loss_weight": 1.0,
            "outlier_loss_threshold": 1.0,
            "globally_reduce_loss_metrics": False,
        }
        scalar_model = loss_module.LPIPSWithDiscriminator(**common_loss_kwargs)
        packed_model = loss_module.LPIPSWithDiscriminator(
            **common_loss_kwargs,
            pack_reconstruction_normalization_reductions=True,
        )
        image_list = [torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)]  # list[[T,C,H,W]]
        scalar_rec_list = [torch.full_like(image, 0.25, requires_grad=True) for image in image_list]
        packed_rec_list = [rec.detach().clone().requires_grad_(True) for rec in scalar_rec_list]
        posterior_mean = torch.tensor(
            [[0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )  # [N,C]
        scalar_posterior = MockPosterior(batch_size=2, latent_dim=4)
        scalar_posterior.mean = posterior_mean.clone().requires_grad_(True)
        packed_posterior = MockPosterior(batch_size=2, latent_dim=4)
        packed_posterior.mean = posterior_mean.clone().requires_grad_(True)

        scalar_loss, _ = scalar_model(
            img_list=image_list,
            rec_list=scalar_rec_list,
            img_resize=image_list,
            rec_resize=scalar_rec_list,
            posteriors=scalar_posterior,
            task_type="image_rec_p16",
            split="train",
            accelerator=MockAccelerator(),
        )
        packed_loss, _ = packed_model(
            img_list=image_list,
            rec_list=packed_rec_list,
            img_resize=image_list,
            rec_resize=packed_rec_list,
            posteriors=packed_posterior,
            task_type="image_rec_p16",
            split="train",
            accelerator=MockAccelerator(),
        )
        scalar_loss.backward()
        packed_loss.backward()

        assert reduction_shapes == [(), (), (), (3,)]
        torch.testing.assert_close(packed_loss.detach(), scalar_loss.detach())
        for packed_rec, scalar_rec in zip(packed_rec_list, scalar_rec_list, strict=True):
            torch.testing.assert_close(packed_rec.grad, scalar_rec.grad)
        torch.testing.assert_close(packed_posterior.mean.grad, scalar_posterior.mean.grad)

    def test_gloo_prefetched_reconstruction_counts_preserve_loss_and_gradients(self) -> None:
        """CPU-prefetched reconstruction counts must preserve the exact objective."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        common_loss_kwargs = {
            "kl_weight": 1.0,
            "pixel_weight": 1.0,
            "perceptual_weight": 0.0,
            "clip_weight": 0.0,
            "gram_weight": 0.0,
            "gen_weight": 1.0,
            "use_rec_loss": True,
            "use_reg_loss": True,
            "normalize_loss": True,
        }
        baseline_model = LPIPSWithDiscriminator(**common_loss_kwargs)
        candidate_model = LPIPSWithDiscriminator(
            **common_loss_kwargs,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        image_list = [torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)]  # list[[T,C,H,W]]
        baseline_rec_list = [torch.full_like(image, 0.25, requires_grad=True) for image in image_list]
        candidate_rec_list = [rec.detach().clone().requires_grad_(True) for rec in baseline_rec_list]
        posterior_mean = torch.tensor(
            [[0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )  # [N,C]
        baseline_posterior = MockPosterior(batch_size=2, latent_dim=4)
        baseline_posterior.mean = posterior_mean.clone().requires_grad_(True)
        candidate_posterior = MockPosterior(batch_size=2, latent_dim=4)
        candidate_posterior.mean = posterior_mean.clone().requires_grad_(True)
        input_coords = torch.tensor(
            [[0, 0, 0, 0], [1, 0, 0, 0]],
            dtype=torch.int32,
        )  # [N,D]
        normalizer = candidate_model.prepare_reconstruction_distributed_normalizer(
            input_features=posterior_mean,
            input_coords=input_coords,
            num_reconstruction_samples=len(image_list),
        )
        assert normalizer is not None

        baseline_loss, _ = baseline_model(
            img_list=image_list,
            rec_list=baseline_rec_list,
            img_resize=image_list,
            rec_resize=baseline_rec_list,
            posteriors=baseline_posterior,
            task_type="image_rec_p16",
            split="train",
            accelerator=MockAccelerator(),
        )
        candidate_loss, _ = candidate_model(
            img_list=image_list,
            rec_list=candidate_rec_list,
            img_resize=image_list,
            rec_resize=candidate_rec_list,
            posteriors=candidate_posterior,
            task_type="image_rec_p16",
            split="train",
            accelerator=MockAccelerator(),
            reconstruction_distributed_normalizer=normalizer,
        )
        baseline_loss.backward()
        candidate_loss.backward()

        torch.testing.assert_close(candidate_loss.detach(), baseline_loss.detach())
        for candidate_rec, baseline_rec in zip(candidate_rec_list, baseline_rec_list, strict=True):
            torch.testing.assert_close(candidate_rec.grad, baseline_rec.grad)
        torch.testing.assert_close(candidate_posterior.mean.grad, baseline_posterior.mean.grad)

    def test_gloo_prefetched_reconstruction_counts_come_from_sparse_input(self) -> None:
        """Early reconstruction counts must match the row and frame-group layout."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        loss_model = LPIPSWithDiscriminator(
            use_rec_loss=True,
            use_reg_loss=True,
            perceptual_weight=0.0,
            clip_weight=0.0,
            outlier_loss_weight=1.0,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        input_features = torch.zeros(5, 4)  # [N,C]
        input_coords = torch.tensor(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 1],
            ],
            dtype=torch.int32,
        )  # [N,D]

        normalizer = loss_model.prepare_reconstruction_distributed_normalizer(
            input_features=input_features,
            input_coords=input_coords,
            num_reconstruction_samples=2,
        )

        assert normalizer is not None
        torch.testing.assert_close(normalizer.wait(), torch.tensor([2.0, 5.0, 3.0]))

    def test_accumulation_window_normalizer_prefetch_requires_backend(self) -> None:
        """Trainer lookahead must not be enabled without a reduction backend."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="requires Gloo or NCCL"):
            LPIPSWithDiscriminator(prefetch_distributed_normalizers_across_accumulation=True)

    def test_distributed_normalizer_prefetch_rejects_multiple_backends(self) -> None:
        """One normalizer must never be launched on two process groups."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="both Gloo and NCCL"):
            LPIPSWithDiscriminator(
                prefetch_distributed_normalizers_with_gloo=True,
                prefetch_distributed_normalizers_with_nccl=True,
            )

    def test_nccl_normalizer_prefetch_rejects_cpu_target(self) -> None:
        """NCCL prefetch should fail before attempting a collective on CPU."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        loss_model = LPIPSWithDiscriminator(
            use_itg_loss=True,
            use_rec_loss=False,
            prefetch_distributed_normalizers_with_nccl=True,
        )

        with pytest.raises(ValueError, match="requires a CUDA target"):
            loss_model.prepare_itg_distributed_normalizer(
                torch.tensor([[0, 1, -100]]),  # [B,S]
                None,
                target_device=torch.device("cpu"),
            )

    @staticmethod
    def _build_sparse_posterior(latent_mean: torch.Tensor, coords: torch.Tensor) -> object:
        """Build a sparse posterior with fixed means and unit variances."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        logvar = torch.zeros_like(latent_mean)  # [N,C]
        posterior_parameters = torch.cat([latent_mean, logvar], dim=1)  # [N,2C]
        sparse_parameters = SparseTensor(feats=posterior_parameters, coords=coords)  # feats: [N,2C], coords: [N,D]
        return DiagonalGaussianDistribution(sparse_parameters)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"lcr_loss_weight": -0.1}, "lcr_loss_weight"),
            ({"lcr_loss_threshold": 1.1}, "lcr_loss_threshold"),
            ({"lcr_loss_temporal_layout": "causal"}, "lcr_loss_temporal_layout"),
            ({"lcr_loss_temporal_tail_mode": "pad"}, "lcr_loss_temporal_tail_mode"),
            ({"lcr_loss_adaptive_multiplier": 0.0}, "lcr_loss_adaptive_multiplier"),
            ({"lcr_loss_adaptive_max": 0.0}, "lcr_loss_adaptive_max"),
            ({"lcr_loss_weight": 0.1, "use_reg_loss": False}, "requires use_reg_loss"),
            (
                {"lcr_loss_weight": 0.1, "lcr_loss_adaptive_weight": True, "use_rec_loss": False},
                "requires use_rec_loss",
            ),
        ],
    )
    def test_lcr_rejects_invalid_configuration(self, kwargs: dict[str, object], message: str) -> None:
        """Invalid LCR weights, targets, layouts, and tail modes should fail at construction."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match=message):
            LPIPSWithDiscriminator(perceptual_weight=0.0, clip_weight=0.0, **kwargs)

    def test_lcr_sparse_spatial_window_matches_pearson_hinge(self, loss_model) -> None:
        """One complete 2x2 window should match the exact upper-triangle Pearson mean."""
        latent_mean = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))

        lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-image_rec")
        lcr_loss.backward()

        expected_correlation = torch.tensor(-1.0 / 3.0, dtype=torch.float32)  # []
        expected_loss = torch.tensor(0.75 + 1.0 / 3.0, dtype=torch.float32)  # []
        torch.testing.assert_close(log["train-image_rec/image_localcorr"], expected_correlation)
        torch.testing.assert_close(log["train-image_rec/avg_localcorr"], expected_correlation)
        torch.testing.assert_close(lcr_loss, expected_loss)
        torch.testing.assert_close(log["train-image_rec/lcr_image_window_count"], torch.tensor(1.0))
        torch.testing.assert_close(log["train-image_rec/lcr_video_window_count"], torch.tensor(0.0))
        assert latent_mean.grad is not None
        assert torch.isfinite(latent_mean.grad).all()

    def test_lcr_distributed_mean_exposes_global_value_and_ddp_scaled_local_gradient(
        self,
        loss_model,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The LCR surrogate should be value-exact and cancel DDP's gradient averaging."""
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
        local_sum = torch.tensor(2.0, requires_grad=True)  # []
        global_sum = torch.tensor(10.0)  # []
        global_count = torch.tensor(4.0)  # []

        correlation = loss_model._distributed_lcr_correlation_mean(
            local_sum,
            global_sum,
            global_count,
        )  # []
        correlation.backward()

        torch.testing.assert_close(correlation.detach(), torch.tensor(2.5))
        assert local_sum.grad is not None
        torch.testing.assert_close(local_sum.grad, torch.tensor(0.5))

    @pytest.mark.parametrize(
        ("num_frames", "expected_video_windows", "expected_fallback_fraction"),
        [(1, 0.0, 0.0), (2, 1.0, 1.0), (3, 1.0, 0.0), (4, 2.0, 0.5), (5, 2.0, 0.0)],
    )
    def test_lcr_temporal_windows_cover_even_length_tails(
        self,
        loss_model,
        num_frames: int,
        expected_video_windows: float,
        expected_fallback_fraction: float,
    ) -> None:
        """Paper windows plus one overlapping tail should cover every supported latent length."""
        generator = torch.Generator().manual_seed(901 + num_frames)
        latent_mean = torch.randn(num_frames * 4, 6, generator=generator)  # [N,C]
        coords = torch.tensor(
            [
                [0, time_index, height_index, width_index, 0]
                for time_index in range(num_frames)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))

        _lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")

        torch.testing.assert_close(log["train-video_rec/lcr_image_window_count"], torch.tensor(1.0))
        torch.testing.assert_close(
            log["train-video_rec/lcr_video_window_count"],
            torch.tensor(expected_video_windows),
        )
        torch.testing.assert_close(
            log["train-video_rec/lcr_temporal_fallback_window_fraction"],
            torch.tensor(expected_fallback_fraction),
        )

    def test_lcr_drop_mode_preserves_paper_complete_window_subset(self, loss_model) -> None:
        """Drop mode should leave a two-frame latent without a complete post-first-frame pair."""
        latent_mean = torch.randn(8, 5, generator=torch.Generator().manual_seed(17))  # [N,C]
        coords = torch.tensor(
            [
                [0, time_index, height_index, width_index, 0]
                for time_index in range(2)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))
        loss_model.lcr_loss_temporal_tail_mode = "drop"

        _lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")

        torch.testing.assert_close(log["train-video_rec/lcr_video_window_count"], torch.tensor(0.0))
        torch.testing.assert_close(log["train-video_rec/video_localcorr"], torch.tensor(0.0))

    @pytest.mark.parametrize(
        ("num_frames", "expected_image_windows", "expected_video_windows", "expected_fallback_fraction"),
        [
            (1, 1.0, 0.0, 0.0),
            (2, 0.0, 1.0, 0.0),
            (3, 0.0, 2.0, 0.5),
            (4, 0.0, 2.0, 0.0),
            (5, 0.0, 3.0, 1.0 / 3.0),
        ],
    )
    def test_lcr_uniform_temporal_windows_pair_from_first_frame(
        self,
        loss_model: Any,
        num_frames: int,
        expected_image_windows: float,
        expected_video_windows: float,
        expected_fallback_fraction: float,
    ) -> None:
        """Uniform layout should pair from t=0 and overlap only an odd final tail."""
        generator = torch.Generator().manual_seed(1901 + num_frames)
        latent_mean = torch.randn(num_frames * 4, 6, generator=generator)  # [N,C]
        coords = torch.tensor(
            [
                [0, time_index, height_index, width_index, 0]
                for time_index in range(num_frames)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))
        loss_model.lcr_loss_temporal_layout = "uniform"

        _lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")

        torch.testing.assert_close(
            log["train-video_rec/lcr_image_window_count"],
            torch.tensor(expected_image_windows),
        )
        torch.testing.assert_close(
            log["train-video_rec/lcr_video_window_count"],
            torch.tensor(expected_video_windows),
        )
        torch.testing.assert_close(
            log["train-video_rec/lcr_temporal_fallback_window_fraction"],
            torch.tensor(expected_fallback_fraction),
        )

    @pytest.mark.parametrize("num_frames", range(1, 10))
    def test_lcr_uniform_with_spatial_drop_matches_paper_temporal_window_count(
        self,
        loss_model: Any,
        num_frames: int,
    ) -> None:
        """Dropping the uniform odd tail should isolate pair alignment at equal window count."""
        generator = torch.Generator().manual_seed(3901 + num_frames)
        latent_mean = torch.randn(num_frames * 4, 6, generator=generator)  # [N,C]
        coords = torch.tensor(
            [
                [0, time_index, height_index, width_index, 0]
                for time_index in range(num_frames)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))

        _paper_loss, paper_log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")
        loss_model.lcr_loss_temporal_layout = "uniform_with_first_frame_spatial"
        loss_model.lcr_loss_temporal_tail_mode = "drop"
        _matched_loss, matched_log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")

        torch.testing.assert_close(
            matched_log["train-video_rec/lcr_image_window_count"],
            paper_log["train-video_rec/lcr_image_window_count"],
        )
        torch.testing.assert_close(
            matched_log["train-video_rec/lcr_video_window_count"],
            paper_log["train-video_rec/lcr_video_window_count"],
        )
        torch.testing.assert_close(
            matched_log["train-video_rec/lcr_temporal_fallback_window_fraction"],
            torch.tensor(0.0),
        )

    @pytest.mark.parametrize(
        ("temporal_layout", "expected_image_windows", "expected_video_windows", "expected_fallback_fraction"),
        [
            ("first_frame_spatial", 5.0, 6.0, 1.0 / 3.0),
            ("uniform", 1.0, 8.0, 1.0 / 4.0),
            ("uniform_with_first_frame_spatial", 5.0, 8.0, 1.0 / 4.0),
        ],
    )
    def test_lcr_temporal_layout_handles_mixed_frame_counts_in_one_sparse_batch(
        self,
        loss_model: Any,
        temporal_layout: str,
        expected_image_windows: float,
        expected_video_windows: float,
        expected_fallback_fraction: float,
    ) -> None:
        """Packed samples must use their own temporal extent when selecting LCR windows."""
        frame_counts = [1, 2, 3, 4, 5]
        latent_mean = torch.randn(sum(frame_counts) * 4, 6, generator=torch.Generator().manual_seed(2147))  # [N,C]
        coords = torch.tensor(
            [
                [sample_index, time_index, height_index, width_index, 0]
                for sample_index, num_frames in enumerate(frame_counts)
                for time_index in range(num_frames)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))
        loss_model.lcr_loss_temporal_layout = temporal_layout

        _lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-video_rec")

        torch.testing.assert_close(
            log["train-video_rec/lcr_image_window_count"],
            torch.tensor(expected_image_windows),
        )
        torch.testing.assert_close(
            log["train-video_rec/lcr_video_window_count"],
            torch.tensor(expected_video_windows),
        )
        torch.testing.assert_close(
            log["train-video_rec/lcr_temporal_fallback_window_fraction"],
            torch.tensor(expected_fallback_fraction),
        )

    def test_lcr_excludes_incomplete_spatial_edges_and_invalid_sparse_rows(self, loss_model) -> None:
        """Only complete 2x2 windows should count, and padded sparse rows should be ignored."""
        latent_mean = torch.randn(10, 5, generator=torch.Generator().manual_seed(33))  # [N,C]
        coords = torch.tensor(
            [
                *[[0, 0, height_index, width_index, 0] for height_index in range(3) for width_index in range(3)],
                [-1, -1, -1, -1, -1],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))

        lcr_loss, log = loss_model.compute_local_correlation_loss(posterior, {}, "train-image_rec")

        assert torch.isfinite(lcr_loss)
        torch.testing.assert_close(log["train-image_rec/lcr_image_window_count"], torch.tensor(1.0))

    @pytest.mark.parametrize(
        "temporal_layout",
        ["first_frame_spatial", "uniform", "uniform_with_first_frame_spatial"],
    )
    def test_lcr_dense_video_matches_sparse_layout(self, loss_model: Any, temporal_layout: str) -> None:
        """Every temporal layout must agree between dense and sparse posterior representations."""
        dense_mean = torch.randn(1, 5, 4, 2, 2, generator=torch.Generator().manual_seed(48))  # [B,C,T,H,W]
        sparse_mean = dense_mean.permute(0, 2, 3, 4, 1).reshape(-1, 5)  # [N,C]
        coords = torch.tensor(
            [
                [0, time_index, height_index, width_index, 0]
                for time_index in range(4)
                for height_index in range(2)
                for width_index in range(2)
            ],
            dtype=torch.int32,
        )  # [N,D]
        dense_posterior = SimpleNamespace(mean=dense_mean, raw_parameters=None)
        sparse_posterior = SimpleNamespace(mean=sparse_mean, raw_parameters=SimpleNamespace(coords=coords))
        loss_model.lcr_loss_temporal_layout = temporal_layout

        dense_loss, dense_log = loss_model.compute_local_correlation_loss(dense_posterior, {}, "train-video_rec")
        sparse_loss, sparse_log = loss_model.compute_local_correlation_loss(sparse_posterior, {}, "train-video_rec")

        torch.testing.assert_close(dense_loss, sparse_loss)
        for metric_name in (
            "image_localcorr",
            "video_localcorr",
            "avg_localcorr",
            "lcr_image_window_count",
            "lcr_video_window_count",
            "lcr_temporal_fallback_window_fraction",
        ):
            torch.testing.assert_close(
                dense_log[f"train-video_rec/{metric_name}"],
                sparse_log[f"train-video_rec/{metric_name}"],
            )

    def test_lcr_matches_released_ssvae_window_reference(self, loss_model) -> None:
        """Vectorized LCR must match the released explicit-window calculation."""

        def explicit_pearson_mean(windows: torch.Tensor) -> torch.Tensor:  # windows: [G,S,C], returns: []
            centered_windows = windows - windows.mean(dim=-1, keepdim=True)  # [G,S,C]
            normalized_windows = centered_windows / (centered_windows.norm(dim=-1, keepdim=True) + 1.0e-8)  # [G,S,C]
            similarities = normalized_windows @ normalized_windows.transpose(1, 2)  # [G,S,S]
            num_tokens = int(windows.shape[1])
            pair_indices = torch.triu_indices(num_tokens, num_tokens, offset=1)  # [2,P]
            return similarities[:, pair_indices[0], pair_indices[1]].mean()  # []

        dense_mean = torch.randn(2, 6, 5, 4, 6, generator=torch.Generator().manual_seed(148))  # [B,C,T,H,W]
        channel_mean = dense_mean.mean(dim=(0, 2, 3, 4), keepdim=True)  # [1,C,1,1,1]
        channel_std = dense_mean.std(dim=(0, 2, 3, 4), correction=1, keepdim=True)  # [1,C,1,1,1]
        standardized_mean = (dense_mean - channel_mean.detach()) / (channel_std.detach() + 1.0e-6)  # [B,C,T,H,W]
        batch_size, num_channels, num_frames, height, width = standardized_mean.shape
        spatial_windows = standardized_mean.reshape(
            batch_size,
            num_channels,
            num_frames,
            height // 2,
            2,
            width // 2,
            2,
        ).permute(0, 2, 3, 5, 4, 6, 1)  # [B,T,H/2,W/2,2,2,C]
        first_frame_windows = spatial_windows[:, :1].reshape(-1, 4, num_channels)  # [Gi,4,C]
        video_windows = (
            spatial_windows[:, 1:]
            .reshape(
                batch_size,
                (num_frames - 1) // 2,
                2,
                height // 2,
                width // 2,
                2,
                2,
                num_channels,
            )
            .permute(0, 1, 3, 4, 2, 5, 6, 7)
        )  # [B,(T-1)/2,H/2,W/2,2,2,2,C]
        video_windows = video_windows.reshape(-1, 8, num_channels)  # [Gv,8,C]
        expected_image_correlation = explicit_pearson_mean(first_frame_windows)  # []
        expected_video_correlation = explicit_pearson_mean(video_windows)  # []
        expected_average_correlation = (expected_image_correlation + expected_video_correlation) / 2.0  # []
        expected_lcr_loss = torch.relu(0.75 - expected_average_correlation)  # []
        dense_posterior = SimpleNamespace(mean=dense_mean, raw_parameters=None)

        lcr_loss, log = loss_model.compute_local_correlation_loss(dense_posterior, {}, "train-video_rec")

        torch.testing.assert_close(log["train-video_rec/image_localcorr"], expected_image_correlation)
        torch.testing.assert_close(log["train-video_rec/video_localcorr"], expected_video_correlation)
        torch.testing.assert_close(log["train-video_rec/avg_localcorr"], expected_average_correlation)
        torch.testing.assert_close(lcr_loss, expected_lcr_loss)

    def test_lcr_uniform_with_spatial_matches_explicit_component_reference(self, loss_model: Any) -> None:
        """Matched hybrid LCR must combine t=0 spatial and uniform temporal correlations."""

        def explicit_pearson_mean(windows: torch.Tensor) -> torch.Tensor:  # windows: [G,S,C], returns: []
            centered_windows = windows - windows.mean(dim=-1, keepdim=True)  # [G,S,C]
            normalized_windows = centered_windows / (centered_windows.norm(dim=-1, keepdim=True) + 1.0e-8)  # [G,S,C]
            similarities = normalized_windows @ normalized_windows.transpose(1, 2)  # [G,S,S]
            num_tokens = int(windows.shape[1])
            pair_indices = torch.triu_indices(num_tokens, num_tokens, offset=1)  # [2,P]
            return similarities[:, pair_indices[0], pair_indices[1]].mean()  # []

        dense_mean = torch.randn(2, 6, 4, 4, 6, generator=torch.Generator().manual_seed(3148))  # [B,C,T,H,W]
        channel_mean = dense_mean.mean(dim=(0, 2, 3, 4), keepdim=True)  # [1,C,1,1,1]
        channel_std = dense_mean.std(dim=(0, 2, 3, 4), correction=1, keepdim=True)  # [1,C,1,1,1]
        standardized_mean = (dense_mean - channel_mean.detach()) / (channel_std.detach() + 1.0e-6)  # [B,C,T,H,W]
        batch_size, num_channels, num_frames, height, width = standardized_mean.shape
        spatial_windows = standardized_mean.reshape(
            batch_size,
            num_channels,
            num_frames,
            height // 2,
            2,
            width // 2,
            2,
        ).permute(0, 2, 3, 5, 4, 6, 1)  # [B,T,H/2,W/2,2,2,C]
        first_frame_windows = spatial_windows[:, :1].reshape(-1, 4, num_channels)  # [Gi,4,C]
        video_windows = (
            spatial_windows.reshape(
                batch_size,
                num_frames // 2,
                2,
                height // 2,
                width // 2,
                2,
                2,
                num_channels,
            )
            .permute(0, 1, 3, 4, 2, 5, 6, 7)
            .reshape(-1, 8, num_channels)
        )  # [Gv,8,C]
        expected_image_correlation = explicit_pearson_mean(first_frame_windows)  # []
        expected_video_correlation = explicit_pearson_mean(video_windows)  # []
        expected_average_correlation = (expected_image_correlation + expected_video_correlation) / 2.0  # []
        expected_lcr_loss = torch.relu(0.75 - expected_average_correlation)  # []
        dense_posterior = SimpleNamespace(mean=dense_mean, raw_parameters=None)
        loss_model.lcr_loss_temporal_layout = "uniform_with_first_frame_spatial"
        loss_model.lcr_loss_temporal_tail_mode = "drop"

        lcr_loss, log = loss_model.compute_local_correlation_loss(dense_posterior, {}, "train-video_rec")

        torch.testing.assert_close(log["train-video_rec/image_localcorr"], expected_image_correlation)
        torch.testing.assert_close(log["train-video_rec/video_localcorr"], expected_video_correlation)
        torch.testing.assert_close(log["train-video_rec/avg_localcorr"], expected_average_correlation)
        torch.testing.assert_close(log["train-video_rec/lcr_temporal_fallback_window_fraction"], torch.tensor(0.0))
        torch.testing.assert_close(lcr_loss, expected_lcr_loss)

    def test_lcr_weight_is_not_video_rec_scaled_and_log_only_is_non_mutating(self, loss_model) -> None:
        """LCR is a latent regularizer, while log-only mode must leave the objective unchanged."""
        latent_mean = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(
            mean=latent_mean,
            logvar=torch.zeros_like(latent_mean),
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(latent_mean.shape[0]),
        )
        loss_model.gen_weight = 0.5
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 2.0

        reg_loss, log = loss_model.compute_reg_loss(posterior, {}, "train-video_rec", task_weight=24.0)

        expected_raw_lcr_loss = torch.tensor(0.75 + 1.0 / 3.0, dtype=torch.float32)  # []
        torch.testing.assert_close(reg_loss, expected_raw_lcr_loss)
        torch.testing.assert_close(log["train-video_rec/lcr_loss"], expected_raw_lcr_loss)
        torch.testing.assert_close(log["train-video_rec/weighted_lcr_loss"], expected_raw_lcr_loss)

        loss_model.lcr_loss_log_only = True
        log_only_loss, log_only_log = loss_model.compute_reg_loss(
            posterior,
            {},
            "train-video_rec",
            task_weight=24.0,
        )
        torch.testing.assert_close(log_only_loss, torch.tensor(0.0))
        torch.testing.assert_close(log_only_log["train-video_rec/lcr_loss"], expected_raw_lcr_loss)

    def test_metric_only_lcr_preserves_loss_and_gradients(
        self,
        loss_model,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Metric-only LCR must log the native statistic without changing optimization."""
        latent_values = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]

        def _build_posterior(latent_mean: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(
                mean=latent_mean,
                logvar=torch.zeros_like(latent_mean),  # [N,C]
                raw_parameters=SimpleNamespace(coords=coords),
                kl=lambda: latent_mean.square(),  # [N,C]
            )

        control_latent = latent_values.clone().requires_grad_(True)
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.25
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.0
        loss_model.lcr_loss_log_only = False
        loss_model.lcr_loss_adaptive_weight = False
        control_loss, control_log = loss_model.compute_reg_loss(
            _build_posterior(control_latent),
            {},
            "train-image_rec",
        )
        control_loss.backward()
        assert not any("lcr" in key for key in control_log)

        metric_latent = latent_values.clone().requires_grad_(True)
        loss_model.lcr_loss_log_only = True

        def _reject_adaptive_grad(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise AssertionError("Metric-only LCR must not evaluate adaptive gradients.")

        monkeypatch.setattr(torch.autograd, "grad", _reject_adaptive_grad)
        metric_loss, metric_log = loss_model.compute_reg_loss(
            _build_posterior(metric_latent),
            {},
            "train-image_rec",
        )
        metric_loss.backward()

        torch.testing.assert_close(metric_loss.detach(), control_loss.detach())
        torch.testing.assert_close(metric_latent.grad, control_latent.grad)
        torch.testing.assert_close(metric_log["train-image_rec/kl_loss"], control_log["train-image_rec/kl_loss"])
        torch.testing.assert_close(
            metric_log["train-image_rec/lcr_loss"],
            torch.tensor(0.75 + 1.0 / 3.0),
        )
        torch.testing.assert_close(metric_log["train-image_rec/lcr_effective_weight"], torch.tensor(0.0))
        torch.testing.assert_close(metric_log["train-image_rec/weighted_lcr_loss"], torch.tensor(0.0))
        assert not any("lcr_adaptive" in key for key in metric_log)

    def test_lcr_adaptive_weight_matches_encoder_gradient_ratio(self, loss_model) -> None:
        """Adaptive LCR should reproduce the released SSVAE gradient-norm balancing rule."""
        encoder_last_layer = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(71)))  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(
            mean=encoder_last_layer,
            logvar=torch.zeros_like(encoder_last_layer),
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(encoder_last_layer.shape[0]),
        )
        reconstruction_loss = encoder_last_layer.square().mean()  # []
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.02
        loss_model.lcr_loss_adaptive_weight = True
        loss_model.lcr_loss_adaptive_multiplier = 0.1

        reg_loss, log = loss_model.compute_reg_loss(
            posterior,
            {},
            "train-image_rec",
            reconstruction_loss=reconstruction_loss,
            encoder_last_layer=encoder_last_layer,
        )
        reg_loss.backward()

        expected_effective_weight = 0.1 * 0.02 * log["train-image_rec/lcr_adaptive_ratio"]  # []
        expected_weighted_loss = expected_effective_weight * log["train-image_rec/lcr_loss"]  # []
        expected_clip_fraction = torch.tensor(0.0)  # []
        torch.testing.assert_close(log["train-image_rec/lcr_effective_weight"], expected_effective_weight)
        torch.testing.assert_close(log["train-image_rec/weighted_lcr_loss"], expected_weighted_loss)
        torch.testing.assert_close(
            log["train-image_rec/lcr_adaptive_ratio_unclipped"],
            log["train-image_rec/lcr_adaptive_ratio"],
        )
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio_clip_fraction"], expected_clip_fraction)
        assert log["train-image_rec/lcr_reconstruction_grad_norm"] > 0
        assert log["train-image_rec/lcr_grad_norm"] > 0
        assert encoder_last_layer.grad is not None
        assert torch.isfinite(encoder_last_layer.grad).all()

    def test_lcr_adaptive_weight_caps_runaway_gradient_ratio(self, loss_model) -> None:
        """A tiny LCR gradient must not amplify its effective weight beyond the configured ceiling."""
        encoder_last_layer = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(77)))  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(
            mean=encoder_last_layer,
            logvar=torch.zeros_like(encoder_last_layer),  # [N,C]
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(encoder_last_layer.shape[0]),  # [N]
        )
        reconstruction_loss = 1_000.0 * encoder_last_layer.square().mean()  # []
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.02
        loss_model.lcr_loss_adaptive_weight = True
        loss_model.lcr_loss_adaptive_multiplier = 0.1
        loss_model.lcr_loss_adaptive_max = 0.5

        reg_loss, log = loss_model.compute_reg_loss(
            posterior,
            {},
            "train-image_rec",
            reconstruction_loss=reconstruction_loss,
            encoder_last_layer=encoder_last_layer,
        )
        reg_loss.backward()

        expected_ratio = torch.tensor(0.5)  # []
        expected_effective_weight = torch.tensor(0.001)  # []
        expected_clip_fraction = torch.tensor(1.0)  # []
        assert log["train-image_rec/lcr_adaptive_ratio_unclipped"] > expected_ratio
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio"], expected_ratio)
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio_clip_fraction"], expected_clip_fraction)
        torch.testing.assert_close(log["train-image_rec/lcr_effective_weight"], expected_effective_weight)
        assert encoder_last_layer.grad is not None
        assert torch.isfinite(encoder_last_layer.grad).all()

    def test_lcr_adaptive_weight_handles_zero_complete_windows(self, loss_model) -> None:
        """A legitimate zero-window batch should disable adaptive LCR without requesting gradients."""
        encoder_last_layer = nn.Parameter(torch.randn(1, 5, generator=torch.Generator().manual_seed(72)))  # [N,C]
        coords = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32)  # [N,D]
        posterior = SimpleNamespace(
            mean=encoder_last_layer,
            logvar=torch.zeros_like(encoder_last_layer),  # [N,C]
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(encoder_last_layer.shape[0]),  # [N]
        )
        reconstruction_loss = encoder_last_layer.square().mean()  # []
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.02
        loss_model.lcr_loss_adaptive_weight = True

        reg_loss, log = loss_model.compute_reg_loss(
            posterior,
            {},
            "train-image_rec",
            reconstruction_loss=reconstruction_loss,
            encoder_last_layer=encoder_last_layer,
        )

        torch.testing.assert_close(reg_loss, torch.zeros_like(reg_loss))  # []
        torch.testing.assert_close(log["train-image_rec/lcr_image_window_count"], torch.tensor(0.0))  # []
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio_unclipped"], torch.tensor(0.0))  # []
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio"], torch.tensor(0.0))  # []
        torch.testing.assert_close(log["train-image_rec/lcr_adaptive_ratio_clip_fraction"], torch.tensor(0.0))  # []
        torch.testing.assert_close(log["train-image_rec/lcr_effective_weight"], torch.tensor(0.0))  # []

    def test_lcr_adaptive_weight_rejects_disconnected_reconstruction_loss(self, loss_model) -> None:
        """Reconstruction disconnected from the adaptive reference layer must fail closed."""
        latent_mean = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(73)))  # [N,C]
        disconnected_layer = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(74)))  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(
            mean=latent_mean,
            logvar=torch.zeros_like(latent_mean),  # [N,C]
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(latent_mean.shape[0]),  # [N]
        )
        reconstruction_loss = latent_mean.square().mean()  # []
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.02
        loss_model.lcr_loss_adaptive_weight = True

        with pytest.raises(RuntimeError, match="not have been used in the graph"):
            loss_model.compute_reg_loss(
                posterior,
                {},
                "train-image_rec",
                reconstruction_loss=reconstruction_loss,
                encoder_last_layer=disconnected_layer,
            )

    def test_lcr_adaptive_weight_rejects_disconnected_lcr_loss(self, loss_model) -> None:
        """LCR disconnected from the adaptive reference layer must independently fail closed."""
        latent_mean = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(75)))  # [N,C]
        encoder_last_layer = nn.Parameter(torch.randn(4, 5, generator=torch.Generator().manual_seed(76)))  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(
            mean=latent_mean,
            logvar=torch.zeros_like(latent_mean),  # [N,C]
            raw_parameters=SimpleNamespace(coords=coords),
            kl=lambda: torch.zeros(latent_mean.shape[0]),  # [N]
        )
        reconstruction_loss = encoder_last_layer.square().mean()  # []
        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.lcr_loss_weight = 0.02
        loss_model.lcr_loss_adaptive_weight = True

        with pytest.raises(RuntimeError, match="not have been used in the graph"):
            loss_model.compute_reg_loss(
                posterior,
                {},
                "train-image_rec",
                reconstruction_loss=reconstruction_loss,
                encoder_last_layer=encoder_last_layer,
            )

    def test_outlier_penalty_uses_channelwise_per_frame_threshold(self, loss_model) -> None:
        """OPL should match the paper's vector mean/std interpretation per latent frame."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.outlier_loss_threshold = 1.0

        outlier_loss, log = loss_model.compute_outlier_penalty_loss(posterior, {}, "train")

        expected_outlier_loss = torch.tensor((7.5 - 4.3301272) / 4.0, dtype=torch.float32)  # []
        expected_margin_max = torch.tensor(7.5 - 4.3301272, dtype=torch.float32)  # []
        expected_outlier_fraction = torch.tensor(0.25, dtype=torch.float32)  # []
        torch.testing.assert_close(outlier_loss, expected_outlier_loss)
        assert set(log) == {
            "train/outlier_loss",
            "train/outlier_group_count",
            "train/latent_outlier_fraction",
            "train/latent_outlier_margin_max",
            "train/outlier_token_count",
        }
        torch.testing.assert_close(log["train/outlier_loss"], expected_outlier_loss)
        torch.testing.assert_close(log["train/outlier_group_count"], torch.tensor(1.0))
        torch.testing.assert_close(log["train/latent_outlier_margin_max"], expected_margin_max)
        torch.testing.assert_close(log["train/latent_outlier_fraction"], expected_outlier_fraction)
        torch.testing.assert_close(log["train/outlier_token_count"], torch.tensor(4.0))

    def test_outlier_penalty_groups_sparse_video_time_independently(self, loss_model) -> None:
        """Rolling video time into batch should prevent different frames from penalizing each other."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [100.0, 0.0],
                [100.0, 0.0],
                [100.0, 0.0],
                [100.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.outlier_loss_threshold = 0.5

        outlier_loss, log = loss_model.compute_outlier_penalty_loss(posterior, {}, "train-video_rec")

        expected_zero = torch.tensor(0.0, dtype=torch.float32)  # []
        torch.testing.assert_close(outlier_loss, expected_zero)
        torch.testing.assert_close(log["train-video_rec/outlier_loss"], expected_zero)
        torch.testing.assert_close(log["train-video_rec/latent_outlier_fraction"], expected_zero)

    def test_outlier_penalty_ignores_invalid_sparse_rows(self, loss_model) -> None:
        """Padded sparse rows should not influence latent outlier statistics."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [1000.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [-1, -1, -1, -1, -1],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=SimpleNamespace(coords=coords))
        loss_model.outlier_loss_threshold = 0.5

        outlier_loss, log = loss_model.compute_outlier_penalty_loss(posterior, {}, "train-video_rec")

        expected_zero = torch.tensor(0.0, dtype=torch.float32)  # []
        torch.testing.assert_close(outlier_loss, expected_zero)
        torch.testing.assert_close(log["train-video_rec/outlier_loss"], expected_zero)
        torch.testing.assert_close(log["train-video_rec/latent_outlier_margin_max"], expected_zero)

    def test_outlier_penalty_backward_has_finite_gradients(self, loss_model) -> None:
        """OPL backward should stay finite for flat channels and single-token frames."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [10.0, 0.0],
                [1.0, 2.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 1, 0, 0, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.outlier_loss_threshold = 1.0

        outlier_loss, _log = loss_model.compute_outlier_penalty_loss(posterior, {}, "train-video_rec")
        outlier_loss.backward()

        assert outlier_loss.item() > 0.0
        assert latent_mean.grad is not None
        finite_grad_mask = torch.isfinite(latent_mean.grad)  # [N,C]
        assert finite_grad_mask.all()

    def test_outlier_penalty_dense_video_uses_channel_first_layout(self, loss_model) -> None:
        """Dense posterior fallback should group standard [B,C,T,H,W] tensors by frame."""
        latent_mean = torch.tensor(
            [
                [
                    [[[0.0, 0.0], [0.0, 10.0]]],
                    [[[0.0, 0.0], [0.0, 0.0]]],
                ]
            ],
            dtype=torch.float32,
        )  # [B,C,T,H,W]
        posterior = SimpleNamespace(mean=latent_mean, raw_parameters=None)
        loss_model.outlier_loss_threshold = 1.0

        outlier_loss, log = loss_model.compute_outlier_penalty_loss(posterior, {}, "train-video_rec")

        expected_outlier_loss = torch.tensor((7.5 - 4.3301272) / 4.0, dtype=torch.float32)  # []
        torch.testing.assert_close(outlier_loss, expected_outlier_loss)
        torch.testing.assert_close(log["train-video_rec/outlier_loss"], expected_outlier_loss)

    def test_outlier_penalty_is_default_off_in_reg_loss(self, loss_model) -> None:
        """Default loss config should not compute or add OPL."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_weight = 0.0
        loss_model.outlier_loss_log_only = False

        reg_loss, log = loss_model.compute_reg_loss(posterior, {}, "train-video_rec", task_weight=24.0)

        expected_zero = torch.tensor(0.0, dtype=torch.float32)  # []
        torch.testing.assert_close(reg_loss, expected_zero)
        assert "train-video_rec/outlier_loss" not in log

    def test_outlier_penalty_weight_is_not_video_rec_scaled(self, loss_model) -> None:
        """OPL is a latent regularizer and should not inherit video_rec_weight/task_weight."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.gen_weight = 0.5
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_threshold = 1.0
        loss_model.outlier_loss_weight = 2.0

        reg_loss, log = loss_model.compute_reg_loss(posterior, {}, "train-video_rec", task_weight=24.0)

        expected_raw_outlier_loss = torch.tensor((7.5 - 4.3301272) / 4.0, dtype=torch.float32)  # []
        expected_weighted_loss = expected_raw_outlier_loss  # [] = 0.5 * 2.0 * raw, no task_weight
        torch.testing.assert_close(reg_loss, expected_weighted_loss)
        torch.testing.assert_close(log["train-video_rec/outlier_loss"], expected_raw_outlier_loss)

    def test_outlier_penalty_log_only_does_not_add_to_reg_loss(self, loss_model) -> None:
        """Log-only OPL should report metrics without changing the optimization loss."""
        latent_mean = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [N,C]
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )  # [N,D]
        posterior = self._build_sparse_posterior(latent_mean, coords)
        loss_model.kl_weight = 0.0
        loss_model.outlier_loss_threshold = 1.0
        loss_model.outlier_loss_weight = 2.0
        loss_model.outlier_loss_log_only = True

        reg_loss, log = loss_model.compute_reg_loss(posterior, {}, "train-video_rec", task_weight=24.0)

        expected_zero = torch.tensor(0.0, dtype=torch.float32)  # []
        expected_raw_outlier_loss = torch.tensor((7.5 - 4.3301272) / 4.0, dtype=torch.float32)  # []
        torch.testing.assert_close(reg_loss, expected_zero)
        torch.testing.assert_close(log["train-video_rec/outlier_loss"], expected_raw_outlier_loss)

    def test_forward_basic(self, loss_model):
        """Test basic forward pass."""
        batch_size = 2
        img_list = [torch.randn(batch_size, 3, 64, 64)]
        rec_list = [torch.randn(batch_size, 3, 64, 64)]
        img_resize = [torch.randn(batch_size, 3, 64, 64)]
        rec_resize = [torch.randn(batch_size, 3, 64, 64)]
        posteriors = MockPosterior(batch_size)

        loss, log = loss_model(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_resize,
            rec_resize=rec_resize,
            posteriors=posteriors,
            task_type="image_rec",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
        )

        assert isinstance(loss, torch.Tensor)
        assert loss.numel() == 1
        assert isinstance(log, dict)
        assert "train-image_rec/total_loss" in log
        assert "train-image_rec/rec_loss" in log

    def test_forward_with_commit_loss(self, loss_model):
        """Test forward pass with commitment loss."""
        batch_size = 2
        img_list = [torch.randn(batch_size, 3, 64, 64)]
        rec_list = [torch.randn(batch_size, 3, 64, 64)]
        img_resize = [torch.randn(batch_size, 3, 64, 64)]
        rec_resize = [torch.randn(batch_size, 3, 64, 64)]
        posteriors = MockPosterior(batch_size)
        commit_loss = torch.tensor(0.1)

        loss, log = loss_model(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_resize,
            rec_resize=rec_resize,
            posteriors=posteriors,
            commit_loss=commit_loss,
            task_type="image_rec",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
        )

        assert "train-image_rec/commit_loss" in log
        # Loss should include commitment loss
        assert loss > 0

    def test_forward_computes_itc_for_image_text_task(self) -> None:
        """ITC should run for the current image_text task namespace."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        class ConstantITCLoss(nn.Module):
            def forward(
                self,
                image_features: torch.Tensor,
                text_features: torch.Tensor,
                logit_scale: torch.Tensor | None,
                logit_bias: torch.Tensor | None,
                accelerator: object | None = None,
            ) -> torch.Tensor:
                del text_features, logit_scale, logit_bias, accelerator
                return image_features.new_tensor([2.0, 4.0])  # [B]

        loss_model = LPIPSWithDiscriminator(
            kl_weight=0.0,
            pixel_weight=0.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            itc_weight=0.5,
            use_disc_loss=False,
            use_itc_loss=False,
            use_itd_loss=False,
            use_post_itd_loss=False,
            use_rec_loss=False,
            use_reg_loss=False,
            normalize_loss=True,
        )
        loss_model.use_itc_loss = True
        loss_model.image_text_loss = ConstantITCLoss()
        image_feat = torch.randn(2, 4)  # [B,C]
        text_feat = torch.randn(2, 4)  # [B,C]

        loss, log = loss_model(
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=MockPosterior(batch_size=2, latent_dim=4),
            image_feat=image_feat,
            text_feat=text_feat,
            task_type="image_text_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            logit_scale=torch.tensor(1.0),  # []
            logit_bias=torch.tensor(0.0),  # []
            accelerator=MockAccelerator(),
        )

        expected_itc_loss = torch.tensor(3.0)  # []
        expected_loss = torch.tensor(1.5)  # []
        torch.testing.assert_close(log["train-image_text_p16/itc_loss"], expected_itc_loss)
        torch.testing.assert_close(loss, expected_loss)

    def test_discriminator_step_returns_zero(self, loss_model):
        """Test that discriminator step returns zero when disabled."""
        batch_size = 2
        img_list = [torch.randn(batch_size, 3, 64, 64)]
        rec_list = [torch.randn(batch_size, 3, 64, 64)]
        img_resize = [torch.randn(batch_size, 3, 64, 64)]
        rec_resize = [torch.randn(batch_size, 3, 64, 64)]
        posteriors = MockPosterior(batch_size)

        loss, log = loss_model(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_resize,
            rec_resize=rec_resize,
            posteriors=posteriors,
            task_type="image_rec",
            optimizer_idx=1,  # Discriminator step
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
        )

        assert loss == 0
        assert log == {}

    def test_distributed_mean_over_local_samples_single_process(self, loss_model):
        """Test local sample averaging path without distributed initialization."""
        sample_losses = [
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(3.0, requires_grad=True),
        ]

        mean_loss = loss_model._distributed_mean_over_local_samples(sample_losses)

        assert torch.isclose(mean_loss.detach(), torch.tensor(2.0))

    def test_global_mean_over_local_samples_logs_detached_mean(self):
        """Logging helper should return the true sample mean without gradient."""
        try:
            from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
                LPIPSWithDiscriminator,
            )
        except ModuleNotFoundError as exc:
            pytest.skip(f"Optional perceptual dependency unavailable: {exc}")
        sample_losses = [
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(3.0, requires_grad=True),
        ]

        mean_loss = LPIPSWithDiscriminator._distributed_global_mean_over_local_samples(sample_losses)

        assert torch.isclose(mean_loss, torch.tensor(2.0))
        assert mean_loss.requires_grad is False

    def test_dual_latent_discrete_path_requires_rank_agreement(
        self,
        loss_model,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Discrete-path collective gates should fail fast when ranks disagree."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            sparse_gan_loss as loss_module,
        )

        reduced_values: list[torch.Tensor] = []

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            reduced_value = tensor.detach().clone()  # []
            reduced_values.append(reduced_value)
            # Leave the count unchanged: one local true rank out of world_size=2.

        monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(loss_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(loss_module.dist, "all_reduce", fake_all_reduce)
        loss_model.use_dual_latent = True

        img_list = [
            torch.zeros(1, 1, 1, 1),  # [T,C,H,W]
            torch.zeros(1, 1, 1, 1),  # [T,C,H,W]
        ]  # list[[T,C,H,W]]
        rec_list = [
            torch.ones(1, 1, 1, 1),  # [T,C,H,W]
            torch.ones(1, 1, 1, 1),  # [T,C,H,W]
        ]  # list[[T,C,H,W]]

        with pytest.raises(RuntimeError, match="dual-latent discrete reconstruction samples"):
            loss_model.compute_reconstruction_loss(
                img_list=img_list,
                rec_list=rec_list,
                img_resize=img_list,
                rec_resize=rec_list,
                log={},
                split="train-image_rec",
            )

        assert len(reduced_values) == 1
        expected_reduced_count = torch.tensor(1.0)  # []
        torch.testing.assert_close(reduced_values[0], expected_reduced_count)

    def test_image_reconstruction_scalar_fallback_uses_distributed_element_mean(
        self,
        loss_model,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Image CLIP and Gram scalar fallbacks should avoid rank-size biased means."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import (
            sparse_gan_loss as loss_module,
        )

        class VectorLoss(nn.Module):
            def __init__(self, values: torch.Tensor) -> None:
                super().__init__()
                self.values = values  # [N]

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                del input, target
                return self.values  # [N]

        clip_values = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)  # [N]
        gram_values = torch.tensor([2.0, 4.0], dtype=torch.float32, requires_grad=True)  # [N]
        loss_model.clip_loss = VectorLoss(clip_values)
        loss_model.gram_loss = VectorLoss(gram_values)

        remote_counts = [1.0, 1.0]
        remote_sum_counts = [(4.0, 1.0), (8.0, 1.0)]

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            if tensor.ndim == 0:
                tensor.add_(remote_counts.pop(0))  # []
            else:
                remote_sum, remote_count = remote_sum_counts.pop(0)
                tensor.add_(tensor.new_tensor([remote_sum, remote_count]))  # [2]

        monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(loss_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(loss_module.dist, "all_reduce", fake_all_reduce)

        rec_losses = [torch.zeros((), dtype=torch.float32)]  # []
        image = torch.zeros(2, 3, 4, 4, dtype=torch.float32)  # [B,C,H,W]
        updated_rec_losses, log = loss_model.compute_img_rec_loss(
            rec_loss=rec_losses,
            img_concat=image,
            rec_concat=image,
            split="train",
            log={},
            prefix="image_",
            clip_weight=2.0,
            gram_weight=3.0,
        )

        torch.testing.assert_close(updated_rec_losses[0], torch.tensor(16.0))
        torch.testing.assert_close(log["train/image_clip_loss"], torch.tensor(7.0 / 3.0))
        torch.testing.assert_close(log["train/image_gram_loss"], torch.tensor(14.0 / 3.0))

    def test_native_image_vgg_losses_group_shapes_and_preserve_clip_crop(self, loss_model) -> None:
        """Native VGG losses should batch equal shapes while CLIP retains the shared crop."""

        class RecordingLoss(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_shapes: list[tuple[int, ...]] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                self.input_shapes.append(tuple(input.shape))
                values = (target - input).abs().flatten(1).mean(dim=1)  # [B]
                return values.view(-1, 1, 1, 1)  # [B,1,1,1]

        native_lpips = RecordingLoss()
        cropped_clip = RecordingLoss()
        native_gram = RecordingLoss()
        loss_model.perceptual_spatial_mode = "native_bucket"
        loss_model.gram_spatial_mode = "native_bucket"
        loss_model.perceptual_max_pixels_per_forward = 32
        loss_model.perceptual_weight = 1.0
        loss_model.clip_weight = 1.0
        loss_model.gram_weight = 1.0
        loss_model.perceptual_loss = native_lpips
        loss_model.clip_loss = cropped_clip
        loss_model.gram_loss = native_gram

        img_native = [
            torch.zeros(1, 3, 4, 4),  # [T,C,H,W]
            torch.zeros(1, 3, 8, 4),  # [T,C,H,W]
            torch.zeros(1, 3, 4, 4),  # [T,C,H,W]
        ]
        rec_native = [
            torch.full((1, 3, 4, 4), 1.0, requires_grad=True),  # [T,C,H,W]
            torch.full((1, 3, 8, 4), 2.0, requires_grad=True),  # [T,C,H,W]
            torch.full((1, 3, 4, 4), 3.0, requires_grad=True),  # [T,C,H,W]
        ]
        rec_losses = [torch.zeros_like(rec) for rec in rec_native]  # list[[T,C,H,W]]
        img_crop = torch.zeros(3, 3, 2, 2)  # [B,C,Hc,Wc]
        rec_crop = torch.ones(3, 3, 2, 2)  # [B,C,Hc,Wc]

        updated_rec_losses, log = loss_model.compute_img_rec_loss(
            rec_loss=rec_losses,
            img_concat=img_crop,
            rec_concat=rec_crop,
            split="train",
            log={},
            img_native=img_native,
            rec_native=rec_native,
        )

        assert native_lpips.input_shapes == [(2, 3, 4, 4), (1, 3, 8, 4)]
        assert cropped_clip.input_shapes == [(3, 3, 2, 2)]
        assert native_gram.input_shapes == [(2, 3, 4, 4), (1, 3, 8, 4)]
        expected_means = (3.0, 5.0, 7.0)
        for updated, expected in zip(updated_rec_losses, expected_means, strict=True):
            torch.testing.assert_close(updated.mean(), torch.tensor(expected))
        objective = sum(updated.mean() for updated in updated_rec_losses)  # []
        objective.backward()
        for reconstruction in rec_native:
            assert reconstruction.grad is not None
            assert torch.count_nonzero(reconstruction.grad) == reconstruction.numel()
        torch.testing.assert_close(log["train/perceptual_loss"], torch.tensor(2.0))
        torch.testing.assert_close(log["train/clip_loss"], torch.tensor(1.0))
        torch.testing.assert_close(log["train/gram_loss"], torch.tensor(2.0))

    def test_video_rec_uses_sampled_lpips(self, loss_model):
        """Video reconstruction should add sampled framewise LPIPS when configured."""

        class DummyPerceptual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                del target
                self.batch_sizes.append(input.shape[0])
                return torch.ones((input.shape[0], 1, 1, 1), device=input.device, dtype=input.dtype)

        dummy_perceptual = DummyPerceptual()
        loss_model.video_perceptual_weight = 2.0
        loss_model.video_perceptual_max_frames = 2
        loss_model.perceptual_loss = dummy_perceptual

        img_list = [
            torch.zeros(4, 3, 8, 8),
            torch.zeros(1, 3, 8, 8),
        ]
        rec_list = [
            torch.ones(4, 3, 8, 8),
            torch.ones(1, 3, 8, 8),
        ]
        log: dict[str, torch.Tensor] = {}

        loss, weighted_rec_loss = loss_model.compute_reconstruction_loss(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            log=log,
            split="train-video_rec",
        )

        assert dummy_perceptual.batch_sizes == [2, 1]
        assert torch.isclose(weighted_rec_loss.detach(), torch.tensor(3.0))
        assert torch.isclose(loss.detach(), torch.tensor(3.0))
        assert torch.isclose(log["train-video_rec/video_perceptual_loss"].detach(), torch.tensor(1.0))
        assert "train-video_rec/video_perceptual_selected_frames_mean" not in log
        assert "train-video_rec/video_perceptual_selected_frames_max" not in log
        assert "train-video_rec/video_perceptual_source_frames_mean" not in log
        assert "train-video_rec/video_perceptual_selected_frame_ratio_mean" not in log

    def test_video_rec_uses_all_frame_lpips_when_limits_disabled(self, loss_model):
        """Whole-frame video LPIPS should still use all frames when limits are disabled."""

        class DummyPerceptual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []
                self.data_ptrs: list[tuple[int, int]] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                self.batch_sizes.append(input.shape[0])
                self.data_ptrs.append((input.data_ptr(), target.data_ptr()))
                return torch.ones((input.shape[0], 1, 1, 1), device=input.device, dtype=input.dtype)

        dummy_perceptual = DummyPerceptual()
        loss_model.video_perceptual_weight = 2.0
        loss_model.video_perceptual_min_frames = None
        loss_model.video_perceptual_max_frames = None
        loss_model.video_perceptual_target_stride_frames = None
        loss_model.perceptual_loss = dummy_perceptual

        img_list = [
            torch.zeros(4, 3, 8, 8),
            torch.zeros(1, 3, 8, 8),
        ]
        rec_list = [
            torch.ones(4, 3, 8, 8),
            torch.ones(1, 3, 8, 8),
        ]
        log: dict[str, torch.Tensor] = {}

        loss, weighted_rec_loss = loss_model.compute_reconstruction_loss(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            log=log,
            split="train-video_rec",
        )

        assert dummy_perceptual.batch_sizes == [4, 1]
        assert dummy_perceptual.data_ptrs == [
            (img_list[0].data_ptr(), rec_list[0].data_ptr()),
            (img_list[1].data_ptr(), rec_list[1].data_ptr()),
        ]
        assert torch.isclose(weighted_rec_loss.detach(), torch.tensor(3.0))
        assert torch.isclose(loss.detach(), torch.tensor(3.0))
        assert torch.isclose(log["train-video_rec/video_perceptual_loss"].detach(), torch.tensor(1.0))
        assert "train-video_rec/video_perceptual_selected_frames_mean" not in log
        assert "train-video_rec/video_perceptual_selected_frames_max" not in log
        assert "train-video_rec/video_perceptual_source_frames_mean" not in log
        assert "train-video_rec/video_perceptual_selected_frame_ratio_mean" not in log

    def test_video_rec_chunks_all_frame_lpips_without_changing_mean(self, loss_model) -> None:
        """Chunked video LPIPS should preserve the all-frame mean objective."""

        class RecordingPerceptual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                self.batch_sizes.append(input.shape[0])
                frame_loss = (target - input).flatten(1).mean(dim=1)  # [T]
                return frame_loss.view(-1, 1, 1, 1)  # [T,1,1,1]

        recording_perceptual = RecordingPerceptual()
        loss_model.video_perceptual_weight = 2.0
        loss_model.video_perceptual_min_frames = None
        loss_model.video_perceptual_max_frames = None
        loss_model.video_perceptual_target_stride_frames = None
        loss_model.video_perceptual_chunk_frames = 2
        loss_model.perceptual_loss = recording_perceptual

        img_video = torch.arange(5 * 3 * 2 * 2, dtype=torch.float32).view(5, 3, 2, 2)  # [T,C,H,W]
        frame_offsets = torch.arange(5, dtype=torch.float32).view(5, 1, 1, 1)  # [T,1,1,1]
        rec_video = (img_video + frame_offsets).detach().requires_grad_(True)  # [T,C,H,W]

        penalties, log = loss_model.compute_video_perceptual_loss(
            img_resize=[img_video],
            rec_resize=[rec_video],
            split="train-video_rec",
            log={},
        )

        expected_raw_loss = frame_offsets.flatten().mean()  # []
        assert recording_perceptual.batch_sizes == [2, 2, 1]
        assert len(penalties) == 1
        assert torch.isclose(penalties[0], 2.0 * expected_raw_loss)
        assert torch.isclose(log["train-video_rec/video_perceptual_loss"], expected_raw_loss)
        penalties[0].backward()
        assert rec_video.grad is not None
        expected_gradient = torch.full_like(rec_video, 2.0 / rec_video.numel())  # [T,C,H,W]
        torch.testing.assert_close(rec_video.grad, expected_gradient)

    def test_video_lpips_rejects_mismatched_input_dtype(self, loss_model) -> None:
        """Video LPIPS requires target and reconstruction execution contracts to match."""
        loss_model.video_perceptual_weight = 1.0
        img_video = torch.zeros(2, 3, 4, 4, dtype=torch.float32)  # [T,C,H,W]
        rec_video = torch.zeros(2, 3, 4, 4, dtype=torch.float64)  # [T,C,H,W]

        with pytest.raises(ValueError, match="identical devices and dtypes"):
            loss_model.compute_video_perceptual_loss(
                img_resize=[img_video],
                rec_resize=[rec_video],
                split="train-video_rec",
                log={},
            )

    def test_native_video_lpips_uses_bucket_shape_and_pixel_budgets(self, loss_model) -> None:
        """Native video LPIPS should sample and chunk by pixels without using the shared crop."""

        class RecordingPerceptual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_shapes: list[tuple[int, ...]] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                self.input_shapes.append(tuple(input.shape))
                frame_loss = (target - input).abs().flatten(1).mean(dim=1)  # [T]
                return frame_loss.view(-1, 1, 1, 1)  # [T,1,1,1]

        recording_perceptual = RecordingPerceptual()
        loss_model.perceptual_spatial_mode = "native_bucket"
        loss_model.perceptual_max_pixels_per_forward = 128
        loss_model.video_perceptual_max_total_pixels = 256
        loss_model.video_perceptual_min_frames = 4
        loss_model.video_perceptual_max_frames = None
        loss_model.video_perceptual_target_stride_frames = None
        loss_model.video_perceptual_chunk_frames = 32
        loss_model.video_perceptual_sampling = "stratified"
        loss_model.video_perceptual_jitter = False
        loss_model.video_perceptual_weight = 2.0
        loss_model.perceptual_loss = recording_perceptual

        img_native = [torch.zeros(8, 3, 8, 8)]  # list[[T,C,H,W]]
        rec_native = [torch.ones(8, 3, 8, 8, requires_grad=True)]  # list[[T,C,H,W]]
        img_crop = [torch.zeros(8, 3, 4, 4)]  # list[[T,C,Hc,Wc]]
        rec_crop = [torch.ones(8, 3, 4, 4)]  # list[[T,C,Hc,Wc]]

        loss, weighted_rec_loss = loss_model.compute_reconstruction_loss(
            img_list=img_native,
            rec_list=rec_native,
            img_resize=img_crop,
            rec_resize=rec_crop,
            log={},
            split="train-video_rec",
        )

        assert recording_perceptual.input_shapes == [(2, 3, 8, 8), (2, 3, 8, 8)]
        torch.testing.assert_close(weighted_rec_loss.detach(), torch.tensor(3.0))
        torch.testing.assert_close(loss.detach(), torch.tensor(3.0))
        loss.backward()
        assert rec_native[0].grad is not None

    def test_video_perceptual_frame_indices_stratified_without_jitter(self, loss_model):
        """Stratified video LPIPS sampling should cover one deterministic frame per bin."""
        loss_model.video_perceptual_max_frames = 4
        loss_model.video_perceptual_sampling = "stratified"
        loss_model.video_perceptual_jitter = False

        frame_indices = loss_model._select_video_perceptual_frame_indices(
            num_frames=8,
            device=torch.device("cpu"),
        )

        assert frame_indices.tolist() == [0, 2, 4, 6]

    def test_video_perceptual_frame_count_can_scale_with_clip_length(self, loss_model):
        """Adaptive LPIPS frame count should keep short clips at 4 and long clips at 6."""
        loss_model.video_perceptual_min_frames = 4
        loss_model.video_perceptual_max_frames = 6
        loss_model.video_perceptual_target_stride_frames = 16

        assert loss_model._resolve_video_perceptual_num_frames(48) == 4
        assert loss_model._resolve_video_perceptual_num_frames(120) == 6

    def test_video_perceptual_frame_indices_adaptive_without_jitter(self, loss_model):
        """Adaptive LPIPS sampling should expand temporal coverage on longer clips."""
        loss_model.video_perceptual_min_frames = 4
        loss_model.video_perceptual_max_frames = 6
        loss_model.video_perceptual_target_stride_frames = 16
        loss_model.video_perceptual_sampling = "stratified"
        loss_model.video_perceptual_jitter = False

        short_indices = loss_model._select_video_perceptual_frame_indices(
            num_frames=48,
            device=torch.device("cpu"),
        )
        long_indices = loss_model._select_video_perceptual_frame_indices(
            num_frames=120,
            device=torch.device("cpu"),
        )

        assert short_indices.tolist() == [5, 17, 29, 41]
        assert long_indices.tolist() == [9, 29, 49, 69, 89, 109]

    def test_video_perceptual_loss_reuses_same_frame_indices_for_target_and_reconstruction(self, loss_model):
        """Video LPIPS should compare matching timestamps within each clip."""

        class RecordingPerceptual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_frames: list[torch.Tensor] = []
                self.target_frames: list[torch.Tensor] = []

            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                self.input_frames.append(input.detach().clone())
                self.target_frames.append(target.detach().clone())
                return torch.zeros((input.shape[0], 1, 1, 1), device=input.device, dtype=input.dtype)

        recording_perceptual = RecordingPerceptual()
        loss_model.video_perceptual_weight = 1.0
        loss_model.video_perceptual_max_frames = 2
        loss_model.perceptual_loss = recording_perceptual

        frame_index_calls = iter(
            [
                torch.tensor([0, 2], dtype=torch.long),
                torch.tensor([1, 3], dtype=torch.long),
            ]
        )

        def fake_select_video_perceptual_frame_indices(
            num_frames: int,
            device: torch.device,
            frame_pixels: int | None = None,
        ) -> torch.Tensor:
            del num_frames, frame_pixels
            return next(frame_index_calls).to(device=device)

        loss_model._select_video_perceptual_frame_indices = fake_select_video_perceptual_frame_indices

        img_video = torch.stack(
            [torch.full((3, 2, 2), float(frame_idx)) for frame_idx in range(4)],
            dim=0,
        )
        rec_video = torch.stack(
            [torch.full((3, 2, 2), float(frame_idx + 100)) for frame_idx in range(4)],
            dim=0,
        )

        penalties, log = loss_model.compute_video_perceptual_loss(
            img_resize=[img_video],
            rec_resize=[rec_video],
            split="train-video_rec",
            log={},
        )

        assert len(recording_perceptual.input_frames) == 1
        assert len(recording_perceptual.target_frames) == 1
        assert torch.equal(
            recording_perceptual.target_frames[0] - recording_perceptual.input_frames[0],
            torch.full_like(recording_perceptual.input_frames[0], 100.0),
        )
        assert len(penalties) == 1
        assert torch.isclose(penalties[0], torch.tensor(0.0))
        assert torch.isclose(log["train-video_rec/video_perceptual_loss"], torch.tensor(0.0))

    def test_video_i3d_loss_adds_gram_and_feature_penalties(self, loss_model) -> None:
        """Video I3D losses should contribute per-sample additive penalties."""

        class DummyVideoI3DLoss(nn.Module):
            def forward(
                self,
                img_list: list[torch.Tensor],  # list[[T,C,H,W]]
                rec_list: list[torch.Tensor],  # list[[T,C,H,W]]
            ) -> tuple[torch.Tensor, torch.Tensor]:  # returns [B], [B]
                assert len(img_list) == len(rec_list) == 2
                gram_loss = torch.tensor([2.0, 4.0], dtype=torch.float32)  # [B]
                feature_loss = torch.tensor([3.0, 5.0], dtype=torch.float32)  # [B]
                return gram_loss, feature_loss

        loss_model.video_gram_weight = 0.5
        loss_model.video_feature_weight = 0.25
        loss_model.video_i3d_loss = DummyVideoI3DLoss()

        img_list = [
            torch.zeros(2, 3, 2, 2),
            torch.zeros(2, 3, 2, 2),
        ]  # list[[T,C,H,W]]
        rec_list = [
            torch.ones(2, 3, 2, 2),
            torch.ones(2, 3, 2, 2),
        ]  # list[[T,C,H,W]]
        log: dict[str, torch.Tensor] = {}

        loss, weighted_rec_loss = loss_model.compute_reconstruction_loss(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            log=log,
            split="train-video_rec",
        )

        expected_loss = torch.tensor(3.5)  # []
        torch.testing.assert_close(loss.detach(), expected_loss)
        torch.testing.assert_close(weighted_rec_loss.detach(), expected_loss)
        torch.testing.assert_close(log["train-video_rec/video_i3d_gram_loss"], torch.tensor(3.0))
        torch.testing.assert_close(log["train-video_rec/video_i3d_feature_loss"], torch.tensor(4.0))

    def test_video_i3d_logs_only_active_components(self, loss_model) -> None:
        """Inactive I3D components should not appear as W&B-style loss metrics."""

        class DummyVideoI3DLoss(nn.Module):
            def forward(
                self,
                img_list: list[torch.Tensor],  # list[[T,C,H,W]]
                rec_list: list[torch.Tensor],  # list[[T,C,H,W]]
            ) -> tuple[torch.Tensor, torch.Tensor]:  # returns [B], [B]
                assert len(img_list) == len(rec_list) == 1
                gram_loss = torch.tensor([2.0], dtype=torch.float32)  # [B]
                feature_loss = torch.tensor([3.0], dtype=torch.float32)  # [B]
                return gram_loss, feature_loss

        loss_model.video_gram_weight = 0.5
        loss_model.video_feature_weight = 0.0
        loss_model.video_i3d_loss = DummyVideoI3DLoss()

        img_list = [torch.zeros(2, 3, 2, 2)]  # list[[T,C,H,W]]
        rec_list = [torch.ones(2, 3, 2, 2)]  # list[[T,C,H,W]]
        log: dict[str, torch.Tensor] = {}

        loss, weighted_rec_loss = loss_model.compute_reconstruction_loss(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            log=log,
            split="train-video_rec",
        )

        expected_loss = torch.tensor(2.0)  # []
        torch.testing.assert_close(loss.detach(), expected_loss)
        torch.testing.assert_close(weighted_rec_loss.detach(), expected_loss)
        torch.testing.assert_close(log["train-video_rec/video_i3d_gram_loss"], torch.tensor(2.0))
        assert "train-video_rec/video_i3d_feature_loss" not in log

    def test_video_perceptual_frame_indices_stratified_with_jitter(self, loss_model):
        """Stratified jittered sampling should stay inside each temporal bin."""
        loss_model.video_perceptual_max_frames = 4
        loss_model.video_perceptual_sampling = "stratified"
        loss_model.video_perceptual_jitter = True
        torch.manual_seed(0)

        frame_indices = loss_model._select_video_perceptual_frame_indices(
            num_frames=10,
            device=torch.device("cpu"),
        )

        assert frame_indices.shape == (4,)
        assert frame_indices.tolist() == sorted(frame_indices.tolist())
        expected_bins = [(0, 2), (2, 5), (5, 7), (7, 10)]
        for frame_index, (start, end) in zip(frame_indices.tolist(), expected_bins, strict=True):
            assert start <= frame_index < end

    def test_video_perceptual_sampling_mode_validation(self):
        """Invalid video perceptual sampling modes should fail fast."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="video_perceptual_sampling"):
            LPIPSWithDiscriminator(
                pixel_weight=1.0,
                perceptual_weight=0.0,
                clip_weight=0.0,
                gram_weight=0.0,
                video_perceptual_sampling="not-a-mode",
                use_disc_loss=False,
                use_itc_loss=False,
                use_itd_loss=False,
                use_post_itd_loss=False,
                normalize_loss=True,
            )

    def test_video_perceptual_frame_count_validation(self):
        """Invalid adaptive video LPIPS frame-count settings should fail fast."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="video_perceptual_min_frames"):
            LPIPSWithDiscriminator(video_perceptual_min_frames=0)

        with pytest.raises(ValueError, match="video_perceptual_target_stride_frames"):
            LPIPSWithDiscriminator(video_perceptual_target_stride_frames=0)

        with pytest.raises(ValueError, match="video_perceptual_chunk_frames"):
            LPIPSWithDiscriminator(video_perceptual_chunk_frames=0)

        with pytest.raises(ValueError, match="perceptual_spatial_mode"):
            LPIPSWithDiscriminator(perceptual_spatial_mode="native-ish")

        with pytest.raises(ValueError, match="gram_spatial_mode"):
            LPIPSWithDiscriminator(gram_spatial_mode="native-ish")

        with pytest.raises(ValueError, match="perceptual_max_pixels_per_forward"):
            LPIPSWithDiscriminator(perceptual_max_pixels_per_forward=0)

        with pytest.raises(ValueError, match="video_perceptual_max_total_pixels"):
            LPIPSWithDiscriminator(video_perceptual_max_total_pixels=0)

        with pytest.raises(ValueError, match="video_perceptual_min_frames cannot exceed"):
            LPIPSWithDiscriminator(video_perceptual_min_frames=7, video_perceptual_max_frames=6)

        with pytest.raises(ValueError, match="video_rec_weight"):
            LPIPSWithDiscriminator(video_rec_weight=0.0)

        with pytest.raises(ValueError, match="video_gram_weight"):
            LPIPSWithDiscriminator(video_gram_weight=-1.0)

        with pytest.raises(ValueError, match="video_feature_weight"):
            LPIPSWithDiscriminator(video_feature_weight=-1.0)

        with pytest.raises(ValueError, match="video_i3d_crop_num_frames"):
            LPIPSWithDiscriminator(video_i3d_crop_num_frames=0)

        with pytest.raises(ValueError, match="video_i3d_crop_size"):
            LPIPSWithDiscriminator(video_i3d_crop_size=0)

        with pytest.raises(ValueError, match="outlier_loss_weight"):
            LPIPSWithDiscriminator(outlier_loss_weight=-1.0)

        with pytest.raises(ValueError, match="outlier_loss_threshold"):
            LPIPSWithDiscriminator(outlier_loss_threshold=0.0)

    def test_video_rec_weight_scales_only_video_reconstruction(self, loss_model) -> None:
        """A dedicated video reconstruction weight should not affect image reconstruction."""
        batch_size = 2
        img_list = [torch.zeros(batch_size, 3, 8, 8)]
        rec_list = [torch.ones(batch_size, 3, 8, 8)]
        posteriors = MockPosterior(batch_size)

        loss_model.gen_weight = 1.0
        loss_model.kl_weight = 0.0
        loss_model.video_rec_weight = 2.0

        image_loss, _ = loss_model(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            posteriors=posteriors,
            task_type="image_rec_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
        )

        video_loss, _ = loss_model(
            img_list=img_list,
            rec_list=rec_list,
            img_resize=img_list,
            rec_resize=rec_list,
            posteriors=posteriors,
            task_type="video_rec_720_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
        )

        assert torch.allclose(video_loss.detach(), image_loss.detach() * 2.0, atol=1e-6)

    def _build_itg_only_loss(
        self,
        itg_loss_chunk_size: int | None,
        *,
        use_itg_weighted_ce: bool = False,
        itg_weighted_ce_exponent: float = 0.5,
        globally_reduce_loss_metrics: bool = True,
        pack_itg_normalization_reductions: bool = False,
        prefetch_distributed_normalizers_with_gloo: bool = False,
    ) -> nn.Module:
        """Build a minimal ITG-only loss model for parity checks."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        return LPIPSWithDiscriminator(
            kl_weight=0.0,
            pixel_weight=0.0,
            perceptual_weight=0.0,
            clip_weight=0.0,
            gram_weight=0.0,
            use_disc_loss=False,
            use_itc_loss=False,
            use_itd_loss=False,
            use_post_itd_loss=False,
            use_rec_loss=False,
            use_reg_loss=False,
            normalize_loss=True,
            itg_weight=1.0,
            use_itg_loss=True,
            itg_loss_chunk_size=itg_loss_chunk_size,
            use_itg_weighted_ce=use_itg_weighted_ce,
            itg_weighted_ce_exponent=itg_weighted_ce_exponent,
            globally_reduce_loss_metrics=globally_reduce_loss_metrics,
            pack_itg_normalization_reductions=pack_itg_normalization_reductions,
            prefetch_distributed_normalizers_with_gloo=prefetch_distributed_normalizers_with_gloo,
        )

    def _run_itg_forward(
        self,
        loss_model: nn.Module,
        text_logits: torch.Tensor,
        text_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the ITG-only forward path."""
        posteriors = MockPosterior(batch_size=text_logits.shape[0], latent_dim=4)
        return loss_model(
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=posteriors,
            task_type="image_caption_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
            text_logits=text_logits,
            text_targets=text_targets,
        )

    def test_itg_chunked_loss_matches_unchunked(self) -> None:
        """Chunked ITG loss must match the original full CE path."""
        torch.manual_seed(0)
        base_logits = torch.randn(2, 7, 17, dtype=torch.float32)
        text_targets = torch.tensor(
            [
                [151643, 4, 7, -100, 2, 9, 3],
                [151643, 1, -100, 5, 6, 8, 10],
            ],
            dtype=torch.long,
        )

        unchunked_logits = base_logits.clone().requires_grad_(True)
        chunked_logits = base_logits.clone().requires_grad_(True)

        unchunked_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=None)
        chunked_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=5)

        unchunked_loss, unchunked_log = self._run_itg_forward(
            unchunked_loss_model,
            unchunked_logits,
            text_targets,
        )
        chunked_loss, chunked_log = self._run_itg_forward(
            chunked_loss_model,
            chunked_logits,
            text_targets,
        )

        unchunked_loss.backward()
        chunked_loss.backward()

        assert torch.allclose(unchunked_loss.detach(), chunked_loss.detach(), atol=1e-6)
        assert torch.allclose(unchunked_logits.grad, chunked_logits.grad, atol=1e-6)

        metric_keys = [
            "train-image_caption_p16/itg_loss",
            "train-image_caption_p16/itg_perplexity",
            "train-image_caption_p16/itg_token_accuracy",
            "train-image_caption_p16/itg_num_valid_tokens",
            "train-image_caption_p16/itg_num_valid_tokens_global",
            "train-image_caption_p16/total_loss",
        ]
        for metric_key in metric_keys:
            assert metric_key in unchunked_log
            assert metric_key in chunked_log
            assert torch.allclose(unchunked_log[metric_key], chunked_log[metric_key], atol=1e-6)

    @pytest.mark.parametrize("use_weighted_ce", [False, True])
    @pytest.mark.parametrize("simulate_distributed", [False, True])
    def test_itg_chunked_hidden_projection_matches_dense_logits(
        self,
        use_weighted_ce: bool,
        simulate_distributed: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Chunked LM-head projection must preserve loss, metrics, and gradients."""
        torch.manual_seed(31)
        baseline_hidden_states = torch.randn(2, 7, 5, dtype=torch.float32, requires_grad=True)  # [B,S,D]
        chunked_hidden_states = baseline_hidden_states.detach().clone().requires_grad_(True)  # [B,S,D]
        baseline_projection = nn.Linear(5, 11, bias=True)
        chunked_projection = nn.Linear(5, 11, bias=True)
        chunked_projection.load_state_dict(baseline_projection.state_dict())
        baseline_logits = baseline_projection(baseline_hidden_states)  # [B,S,V]
        text_targets = torch.tensor(  # [B,S]
            [
                [0, 4, 7, 2, 9, -100, -100],
                [0, 1, 5, 6, 8, 10, -100],
            ],
            dtype=torch.long,
        )
        segment_ids = torch.tensor(  # [B,S]
            [
                [0, 0, 0, 1, 1, -1, -1],
                [0, 0, 1, 1, 1, 1, -1],
            ],
            dtype=torch.long,
        )
        if simulate_distributed:

            def _fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
                del op
                if tensor.numel() == 3:
                    tensor += tensor.new_tensor([5.0, 7.0, 2.0])  # [3]
                else:
                    tensor += tensor.new_tensor(7.0)  # []

            monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
            monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
            monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
        baseline_model = self._build_itg_only_loss(
            itg_loss_chunk_size=3,
            use_itg_weighted_ce=use_weighted_ce,
            pack_itg_normalization_reductions=simulate_distributed,
        )
        chunked_model = self._build_itg_only_loss(
            itg_loss_chunk_size=3,
            use_itg_weighted_ce=use_weighted_ce,
            pack_itg_normalization_reductions=simulate_distributed,
        )
        common_kwargs = {
            "img_list": [],
            "rec_list": None,
            "img_resize": [],
            "rec_resize": None,
            "posteriors": MockPosterior(batch_size=2, latent_dim=4),
            "task_type": "image_vqa_p16",
            "optimizer_idx": 0,
            "global_step": 0,
            "split": "train",
            "accelerator": MockAccelerator(),
            "text_targets": text_targets,
            "segment_ids": segment_ids,
        }
        projected_chunk_sizes: list[int] = []

        def _record_projection_chunk(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            del module
            projected_chunk_sizes.append(args[0].shape[0])

        projection_hook = chunked_projection.register_forward_pre_hook(_record_projection_chunk)
        baseline_loss, baseline_log = baseline_model(text_logits=baseline_logits, **common_kwargs)
        chunked_loss, chunked_log = chunked_model(
            text_hidden_states=chunked_hidden_states,
            text_output_projection=chunked_projection,
            **common_kwargs,
        )
        baseline_loss.backward()
        chunked_loss.backward()
        projection_hook.remove()

        torch.testing.assert_close(chunked_loss.detach(), baseline_loss.detach())
        torch.testing.assert_close(chunked_hidden_states.grad, baseline_hidden_states.grad)
        torch.testing.assert_close(chunked_projection.weight.grad, baseline_projection.weight.grad)
        torch.testing.assert_close(chunked_projection.bias.grad, baseline_projection.bias.grad)
        assert projected_chunk_sizes
        assert max(projected_chunk_sizes) <= 3
        for metric_name, baseline_value in baseline_log.items():
            torch.testing.assert_close(chunked_log[metric_name], baseline_value)

    def test_itg_chunked_hidden_projection_handles_all_ignored_targets(self) -> None:
        """An empty supervision batch must retain zero gradients through the LM head."""
        hidden_states = torch.randn(2, 6, 5, dtype=torch.float32, requires_grad=True)  # [B,S,D]
        output_projection = nn.Linear(5, 11, bias=True)
        text_targets = torch.full((2, 6), -100, dtype=torch.long)  # [B,S]
        loss_model = self._build_itg_only_loss(itg_loss_chunk_size=3, use_itg_weighted_ce=True)

        loss, log = loss_model(
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=MockPosterior(batch_size=2, latent_dim=4),
            task_type="image_vqa_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
            text_hidden_states=hidden_states,
            text_output_projection=output_projection,
            text_targets=text_targets,
        )
        loss.backward()

        torch.testing.assert_close(loss.detach(), torch.tensor(0.0))
        assert hidden_states.grad is not None
        assert output_projection.weight.grad is not None
        assert output_projection.bias.grad is not None
        torch.testing.assert_close(hidden_states.grad, torch.zeros_like(hidden_states))  # [B,S,D]
        torch.testing.assert_close(output_projection.weight.grad, torch.zeros_like(output_projection.weight))  # [V,D]
        torch.testing.assert_close(output_projection.bias.grad, torch.zeros_like(output_projection.bias))  # [V]
        torch.testing.assert_close(log["train-image_vqa_p16/itg_token_accuracy"], torch.tensor(0.0))

    def test_itg_chunked_hidden_projection_skips_checkpoint_without_grad(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Evaluation should chunk LM projection without checkpoint bookkeeping."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import sparse_gan_loss

        hidden_states = torch.randn(1, 6, 5, dtype=torch.float32)  # [B,S,D]
        output_projection = nn.Linear(5, 11, bias=True)
        text_targets = torch.tensor([[0, 1, 2, 3, -100, -100]], dtype=torch.long)  # [B,S]
        loss_model = self._build_itg_only_loss(itg_loss_chunk_size=2)

        def _forbid_checkpoint(*args: object, **kwargs: object) -> torch.Tensor:
            del args, kwargs
            raise AssertionError("Activation checkpointing is unnecessary under no_grad")

        monkeypatch.setattr(sparse_gan_loss.checkpoint_utils, "checkpoint", _forbid_checkpoint)
        with torch.no_grad():
            loss, _ = loss_model(
                img_list=[],
                rec_list=None,
                img_resize=[],
                rec_resize=None,
                posteriors=MockPosterior(batch_size=1, latent_dim=4),
                task_type="image_vqa_p16",
                optimizer_idx=0,
                global_step=0,
                split="val",
                accelerator=MockAccelerator(),
                text_hidden_states=hidden_states,
                text_output_projection=output_projection,
                text_targets=text_targets,
            )

        assert torch.isfinite(loss).item()

    def test_itg_weighted_ce_exponent_zero_matches_per_token_loss(self) -> None:
        """Weighted CE with exponent 0 must exactly match global per-token CE."""
        torch.manual_seed(1)
        base_logits = torch.randn(2, 6, 13, dtype=torch.float32)  # [B,S,V]
        text_targets = torch.tensor(  # [B,S]
            [
                [151643, 4, 7, -100, 2, 9],
                [151643, 1, -100, 5, 6, 8],
            ],
            dtype=torch.long,
        )

        unweighted_logits = base_logits.clone().requires_grad_(True)  # [B,S,V]
        weighted_logits = base_logits.clone().requires_grad_(True)  # [B,S,V]
        unweighted_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=None)
        weighted_loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=4,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.0,
        )

        unweighted_loss, unweighted_log = self._run_itg_forward(
            unweighted_loss_model,
            unweighted_logits,
            text_targets,
        )
        weighted_loss, weighted_log = self._run_itg_forward(
            weighted_loss_model,
            weighted_logits,
            text_targets,
        )

        unweighted_loss.backward()
        weighted_loss.backward()

        assert torch.allclose(unweighted_loss.detach(), weighted_loss.detach(), atol=1e-6)
        assert torch.allclose(unweighted_logits.grad, weighted_logits.grad, atol=1e-6)
        assert torch.allclose(
            unweighted_log["train-image_caption_p16/itg_loss"],
            weighted_log["train-image_caption_p16/itg_loss"],
            atol=1e-6,
        )

    def test_itg_weighted_ce_square_root_balances_sample_lengths(self) -> None:
        """Exponent 0.5 should reduce, but not erase, long-sample dominance."""
        logits_data = torch.zeros(2, 5, 4, dtype=torch.float32)  # [B,S,V]
        logits_data[1, 0, 2] = 4.0
        logits_data[1, 1, 2] = 4.0
        logits_data[1, 2, 2] = 4.0
        logits = logits_data.clone().requires_grad_(True)  # [B,S,V]
        text_targets = torch.tensor(  # [B,S]
            [
                [0, 1, -100, -100, -100],
                [0, 2, 2, 2, -100],
            ],
            dtype=torch.long,
        )

        loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=None,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
        )
        loss, log = self._run_itg_forward(loss_model, logits, text_targets)

        shift_logits = logits_data[..., :-1, :]  # [B,T,V]
        shift_targets = text_targets[..., 1:]  # [B,T]
        token_losses = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),  # [B*T,V]
            shift_targets.reshape(-1),  # [B*T]
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_targets)  # [B,T]
        sample0_mask = shift_targets[0] != -100  # [T]
        sample1_mask = shift_targets[1] != -100  # [T]
        sample0_loss = token_losses[0, sample0_mask].sum()  # []
        sample1_loss = token_losses[1, sample1_mask].sum()  # []
        sample0_count = sample0_mask.sum().to(dtype=token_losses.dtype)  # []
        sample1_count = sample1_mask.sum().to(dtype=token_losses.dtype)  # []
        expected_weighted_loss = (sample0_loss / sample0_count.sqrt() + sample1_loss / sample1_count.sqrt()) / (
            sample0_count.sqrt() + sample1_count.sqrt()
        )  # []
        expected_token_loss = (sample0_loss + sample1_loss) / (sample0_count + sample1_count)  # []

        assert torch.allclose(loss.detach(), expected_weighted_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_loss"], expected_weighted_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_token_loss"], expected_token_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_samples"], torch.tensor(2.0))

    def test_itg_weighted_ce_packs_global_metrics_without_changing_gradients(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Metric-only scalars should share the required denominator collective."""
        torch.manual_seed(17)
        base_logits = torch.randn(2, 6, 13, dtype=torch.float32)  # [B,S,V]
        text_targets = torch.tensor(
            [
                [0, 4, 7, -100, 2, 9],
                [0, 1, -100, 5, 6, 8],
            ],
            dtype=torch.long,
        )  # [B,S]
        remote_denominator = 4.0
        remote_valid_tokens = 7.0
        remote_valid_samples = 2.0
        reduction_shapes: list[tuple[int, ...]] = []

        def _fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            reduction_shapes.append(tuple(tensor.shape))
            if tensor.numel() == 3:
                tensor += tensor.new_tensor([remote_denominator, remote_valid_tokens, remote_valid_samples])  # [3]
            else:
                tensor += tensor.new_tensor(remote_denominator)  # []

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
        monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

        globally_logged_logits = base_logits.clone().requires_grad_(True)
        locally_logged_logits = base_logits.clone().requires_grad_(True)
        globally_logged_model = self._build_itg_only_loss(
            itg_loss_chunk_size=4,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
            pack_itg_normalization_reductions=True,
        )
        locally_logged_model = self._build_itg_only_loss(
            itg_loss_chunk_size=4,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
            globally_reduce_loss_metrics=False,
            pack_itg_normalization_reductions=True,
        )

        globally_logged_loss, globally_logged_metrics = self._run_itg_forward(
            globally_logged_model,
            globally_logged_logits,
            text_targets,
        )
        locally_logged_loss, locally_logged_metrics = self._run_itg_forward(
            locally_logged_model,
            locally_logged_logits,
            text_targets,
        )
        globally_logged_loss.backward()
        locally_logged_loss.backward()

        assert reduction_shapes == [(3,), ()]
        torch.testing.assert_close(locally_logged_loss.detach(), globally_logged_loss.detach())
        torch.testing.assert_close(locally_logged_logits.grad, globally_logged_logits.grad)
        assert "train-image_caption_p16/itg_num_valid_tokens_global" in globally_logged_metrics
        assert "train-image_caption_p16/itg_num_valid_samples_global" in globally_logged_metrics
        assert "train-image_caption_p16/itg_num_valid_tokens_global" not in locally_logged_metrics
        assert "train-image_caption_p16/itg_num_valid_samples_global" not in locally_logged_metrics

    def test_gloo_prefetched_itg_normalizer_preserves_weighted_loss_and_gradients(self) -> None:
        """CPU-prefetched target statistics must preserve weighted CE exactly."""
        torch.manual_seed(9)
        base_logits = torch.randn(1, 8, 13, dtype=torch.float32)  # [B,S,V]
        text_targets = torch.tensor([[0, 2, 3, 4, 5, 6, -100, -100]], dtype=torch.long)  # [B,S]
        segment_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1]], dtype=torch.long)  # [B,S]
        baseline_logits = base_logits.clone().requires_grad_(True)
        candidate_logits = base_logits.clone().requires_grad_(True)
        baseline_model = self._build_itg_only_loss(
            itg_loss_chunk_size=2,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
        )
        candidate_model = self._build_itg_only_loss(
            itg_loss_chunk_size=2,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        normalizer = candidate_model.prepare_itg_distributed_normalizer(text_targets, segment_ids)
        assert normalizer is not None
        common_kwargs = {
            "img_list": [],
            "rec_list": None,
            "img_resize": [],
            "rec_resize": None,
            "posteriors": MockPosterior(batch_size=1, latent_dim=4),
            "task_type": "image_caption_p16",
            "optimizer_idx": 0,
            "global_step": 0,
            "split": "train",
            "accelerator": MockAccelerator(),
            "text_targets": text_targets,
            "segment_ids": segment_ids,
        }

        baseline_loss, baseline_log = baseline_model(text_logits=baseline_logits, **common_kwargs)
        candidate_loss, candidate_log = candidate_model(
            text_logits=candidate_logits,
            itg_distributed_normalizer=normalizer,
            **common_kwargs,
        )
        baseline_loss.backward()
        candidate_loss.backward()

        torch.testing.assert_close(candidate_loss.detach(), baseline_loss.detach())
        torch.testing.assert_close(candidate_logits.grad, baseline_logits.grad)
        for metric_name in ("itg_loss", "itg_num_valid_tokens_global", "itg_num_valid_samples_global", "total_loss"):
            metric_key = f"train-image_caption_p16/{metric_name}"
            torch.testing.assert_close(candidate_log[metric_key], baseline_log[metric_key])

    def test_gloo_prefetched_normalizer_reduces_cpu_values_and_waits_lazily(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Normalizer prefetch must use its Gloo group asynchronously and wait once."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import sparse_gan_loss

        loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=2,
            use_itg_weighted_ce=True,
            prefetch_distributed_normalizers_with_gloo=True,
        )
        process_group = object()
        loss_model.set_distributed_normalizer_process_group(process_group)
        text_targets = torch.tensor([[0, 1, 2, 3, -100]], dtype=torch.long)  # [B,S]
        segment_ids = torch.tensor([[0, 0, 1, 1, -1]], dtype=torch.long)  # [B,S]

        class _FakeWork:
            def __init__(self) -> None:
                self.wait_count = 0

            def wait(self) -> None:
                self.wait_count += 1

        fake_work = _FakeWork()
        observed: list[tuple[torch.device, object, bool]] = []

        def _fake_all_reduce(
            values: torch.Tensor,
            *,
            group: object,
            async_op: bool,
        ) -> _FakeWork:
            observed.append((values.device, group, async_op))
            values.mul_(2.0)
            return fake_work

        monkeypatch.setattr(sparse_gan_loss.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(sparse_gan_loss.dist, "all_reduce", _fake_all_reduce)
        normalizer = loss_model.prepare_itg_distributed_normalizer(text_targets, segment_ids)

        assert normalizer is not None
        assert observed == [(torch.device("cpu"), process_group, True)]
        assert fake_work.wait_count == 0
        torch.testing.assert_close(normalizer.wait(), torch.tensor([4.0, 4.0, 4.0]))
        assert fake_work.wait_count == 1
        normalizer.wait()
        assert fake_work.wait_count == 1

    def test_itg_weighted_ce_packed_reduction_is_opt_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The default weighted-CE path should retain separate scalar reductions."""
        reduction_shapes: list[tuple[int, ...]] = []

        def _fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            reduction_shapes.append(tuple(tensor.shape))

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
        monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

        loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=4,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
        )
        logits = torch.randn(1, 5, 7, dtype=torch.float32, requires_grad=True)  # [B,S,V]
        targets = torch.tensor([[0, 1, 2, -100, 3]], dtype=torch.long)  # [B,S]

        loss, _ = self._run_itg_forward(loss_model, logits, targets)
        loss.backward()

        assert reduction_shapes == [(), (), ()]

    def test_itg_chunked_loss_handles_all_ignored_targets(self) -> None:
        """Chunked ITG loss must stay finite when every shifted token is ignored."""
        logits = torch.randn(2, 6, 11, dtype=torch.float32, requires_grad=True)
        text_targets = torch.full((2, 6), -100, dtype=torch.long)

        chunked_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=4)
        loss, log = self._run_itg_forward(chunked_loss_model, logits, text_targets)
        loss.backward()

        assert torch.allclose(loss.detach(), torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_loss"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_perplexity"], torch.tensor(1.0))
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_tokens"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_tokens_global"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_token_accuracy"], torch.tensor(0.0))

    def test_itg_weighted_ce_handles_all_ignored_targets(self) -> None:
        """Weighted CE must preserve a differentiable zero when every shifted token is ignored."""
        logits = torch.randn(2, 6, 11, dtype=torch.float32, requires_grad=True)  # [B,S,V]
        text_targets = torch.full((2, 6), -100, dtype=torch.long)  # [B,S]

        weighted_loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=4,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
        )
        loss, log = self._run_itg_forward(weighted_loss_model, logits, text_targets)
        loss.backward()

        assert torch.allclose(loss.detach(), torch.tensor(0.0))
        assert logits.grad is not None
        assert torch.allclose(logits.grad, torch.zeros_like(logits))  # [B,S,V]
        assert torch.allclose(log["train-image_caption_p16/itg_loss"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_token_loss"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_samples"], torch.tensor(0.0))
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_tokens"], torch.tensor(0.0))

    def test_itg_weighted_ce_casts_only_valid_target_chunks_to_fp32(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Weighted CE should exclude ignored rows before bounded FP32 conversion."""
        logits = torch.randn(2, 7, 13, dtype=torch.bfloat16, requires_grad=True)  # [B,S,V]
        text_targets = torch.tensor(
            [
                [0, 1, -100, -100, 2, 3, -100],
                [0, -100, 4, 5, -100, 6, 7],
            ],
            dtype=torch.long,
        )  # [B,S]
        loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=2,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=0.5,
        )
        original_cross_entropy = torch.nn.functional.cross_entropy
        observed_chunk_sizes: list[int] = []

        def _traced_cross_entropy(
            input_tensor: torch.Tensor,
            target_tensor: torch.Tensor,
            **kwargs: object,
        ) -> torch.Tensor:
            assert input_tensor.dtype == torch.float32
            assert (target_tensor != -100).all().item()
            observed_chunk_sizes.append(input_tensor.shape[0])
            return original_cross_entropy(input_tensor, target_tensor, **kwargs)

        monkeypatch.setattr(torch.nn.functional, "cross_entropy", _traced_cross_entropy)
        loss, _ = self._run_itg_forward(loss_model, logits, text_targets)
        loss.backward()

        assert observed_chunk_sizes
        assert max(observed_chunk_sizes) <= 2
        assert sum(observed_chunk_sizes) == int((text_targets[..., 1:] != -100).sum().item())
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all().item()

    def test_itg_chunked_loss_avoids_tensor_python_branching(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ITG path should not scalarize tensor conditions back to Python."""
        logits = torch.randn(2, 6, 11, dtype=torch.float32, requires_grad=True)
        text_targets = torch.tensor(
            [
                [1, 2, 3, -100, 4, 5],
                [1, 2, -100, -100, 4, 5],
            ],
            dtype=torch.long,
        )

        chunked_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=4)

        def _forbid_any(*args: object, **kwargs: object) -> torch.Tensor:
            del args, kwargs
            raise AssertionError("Tensor.any() should not be used in the ITG reduction path")

        def _forbid_bool(self: torch.Tensor) -> bool:
            del self
            raise AssertionError("Tensor.__bool__() should not be used in the ITG reduction path")

        with monkeypatch.context() as patched:
            patched.setattr(torch.Tensor, "any", _forbid_any)
            patched.setattr(torch.Tensor, "__bool__", _forbid_bool)
            loss, log = self._run_itg_forward(chunked_loss_model, logits, text_targets)
            loss.backward()

        assert torch.isfinite(loss.detach()).cpu().item()
        assert log["train-image_caption_p16/itg_num_valid_tokens"].cpu().item() == 7.0
        assert "train-image_caption_p16/itg_token_accuracy" in log
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all().cpu().item()
        assert logits.grad.abs().sum().cpu().item() > 0.0

    def test_itg_loss_masks_cross_segment_targets_for_packed_sequences(self) -> None:
        """Packed ITG loss should ignore next-token targets that cross segment boundaries."""
        logits = torch.tensor(
            [
                [
                    [0.0, 8.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 8.0],
                    [0.0, 0.0, 8.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        text_targets = torch.tensor([[0, 1, 2, 2]], dtype=torch.long)
        segment_ids = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)

        chunked_loss_model = self._build_itg_only_loss(itg_loss_chunk_size=None)
        loss, log = chunked_loss_model(
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=MockPosterior(batch_size=1, latent_dim=4),
            task_type="image_caption_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
            text_logits=logits,
            text_targets=text_targets,
            segment_ids=segment_ids,
        )

        expected_loss = torch.nn.functional.cross_entropy(
            torch.tensor(
                [
                    [0.0, 8.0, 0.0, 0.0],
                    [0.0, 0.0, 8.0, 0.0],
                ],
                dtype=torch.float32,
            ),
            torch.tensor([1, 2], dtype=torch.long),
        )

        assert torch.allclose(loss.detach(), expected_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_tokens"], torch.tensor(2.0))

    def test_itg_weighted_ce_uses_packed_segments_as_samples(self) -> None:
        """Weighted CE should normalize packed segments as distinct samples."""
        logits_data = torch.zeros(1, 6, 4, dtype=torch.float32)  # [B,S,V]
        logits_data[0, 2, 2] = 4.0
        logits_data[0, 3, 2] = 4.0
        logits = logits_data.clone().requires_grad_(True)  # [B,S,V]
        text_targets = torch.tensor([[0, 1, 2, 2, 2, -100]], dtype=torch.long)  # [B,S]
        segment_ids = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)  # [B,S]

        loss_model = self._build_itg_only_loss(
            itg_loss_chunk_size=None,
            use_itg_weighted_ce=True,
            itg_weighted_ce_exponent=1.0,
        )
        loss, log = loss_model(
            img_list=[],
            rec_list=None,
            img_resize=[],
            rec_resize=None,
            posteriors=MockPosterior(batch_size=1, latent_dim=4),
            task_type="image_caption_p16",
            optimizer_idx=0,
            global_step=0,
            split="train",
            accelerator=MockAccelerator(),
            text_logits=logits,
            text_targets=text_targets,
            segment_ids=segment_ids,
        )

        shift_logits = logits_data[..., :-1, :]  # [B,T,V]
        shift_targets = text_targets[..., 1:].clone()  # [B,T]
        same_segment = (segment_ids[..., 1:] >= 0) & (segment_ids[..., :-1] >= 0)  # [B,T]
        same_segment &= segment_ids[..., 1:] == segment_ids[..., :-1]  # [B,T]
        shift_targets = shift_targets.masked_fill(~same_segment, -100)  # [B,T]
        token_losses = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),  # [B*T,V]
            shift_targets.reshape(-1),  # [B*T]
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_targets)  # [B,T]
        segment0_mask = (segment_ids[..., 1:] == 0) & (shift_targets != -100)  # [B,T]
        segment1_mask = (segment_ids[..., 1:] == 1) & (shift_targets != -100)  # [B,T]
        segment0_loss = token_losses[segment0_mask].sum()  # []
        segment1_loss = token_losses[segment1_mask].sum()  # []
        segment0_count = segment0_mask.sum().to(dtype=token_losses.dtype)  # []
        segment1_count = segment1_mask.sum().to(dtype=token_losses.dtype)  # []
        expected_loss = (segment0_loss / segment0_count + segment1_loss / segment1_count) / 2.0  # []

        assert torch.allclose(loss.detach(), expected_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_loss"], expected_loss, atol=1e-6)
        assert torch.allclose(log["train-image_caption_p16/itg_num_valid_samples"], torch.tensor(2.0))

    def test_itg_chunk_size_validation(self) -> None:
        """Invalid chunk sizes should fail fast at construction time."""
        with pytest.raises(ValueError, match="itg_loss_chunk_size"):
            self._build_itg_only_loss(itg_loss_chunk_size=0)

    def test_itg_weighted_ce_exponent_validation(self) -> None:
        """Invalid weighted CE exponents should fail fast at construction time."""
        with pytest.raises(ValueError, match="itg_weighted_ce_exponent"):
            self._build_itg_only_loss(
                itg_loss_chunk_size=None,
                use_itg_weighted_ce=True,
                itg_weighted_ce_exponent=1.5,
            )

    def test_itg_weighted_ce_requires_itg_loss(self) -> None:
        """Weighted CE should not be silently ignored when ITG loss is disabled."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="use_itg_weighted_ce=True requires use_itg_loss=True"):
            LPIPSWithDiscriminator(
                use_itg_loss=False,
                use_itg_weighted_ce=True,
            )

    def test_packed_reconstruction_counts_reject_dual_latent_loss(self) -> None:
        """Packed count positions require the single-latent S4 loss layout."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        with pytest.raises(ValueError, match="does not support dual-latent"):
            LPIPSWithDiscriminator(
                use_dual_latent=True,
                pack_reconstruction_normalization_reductions=True,
            )


@pytest.mark.L0
class TestModuleExports:
    """Tests for module exports."""

    def test_losses_init_exports(self):
        """Test that all expected classes are exported from losses module."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual import losses

        assert hasattr(losses, "LPIPSWithDiscriminator")
        assert hasattr(losses, "LPIPS")
        assert hasattr(losses, "load_clip_vision_model_with_activations")
        assert hasattr(losses, "GramMatrixLoss")
        assert hasattr(losses, "I3DVideoFeatureLoss")
        assert hasattr(losses, "SiglipDistilLoss")
        assert hasattr(losses, "ClipLoss")
        assert hasattr(losses, "SigLipLoss")

    def test_perceptuals_exports(self):
        """Test perceptuals submodule exports."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import perceptuals

        assert hasattr(perceptuals, "LPIPS")
        assert hasattr(perceptuals, "GramMatrixLoss")
        assert hasattr(perceptuals, "I3DVideoFeatureLoss")
