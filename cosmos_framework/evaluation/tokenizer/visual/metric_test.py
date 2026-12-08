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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class TestMetricFunctions:
    """Test standalone metric computation functions."""

    def test_compute_psnr_identical(self):
        """Test PSNR with identical tensors."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_psnr

        # Images in [0, 1] range
        original = torch.rand(2, 3, 64, 64)
        psnr = compute_psnr(original, original)
        # Identical images should return 100.0 dB maximum
        assert psnr == 100.0, f"Identical tensors should have PSNR=100.0, got {psnr}"

    def test_compute_psnr_different(self):
        """Test PSNR with different tensors."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_psnr

        # Images in [0, 1] range
        original = torch.rand(2, 3, 64, 64)
        reconstructed = torch.rand(2, 3, 64, 64)
        psnr = compute_psnr(original, reconstructed, max_value=1.0)

        # PSNR should be finite and positive for different images
        assert psnr > 0, "PSNR should be positive"
        assert psnr < 100, "PSNR should be reasonable"

    def test_compute_psnr_list_input(self):
        """Test PSNR with list of tensors."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_psnr

        # List of images in [0, 1] range
        original = [torch.rand(3, 64, 64) for _ in range(3)]
        reconstructed = [torch.rand(3, 64, 64) for _ in range(3)]
        psnr = compute_psnr(original, reconstructed, max_value=1.0)

        assert psnr > 0, "PSNR should be positive"
        assert psnr < 100, "PSNR should be reasonable"


class TestValidationMetricPrecision:
    """Validation metrics must not inherit the model's reduced-precision autocast."""

    def test_fid_disables_outer_autocast(self) -> None:
        """FID feature extraction should retain its historical FP32 metric path."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureFID:
            def __init__(self) -> None:
                self.autocast_states: list[bool] = []
                self.input_dtypes: list[torch.dtype] = []
                self.compute_autocast_states: list[bool] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                assert real is True
                self.autocast_states.append(torch.is_autocast_enabled("cpu"))
                self.input_dtypes.append(images.dtype)

            def compute(self) -> torch.Tensor:  # returns: []
                self.compute_autocast_states.append(torch.is_autocast_enabled("cpu"))
                return torch.tensor(2.0, dtype=torch.float32)  # []

        computer = FIDComputer(device="cpu")
        capture_fid = CaptureFID()
        computer._initialized = True
        computer._metric = capture_fid
        images = torch.zeros(2, 3, 8, 8, dtype=torch.float32)  # [B,C,H,W]

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            computer.update(images, real=True)
            fid_value = computer.compute()

        assert fid_value == pytest.approx(2.0)
        assert capture_fid.autocast_states == [False]
        assert capture_fid.compute_autocast_states == [False]
        assert capture_fid.input_dtypes == [torch.float32]


class TestCodebookUsage:
    """Test codebook usage computation."""

    def test_compute_codebook_usage_uniform(self, monkeypatch: pytest.MonkeyPatch):
        """Test usage with uniform code distribution."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

        num_codes = 1000
        # Create uniform distribution
        indices = torch.arange(num_codes).repeat(10)

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

        usage = compute_codebook_usage(indices, num_codes)

        # All codes used equally should give high perplexity
        assert usage["active_codes"] == num_codes
        assert usage["active_ratio"] == 100.0
        # Perplexity should be close to num_codes for uniform distribution
        assert usage["perplexity"] > num_codes * 0.9

    def test_compute_codebook_usage_sparse(self, monkeypatch: pytest.MonkeyPatch):
        """Test usage with sparse code distribution."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

        num_codes = 1000
        # Only use 10 codes
        indices = torch.randint(0, 10, (1000,))

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

        usage = compute_codebook_usage(indices, num_codes)

        assert usage["active_codes"] <= 10
        assert usage["active_ratio"] <= 1.0
        assert usage["perplexity"] <= 10

    def test_compute_codebook_usage_reduces_fixed_histogram(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Distributed usage should reduce code counts without gathering token indices."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

        calls: list[torch.Tensor] = []

        def fake_all_reduce(histogram: torch.Tensor, op: object) -> None:  # histogram: [K+1]
            del op
            calls.append(histogram.clone())  # [K+1]
            histogram.add_(torch.tensor([0, 2, 1, 0, 0]))  # [K+1]

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            torch.distributed,
            "all_gather",
            lambda *_args, **_kwargs: pytest.fail("codebook usage must not gather token indices"),
        )

        usage = compute_codebook_usage(torch.tensor([0, 0]), num_codes=4)

        assert len(calls) == 1
        torch.testing.assert_close(calls[0], torch.tensor([2, 0, 0, 0, 0]))
        assert usage["active_codes"] == 3
        assert usage["active_ratio"] == 75.0

    def test_compute_codebook_usage_empty_rank_still_joins_reduction(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rank with no local codes must still participate in the histogram collective."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

        call_count = 0

        def fake_all_reduce(histogram: torch.Tensor, op: object) -> None:  # histogram: [K+1]
            nonlocal call_count
            del op
            call_count += 1
            histogram.add_(torch.tensor([0, 1, 0, 0, 0]))  # [K+1]

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        usage = compute_codebook_usage(torch.empty(0, dtype=torch.long), num_codes=4)

        assert call_count == 1
        assert usage["active_codes"] == 1
        assert usage["active_ratio"] == 25.0

    def test_compute_codebook_usage_reports_remote_invalid_index_without_deadlock(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Every rank should observe an invalid-index sentinel through the shared reduction."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

        def fake_all_reduce(histogram: torch.Tensor, op: object) -> None:  # histogram: [K+1]
            del op
            histogram[-1].add_(1)

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        with pytest.raises(ValueError, match="out-of-range value"):
            compute_codebook_usage(torch.tensor([0, 1]), num_codes=4)


class TestImageNetAccuracy:
    """Test ImageNet zero-shot accuracy computation."""

    def test_compute_imagenet_accuracy_top1(self):
        """Test top-1 accuracy computation."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_imagenet_accuracy

        # Create dummy features
        num_samples = 100
        num_classes = 10
        dim = 512

        image_features = torch.randn(num_samples, dim)
        image_features = torch.nn.functional.normalize(image_features, dim=-1)

        text_features = torch.randn(num_classes, dim)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

        # Create labels that match the highest similarity
        logits = image_features @ text_features.T
        labels = logits.argmax(dim=-1)

        results = compute_imagenet_accuracy(image_features, text_features, labels, logit_scale=1.0)

        # Should get 100% accuracy with correct labels
        assert results["top1_acc"] == 100.0

    def test_compute_imagenet_accuracy_random(self):
        """Test accuracy with random labels."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import compute_imagenet_accuracy

        num_samples = 1000
        num_classes = 100
        dim = 512

        image_features = torch.randn(num_samples, dim)
        image_features = torch.nn.functional.normalize(image_features, dim=-1)

        text_features = torch.randn(num_classes, dim)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

        # Random labels
        labels = torch.randint(0, num_classes, (num_samples,))

        results = compute_imagenet_accuracy(image_features, text_features, labels, logit_scale=1.0)

        # Random should get ~1% for top1, ~5% for top5
        assert results["top1_acc"] < 10  # Should be around 1%
        assert results["top5_acc"] < 20  # Should be around 5%


class TestFIDComputer:
    """Test FID computation using torchmetrics."""

    def test_fid_computer_init(self):
        """Test FIDComputer initialization."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        computer = FIDComputer(device="cpu")
        # Lazy initialization - metric not created until first use
        assert computer._metric is None
        assert computer._initialized is False

    def test_fid_computer_reset_delegates_to_initialized_metric(self) -> None:
        """FIDComputer reset should clear state through the initialized metric."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureMetric:
            def __init__(self) -> None:
                self.reset_calls: int = 0

            def reset(self) -> None:
                self.reset_calls += 1

        computer = FIDComputer(device="cpu")
        metric = CaptureMetric()
        computer._initialized = True
        computer._metric = metric

        computer.reset()

        assert metric.reset_calls == 1

    def test_fid_computer_empty(self):
        """Test FID with no samples."""
        import math

        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        computer = FIDComputer(device="cpu")
        fid = computer.compute()

        assert math.isnan(fid), "Empty FID should be NaN"

    def test_fid_computer_update_delegates_real_and_fake_images(self) -> None:
        """FIDComputer should forward image batches and their real/fake labels."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureMetric:
            def __init__(self) -> None:
                self.calls: list[tuple[torch.Tensor, bool]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                self.calls.append((images.detach().clone(), real))  # [B,C,H,W]

        computer = FIDComputer(device="cpu")
        metric = CaptureMetric()
        computer._initialized = True
        computer._metric = metric

        real_images = torch.rand(2, 3, 64, 64)  # [B,C,H,W]
        fake_images = torch.rand(2, 3, 64, 64)  # [B,C,H,W]

        computer.update(real_images, real=True)
        computer.update(fake_images, real=False)

        assert len(metric.calls) == 2
        torch.testing.assert_close(metric.calls[0][0], real_images)
        assert metric.calls[0][1] is True
        torch.testing.assert_close(metric.calls[1][0], fake_images)
        assert metric.calls[1][1] is False

    def test_fid_computer_flattens_channel_first_video(self) -> None:
        """FIDComputer should flatten [B,C,T,H,W] videos without mixing channels and time."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureMetric:
            def __init__(self) -> None:
                self.calls: list[tuple[torch.Tensor, bool]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                self.calls.append((images.detach().clone(), real))  # [B*T,C,H,W]

        computer = FIDComputer(device="cpu")
        metric = CaptureMetric()
        computer._initialized = True
        computer._metric = metric

        video = torch.arange(2 * 3 * 4 * 2 * 2, dtype=torch.float32).reshape(2, 3, 4, 2, 2)  # [B,C,T,H,W]
        computer.update(video, real=True)

        expected = video.permute(0, 2, 1, 3, 4).contiguous().reshape(8, 3, 2, 2)  # [B*T,C,H,W]
        captured, real = metric.calls[0]
        assert real is True
        torch.testing.assert_close(captured, expected)

    def test_fid_computer_flattens_batch_time_channel_video(self) -> None:
        """FIDComputer should flatten [B,T,C,H,W] videos when that layout is explicit."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureMetric:
            def __init__(self) -> None:
                self.calls: list[tuple[torch.Tensor, bool]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                self.calls.append((images.detach().clone(), real))  # [B*T,C,H,W]

        computer = FIDComputer(device="cpu")
        metric = CaptureMetric()
        computer._initialized = True
        computer._metric = metric

        video = torch.arange(2 * 4 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 4, 3, 2, 2)  # [B,T,C,H,W]
        computer.update(video, real=False, layout="btchw")

        expected = video.reshape(8, 3, 2, 2)  # [B*T,C,H,W]
        captured, real = metric.calls[0]
        assert real is False
        torch.testing.assert_close(captured, expected)

    def test_fid_computer_rejects_ambiguous_video_layout(self) -> None:
        """FIDComputer should reject 5D tensors where auto layout detection is ambiguous."""
        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class CaptureMetric:
            def update(self, images: torch.Tensor, real: bool) -> None:
                del images, real

        computer = FIDComputer(device="cpu")
        computer._initialized = True
        computer._metric = CaptureMetric()

        video = torch.zeros(2, 3, 3, 2, 2, dtype=torch.float32)  # [B,?, ?,H,W]
        with pytest.raises(ValueError, match="Ambiguous 5D FID image layout"):
            computer.update(video, real=True)

    def test_fid_computer_custom_feature_extractor(self):
        """FIDComputer should compute a finite value with a custom feature extractor."""
        import math

        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class TinyFeat(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_features = 8

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.reshape(x.shape[0], -1)[:, :8].float()

        computer = FIDComputer(device="cpu", feature=TinyFeat(), normalize=True)
        real_images = torch.rand(4, 3, 4, 4)
        fake_images = torch.rand(4, 3, 4, 4)

        computer.update(real_images, real=True)
        computer.update(fake_images, real=False)
        fid = computer.compute()

        assert math.isfinite(fid), "Custom-feature FID should be finite"

    def test_fid_computer_matches_torchmetrics_single_process(self):
        """FIDComputer should preserve torchmetrics FID numerics."""
        from torchmetrics.image.fid import FrechetInceptionDistance  # noqa: I001

        from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer

        class TinyFeat(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_features = 8

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.reshape(x.shape[0], -1)[:, :8].float()

        real_images = torch.rand(4, 3, 4, 4)
        fake_images = torch.rand(4, 3, 4, 4)

        raw = FrechetInceptionDistance(feature=TinyFeat(), normalize=True).cpu()
        raw.update(real_images, real=True)
        raw.update(fake_images, real=False)
        raw_fid = float(raw.compute())

        wrapped = FIDComputer(device="cpu", feature=TinyFeat(), normalize=True)
        wrapped.update(real_images, real=True)
        wrapped.update(fake_images, real=False)
        wrapped_fid = wrapped.compute()

        assert wrapped_fid == pytest.approx(raw_fid, abs=1e-7)
