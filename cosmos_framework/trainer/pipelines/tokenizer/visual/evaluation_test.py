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

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class TestTokenizerModelEvalAttributes:
    """Tests for TokenizerModel evaluation attributes."""

    @pytest.mark.parametrize(
        "task_type",
        ["davis_720p_image_rec"],
    )
    def test_davis_metric_preparation_preserves_complete_loader_tensor(
        self,
        monkeypatch: pytest.MonkeyPatch,
        task_type: str,
    ) -> None:
        """The active online DAVIS fixed view must bypass the 256 crop."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import (
            _prepare_image_reconstruction_metric_lists,
        )

        original = torch.zeros(3, 9, 16, dtype=torch.float32)  # [C,H,W]
        reconstruction = torch.ones(3, 9, 16, dtype=torch.float32)  # [C,H,W]
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("DAVIS metric preparation must not resize or crop.")
            ),
        )

        originals, reconstructions = _prepare_image_reconstruction_metric_lists(
            task_type,
            [original],
            [reconstruction],
        )

        assert originals[0] is original
        assert originals[0].shape == (3, 9, 16)
        assert reconstructions[0].shape == (3, 9, 16)

    def test_online_imagenet_metric_preparation_retains_fixed_256_contract(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The DAVIS correction must not change the historical ImageNet metric view."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import (
            _prepare_image_reconstruction_metric_lists,
        )

        resize_calls: list[tuple[int | tuple[int, int], str]] = []

        def fake_resize_and_crop(
            images: list[torch.Tensor],
            target_length: int | tuple[int, int],
            crop: str,
        ) -> list[torch.Tensor]:
            resize_calls.append((target_length, crop))
            return [torch.zeros(3, 256, 256, dtype=image.dtype) for image in images]  # [[C,256,256], ...]

        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop",
            fake_resize_and_crop,
        )
        original = torch.zeros(3, 320, 512, dtype=torch.float32)  # [C,H,W]
        reconstruction = torch.ones(3, 320, 512, dtype=torch.float32)  # [C,H,W]

        originals, reconstructions = _prepare_image_reconstruction_metric_lists(
            "imagenet_image_rec",
            [original],
            [reconstruction],
        )

        assert resize_calls == [(256, "center"), (256, "center")]
        assert originals[0].shape == (3, 256, 256)
        assert reconstructions[0].shape == (3, 256, 256)

    def test_model_has_fid_metric_attr(self):
        """TokenizerModel should have fid_metric attribute."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)  # Disable to avoid torchmetrics import
        model = TokenizerPipeline(config)
        assert hasattr(model, "fid_metric")

    def test_model_has_zeroshot_weights_attr(self):
        """TokenizerModel should have zeroshot_weights attribute."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)
        assert hasattr(model, "zeroshot_weights")
        assert model.zeroshot_weights is None  # Initially None

    def test_validation_step_accepts_numeric_tensor_zeroshot_labels(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Validation zero-shot accuracy should accept normal tensor labels."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class FakeNetwork:
            def __init__(self) -> None:
                self.config = SimpleNamespace(use_decoder=True)
                self.patch_size = (1, 16, 16)
                self.use_quantizer = False
                self.use_dual_latent = False

            def encode(
                self,
                x: object,
                normalize: bool = True,
                compute_image_feat: bool = False,
            ) -> tuple[object, torch.Tensor, object]:
                assert normalize is True
                assert compute_image_feat is True
                image_feat = torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ],
                    dtype=torch.float32,
                )  # [B,D]
                return x, image_feat, x

            def decode(self, latent: object, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=latent)

        class FakePosterior:
            def __init__(self, latent: object) -> None:
                self._latent = latent

            def mode(self) -> torch.Tensor:
                return self._latent.feats  # [N,C]

        def fake_sparse_to_img_list(_obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "imagenet_image_text"
            return [torch.zeros(3, 16, 16, dtype=torch.float32), torch.zeros(3, 16, 16, dtype=torch.float32)]  # [C,H,W]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder.DiagonalGaussianDistribution",
            FakePosterior,
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda recs, _imgs: recs,
        )

        config = ModelConfig(eval_fid=False, eval_imagenet_zeroshot=True, metric=None)
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = FakeNetwork()
        model.zeroshot_weights = torch.tensor(
            [
                [2.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )  # [D,num_classes]

        output_batch, loss = executor.validation_step(
            {
                "feats": torch.zeros(2, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.tensor(
                    [
                        [0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0],
                    ],
                    dtype=torch.int32,
                ),  # [N,D]
                "label": torch.tensor([0, 1], dtype=torch.int64),  # [B]
                "task_type": "imagenet_image_text",
            },
            iteration=0,
        )

        assert loss.item() == 0.0
        assert output_batch["metrics"]["imagenet_acc1"] == {"sum": 200.0, "count": 2}
        assert output_batch["metrics"]["imagenet_acc5"] == {"sum": 200.0, "count": 2}

    def test_validation_metric_is_created_lazily_when_metric_is_none(self):
        """Validation should still have PSNR/SSIM metrics when config.metric is None."""
        from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import TokenizerMetric
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False, eval_imagenet_zeroshot=False, metric=None)
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)

        assert model.metric is None
        assert model.validation_metric is None

        validation_metric = executor._get_validation_metric()

        assert isinstance(validation_metric, TokenizerMetric)
        assert validation_metric.compute_psnr is True
        assert validation_metric.compute_ssim is True
        assert validation_metric.compute_lpips is False
        assert validation_metric.compute_code_usage is False
        assert model.validation_metric is validation_metric
        assert executor._get_validation_metric() is validation_metric

        state_dict = model.state_dict()
        assert not any(key.startswith("validation_metric.") for key in state_dict)

    def test_validation_metric_enables_lpips_without_registering_checkpoint_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Online image LPIPS should stay outside the trainable model state."""
        from cosmos_framework.evaluation.tokenizer.visual import reconstruction_metrics
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        monkeypatch.setattr(reconstruction_metrics, "HAS_TORCHMETRICS", False)
        config = ModelConfig(
            eval_fid=False,
            eval_lpips=True,
            eval_imagenet_zeroshot=False,
            metric=None,
        )
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)

        validation_metric = executor._get_validation_metric()

        assert validation_metric.compute_lpips is True
        assert "validation_metric" not in model._modules
        assert not any(key.startswith("validation_metric.") for key in model.state_dict())

    @pytest.mark.parametrize("eval_lpips", [False, True])
    def test_tokenbench_validation_step_does_not_resize(
        self,
        monkeypatch: pytest.MonkeyPatch,
        eval_lpips: bool,
    ) -> None:
        """Online TokenBench validation should stay on native shapes and bypass resize_and_crop."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        original_video = torch.zeros(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstructed_video = torch.ones(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        original_video_padded = torch.full((4, 3, 16, 16), -1.0, dtype=torch.float32)  # [T_pad,C,H_pad,W_pad]
        reconstructed_video_padded = torch.full((4, 3, 16, 16), 1.0, dtype=torch.float32)  # [T_pad,C,H_pad,W_pad]
        original_video_padded[:2, :, :8, :8] = original_video  # [T_pad,C,H_pad,W_pad]
        reconstructed_video_padded[:2, :, :8, :8] = reconstructed_video  # [T_pad,C,H_pad,W_pad]
        reconstruction_marker = object()

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(
                self,
                value: object | None = None,
                *,
                feats: torch.Tensor | None = None,
            ) -> "FakeSparseTensor":
                replacement = feats if feats is not None else value
                if isinstance(replacement, torch.Tensor):
                    return FakeSparseTensor(replacement, self.coords)
                return self

        class FakePosterior:
            def __init__(self, _latent: FakeSparseTensor) -> None:
                pass

            def mode(self) -> None:
                return None

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False

            def encode(
                self,
                x: FakeSparseTensor,
                normalize: bool = True,
                compute_image_feat: bool = False,
            ) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                assert compute_image_feat is False
                x.feats = x.feats[:-1]  # [N-1,C]
                x.coords = x.coords[:-1]  # [N-1,D]
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "tokenbench_480p_fps16_full_e160_d160"
            if obj is not reconstruction_marker:
                assert isinstance(obj, FakeSparseTensor)
                assert obj.feats.shape[0] == 1
            return [reconstructed_video_padded if obj is reconstruction_marker else original_video_padded]

        def fail_resize(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("TokenBench validation should not call resize_and_crop.")

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder.DiagonalGaussianDistribution",
            FakePosterior,
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("TokenBench validation should not call crop_tensors_to_match.")
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop", fail_resize
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
            compute_lpips: bool = True,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert compute_lpips is eval_lpips
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert torch.equal(original_videos[0], original_video)
            assert torch.equal(reconstructed_videos[0], reconstructed_video)
            metrics = {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
            }
            if compute_lpips:
                metrics["lpips"] = {"sum": 0.2, "count": 1}
            return metrics

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )

        model = TokenizerPipeline(
            ModelConfig(
                eval_fid=False,
                eval_lpips=eval_lpips,
                eval_imagenet_zeroshot=False,
                metric=None,
                precision="float32",
            )
        )
        executor = TokenizerExecutor(model)
        model.network = FakeNetwork()
        monkeypatch.setattr(executor, "_get_validation_metric", lambda: object())

        output_batch, _ = executor.validation_step(
            data_batch={
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),  # [B,3]
                "task_type": "tokenbench_480p_fps16_full_e160_d160",
            },
            iteration=9,
        )

        assert output_batch["metrics"]["psnr"]["count"] == 1
        assert ("lpips" in output_batch["metrics"]) is eval_lpips
        assert torch.equal(output_batch["trace_inputs"], original_video)
        assert torch.equal(output_batch["trace_reconstructions"], reconstructed_video)

    def test_generic_video_rec_validation_step_skips_reconstruction_metrics(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Generic video_rec validation should stay train-only and not log online rec metrics."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        original_video = torch.zeros(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstructed_video = torch.ones(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstruction_marker = object()

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(
                self,
                value: object | None = None,
                *,
                feats: torch.Tensor | None = None,
            ) -> "FakeSparseTensor":
                replacement = feats if feats is not None else value
                if isinstance(replacement, torch.Tensor):
                    return FakeSparseTensor(replacement, self.coords)
                return self

        class FakePosterior:
            def __init__(self, _latent: FakeSparseTensor) -> None:
                pass

            def mode(self) -> None:
                return None

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False

            def encode(
                self,
                x: FakeSparseTensor,
                normalize: bool = True,
                compute_image_feat: bool = False,
            ) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                assert compute_image_feat is False
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "video_rec_720_p16"
            return [reconstructed_video if obj is reconstruction_marker else original_video]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder.DiagonalGaussianDistribution",
            FakePosterior,
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Generic video_rec validation should not call crop_tensors_to_match.")
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Generic video_rec validation should not call resize_and_crop.")
            ),
        )

        model = TokenizerPipeline(
            ModelConfig(
                eval_fid=False,
                eval_imagenet_zeroshot=False,
                metric=None,
                precision="float32",
            )
        )
        executor = TokenizerExecutor(model)
        model.network = FakeNetwork()
        monkeypatch.setattr(
            executor,
            "_get_validation_metric",
            lambda: (_ for _ in ()).throw(
                AssertionError("Generic video_rec validation should not build validation metrics.")
            ),
        )

        output_batch, _ = executor.validation_step(
            data_batch={
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "task_type": "video_rec_720_p16",
            },
            iteration=9,
        )

        assert output_batch["metrics"] == {}
        assert output_batch["validation_loss_valid"] is False
        assert "trace_inputs" not in output_batch
        assert "trace_reconstructions" not in output_batch
        assert torch.equal(output_batch["inputs"], original_video)
        assert torch.equal(output_batch["reconstructions"], reconstructed_video)

    def test_model_has_accuracy_method(self):
        """TokenizerModel should have accuracy method."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)
        assert hasattr(model, "accuracy")
        assert callable(model.accuracy)

    def test_model_has_init_zeroshot_classifier_method(self):
        """TokenizerModel should have init_zeroshot_classifier method."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)
        assert hasattr(model, "init_zeroshot_classifier")
        assert callable(model.init_zeroshot_classifier)


class TestAccuracyMethod:
    """Tests for the accuracy computation method."""

    def test_accuracy_top1(self):
        """Test top-1 accuracy computation."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)

        # Create mock logits and targets
        # 4 samples, 10 classes
        logits = torch.randn(4, 10)
        # Set the correct class to have highest logit for first 2 samples
        targets = torch.tensor([0, 1, 2, 3])
        logits[0, 0] = 100.0  # Correct prediction
        logits[1, 1] = 100.0  # Correct prediction
        logits[2, 5] = 100.0  # Wrong prediction (target is 2)
        logits[3, 5] = 100.0  # Wrong prediction (target is 3)

        acc1, acc5 = model.accuracy(logits, targets, topk=(1, 5))

        # 2 out of 4 correct for top-1
        assert acc1.item() == 2.0

    def test_accuracy_top5(self):
        """Test top-5 accuracy computation."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)

        # Create mock logits where target is in top-5
        logits = torch.zeros(4, 10)
        targets = torch.tensor([0, 1, 2, 3])

        # Make targets in top-5 for all samples
        for i in range(4):
            logits[i, targets[i]] = 5.0 - i  # Will be in top-5

        _, acc5 = model.accuracy(logits, targets, topk=(1, 5))

        # All 4 should be in top-5
        assert acc5.item() == 4.0


@pytest.mark.GPU
class TestFIDMetricInitialization:
    """Tests for FID metric initialization (requires GPU and torchmetrics)."""

    def test_fid_metric_initialized_when_enabled(self):
        """FID metric should be initialized when eval_fid=True."""
        pytest.importorskip("torchmetrics")
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=True)
        model = TokenizerPipeline(config)

        assert model.fid_metric is not None

    def test_fid_metric_not_initialized_when_disabled(self):
        """FID metric should not be initialized when eval_fid=False."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(eval_fid=False)
        model = TokenizerPipeline(config)

        assert model.fid_metric is None
