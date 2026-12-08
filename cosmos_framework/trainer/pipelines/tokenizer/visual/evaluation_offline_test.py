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

    def test_tokenbench_validation_step_uses_boundary_padding_settings(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Online TokenBench validation should apply configured boundary-padding reconstruction."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig  # noqa: I001
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor

        dense_input = torch.zeros(1, 16, 8, 8, 3, dtype=torch.float32)  # [B,T,H,W,C]
        dense_reconstruction = torch.ones(1, 16, 8, 8, 3, dtype=torch.float32)  # [B,T,H,W,C]
        original_video = dense_input[0].permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
        reconstructed_video = dense_reconstruction[0].permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
        reconstruction_calls: list[dict[str, object]] = []

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def replace(self, *, feats: torch.Tensor) -> "FakeSparseTensor":
                return FakeSparseTensor(feats, self.coords)

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (4, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False

            def encode(self, *_args: object, **_kwargs: object) -> object:
                raise AssertionError("Boundary-padded TokenBench validation should use the chunked eval helper.")

        def fake_sparse_input_to_dense_media(
            sparse_input: object,
            patch_size: tuple[int, int, int],
            task_type: str,
        ) -> torch.Tensor:
            assert isinstance(sparse_input, FakeSparseTensor)
            assert patch_size == (4, 16, 16)
            assert task_type == "video_rec"
            return dense_input  # [B,T,H,W,C]

        def fake_reconstruct_video_with_boundary_padding(**kwargs: object) -> torch.Tensor:
            reconstruction_calls.append(dict(kwargs))
            assert kwargs["dense_runtime"] is None
            assert kwargs["dense_input"] is dense_input
            assert kwargs["pad_frames"] == 1
            assert kwargs["encode_chunk_size_before_padding"] == 14
            assert kwargs["pixel_trim"] is True
            return dense_reconstruction  # [B,T,H,W,C]

        def fake_dense_media_to_eval_list(media: torch.Tensor, task_type: str) -> list[torch.Tensor]:
            assert task_type == "video_rec"
            if media is dense_input:
                return [original_video]
            if media is dense_reconstruction:
                return [reconstructed_video]
            raise AssertionError("Unexpected dense media tensor.")

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
            compute_lpips: bool = True,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert compute_lpips is False
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert torch.equal(original_videos[0], original_video)
            assert torch.equal(reconstructed_videos[0], reconstructed_video)
            return {
                "psnr": {"sum": 31.0, "count": 1},
                "ssim": {"sum": 0.81, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_input_to_dense_media",
            fake_sparse_input_to_dense_media,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._reconstruct_video_with_boundary_padding",
            fake_reconstruct_video_with_boundary_padding,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._dense_media_to_eval_list",
            fake_dense_media_to_eval_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )

        model = TokenizerPipeline(
            ModelConfig(
                eval_fid=False,
                eval_imagenet_zeroshot=True,
                metric=None,
                precision="float32",
            )
        )
        executor = TokenizerExecutor(model)
        model.network = FakeNetwork()
        model.zeroshot_weights = torch.zeros(1, 1)  # [D,K]
        monkeypatch.setattr(executor, "_get_validation_metric", lambda: object())

        output_batch, _ = executor.validation_step(
            data_batch={
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[16, 8, 8]], dtype=torch.int32),  # [B,3]
                "task_type": "tokenbench_video_rec_480p_fps16_full_e16_d16_s16_c0",
                "tokenbench_pad_frames": 1,
                "tokenbench_encode_chunk_size_before_padding": 14,
                "tokenbench_pixel_trim": True,
            },
            iteration=9,
        )

        assert len(reconstruction_calls) == 1
        assert output_batch["metrics"]["psnr"]["sum"] == pytest.approx(31.0)
        assert torch.equal(output_batch["trace_inputs"], original_video)
        assert torch.equal(output_batch["trace_reconstructions"], reconstructed_video)
