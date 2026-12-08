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

"""Tests for training infrastructure.

Verifies that:
1. Optimizer parameter groups work correctly
2. Scheduler computes correct LR values
3. TokenizerModel can instantiate and run training_step
4. Model can save and load state dicts
"""

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.distributed._state_dict_utils import _copy_state_dict, _create_cpu_state_dict

pytestmark = [pytest.mark.L1]


class TestModelConfig:
    """Test model configuration and instantiation."""

    def test_load_state_dict_reinitializes_ema_for_frozen_parameters(self) -> None:
        """EMA buffers should mirror loaded weights even when params are frozen."""
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig())
        model.network = nn.Linear(2, 2)
        model.network.weight.requires_grad_(False)
        model.network.bias.requires_grad_(False)

        class FakeEMA(nn.Module):
            def __init__(self, network: nn.Linear) -> None:
                super().__init__()
                self.register_buffer(
                    get_buffer_name("network.weight"),
                    torch.full_like(network.weight, -1.0),
                )  # [D,D]
                self.register_buffer(
                    get_buffer_name("network.bias"),
                    torch.full_like(network.bias, -1.0),
                )  # [D]

        model.ema = FakeEMA(model.network)
        checkpoint_state = {
            "network.weight": torch.full_like(model.network.weight, 7.0),
            "network.bias": torch.full_like(model.network.bias, 3.0),
        }

        load_result = model.load_state_dict(checkpoint_state, strict=False, assign=True)

        torch.testing.assert_close(
            model.ema._buffers[get_buffer_name("network.weight")],
            checkpoint_state["network.weight"],
        )
        torch.testing.assert_close(
            model.ema._buffers[get_buffer_name("network.bias")],
            checkpoint_state["network.bias"],
        )
        assert "network.weight" not in load_result.missing_keys
        assert "network.bias" not in load_result.missing_keys

    def test_load_state_dict_reinitializes_only_missing_ema_buffers(self) -> None:
        """Partial EMA warm starts should initialize newly tracked parameters from loaded weights."""
        from cosmos_framework.trainer.optimization.ema import EMAModelTracker, get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig())
        model.network = nn.Module()
        model.network.decoder = nn.Linear(1, 1, bias=False)
        model.network.head = nn.Linear(1, 1, bias=False)
        model.network.untouched = nn.Linear(1, 1, bias=False)
        model.network.decoder.weight.data.fill_(-2.0)  # [1,1]
        model.network.head.weight.data.fill_(-3.0)  # [1,1]
        model.network.untouched.weight.data.fill_(-4.0)  # [1,1]
        model.ema = EMAModelTracker(model, beta=0.9999)
        model.ema._buffers[get_buffer_name("network.untouched.weight")].fill_(13.0)  # [1,1]
        checkpoint_decoder = torch.full_like(model.network.decoder.weight, 7.0)  # [1,1]
        checkpoint_head = torch.full_like(model.network.head.weight, 5.0)  # [1,1]
        checkpoint_head_ema = torch.full_like(model.network.head.weight, 11.0)  # [1,1]
        checkpoint_state = {
            "network.decoder.weight": checkpoint_decoder,
            "network.head.weight": checkpoint_head,
            f"ema.{get_buffer_name('network.head.weight')}": checkpoint_head_ema,
        }

        model.load_state_dict(checkpoint_state, strict=False)

        decoder_ema = model.ema._buffers[get_buffer_name("network.decoder.weight")]  # [1,1]
        head_ema = model.ema._buffers[get_buffer_name("network.head.weight")]  # [1,1]
        untouched_ema = model.ema._buffers[get_buffer_name("network.untouched.weight")]  # [1,1]
        torch.testing.assert_close(model.network.decoder.weight, checkpoint_decoder)
        torch.testing.assert_close(decoder_ema, checkpoint_decoder)
        torch.testing.assert_close(head_ema, checkpoint_head_ema)
        torch.testing.assert_close(untouched_ema, torch.full((1, 1), 13.0))  # [1,1]

    def test_load_state_dict_ignores_only_intentionally_excluded_loss_state(self) -> None:
        """DCP resume should tolerate frozen loss state omissions but report model omissions."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig())
        model.network = nn.Linear(2, 2)
        model.loss_fn = nn.Linear(2, 2)
        checkpoint_state = model.state_dict()

        assert not any(key.startswith("loss_fn.") for key in checkpoint_state)
        checkpoint_state.pop("network.bias")

        load_result = model.load_state_dict(checkpoint_state, strict=False)

        assert "network.bias" in load_result.missing_keys
        assert not any(key.startswith("loss_fn.") for key in load_result.missing_keys)

    @pytest.mark.parametrize(
        ("checkpoint_mutation", "expected_error"),
        [
            ("missing", r"Missing key\(s\) in state_dict"),
            ("unexpected", r"Unexpected key\(s\) in state_dict"),
            ("shape_mismatch", "size mismatch for network.weight"),
        ],
    )
    def test_load_state_dict_strict_rejects_incompatible_model_state(
        self,
        checkpoint_mutation: str,
        expected_error: str,
    ) -> None:
        """Strict generic and legacy loads must reject every incompatible model state."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig())
        model.network = nn.Linear(2, 2)
        checkpoint_state = model.state_dict()
        if checkpoint_mutation == "missing":
            checkpoint_state.pop("network.bias")
        elif checkpoint_mutation == "unexpected":
            checkpoint_state["network.unexpected"] = torch.zeros(1)  # [1]
        elif checkpoint_mutation == "shape_mismatch":
            checkpoint_state["network.weight"] = torch.zeros(3, 2)  # [3,2]
        else:
            raise AssertionError(f"Unknown checkpoint mutation: {checkpoint_mutation}")

        with pytest.raises(RuntimeError, match=expected_error):
            model.load_state_dict(checkpoint_state, strict=True)

    def test_load_state_dict_non_strict_reports_incompatible_model_state(self) -> None:
        """Non-strict warm starts should skip mismatches and report all incompatibilities."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig())
        model.network = nn.Linear(2, 2)
        checkpoint_state = model.state_dict()
        checkpoint_state["network.weight"] = torch.zeros(3, 2)  # [3,2]
        checkpoint_state["network.unexpected"] = torch.zeros(1)  # [1]

        load_result = model.load_state_dict(checkpoint_state, strict=False)

        assert load_result.missing_keys == ["network.weight"]
        assert load_result.unexpected_keys == ["network.unexpected"]

    def test_load_state_dict_strict_ignores_historical_rq_global_ema_copy(self) -> None:
        """Strict legacy resume should accept only the obsolete RQ global-EMA key."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )
        from cosmos_framework.trainer.optimization.ema import EMAModelTracker, get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _RQNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.quantizer: RQBottleneck = RQBottleneck(
                    latent_shape=(1, 1, 2),
                    code_shape=(1, 1, 4),
                    n_embed=4,
                    shared_codebook=True,
                    restart_unused_codes=False,
                )

        model = TokenizerPipeline(ModelConfig(freeze_continuous_path=True, eval_fid=False))
        executor = TokenizerExecutor(model)
        model.network = _RQNetwork()
        executor._prepare_rq_quantizer_for_training()
        model.ema = EMAModelTracker(model, beta=0.9999)
        legacy_ema_key = f"ema.{get_buffer_name('network.quantizer.codebooks.0.weight')}"
        checkpoint_state = model.state_dict()
        checkpoint_state[legacy_ema_key] = model.network.quantizer.codebooks[0].weight.detach().clone()  # [K+1,E]
        fabricated_ema_key = f"ema.{get_buffer_name('network.quantizer.codebooks.1.weight')}"
        fabricated_state = dict(checkpoint_state)
        fabricated_state[fabricated_ema_key] = model.network.quantizer.codebooks[1].weight.detach().clone()  # [K+1,E]

        with pytest.raises(RuntimeError, match=fabricated_ema_key):
            model.load_state_dict(fabricated_state, strict=True)

        load_result = model.load_state_dict(checkpoint_state, strict=True)

        assert legacy_ema_key not in model.state_dict()
        assert not load_result.missing_keys
        assert not load_result.unexpected_keys


class MockSparseTensor:
    """Mock SparseTensor for testing."""

    def __init__(self, feats, coords=None, layout=None, **kwargs):
        del kwargs
        self.feats = feats
        # coords format: [batch, T, H, W, Z] - 5 columns
        self.coords = coords if coords is not None else torch.zeros(feats.shape[0], 5, dtype=torch.int)
        self._layout = layout

    @property
    def layout(self):
        """Compute layout mapping batch index to feature indices."""
        if self._layout is not None:
            return self._layout
        # Group indices by batch (coords[:, 0] is batch index)
        batch_indices = self.coords[:, 0]
        unique_batches = batch_indices.unique()
        layout = []
        for b in range(unique_batches.max().item() + 1 if len(unique_batches) > 0 else 0):
            mask = batch_indices == b
            layout.append(mask.nonzero().squeeze(-1))
        # Handle case where all coords have same batch index
        if len(layout) == 0:
            layout = [torch.arange(self.feats.shape[0])]
        return layout

    @property
    def shape(self):
        """Return (batch_size,) based on unique batch indices."""
        return (len(self.layout),)

    def get_batch_seq_lens(self) -> list[int]:
        """Return per-batch token counts from the mock's index layout."""
        return [len(batch_indices) for batch_indices in self.layout]

    def replace(self, feats: torch.Tensor) -> "MockSparseTensor":
        """Create new SparseTensor with replaced features."""
        return MockSparseTensor(feats, self.coords)

    def has_cls_token(self):
        return False

    def __getitem__(self, idx):
        """Index by batch to get subset of features/coords."""
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = range(*idx.indices(self.shape[0]))

        coords_list = []
        feats_list = []
        layout = self.layout

        for new_idx, old_idx in enumerate(idx):
            if old_idx >= len(layout):
                # Out of bounds - return empty
                empty_coords = torch.empty((0, self.coords.shape[1]), dtype=self.coords.dtype)
                empty_feats = torch.empty((0,) + self.feats.shape[1:], dtype=self.feats.dtype)
                coords_list.append(empty_coords)
                feats_list.append(empty_feats)
            else:
                batch_indices = layout[old_idx]
                if len(batch_indices) > 0:
                    batch_coords = self.coords[batch_indices].clone()
                    batch_coords[:, 0] = new_idx
                    coords_list.append(batch_coords)
                    feats_list.append(self.feats[batch_indices])
                else:
                    empty_coords = torch.empty((0, self.coords.shape[1]), dtype=self.coords.dtype)
                    empty_feats = torch.empty((0,) + self.feats.shape[1:], dtype=self.feats.dtype)
                    coords_list.append(empty_coords)
                    feats_list.append(empty_feats)

        if len(coords_list) == 0:
            new_coords = torch.empty((0, self.coords.shape[1]), dtype=self.coords.dtype)
            new_feats = torch.empty((0,) + self.feats.shape[1:], dtype=self.feats.dtype)
        else:
            new_coords = torch.cat(coords_list, dim=0)
            new_feats = torch.cat(feats_list, dim=0)

        # Precompute layout for the new tensor
        new_layout = []
        offset = 0
        for c in coords_list:
            new_layout.append(torch.arange(offset, offset + c.shape[0]))
            offset += c.shape[0]

        return MockSparseTensor(new_feats, new_coords, layout=new_layout)


class MockDecoderOutput:
    """Mock decoder output."""

    def __init__(self, sample):
        self.sample = sample


class MockNetwork(nn.Module):
    """Mock network for testing TokenizerModel."""

    def __init__(self, latent_dim=32, use_decoder=True, use_quantizer=False):
        super().__init__()
        self.encoder_layer = nn.Linear(768, latent_dim * 2)  # For mean + logvar
        self.decoder_layer = nn.Linear(latent_dim, 768)
        self.use_decoder = use_decoder
        self.use_quantizer = use_quantizer
        self.quantizer_feature_dim = latent_dim
        self.latent_channels = latent_dim
        self.patch_size = (1, 16, 16)
        self.use_text_alignment = False
        self.use_post_text_alignment = False
        self.decoder_temporal_mode = "bidirectional"
        self.inference_num_sample_frames_batch_size = 16
        self.inference_num_sample_frames_stride = 16
        self.inference_kv_cache_size = 0

    def encode(self, x, normalize=True, compute_image_feat=False):
        """Mock encode returning SparseTensor-like z."""
        feats = self.encoder_layer(x.feats)
        z = MockSparseTensor(feats, x.coords)
        image_feat = feats[:, : self.latent_channels] if compute_image_feat else None
        return z, image_feat, x

    def decode(self, latent, training=True, discrete_decoder=False, return_batched_tensor=False):
        """Mock decode returning reconstruction."""
        del training, discrete_decoder
        if return_batched_tensor:
            if latent.coords.numel() == 0:
                dense = torch.empty((0, 1, 0, 0, 3), dtype=latent.feats.dtype, device=latent.feats.device)
            else:
                batch_size = int(latent.coords[:, 0].max().item()) + 1
                height_patches = int(latent.coords[:, 2].max().item()) + 1
                width_patches = int(latent.coords[:, 3].max().item()) + 1
                dense = torch.zeros(
                    batch_size,
                    1,
                    height_patches * self.patch_size[1],
                    width_patches * self.patch_size[2],
                    3,
                    dtype=latent.feats.dtype,
                    device=latent.feats.device,
                )
            return MockDecoderOutput(dense)
        rec_feats = self.decoder_layer(latent.feats[:, : self.latent_channels])
        rec = MockSparseTensor(rec_feats, latent.coords)
        return MockDecoderOutput(rec)


class TestTokenizerModel:
    """Test TokenizerModel class."""

    def test_model_instantiation(self):
        """Test model can be instantiated with config."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(
            precision="float32",
        )
        model = TokenizerPipeline(config)

        assert model.config == config
        assert model.network is None
        assert model.loss_fn is None
        assert model.metric is None

    def test_assert_finite_training_loss_reports_cpu_nan(self) -> None:
        """Finite CPU losses should pass while NaNs retain iteration and task context."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import (
            _assert_finite_training_loss,
        )

        finite_loss = torch.tensor(1.25)  # []
        _assert_finite_training_loss(finite_loss, iteration=12, task_type="video_rec_p16")

        nan_loss = torch.tensor(float("nan"))  # []
        with pytest.raises(RuntimeError) as exc_info:
            _assert_finite_training_loss(nan_loss, iteration=13, task_type="image_rec_p16")

        assert str(exc_info.value) == "Non-finite loss detected at iter=13, task_type=image_rec_p16: nan"

    def test_build_sparse_step_inputs_clones_only_features(self) -> None:
        """Clone-input setup should reuse immutable sparse layout and coordinate storage."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig(precision="float32"))
        executor = TokenizerExecutor(model)
        feats = torch.tensor(  # [N,C]
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ]
        )
        coords = torch.tensor(  # [N,D]
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )

        inputs = executor._build_sparse_step_inputs(
            {"feats": feats, "coords": coords},
            default_task_type="video_rec_p16",
            clone_input=True,
        )

        assert inputs.x_input is not None
        assert inputs.x_input.layout is inputs.x.layout
        assert inputs.x_input.coords.data_ptr() == inputs.x.coords.data_ptr()
        assert inputs.x_input.feats.data_ptr() != inputs.x.feats.data_ptr()
        torch.testing.assert_close(inputs.x_input.feats, inputs.x.feats)

    def test_prepare_accumulation_window_normalizers_defers_commitment_count_until_encoding(self) -> None:
        """Host lookahead must not infer quantizer token counts from input patches."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        itg_normalizer = object()
        reconstruction_normalizer = object()
        calls: list[tuple[str, object]] = []

        class MockLoss:
            prefetch_distributed_normalizers_across_accumulation = True

            def prepare_itg_distributed_normalizer(
                self,
                text_targets: torch.Tensor,
                segment_ids: torch.Tensor | None,
                *,
                target_device: torch.device,
            ) -> object:
                calls.append(("itg", (text_targets.device, segment_ids.device, target_device)))
                return itg_normalizer

            def prepare_reconstruction_distributed_normalizer(
                self,
                *,
                input_features: torch.Tensor,
                input_coords: torch.Tensor,
                num_reconstruction_samples: int,
                target_device: torch.device,
            ) -> object:
                calls.append(
                    (
                        "reconstruction",
                        (
                            input_features.device,
                            input_coords.device,
                            num_reconstruction_samples,
                            target_device,
                        ),
                    )
                )
                return reconstruction_normalizer

            def prepare_commitment_distributed_normalizer(
                self,
                num_tokens: int,
                *,
                target_device: torch.device,
            ) -> object:
                del num_tokens, target_device
                raise AssertionError("Commitment count is unavailable before encoding.")

        model = TokenizerPipeline.__new__(TokenizerPipeline)
        executor = TokenizerExecutor(model)
        model.loss_fn = MockLoss()
        model.config = SimpleNamespace(freeze_continuous_path=False)
        model.network = SimpleNamespace(use_quantizer=True, quantizer_type="rq")
        target_device = torch.device("cuda", 0)
        vqa_batch = {
            "task_type": "image_vqa_p16",
            "text_targets": torch.tensor([[0, 1, -100]]),
            "segment_ids": torch.tensor([[0, 0, -1]]),
        }
        reconstruction_batch = {
            "task_type": "video_rec_p16",
            "feats": torch.zeros(3, 4),
            "coords": torch.tensor(
                [
                    [0, 0, 0, 0],
                    [0, 0, 0, 1],
                    [1, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
        }

        vqa_normalizers = executor.prepare_training_batch_distributed_normalizers(
            vqa_batch,
            target_device=target_device,
        )
        reconstruction_normalizers = executor.prepare_training_batch_distributed_normalizers(
            reconstruction_batch,
            target_device=target_device,
        )

        assert vqa_normalizers == {"itg": itg_normalizer}
        assert reconstruction_normalizers == {"reconstruction": reconstruction_normalizer}
        assert calls == [
            ("itg", (torch.device("cpu"), torch.device("cpu"), target_device)),
            (
                "reconstruction",
                (torch.device("cpu"), torch.device("cpu"), 2, target_device),
            ),
        ]

    def test_training_step_prefetches_commitment_count_from_quantizer_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Commitment normalization must use the post-encoder token count."""
        import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
        from cosmos_framework.model.tokenizer.visual.uniae.models import (
            sparse_autoencoder as sparse_autoencoder_module,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        commitment_normalizer = object()

        class MockRQQuantizer(nn.Module):
            def forward(
                self,
                features: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # features: [N,D], returns [N,D], [N,Q], []
                indices = torch.zeros((features.shape[0], 1), dtype=torch.long, device=features.device)  # [N,Q]
                commitment_loss = features.square().mean()  # []
                return features, indices, commitment_loss

        class TokenReducingRQNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=8, use_decoder=True, use_quantizer=True)
                self.quantizer_type = "rq"
                self.quantizer = MockRQQuantizer()

            def encode(
                self,
                x: MockSparseTensor,
                normalize: bool = True,
                compute_image_feat: bool = False,
            ) -> tuple[MockSparseTensor, torch.Tensor | None, MockSparseTensor]:
                z, image_feat, x_no_proj = super().encode(
                    x,
                    normalize=normalize,
                    compute_image_feat=compute_image_feat,
                )
                kept_indices = torch.tensor([0, 2], dtype=torch.long, device=z.feats.device)  # [Nq]
                reduced_z = MockSparseTensor(z.feats[kept_indices], z.coords[kept_indices])  # [Nq,2D]
                return reduced_z, image_feat, x_no_proj

        class CapturingLoss(nn.Module):
            prefetch_distributed_normalizers_across_accumulation = True

            def __init__(self) -> None:
                super().__init__()
                self.prepared_counts: list[int] = []
                self.observed_count: int | None = None
                self.observed_normalizer: object | None = None

            def prepare_commitment_distributed_normalizer(
                self,
                num_tokens: int,
                *,
                target_device: torch.device | None = None,
            ) -> object:
                del target_device
                self.prepared_counts.append(num_tokens)
                return commitment_normalizer

            def forward(
                self,
                rec_list: list[torch.Tensor] | None = None,
                commit_loss: torch.Tensor | None = None,
                commitment_token_count: int | None = None,
                commitment_distributed_normalizer: object | None = None,
                **kwargs: object,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                assert rec_list is not None
                assert commit_loss is not None
                self.observed_count = commitment_token_count
                self.observed_normalizer = commitment_distributed_normalizer
                loss = rec_list[0].sum() * 0.0 + commit_loss * 0.0  # []
                return loss, {}

        def _mock_sparse_to_img_list(
            x: MockSparseTensor,
            patch_size: tuple[int, int, int],
            task_type: str | None = None,
        ) -> list[torch.Tensor]:
            del patch_size, task_type
            return [x[batch_idx].feats.unsqueeze(0) for batch_idx in range(x.shape[0])]

        def _mock_crop_tensors_to_match(
            rec_list: list[torch.Tensor],
            img_list: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            assert len(rec_list) == len(img_list)
            return rec_list

        def _mock_resize_and_crop(
            img_list: list[torch.Tensor],
            crop: str = "random",
            crop_pos: list[tuple[int, int]] | None = None,
        ) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
            del crop, crop_pos
            return img_list, [(0, 0)] * len(img_list)

        model = TokenizerPipeline(ModelConfig(precision="float32"))
        executor = TokenizerExecutor(model)
        model.network = TokenReducingRQNetwork()
        loss_fn = CapturingLoss()
        model.loss_fn = loss_fn
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(4, 5, dtype=torch.int)  # [N,D]
        coords[2:, 0] = 1  # [N,D]
        batch = {
            "feats": torch.randn(4, 768),  # [N,C]
            "coords": coords,
            "task_type": "image_rec_p16",
        }

        _, loss = executor.training_step(batch, iteration=0)

        assert torch.isfinite(loss)
        assert loss_fn.prepared_counts == [2]
        assert loss_fn.observed_count == 2
        assert loss_fn.observed_normalizer is commitment_normalizer

    def test_text_decoder_validation_metrics_mask_cross_segment_targets(self) -> None:
        """VQA validation metrics should match packed training target masking."""
        import torch.nn.functional as F

        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline.__new__(TokenizerPipeline)
        executor = TokenizerExecutor(model)
        model.loss_fn = None

        logits = torch.zeros(1, 5, 4)  # [B,S,V]
        logits[0, 0, 1] = 3.0  # []
        logits[0, 2, 3] = 3.0  # []
        targets = torch.tensor([[-100, 1, 2, 3, 0]])  # [B,S]
        segment_ids = torch.tensor([[0, 0, 1, 1, -1]])  # [B,S]

        metrics, loss = executor._compute_text_decoder_validation_metrics(
            text_logits=logits,
            text_targets=targets,
            segment_ids=segment_ids,
        )

        expected_targets = torch.tensor([1, -100, 3, -100])  # [B*(S-1)]
        expected_loss_sum = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, 4),  # [B*(S-1),V]
            expected_targets,
            ignore_index=-100,
            reduction="sum",
        )  # []
        expected_loss = expected_loss_sum / 2.0  # []

        assert torch.allclose(loss, expected_loss)
        assert metrics["itg_loss"]["sum"] == pytest.approx(float(expected_loss_sum.item()))
        assert metrics["itg_loss"]["count"] == 2.0
        assert "itg_perplexity" not in metrics
        assert metrics["itg_token_accuracy"] == {"sum": 2.0, "count": 2.0}
        assert metrics["itg_num_valid_tokens"] == {"sum": 2.0, "count": 1.0}

    def test_text_decoder_validation_metrics_chunked_hidden_projection_matches_logits(self) -> None:
        """Chunked validation projection must preserve dense-logit metrics exactly."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        torch.manual_seed(41)
        model = TokenizerPipeline.__new__(TokenizerPipeline)
        executor = TokenizerExecutor(model)
        model.loss_fn = None
        hidden_states = torch.randn(2, 7, 5, dtype=torch.float32)  # [B,S,D]
        output_projection = nn.Linear(5, 11, bias=True)
        logits = output_projection(hidden_states)  # [B,S,V]
        targets = torch.tensor(  # [B,S]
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
        dense_metrics, dense_loss = executor._compute_text_decoder_validation_metrics(
            text_logits=logits,
            text_targets=targets,
            segment_ids=segment_ids,
        )
        projected_chunk_sizes: list[int] = []

        def _record_projection_chunk(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            del module
            projected_chunk_sizes.append(args[0].shape[0])

        projection_hook = output_projection.register_forward_pre_hook(_record_projection_chunk)
        chunked_metrics, chunked_loss = executor._compute_text_decoder_validation_metrics(
            text_logits=None,
            text_targets=targets,
            segment_ids=segment_ids,
            text_hidden_states=hidden_states,
            text_output_projection=output_projection,
            logit_chunk_size=3,
        )
        projection_hook.remove()

        torch.testing.assert_close(chunked_loss, dense_loss)
        assert projected_chunk_sizes
        assert max(projected_chunk_sizes) <= 3
        assert sum(projected_chunk_sizes) == 7
        assert chunked_metrics.keys() == dense_metrics.keys()
        for metric_name in dense_metrics:
            assert chunked_metrics[metric_name]["sum"] == pytest.approx(dense_metrics[metric_name]["sum"])
            assert chunked_metrics[metric_name]["count"] == pytest.approx(dense_metrics[metric_name]["count"])

    def test_image_vqa_validation_uses_configured_chunked_projection(self) -> None:
        """Native VQA validation should request hidden states and bound LM-head rows."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        hidden_states = torch.randn(1, 6, 5, dtype=torch.float32)  # [B,S,D]
        output_projection = nn.Linear(5, 11, bias=True)
        decode_hidden_state_flags: list[bool] = []
        projected_chunk_sizes: list[int] = []

        def _record_projection_chunk(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            del module
            projected_chunk_sizes.append(args[0].shape[0])

        output_projection.register_forward_pre_hook(_record_projection_chunk)

        class _ValidationNetwork:
            use_text_decoder = True
            text_decoder_wrapper = SimpleNamespace(output_projection=output_projection)

            @staticmethod
            def encode(
                x: object,
                normalize: bool,
                compute_image_feat: bool,
            ) -> tuple[None, None, object]:
                del normalize, compute_image_feat
                return None, None, x

            @staticmethod
            def decode_text(
                input_ids: torch.Tensor,
                image_feats: object,
                image_patch_indices: torch.Tensor,
                segment_ids: torch.Tensor | None,
                return_hidden_states: bool,
            ) -> tuple[torch.Tensor, int]:
                del input_ids, image_feats, image_patch_indices, segment_ids
                decode_hidden_state_flags.append(return_hidden_states)
                return hidden_states, 4

        model = TokenizerPipeline.__new__(TokenizerPipeline)
        executor = TokenizerExecutor(model)
        model.config = SimpleNamespace(text_decoder_logit_chunk_size=2)
        model.network = _ValidationNetwork()
        model.loss_fn = None
        step_inputs = SimpleNamespace(
            task_type="image_vqa_p16",
            runtime_task_type="image_vqa_p16",
            feats=torch.zeros(1, 3),  # [N,C]
            x=object(),
        )
        data_batch = {
            "text_inputs": torch.tensor([[0, 1, 2, 3, 4, 0]], dtype=torch.long),  # [B,S]
            "text_targets": torch.tensor([[0, 1, 2, 3, -100, -100]], dtype=torch.long),  # [B,S]
            "image_patch_indices": torch.tensor([1, 2], dtype=torch.long),  # [N]
            "segment_ids": torch.tensor([[0, 0, 0, 0, -1, -1]], dtype=torch.long),  # [B,S]
        }

        output_batch, validation_loss = executor._validation_step_image_vqa(step_inputs, data_batch, iteration=0)

        assert decode_hidden_state_flags == [True]
        assert projected_chunk_sizes
        assert max(projected_chunk_sizes) <= 2
        assert sum(projected_chunk_sizes) == 3
        assert output_batch["metrics"]["num_patches"] == {"sum": 4.0, "count": 1.0}
        assert torch.isfinite(validation_loss).item()

    def test_model_state_dict_excludes_loss(self):
        """Test state_dict excludes loss module."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig()
        model = TokenizerPipeline(config)

        # Add a dummy loss module
        model.loss_fn = nn.Linear(10, 10)

        state_dict = model.state_dict()

        # Should not have loss keys
        loss_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        assert len(loss_keys) == 0, "State dict should exclude loss_fn keys"

    def test_model_forward_basic(self, monkeypatch):
        """Test forward pass with mock network (no decoder)."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        # Mock SparseTensor import
        monkeypatch.setattr(
            "cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline.SparseTensor",
            MockSparseTensor,
            raising=False,
        )
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)

        # Attach mock network with decoder disabled
        model.network = MockNetwork(latent_dim=32, use_decoder=False)

        # Create test batch
        batch_size = 2
        num_patches = 16
        # coords format: [batch, T, H, W, Z] - 5 columns
        coords = torch.zeros(batch_size * num_patches, 5, dtype=torch.int)
        # Set batch indices: first half is batch 0, second half is batch 1
        coords[num_patches:, 0] = 1
        # Set spatial coords (4x4 grid for 16 patches)
        for i in range(num_patches):
            coords[i, 2] = i // 4  # H
            coords[i, 3] = i % 4  # W
            coords[i + num_patches, 2] = i // 4
            coords[i + num_patches, 3] = i % 4
        batch = {
            "feats": torch.randn(batch_size * num_patches, 768),
            "coords": coords,
        }

        output = model.forward(batch)

        # Check output structure
        assert "latent" in output
        assert "image_feat" in output
        assert output["reconstructions"] is None  # use_decoder=False

    def test_model_forward_encoder_output(self, monkeypatch):
        """Test that forward produces valid encoder outputs."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)

        # Attach mock network
        model.network = MockNetwork(latent_dim=32, use_decoder=False)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)

        # coords format: [batch, T, H, W, Z] - 5 columns
        # 32 patches, all in batch 0, arranged as 4x8 grid
        coords = torch.zeros(32, 5, dtype=torch.int)
        for i in range(32):
            coords[i, 2] = i // 8  # H (4 rows)
            coords[i, 3] = i % 8  # W (8 cols)
        batch = {
            "feats": torch.randn(32, 768),
            "coords": coords,
            "task_type": "image_text_p16",
        }

        output = model.forward(batch)

        # Check latent has expected shape (batch*num_patches, latent_dim*2)
        assert output["latent"] is not None
        assert output["latent"].feats.shape[0] == 32
        assert output["latent"].feats.shape[1] == 64  # latent_dim * 2

        # Check image_feat
        assert output["image_feat"] is not None
        assert output["image_feat"].shape[0] == 32
        assert output["image_feat"].shape[1] == 32  # latent_dim

    def test_task_specific_temporal_batch_override_context_restores_original(self) -> None:
        """Task-specific temporal batch overrides should be scoped to one batch."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        model.network = MockNetwork(latent_dim=32, use_decoder=False)
        model.network.random_num_sample_frames_batch_sizes = [8, 12, 16]
        model.network.task_random_num_sample_frames_batch_sizes = {
            "video_rec_480_p16": [92, 128],
            "video_rec_720_p16": [160, 192],
        }

        with model._override_network_temporal_batch_sizes_for_task("video_rec_480_p16"):
            assert model.network.random_num_sample_frames_batch_sizes == [92, 128]

        assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]

        with model._override_network_temporal_batch_sizes_for_task("image_rec_256_p16"):
            assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]

    def test_singleton_task_temporal_override_scopes_eval_encoder_window(self) -> None:
        """A singleton frame override should also control and restore the eval encoder window."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        model.network = MockNetwork(latent_dim=32, use_decoder=False)
        model.network.random_num_sample_frames_batch_sizes = [8, 12, 16]
        model.network.num_sample_frames_batch_size = 16
        model.network.task_random_num_sample_frames_batch_sizes = {"image_vqa": [4]}

        with model._override_network_temporal_batch_sizes_for_task("image_vqa"):
            assert model.network.random_num_sample_frames_batch_sizes == [4]
            assert model.network.num_sample_frames_batch_size == 4

        assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]
        assert model.network.num_sample_frames_batch_size == 16

    def test_task_temporal_batch_sampling_is_rank_invariant_and_rng_scoped(self) -> None:
        """Synchronized temporal choices should ignore rank RNG and restore its state."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32", temporal_batch_size_sampling_seed=17)
        model = TokenizerPipeline(config)
        model.network = MockNetwork(latent_dim=32, use_decoder=False)
        model.network.random_num_sample_frames_batch_sizes = [8, 12, 16]
        model.network.task_random_num_sample_frames_batch_sizes = {
            "video_rec_480_p16": [4, 8, 12, 16, 20, 24, 32],
        }

        rank_draws = []
        expected_next_values = []
        observed_next_values = []
        for rank_seed in (101, 202):
            np.random.seed(rank_seed)
            expected_next_values.append(int(np.random.randint(0, 1_000_000)))

            np.random.seed(rank_seed)
            with model._override_network_temporal_batch_sizes_for_task(
                "video_rec_480_p16",
                iteration=23,
            ):
                choices = model.network.random_num_sample_frames_batch_sizes
                rank_draws.append(tuple(int(np.random.choice(choices)) for _ in range(4)))
            observed_next_values.append(int(np.random.randint(0, 1_000_000)))

        assert rank_draws[0] == rank_draws[1]
        assert observed_next_values == expected_next_values
        assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]

    def test_task_decode_runtime_override_rejects_non_divisible_temporal_settings(self) -> None:
        """Task-specific decode overrides should be raw-frame aligned to the network temporal patch."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        model.network = MockNetwork(latent_dim=32, use_decoder=False)
        model.network.patch_size = (4, 16, 16)
        model.network.task_decode_runtime_settings = {
            "video_rec_480_p16": {
                "decoder_window_frames": 10,
                "decoder_stride_frames": 8,
                "decoder_cache_frames": 0,
            },
        }

        with pytest.raises(ValueError, match="decoder_window_frames must be divisible"):
            model._resolve_task_decode_runtime_settings("video_rec_480_p16")

    def test_model_forward_uses_task_specific_temporal_batch_sizes(self, monkeypatch) -> None:
        """Forward should apply the task-specific train-time temporal batch override."""
        import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class RecordingMockNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=False)
                self.random_num_sample_frames_batch_sizes = [8, 12, 16]
                self.task_random_num_sample_frames_batch_sizes = {
                    "video_rec_480_p16": [92, 128],
                    "video_rec_720_p16": [160, 192],
                }
                self.recorded_random_num_sample_frames_batch_sizes: list[int] | None = None

            def encode(self, x, normalize=True, compute_image_feat=False):
                del normalize
                current = getattr(self, "random_num_sample_frames_batch_sizes", None)
                self.recorded_random_num_sample_frames_batch_sizes = None if current is None else list(current)
                return super().encode(x, normalize=True, compute_image_feat=compute_image_feat)

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        model.network = RecordingMockNetwork()
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", lambda x, patch_size, task_type=None: [x.feats])
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", lambda rec_list, img_list: rec_list)

        coords = torch.zeros(16, 5, dtype=torch.int)
        for index in range(16):
            coords[index, 2] = index // 4
            coords[index, 3] = index % 4
        batch = {
            "feats": torch.randn(16, 768),
            "coords": coords,
            "task_type": "video_rec_720_p16",
        }

        model.forward(batch)

        assert model.network.recorded_random_num_sample_frames_batch_sizes == [160, 192]
        assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]

    def test_training_step_uses_task_specific_temporal_batch_sizes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Training should swap in the task-specific temporal batch sizes before encode."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class RecordingMockNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=False)
                self.random_num_sample_frames_batch_sizes = [8, 12, 16]
                self.task_random_num_sample_frames_batch_sizes = {
                    "video_rec_480_p16": [92, 128],
                    "video_rec_720_p16": [160, 192],
                }
                self.recorded_random_num_sample_frames_batch_sizes: list[int] | None = None

            def encode(self, x, normalize=True, compute_image_feat=False):
                del normalize
                current = getattr(self, "random_num_sample_frames_batch_sizes", None)
                self.recorded_random_num_sample_frames_batch_sizes = None if current is None else list(current)
                return super().encode(x, normalize=True, compute_image_feat=compute_image_feat)

        class DummyLoss(nn.Module):
            def forward(self, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                return torch.tensor(0.0), {}

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = RecordingMockNetwork()
        model.loss_fn = DummyLoss()
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)

        coords = torch.zeros(16, 5, dtype=torch.int)
        for index in range(16):
            coords[index, 2] = index // 4
            coords[index, 3] = index % 4
        batch = {
            "feats": torch.randn(16, 768),
            "coords": coords,
            "task_type": "video_rec_720_p16",
        }

        _, loss = executor.training_step(batch, iteration=0)

        assert loss.item() == 0.0
        assert model.network.recorded_random_num_sample_frames_batch_sizes == [160, 192]
        assert model.network.random_num_sample_frames_batch_sizes == [8, 12, 16]

    def test_training_step_native_video_lpips_skips_unused_resize(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Native video LPIPS should pass bucket tensors through without resize/crop allocations."""
        import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
        from cosmos_framework.model.tokenizer.visual.uniae.models import (
            sparse_autoencoder as sparse_autoencoder_module,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class CapturingLoss(nn.Module):
            perceptual_spatial_mode: str = "native_bucket"

            def __init__(self) -> None:
                super().__init__()
                self.received_native_target: bool = False
                self.received_native_reconstruction: bool = False

            def forward(
                self,
                *,
                img_list: list[torch.Tensor] | None,
                rec_list: list[torch.Tensor] | None,
                img_resize: list[torch.Tensor] | None,
                rec_resize: list[torch.Tensor] | None,
                **kwargs: object,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                assert img_list is not None
                assert rec_list is not None
                self.received_native_target = img_resize is img_list
                self.received_native_reconstruction = rec_resize is rec_list
                return rec_list[0].sum() * 0.0, {}  # []

        def _mock_sparse_to_img_list(
            x: MockSparseTensor,
            patch_size: tuple[int, int, int],
            task_type: str | None = None,
        ) -> list[torch.Tensor]:
            del patch_size, task_type
            return [x.feats.unsqueeze(0)]  # list[[T,N,C]]

        def _mock_crop_tensors_to_match(
            rec_list: list[torch.Tensor],
            img_list: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            assert len(rec_list) == len(img_list)
            return rec_list

        def _reject_resize_and_crop(
            img_list: list[torch.Tensor],
            crop: str = "random",
            crop_pos: list[tuple[int, int]] | None = None,
            **kwargs: object,
        ) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
            del img_list, crop, crop_pos, kwargs
            raise AssertionError("Native video LPIPS must not call resize_and_crop when VideoMAE is disabled.")

        model = TokenizerPipeline(ModelConfig(precision="float32"))
        executor = TokenizerExecutor(model)
        model.network = MockNetwork(latent_dim=32, use_decoder=True)
        loss_fn = CapturingLoss()
        model.loss_fn = loss_fn
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _reject_resize_and_crop)

        coords = torch.zeros(16, 5, dtype=torch.int)  # [N,D]
        for index in range(16):
            coords[index, 2] = index // 4  # []
            coords[index, 3] = index % 4  # []
        batch = {
            "feats": torch.randn(16, 768),  # [N,C]
            "coords": coords,
            "task_type": "video_rec_720_p16",
        }

        _, loss = executor.training_step(batch, iteration=0)

        torch.testing.assert_close(loss, torch.tensor(0.0))
        assert loss_fn.received_native_target
        assert loss_fn.received_native_reconstruction

    def test_training_step_uses_resolved_task_for_runtime_and_logical_task_for_logs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Training should use bucket task runtime overrides while logging the logical task."""
        import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
        from cosmos_framework.model.tokenizer.visual.uniae.models import (
            sparse_autoencoder as sparse_autoencoder_module,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class RecordingMockNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=True)
                self.random_num_sample_frames_batch_sizes = [68, 92, 128, 160]
                self.task_random_num_sample_frames_batch_sizes = {
                    "video_rec_480_stream400_p16": [160],
                }
                self.task_decode_runtime_settings = {
                    "video_rec_480_stream400_p16": {
                        "decoder_window_frames": 160,
                        "decoder_stride_frames": 128,
                        "decoder_cache_frames": 0,
                    },
                }
                self.recorded_random_num_sample_frames_batch_sizes: list[int] | None = None
                self.recorded_decode_training: bool | None = None
                self.recorded_decode_runtime_settings: dict[str, int] | None = None

            def encode(self, x, normalize=True, compute_image_feat=False):
                del normalize
                current = getattr(self, "random_num_sample_frames_batch_sizes", None)
                self.recorded_random_num_sample_frames_batch_sizes = None if current is None else list(current)
                return super().encode(x, normalize=True, compute_image_feat=compute_image_feat)

            def decode(self, latent, training=True, discrete_decoder=False, return_batched_tensor=False):
                self.recorded_decode_training = bool(training)
                self.recorded_decode_runtime_settings = {
                    "decoder_window_frames": int(self.inference_num_sample_frames_batch_size),
                    "decoder_stride_frames": int(self.inference_num_sample_frames_stride),
                    "decoder_cache_frames": int(self.inference_kv_cache_size),
                }
                return super().decode(
                    latent,
                    training=training,
                    discrete_decoder=discrete_decoder,
                    return_batched_tensor=return_batched_tensor,
                )

        class DummyLoss(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.task_type: str | None = None

            def forward(self, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                self.task_type = str(kwargs["task_type"])
                return torch.tensor(0.0), {f"train-{self.task_type}/total_loss": torch.tensor(0.0)}

        def _mock_sparse_to_img_list(x, patch_size, task_type=None):
            del patch_size, task_type
            return [x.feats.unsqueeze(0)]

        def _mock_crop_tensors_to_match(rec_list, img_list):
            del img_list
            return rec_list

        def _mock_resize_and_crop(img_list, crop="random", crop_pos=None):
            del crop_pos
            if crop == "random":
                return img_list, [(0, 0)] * len(img_list)
            return img_list

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = RecordingMockNetwork()
        loss_fn = DummyLoss()
        model.loss_fn = loss_fn
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(16, 5, dtype=torch.int)
        for index in range(16):
            coords[index, 2] = index // 4
            coords[index, 3] = index % 4
        batch = {
            "feats": torch.randn(16, 768),
            "coords": coords,
            "task_type": "video_rec_p16",
            "resolved_task_type": "video_rec_480_stream400_p16",
        }

        output_batch, loss = executor.training_step(batch, iteration=0)

        assert loss.item() == 0.0
        assert loss_fn.task_type == "video_rec_p16"
        assert output_batch["task_type"] == "video_rec_p16"
        assert "train-video_rec_p16/total_loss" in output_batch["loss_dict"]
        assert "train-video_rec_480_stream400_p16/total_loss" not in output_batch["loss_dict"]
        assert model.network.recorded_random_num_sample_frames_batch_sizes == [160]
        assert model.network.recorded_decode_training is False
        assert model.network.recorded_decode_runtime_settings == {
            "decoder_window_frames": 160,
            "decoder_stride_frames": 128,
            "decoder_cache_frames": 0,
        }
        assert model.network.random_num_sample_frames_batch_sizes == [68, 92, 128, 160]
        assert model.network.inference_num_sample_frames_batch_size == 16
        assert model.network.inference_num_sample_frames_stride == 16
        assert model.network.inference_kv_cache_size == 0

    def test_training_step_overlap_decode_override_backpropagates_decoder_gradients(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Overlap-aware training should still backpropagate through decode(training=False)."""
        import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
        from cosmos_framework.model.tokenizer.visual.uniae.models import (
            sparse_autoencoder as sparse_autoencoder_module,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class RecordingMockNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=True)
                self.random_num_sample_frames_batch_sizes = [68, 92, 128, 160]
                self.task_random_num_sample_frames_batch_sizes = {
                    "video_rec_480_stream400_p16": [160],
                }
                self.task_decode_runtime_settings = {
                    "video_rec_480_stream400_p16": {
                        "decoder_window_frames": 160,
                        "decoder_stride_frames": 128,
                        "decoder_cache_frames": 0,
                    },
                }
                self.recorded_decode_training: bool | None = None

            def decode(self, latent, training=True, discrete_decoder=False, return_batched_tensor=False):
                self.recorded_decode_training = bool(training)
                return super().decode(
                    latent,
                    training=training,
                    discrete_decoder=discrete_decoder,
                    return_batched_tensor=return_batched_tensor,
                )

        class DifferentiableReconstructionLoss(nn.Module):
            def forward(self, rec_list=None, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                assert rec_list is not None
                loss = rec_list[0].square().sum()  # []
                return loss, {}

        def _mock_sparse_to_img_list(x, patch_size, task_type=None):
            del patch_size, task_type
            return [x.feats.unsqueeze(0)]  # [1,N,C]

        def _mock_crop_tensors_to_match(rec_list, img_list):
            del img_list
            return rec_list

        def _mock_resize_and_crop(img_list, crop="random", crop_pos=None):
            del crop_pos
            if crop == "random":
                return img_list, [(0, 0)] * len(img_list)
            return img_list

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = RecordingMockNetwork()
        model.loss_fn = DifferentiableReconstructionLoss()
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(16, 5, dtype=torch.int)  # [N,5]
        for index in range(16):
            coords[index, 2] = index // 4
            coords[index, 3] = index % 4
        batch = {
            "feats": torch.randn(16, 768),  # [N,C]
            "coords": coords,
            "task_type": "video_rec_480_stream400_p16",
        }

        model.zero_grad(set_to_none=True)
        _, loss = executor.training_step(batch, iteration=0)
        loss.backward()

        assert model.network.recorded_decode_training is False
        assert model.network.decoder_layer.weight.grad is not None
        assert torch.count_nonzero(model.network.decoder_layer.weight.grad).item() > 0

    def test_training_step_dual_latent_unfreeze_duplicates_targets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dual-latent unfreeze training should compare 2B reconstructions against 2B targets."""
        try:
            import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
            import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
            import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
            from cosmos_framework.model.tokenizer.visual.uniae.models import (
                sparse_autoencoder as sparse_autoencoder_module,
            )
            from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
            from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
            from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"Optional tokenizer model dependency unavailable: {exc}")

        def _mock_sparse_cat(inputs: list[MockSparseTensor], dim: int = 0) -> MockSparseTensor:
            assert dim == 0
            start = 0
            coords_parts = []
            feats_parts = []
            for sparse_tensor in inputs:
                coords = sparse_tensor.coords.clone()  # [N,5]
                coords[:, 0] += start
                coords_parts.append(coords)
                feats_parts.append(sparse_tensor.feats)
                start += sparse_tensor.shape[0]
            return MockSparseTensor(torch.cat(feats_parts, dim=0), torch.cat(coords_parts, dim=0))

        def _mock_sparse_to_img_list(x, patch_size, task_type=None):
            del patch_size, task_type
            return [x[batch_idx].feats.unsqueeze(0) for batch_idx in range(x.shape[0])]

        def _mock_crop_tensors_to_match(rec_list, img_list):
            assert len(rec_list) == len(img_list)
            return rec_list

        def _mock_resize_and_crop(img_list, crop="random", crop_pos=None):
            del crop_pos
            if crop == "random":
                return img_list, [(0, 0)] * len(img_list)
            return img_list

        class IdentityQuantizer(nn.Module):
            def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                indices = torch.zeros(feats.shape[0], dtype=torch.long, device=feats.device)  # [N]
                commit_loss = feats.sum() * 0.0  # []
                return feats, indices, commit_loss

        class DualLatentNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=True, use_quantizer=True)
                self.use_dual_latent = True
                self.quantizer = IdentityQuantizer()

        class LengthCheckingLoss(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.img_len: int | None = None
                self.rec_len: int | None = None

            def forward(self, img_list=None, rec_list=None, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                assert img_list is not None
                assert rec_list is not None
                self.img_len = len(img_list)
                self.rec_len = len(rec_list)
                return rec_list[0].sum() * 0.0, {}

        config = ModelConfig(
            precision="float32",
            freeze_continuous_path=True,
            unfreeze_continuous_decoder=True,
        )
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = DualLatentNetwork()
        loss_fn = LengthCheckingLoss()
        model.loss_fn = loss_fn
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "sparse_cat", _mock_sparse_cat)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(4, 5, dtype=torch.int)  # [N,5]
        coords[2:, 0] = 1
        batch = {
            "feats": torch.randn(4, 768),  # [N,C]
            "coords": coords,
            "task_type": "image_rec_p16",
        }

        _, loss = executor.training_step(batch, iteration=0)

        assert torch.isfinite(loss)
        assert loss_fn.img_len == 4
        assert loss_fn.rec_len == 4

    @pytest.mark.parametrize("compute_code_usage", [True, False])
    def test_training_step_lfq_quantizer_uses_generic_quantizer_contract(
        self,
        monkeypatch: pytest.MonkeyPatch,
        compute_code_usage: bool,
    ) -> None:
        """LFQ should use the generic contract without unwanted code-usage work."""
        try:
            import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
            import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
            import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
            from cosmos_framework.model.tokenizer.visual.uniae.models import (
                sparse_autoencoder as sparse_autoencoder_module,
            )
            from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ
            from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
            from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
            from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"Optional tokenizer model dependency unavailable: {exc}")

        def _mock_sparse_to_img_list(
            x: MockSparseTensor,
            patch_size: tuple[int, int, int],
            task_type: str | None = None,
        ) -> list[torch.Tensor]:
            del patch_size, task_type
            return [x[batch_idx].feats.unsqueeze(0) for batch_idx in range(x.shape[0])]

        def _mock_crop_tensors_to_match(
            rec_list: list[torch.Tensor],
            img_list: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            assert len(rec_list) == len(img_list)
            return rec_list

        def _mock_resize_and_crop(
            img_list: list[torch.Tensor],
            crop: str = "random",
            crop_pos: list[tuple[int, int]] | None = None,
        ) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
            del crop, crop_pos
            return img_list, [(0, 0)] * len(img_list)

        class LFQNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=8, use_decoder=True, use_quantizer=True)
                self.quantizer_feature_dim = 8
                self.quantizer = LFQ(dim=8, codebook_size=16)

        class CapturingLoss(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.commit_loss: torch.Tensor | None = None
                self.quant_indices: torch.Tensor | None = None

            def forward(
                self,
                rec_list: list[torch.Tensor] | None = None,
                commit_loss: torch.Tensor | None = None,
                quant_indices: torch.Tensor | None = None,
                **kwargs: object,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                del kwargs
                assert rec_list is not None
                self.commit_loss = commit_loss
                self.quant_indices = quant_indices
                base_loss = rec_list[0].sum() * 0.0  # []
                if commit_loss is not None:
                    base_loss = base_loss + commit_loss * 0.0  # []
                return base_loss, {}

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = LFQNetwork()
        model.metric = SimpleNamespace(compute_code_usage=compute_code_usage)
        loss_fn = CapturingLoss()
        model.loss_fn = loss_fn
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(4, 5, dtype=torch.int)  # [N,5]
        coords[2:, 0] = 1
        batch = {
            "feats": torch.randn(4, 768),  # [N,C]
            "coords": coords,
            "task_type": "image_rec_p16",
        }

        _, loss = executor.training_step(batch, iteration=0)

        assert torch.isfinite(loss)
        assert loss_fn.commit_loss is not None
        assert loss_fn.commit_loss.dim() == 0
        if compute_code_usage:
            assert loss_fn.quant_indices is not None
            assert loss_fn.quant_indices.shape == (4,)
            assert loss_fn.quant_indices.dtype in (torch.int32, torch.int64, torch.long)
        else:
            assert loss_fn.quant_indices is None

    def test_validation_step_dual_latent_duplicates_targets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dual-latent validation should feed 2B targets into VAE and discrete metrics."""
        try:
            import cosmos_framework.data.tokenizer.visual.model_batch as model_batch_module
            import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
            import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as utils_module
            from cosmos_framework.model.tokenizer.visual.uniae.models import (
                sparse_autoencoder as sparse_autoencoder_module,
            )
            from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
            from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
            from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"Optional tokenizer model dependency unavailable: {exc}")

        def _mock_sparse_cat(inputs: list[MockSparseTensor], dim: int = 0) -> MockSparseTensor:
            assert dim == 0
            start = 0
            coords_parts = []
            feats_parts = []
            for sparse_tensor in inputs:
                coords = sparse_tensor.coords.clone()  # [N,5]
                coords[:, 0] += start
                coords_parts.append(coords)
                feats_parts.append(sparse_tensor.feats)
                start += sparse_tensor.shape[0]
            return MockSparseTensor(torch.cat(feats_parts, dim=0), torch.cat(coords_parts, dim=0))

        def _mock_sparse_to_img_list(x, patch_size, task_type=None):
            del patch_size, task_type
            return [x[batch_idx].feats.unsqueeze(0) for batch_idx in range(x.shape[0])]

        def _mock_crop_tensors_to_match(rec_list, img_list):
            assert len(rec_list) == len(img_list)
            return rec_list

        def _mock_resize_and_crop(
            img_list: list[torch.Tensor],
            target_length: int | tuple[int, int] = 256,
            crop: str = "center",
            crop_pos: tuple[tuple[int, int], ...] = ((0, 0),),
        ) -> list[torch.Tensor]:  # img_list/returns: list of [1,N,C]
            del target_length, crop, crop_pos
            return img_list

        class IdentityQuantizer(nn.Module):
            def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                indices = torch.zeros(feats.shape[0], dtype=torch.long, device=feats.device)  # [N]
                commit_loss = feats.sum() * 0.0  # []
                return feats, indices, commit_loss

        class DualLatentNetwork(MockNetwork):
            def __init__(self) -> None:
                super().__init__(latent_dim=32, use_decoder=True, use_quantizer=True)
                self.use_dual_latent = True
                self.quantizer = IdentityQuantizer()

        class FakeMetric:
            def __call__(self, inputs: dict, outputs: dict, iteration: int) -> dict[str, torch.Tensor]:
                del inputs, outputs, iteration
                return {"psnr": torch.tensor(30.0)}

        config = ModelConfig(precision="float32", eval_fid=False, eval_imagenet_zeroshot=False)
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = DualLatentNetwork()
        model.metric = FakeMetric()
        monkeypatch.setattr(sparse_autoencoder_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "SparseTensor", MockSparseTensor)
        monkeypatch.setattr(sparse_tensor_module, "sparse_cat", _mock_sparse_cat)
        monkeypatch.setattr(utils_module, "sparse_to_img_list", _mock_sparse_to_img_list)
        monkeypatch.setattr(model_batch_module, "crop_tensors_to_match", _mock_crop_tensors_to_match)
        monkeypatch.setattr(model_batch_module, "resize_and_crop", _mock_resize_and_crop)

        coords = torch.zeros(4, 5, dtype=torch.int)  # [N,5]
        coords[2:, 0] = 1
        batch = {
            "feats": torch.randn(4, 768),  # [N,C]
            "coords": coords,
            "task_type": "image_rec_p16",
        }

        output_batch, loss = executor.validation_step(batch, iteration=0)

        assert torch.isfinite(loss)
        assert "psnr" in output_batch["metrics"]
        assert "psnr_discrete" in output_batch["metrics"]

    def test_init_optimizer_scheduler(self):
        """Test optimizer and scheduler initialization."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)

        # Attach mock network (needs parameters)
        model.network = MockNetwork(latent_dim=32)

        # Create optimizer/scheduler configs
        optimizer_config = {
            "type": "AdamW",
            "lr": 1e-4,
            "encoder_lr_multiplier": 0.1,
            "weight_decay": 0.1,
            "betas": (0.9, 0.95),
        }
        scheduler_config = {
            "warmup_steps": 100,
            "total_steps": 1000,
            "end_lr": 1e-6,
        }

        optimizer, scheduler = executor.init_optimizer_scheduler(optimizer_config, scheduler_config)

        # Check optimizer (can be FusedAdam or AdamW depending on CUDA availability)
        from cosmos_framework.trainer.optimization.tokenizer.fused_adam import FusedAdam

        assert isinstance(optimizer, (torch.optim.AdamW, FusedAdam))
        assert len(optimizer.param_groups) >= 1

        # Check scheduler
        from cosmos_framework.trainer.optimization.tokenizer.uniae import CosineWithEndLR

        assert isinstance(scheduler, CosineWithEndLR)
        assert scheduler.warmup_steps == 100
        assert scheduler.total_steps == 1000
        assert scheduler.end_lr == 1e-6

    def test_init_optimizer_scheduler_normalizes_omegaconf_betas_for_async_dcp(self) -> None:
        """Optimizer state should contain only containers supported by async DCP staging."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = MockNetwork(latent_dim=32)

        optimizer_config = OmegaConf.create(
            {
                "type": "AdamW",
                "lr": 1e-4,
                "encoder_lr_multiplier": 0.1,
                "weight_decay": 0.1,
                "betas": [0.9, 0.95],
            }
        )
        scheduler_config = {
            "warmup_steps": 100,
            "total_steps": 1000,
            "end_lr": 1e-6,
        }

        optimizer, _ = executor.init_optimizer_scheduler(optimizer_config, scheduler_config)

        assert optimizer.param_groups[0]["betas"] == (0.9, 0.95)
        assert isinstance(optimizer.param_groups[0]["betas"], tuple)

        state_dict = {"optim": (optimizer.state_dict(), "checkpoints/iter_000001000/optim")}
        cpu_state_dict = _create_cpu_state_dict(state_dict, pin_memory=False, share_memory=False)
        _copy_state_dict(state_dict, cpu_state_dict, non_blocking=False)

    def test_init_optimizer_scheduler_supports_muon_with_existing_groups(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Muon should preserve tokenizer groups and receive its explicit knobs."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual import executor as tokenizer_model
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class FakeMuon(torch.optim.Optimizer):
            def __init__(
                self,
                params: Iterable[torch.Tensor | dict[str, object]],
                **kwargs: object,
            ) -> None:
                self.received_kwargs = kwargs
                self.categorized_model: nn.Module | None = None
                super().__init__(params, {"lr": kwargs["lr"]})

            def categorize_params(self, target_model: nn.Module) -> None:
                self.categorized_model = target_model

        monkeypatch.setattr(tokenizer_model, "MuonWithAuxAdamW", FakeMuon)
        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = MockNetwork(latent_dim=32)

        optimizer, scheduler = executor.init_optimizer_scheduler(
            {
                "type": "MuonWithAuxAdamW",
                "lr": 1.0e-4,
                "encoder_lr_multiplier": 0.1,
                "weight_decay": 0.01,
                "betas": (0.9, 0.95),
                "eps": 1.0e-5,
                "muon_momentum": 0.95,
                "muon_lr_scale": 0.2,
                "ns_steps": 5,
                "nesterov": True,
                "capturable": False,
            },
            {
                "warmup_steps": 100,
                "total_steps": 1_000,
                "end_lr": 1.0e-6,
            },
        )

        assert isinstance(optimizer, FakeMuon)
        assert optimizer.categorized_model is model
        assert optimizer.received_kwargs == {
            "lr": 1.0e-4,
            "muon_momentum": 0.95,
            "muon_lr_scale": 0.2,
            "ns_steps": 5,
            "nesterov": True,
            "weight_decay": 0.01,
            "adam_betas": (0.9, 0.95),
            "eps": 1.0e-5,
            "use_distributed": True,
            "capturable": False,
            "orthogonalize_skip_patterns": (),
        }
        assert {group["name"] for group in optimizer.param_groups} == {
            "encoder_no_decay",
            "encoder_decay",
            "decoder_no_decay",
            "decoder_decay",
        }
        assert scheduler.optimizer is optimizer

    def test_init_optimizer_scheduler_supports_dion2_with_existing_groups(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dion2 should preserve tokenizer groups and default to its supported capturable update."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual import executor as tokenizer_model
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class FakeDion2(torch.optim.Optimizer):
            def __init__(
                self,
                params: Iterable[torch.Tensor | dict[str, object]],
                **kwargs: object,
            ) -> None:
                self.received_kwargs = kwargs
                self.categorized_model: nn.Module | None = None
                super().__init__(params, {"lr": kwargs["lr"]})

            def categorize_params(self, target_model: nn.Module) -> None:
                self.categorized_model = target_model

        monkeypatch.setattr(tokenizer_model, "Dion2WithAuxAdamW", FakeDion2)
        config = ModelConfig(precision="float32")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = MockNetwork(latent_dim=32)

        optimizer, scheduler = executor.init_optimizer_scheduler(
            {
                "type": "Dion2WithAuxAdamW",
                "lr": 1.0e-4,
                "encoder_lr_multiplier": 0.1,
                "weight_decay": 0.01,
                "betas": (0.9, 0.95),
                "eps": 1.0e-5,
                "muon_momentum": 0.95,
                "muon_lr_scale": 0.2,
                "ns_steps": 5,
                "nesterov": True,
                "fraction": 1.0,
                "ef_decay": 0.95,
                "max_dion2_megabatch_width": 7,
                "dion2_profile_phases": False,
            },
            {
                "warmup_steps": 100,
                "total_steps": 1_000,
                "end_lr": 1.0e-6,
            },
        )

        assert isinstance(optimizer, FakeDion2)
        assert optimizer.categorized_model is model
        assert optimizer.received_kwargs == {
            "lr": 1.0e-4,
            "muon_momentum": 0.95,
            "muon_lr_scale": 0.2,
            "ns_steps": 5,
            "nesterov": True,
            "fraction": 1.0,
            "ef_decay": 0.95,
            "weight_decay": 0.01,
            "adam_betas": (0.9, 0.95),
            "eps": 1.0e-5,
            "use_distributed": True,
            "capturable": True,
            "orthogonalize_skip_patterns": (),
            "max_dion2_megabatch_width": 7,
            "dion2_profile_phases": False,
        }
        assert {group["name"] for group in optimizer.param_groups} == {
            "encoder_no_decay",
            "encoder_decay",
            "decoder_no_decay",
            "decoder_decay",
        }
        assert scheduler.optimizer is optimizer

    def test_init_optimizer_scheduler_supports_shape_batched_muon(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Shape-batched Muon should receive its explicit batch bound."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual import executor as tokenizer_model
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class FakeBatchedMuon(torch.optim.Optimizer):
            def __init__(
                self,
                params: Iterable[torch.Tensor | dict[str, object]],
                **kwargs: object,
            ) -> None:
                self.received_kwargs = kwargs
                self.categorized_model: nn.Module | None = None
                super().__init__(params, {"lr": kwargs["lr"]})

            def categorize_params(self, target_model: nn.Module) -> None:
                self.categorized_model = target_model

        monkeypatch.setattr(tokenizer_model, "BatchedMuonWithAuxAdamW", FakeBatchedMuon)
        model = TokenizerPipeline(ModelConfig(precision="float32"))
        executor = TokenizerExecutor(model)
        model.network = MockNetwork(latent_dim=32)

        optimizer, scheduler = executor.init_optimizer_scheduler(
            {
                "type": "BatchedMuonWithAuxAdamW",
                "lr": 1.0e-4,
                "weight_decay": 0.01,
                "max_dense_muon_ns_matrices": 6,
            },
            {"warmup_steps": 100, "total_steps": 1_000, "end_lr": 1.0e-6},
        )

        assert isinstance(optimizer, FakeBatchedMuon)
        assert optimizer.categorized_model is model
        assert optimizer.received_kwargs["max_dense_muon_ns_matrices"] == 6
        assert scheduler.optimizer is optimizer

    def test_on_train_start_keeps_parameters_fp32_for_reduced_precision(self):
        """Reduced precision must come from autocast, not from casting the parameters."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="bfloat16")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = MockNetwork()

        executor.on_train_start()

        # The parameters are the FP32 master copy the optimizer steps; only compute is bf16.
        for param in model.network.parameters():
            assert param.dtype == torch.float32
        assert model._get_compute_dtype() == torch.bfloat16
        with model._compute_autocast():
            # Autocast disables itself when there is no CUDA device to enable it on, so the
            # enabled state is only meaningful on a GPU runner.
            if torch.cuda.is_available():
                assert torch.is_autocast_enabled("cuda")
                assert torch.get_autocast_dtype("cuda") == torch.bfloat16

    def test_compute_autocast_disabled_for_fp32_precision(self):
        """A float32 recipe should train without an autocast context at all."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        model = TokenizerPipeline(ModelConfig(precision="float32"))
        model.network = MockNetwork()

        assert model._get_compute_dtype() == torch.float32
        with model._compute_autocast():
            assert not torch.is_autocast_enabled("cuda")

    def test_on_train_start_bounds_gloo_normalizer_group_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A missing normalizer participant must not leave training blocked indefinitely."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import (
            DISTRIBUTED_NORMALIZER_PROCESS_GROUP_TIMEOUT_SECONDS,
            EMAConfig,
            ModelConfig,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class MockLoss(nn.Module):
            prefetch_distributed_normalizers_with_gloo = True

            def __init__(self) -> None:
                super().__init__()
                self.process_group: object | None = None

            def set_distributed_normalizer_process_group(self, process_group: object) -> None:
                self.process_group = process_group

        process_group = object()
        new_group_kwargs: dict[str, object] = {}

        def _new_group(*, backend: str, timeout: object) -> object:
            new_group_kwargs.update(backend=backend, timeout=timeout)
            return process_group

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "new_group", _new_group)
        model = TokenizerPipeline(
            ModelConfig(
                precision="float32",
                ema=EMAConfig(enabled=False),
                distributed_normalizer_process_group_timeout_seconds=777,
            )
        )
        executor = TokenizerExecutor(model)
        model.network = MockNetwork()
        model.loss_fn = MockLoss()

        executor.on_train_start()

        assert new_group_kwargs["backend"] == "gloo"
        assert DISTRIBUTED_NORMALIZER_PROCESS_GROUP_TIMEOUT_SECONDS == 360
        assert new_group_kwargs["timeout"].total_seconds() == 777
        assert model.loss_fn.process_group is process_group

    @pytest.mark.parametrize("timeout_seconds", [0, -1, True, 1.5])
    def test_on_train_start_rejects_invalid_gloo_normalizer_timeout(
        self,
        timeout_seconds: object,
    ) -> None:
        """The auxiliary process group requires a finite positive integer timeout."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import EMAConfig, ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class MockLoss(nn.Module):
            prefetch_distributed_normalizers_with_gloo = True

        model = TokenizerPipeline(
            ModelConfig(
                precision="float32",
                ema=EMAConfig(enabled=False),
                distributed_normalizer_process_group_timeout_seconds=timeout_seconds,  # type: ignore[arg-type]
            )
        )
        executor = TokenizerExecutor(model)
        model.network = MockNetwork()
        model.loss_fn = MockLoss()

        with pytest.raises(ValueError, match="distributed_normalizer_process_group_timeout_seconds"):
            executor.on_train_start()

    def test_on_train_start_preserves_fp32_ema_checkpoint_precision(self) -> None:
        """EMA must be FP32 before resume loading to avoid a BF16 checkpoint copy."""
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="bfloat16")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = nn.Linear(2, 2, bias=False)
        executor.on_train_start()

        ema_key = f"ema.{get_buffer_name('network.weight')}"
        assert model.ema is not None
        ema_buffer = model.ema._buffers[get_buffer_name("network.weight")]  # [2,2]
        assert ema_buffer.dtype == torch.float32

        checkpoint_ema = torch.tensor(
            [[1.0001, -1.0001], [0.3333, -0.3333]],
            dtype=torch.float32,
        )  # [2,2]
        checkpoint_ema_bfloat16 = checkpoint_ema.to(torch.bfloat16).to(torch.float32)  # [2,2]
        assert not torch.equal(checkpoint_ema, checkpoint_ema_bfloat16)
        checkpoint_state = model.state_dict()
        checkpoint_state[ema_key] = checkpoint_ema

        model.load_state_dict(checkpoint_state, strict=True)

        torch.testing.assert_close(ema_buffer, checkpoint_ema, rtol=0.0, atol=0.0)

    def test_ema_scope_caches_only_explicitly_tracked_parameters(self) -> None:
        """Decoder-only validation must not clone the frozen model or adversary."""
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import EMAConfig, ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _PhaseNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder: nn.Linear = nn.Linear(2, 2, bias=False)
                self.decoder: nn.Linear = nn.Linear(2, 2, bias=False)

        model = TokenizerPipeline(ModelConfig(precision="float32", ema=EMAConfig(enabled=True)))
        executor = TokenizerExecutor(model)
        model.network = _PhaseNetwork()
        model.network.encoder.requires_grad_(False)
        executor.on_train_start()
        assert model.ema is not None
        assert model.ema.tracked_parameter_names == {"network.decoder.weight"}

        regular_decoder = model.network.decoder.weight.detach().clone()  # [2,2]
        regular_encoder = model.network.encoder.weight.detach().clone()  # [2,2]
        ema_decoder = regular_decoder + 2.0  # [2,2]
        model.ema._buffers[get_buffer_name("network.decoder.weight")].copy_(ema_decoder)  # [2,2]

        with model.ema_scope(context="test"):
            assert len(model.ema.collected_params) == 1
            torch.testing.assert_close(model.network.decoder.weight, ema_decoder)
            torch.testing.assert_close(model.network.encoder.weight, regular_encoder)

        torch.testing.assert_close(model.network.decoder.weight, regular_decoder)
        torch.testing.assert_close(model.network.encoder.weight, regular_encoder)

    def test_ema_scope_tracks_decoder_after_torch_compile(self) -> None:
        """Tokenizer EMA membership must survive wrapper-added parameter names."""
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import EMAConfig, ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _PhaseNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder: nn.Linear = nn.Linear(2, 2, bias=False)
                self.decoder: nn.Linear = nn.Linear(2, 2, bias=False)

        model = TokenizerPipeline(ModelConfig(precision="float32", ema=EMAConfig(enabled=True)))
        executor = TokenizerExecutor(model)
        model.network = _PhaseNetwork()
        model.network.encoder.requires_grad_(False)
        executor.on_train_start()
        assert model.ema is not None

        regular_decoder = model.network.decoder.weight.detach().clone()  # [2,2]
        ema_decoder = regular_decoder + 2.0  # [2,2]
        model.ema._buffers[get_buffer_name("network.decoder.weight")].copy_(ema_decoder)  # [2,2]
        model.network.decoder = torch.compile(model.network.decoder)

        with model.ema_scope(context="compiled-test"):
            assert len(model.ema.collected_params) == 1
            torch.testing.assert_close(model.network.decoder.weight, ema_decoder)

        torch.testing.assert_close(model.network.decoder.weight, regular_decoder)

    def test_ema_scope_membership_failure_is_transactional(self) -> None:
        """A failed EMA swap must leave all tokenizer weights and cache state unchanged."""
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import EMAConfig, ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _PhaseNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder: nn.Linear = nn.Linear(2, 2, bias=False)
                self.decoder: nn.Linear = nn.Linear(2, 2, bias=True)

        model = TokenizerPipeline(ModelConfig(precision="float32", ema=EMAConfig(enabled=True)))
        executor = TokenizerExecutor(model)
        model.network = _PhaseNetwork()
        model.network.encoder.requires_grad_(False)
        executor.on_train_start()
        assert model.ema is not None

        replacement_bias = nn.Parameter(model.network.decoder.bias.detach().clone() + 3.0)  # [2]
        model.ema._buffers[get_buffer_name("network.decoder.weight")].add_(10.0)  # [2,2]
        model.network.decoder.bias = replacement_bias
        regular_parameters = {
            name: parameter.detach().clone() for name, parameter in model.named_parameters()
        }  # parameter-shaped tensors

        with pytest.raises(RuntimeError, match="found 1 of 2"):
            with model.ema_scope(context="membership-failure"):
                pytest.fail("EMA scope yielded after its membership changed")

        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, regular_parameters[name])
        assert model.ema.is_cached is False
        assert model.ema.collected_params == []

    def test_decoder_only_finetune_freezes_encoder_and_loss_parameters(self) -> None:
        """The after-stage optimizer must see continuous-decoder parameters only."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import EMAConfig, ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _PhaseNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder: nn.Linear = nn.Linear(2, 2)
                self.decoder: nn.Linear = nn.Linear(2, 2)
                self.discrete_decoder: nn.Linear = nn.Linear(2, 2)

        class _LossWithDeviceSentinel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy_param: nn.Parameter = nn.Parameter(torch.ones(1))  # [1]

        model = TokenizerPipeline(
            ModelConfig(
                precision="float32",
                decoder_only_finetune=True,
                ema=EMAConfig(enabled=True),
            )
        )
        executor = TokenizerExecutor(model)
        model.network = _PhaseNetwork()
        model.loss_fn = _LossWithDeviceSentinel()

        executor.on_train_start()

        assert model.ema is not None
        assert model.ema.tracked_parameter_names == {
            "network.decoder.weight",
            "network.decoder.bias",
        }
        assert all(parameter.requires_grad for parameter in model.network.decoder.parameters())
        assert not any(parameter.requires_grad for parameter in model.network.encoder.parameters())
        assert not any(parameter.requires_grad for parameter in model.network.discrete_decoder.parameters())
        assert not model.loss_fn.dummy_param.requires_grad

    @pytest.mark.parametrize("precision", ["bfloat16", "float16"])
    def test_on_train_start_preserves_exact_fp32_rq_codebook_state(self, precision: str) -> None:
        """Training setup must not round new or skipped RQ state at any precision."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )
        from cosmos_framework.trainer.optimization.ema import get_buffer_name
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class RQNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone: nn.Linear = nn.Linear(2, 2, bias=False)
                self.quantizer = RQBottleneck(
                    latent_shape=(1, 1, 2),
                    code_shape=(1, 1, 1),
                    n_embed=4,
                    restart_unused_codes=False,
                )

        config = ModelConfig(precision=precision, freeze_continuous_path=True)
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = RQNetwork()
        codebook = model.network.quantizer.codebooks[0]
        codebook_values = torch.linspace(0.33331, 0.33491, codebook.weight.numel()).reshape_as(  # [K+1,E]
            codebook.weight
        )
        cluster_values = torch.linspace(0.11113, 0.44447, codebook.cluster_size_ema.numel())  # [K]
        embed_values = torch.linspace(0.22221, 0.55559, codebook.embed_ema.numel()).reshape_as(  # [K,E]
            codebook.embed_ema
        )
        with torch.no_grad():
            codebook.weight.copy_(codebook_values)  # [K+1,E]
            codebook.cluster_size_ema.copy_(cluster_values)  # [K]
            codebook.embed_ema.copy_(embed_values)  # [K,E]
        expected_weight = codebook.weight.detach().clone()  # [K+1,E]
        expected_cluster_size_ema = codebook.cluster_size_ema.detach().clone()  # [K]
        expected_embed_ema = codebook.embed_ema.detach().clone()  # [K,E]

        reduced_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
        rounded_weight = expected_weight.to(reduced_dtype).to(torch.float32)  # [K+1,E]
        rounded_cluster_size_ema = expected_cluster_size_ema.to(reduced_dtype).to(torch.float32)  # [K]
        rounded_embed_ema = expected_embed_ema.to(reduced_dtype).to(torch.float32)  # [K,E]
        assert not torch.equal(expected_weight, rounded_weight)
        assert not torch.equal(expected_cluster_size_ema, rounded_cluster_size_ema)
        assert not torch.equal(expected_embed_ema, rounded_embed_ema)

        executor.on_train_start()

        # Every parameter, RQ or not, stays FP32: the reduced precision is autocast's.
        assert model.network.backbone.weight.dtype == torch.float32
        assert model._get_compute_dtype() == reduced_dtype
        assert codebook.weight.dtype == torch.float32
        assert codebook.cluster_size_ema.dtype == torch.float32
        assert codebook.embed_ema.dtype == torch.float32
        torch.testing.assert_close(codebook.weight, expected_weight, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.cluster_size_ema, expected_cluster_size_ema, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.embed_ema, expected_embed_ema, rtol=0.0, atol=0.0)
        assert codebook.weight.requires_grad is False
        assert model.ema is not None
        assert get_buffer_name("network.quantizer.codebooks.0.weight") not in model.ema._buffers

        partial_checkpoint = {
            "network.backbone.weight": torch.full_like(model.network.backbone.weight, 0.25),  # [2,2]
        }
        model.load_state_dict(partial_checkpoint, strict=False)
        torch.testing.assert_close(codebook.weight, expected_weight, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.cluster_size_ema, expected_cluster_size_ema, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.embed_ema, expected_embed_ema, rtol=0.0, atol=0.0)

        checkpoint_weight = expected_weight + 0.000037  # [K+1,E]
        checkpoint_cluster_size_ema = expected_cluster_size_ema + 0.000041  # [K]
        checkpoint_embed_ema = expected_embed_ema + 0.000043  # [K,E]
        checkpoint_state = model.state_dict()
        checkpoint_state["network.quantizer.codebooks.0.weight"] = checkpoint_weight
        checkpoint_state["network.quantizer.codebooks.0.cluster_size_ema"] = checkpoint_cluster_size_ema
        checkpoint_state["network.quantizer.codebooks.0.embed_ema"] = checkpoint_embed_ema

        model.load_state_dict(checkpoint_state, strict=True)

        torch.testing.assert_close(codebook.weight, checkpoint_weight, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.cluster_size_ema, checkpoint_cluster_size_ema, rtol=0.0, atol=0.0)
        torch.testing.assert_close(codebook.embed_ema, checkpoint_embed_ema, rtol=0.0, atol=0.0)

    def test_on_train_start_float16(self):
        """Test on_train_start with float16 precision."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        config = ModelConfig(precision="float16")
        model = TokenizerPipeline(config)
        executor = TokenizerExecutor(model)
        model.network = MockNetwork()

        executor.on_train_start()

        for param in model.network.parameters():
            assert param.dtype == torch.float32
        assert model._get_compute_dtype() == torch.float16
