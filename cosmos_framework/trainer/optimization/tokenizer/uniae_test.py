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

import math

import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.L1]


class TestOptimizerParamGroups:
    """Test optimizer parameter group creation."""

    def test_create_param_groups_separates_encoder(self):
        """Test that encoder params get separate group."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

        # Create a simple model with encoder and decoder
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder_layer = nn.Linear(10, 10)
                self.decoder_layer = nn.Linear(10, 10)

        model = SimpleModel()
        param_groups = create_param_groups(
            model=model,
            base_lr=1e-3,
            encoder_lr_multiplier=0.1,
            weight_decay=0.1,
        )

        # Should have groups for encoder and decoder
        assert len(param_groups) >= 2

        # Find encoder and decoder groups
        encoder_groups = [g for g in param_groups if "encoder" in g.get("name", "")]
        other_groups = [g for g in param_groups if "encoder" not in g.get("name", "")]

        assert len(encoder_groups) > 0, "Should have encoder groups"
        assert len(other_groups) > 0, "Should have other groups"

        # Check LR is different
        encoder_lr = encoder_groups[0]["lr"]
        other_lr = other_groups[0]["lr"]
        assert encoder_lr == 1e-3 * 0.1, "Encoder LR should be 10x smaller"
        assert other_lr == 1e-3, "Other LR should be base LR"

    def test_create_param_groups_excludes_bias_from_decay(self):
        """Test that bias params have zero weight decay."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(10, 10, bias=True)

        model = SimpleModel()
        param_groups = create_param_groups(
            model=model,
            base_lr=1e-3,
            encoder_lr_multiplier=0.1,
            weight_decay=0.1,
        )

        # Find no_decay group
        no_decay_groups = [g for g in param_groups if g["weight_decay"] == 0.0]
        decay_groups = [g for g in param_groups if g["weight_decay"] > 0.0]

        assert len(no_decay_groups) > 0, "Should have no_decay groups for bias"
        assert len(decay_groups) > 0, "Should have decay groups for weights"

    def test_create_param_groups_handles_frozen_params(self):
        """Test that frozen params are excluded."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.frozen_layer = nn.Linear(10, 10)
                self.trainable_layer = nn.Linear(10, 10)
                self.frozen_layer.requires_grad_(False)

        model = SimpleModel()
        param_groups = create_param_groups(
            model=model,
            base_lr=1e-3,
            encoder_lr_multiplier=0.1,
            weight_decay=0.1,
        )

        # Count total params in groups
        total_params = sum(sum(p.numel() for p in g["params"]) for g in param_groups)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert total_params == trainable_params, "Only trainable params should be in groups"

    def test_create_param_groups_retains_frozen_rq_optimizer_layout_placeholder(self) -> None:
        """Corrected RQ freezing must remain compatible with historical optimizer groups."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups
        from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
        from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor
        from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

        class _RQNetwork(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.quantizer: RQBottleneck = RQBottleneck(
                    latent_shape=(1, 1, 2),
                    code_shape=(1, 1, 1),
                    n_embed=4,
                    restart_unused_codes=False,
                )
                self.discrete_decoder: nn.Linear = nn.Linear(2, 2, bias=False)

        model = TokenizerPipeline(ModelConfig(freeze_continuous_path=True, eval_fid=False))
        executor = TokenizerExecutor(model)
        model.network = _RQNetwork()
        codebook_weight = model.network.quantizer.codebooks[0].weight

        # Reproduce the historical path-freezing behavior used to construct
        # optimizer checkpoints before codebooks were correctly re-frozen.
        codebook_weight.requires_grad_(True)  # [K+1,E]
        historical_groups = create_param_groups(model, base_lr=1.0e-3)
        historical_optimizer = torch.optim.AdamW(historical_groups, lr=1.0e-3)
        historical_state = historical_optimizer.state_dict()

        executor._prepare_rq_quantizer_for_training()
        corrected_groups = create_param_groups(model, base_lr=1.0e-3)
        corrected_optimizer = torch.optim.AdamW(corrected_groups, lr=1.0e-3)
        corrected_optimizer.load_state_dict(historical_state)

        assert codebook_weight.requires_grad is False
        assert any(
            parameter is codebook_weight
            for parameter_group in corrected_optimizer.param_groups
            for parameter in parameter_group["params"]
        )
        assert [len(group["params"]) for group in corrected_optimizer.param_groups] == [
            len(group["params"]) for group in historical_optimizer.param_groups
        ]

    def test_create_param_groups_separates_latent_projection(self) -> None:
        """Test that the encoder-to-latent projection can use its own LR group."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

        class TextDecoderWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.text_decoder: nn.Linear = nn.Linear(10, 10)
                self.spatial_merger: nn.Linear = nn.Linear(10, 10)

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder_layer = nn.Linear(10, 10)
                self.proj = nn.Linear(10, 10)
                self.post_alignment_proj = nn.Linear(10, 10)
                self.q_proj = nn.Linear(10, 10)
                self.decoder = nn.Module()
                self.decoder.proj = nn.Linear(10, 10)

        class SimpleModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = Network()
                self.text_decoder_wrapper = TextDecoderWrapper()

        model = SimpleModel()
        base_lr = 1e-3
        latent_proj_multiplier = 0.2
        param_groups = create_param_groups(
            model=model,
            base_lr=base_lr,
            encoder_lr_multiplier=0.1,
            latent_proj_lr_multiplier=latent_proj_multiplier,
            text_decoder_lr_multiplier=0.3,
            weight_decay=0.1,
        )

        param_to_group = {
            id(param): (group["name"], group["lr"]) for group in param_groups for param in group["params"]
        }

        assert param_to_group[id(model.network.proj.weight)] == (
            "latent_proj_decay",
            base_lr * latent_proj_multiplier,
        )
        assert param_to_group[id(model.network.proj.bias)] == (
            "latent_proj_no_decay",
            base_lr * latent_proj_multiplier,
        )
        assert param_to_group[id(model.network.post_alignment_proj.weight)] == (
            "latent_proj_decay",
            base_lr * latent_proj_multiplier,
        )
        assert param_to_group[id(model.network.q_proj.weight)] == ("other_decay", base_lr)
        assert param_to_group[id(model.network.decoder.proj.weight)] == ("decoder_decay", base_lr)
        assert param_to_group[id(model.text_decoder_wrapper.text_decoder.weight)] == (
            "text_decoder_decay",
            base_lr * 0.3,
        )
        assert param_to_group[id(model.text_decoder_wrapper.spatial_merger.weight)] == ("other_decay", base_lr)
        assert param_to_group[id(model.text_decoder_wrapper.spatial_merger.bias)] == ("other_no_decay", base_lr)

    def test_create_param_groups_separates_latent_projection_with_ddp_prefix(self) -> None:
        """Latent projection grouping should still work for DDP-style `module.` names."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import create_param_groups

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(10, 10)
                self.post_alignment_proj = nn.Linear(10, 10)
                self.q_proj = nn.Linear(10, 10)

        class InnerModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = Network()

        class WrappedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.module = InnerModel()

        model = WrappedModel()
        base_lr = 1e-3
        latent_proj_multiplier = 0.2
        param_groups = create_param_groups(
            model=model,
            base_lr=base_lr,
            encoder_lr_multiplier=0.1,
            latent_proj_lr_multiplier=latent_proj_multiplier,
            weight_decay=0.1,
        )

        param_to_group = {
            id(param): (group["name"], group["lr"]) for group in param_groups for param in group["params"]
        }

        assert param_to_group[id(model.module.network.proj.weight)] == (
            "latent_proj_decay",
            base_lr * latent_proj_multiplier,
        )
        assert param_to_group[id(model.module.network.post_alignment_proj.weight)] == (
            "latent_proj_decay",
            base_lr * latent_proj_multiplier,
        )
        assert param_to_group[id(model.module.network.q_proj.weight)] == ("other_decay", base_lr)


class TestCosineScheduler:
    """Test cosine scheduler with end LR."""

    def test_scheduler_warmup_phase(self):
        """Test linear warmup phase."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import CosineWithEndLR

        model = nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        scheduler = CosineWithEndLR(
            optimizer=optimizer,
            warmup_steps=100,
            total_steps=1000,
            end_lr=1e-5,
        )

        # Check warmup LR at various steps
        for step in [0, 25, 50, 75]:
            scheduler.last_epoch = step
            lrs = scheduler.get_lr()
            expected = 1e-3 * step / 100
            assert abs(lrs[0] - expected) < 1e-10, f"Warmup LR mismatch at step {step}"

    def test_scheduler_cosine_phase(self):
        """Test cosine decay phase."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import CosineWithEndLR

        model = nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        scheduler = CosineWithEndLR(
            optimizer=optimizer,
            warmup_steps=100,
            total_steps=1000,
            end_lr=1e-5,
        )

        # At end of warmup, should be at base LR
        scheduler.last_epoch = 100
        lrs = scheduler.get_lr()
        assert abs(lrs[0] - 1e-3) < 1e-10, "Should be at base LR at end of warmup"

        # At end of training, should be at end LR
        scheduler.last_epoch = 1000
        lrs = scheduler.get_lr()
        assert abs(lrs[0] - 1e-5) < 1e-10, "Should be at end LR at end of training"

        # Midpoint should be between base and end
        scheduler.last_epoch = 550  # Midpoint of cosine
        lrs = scheduler.get_lr()
        midpoint_expected = 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * 0.5))
        assert abs(lrs[0] - midpoint_expected) < 1e-10, "Midpoint LR mismatch"

    def test_scheduler_step_integration(self):
        """Test scheduler with actual step() calls."""
        from cosmos_framework.trainer.optimization.tokenizer.uniae import CosineWithEndLR

        model = nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        scheduler = CosineWithEndLR(
            optimizer=optimizer,
            warmup_steps=10,
            total_steps=100,
            end_lr=1e-5,
        )

        # Step through training
        # Note: optimizer.step() should be called before scheduler.step() in real training
        # Here we simulate a dummy forward/backward pass to satisfy PyTorch's warning
        lrs = []
        dummy_input = torch.randn(1, 10)
        for i in range(100):
            # Simulate training step
            loss = model(dummy_input).sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            lrs.append(scheduler.get_last_lr()[0])

        # Should start low, rise during warmup, then decay
        assert lrs[0] < lrs[9], "LR should increase during warmup"
        assert lrs[9] > lrs[99], "LR should decrease after warmup"
        assert abs(lrs[99] - 1e-5) < 1e-6, "Should end near end_lr"
