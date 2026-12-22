# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Unit tests for per-parameter-group LR multiplier support in the optimizer.

Run with:
    python -m pytest projects/cosmos3/cosmos3/unit_tests/test_optimizer_lr_multiplier.py -v
"""

import collections
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

from cosmos_framework.trainer.optimization import optimizer_factory as optimizer_module
from cosmos_framework.trainer.optimization.adamh import AdamH
from cosmos_framework.trainer.optimization.optimizer_factory import (
    _DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER,
    LRSchedulersContainer,
    OptimizersContainer,
    ParamMetadata,
    _build_params_with_metadata,
    build_optimizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

BASE_LR = 1e-4


def _group_by_lr(pairs: list[tuple[nn.Parameter, ParamMetadata]]) -> dict[float, list[nn.Parameter]]:
    """Convert (param, ParamMetadata) pairs into {effective_lr: [params]} for easier assertions."""
    groups: dict[float, list[nn.Parameter]] = collections.defaultdict(list)
    for p, metadata in pairs:
        groups[metadata.lr].append(p)
    return dict(groups)


class _DummyNet(nn.Module):
    """Inner ``net`` module with distinctly named sub-modules for testing parameter selection."""

    def __init__(self) -> None:
        super().__init__()
        self.sound2llm = nn.Linear(4, 4, bias=False)
        self.llm2sound = nn.Linear(4, 4, bias=False)
        self.sound_modality_embed = nn.Embedding(4, 4)
        self.moe_gen = nn.Linear(4, 4, bias=False)
        self.time_embedder = nn.Linear(4, 4, bias=False)


class _DummyNetWithNoDecay(nn.Module):
    """Inner ``net`` module with matrix and one-dimensional parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.norm = nn.LayerNorm(4)


# ``_build_params_with_metadata`` only scans FQNs that start with ``net.`` so it
# can skip the EMA twin (``net_ema.*``); see optimizer.py.  Test models therefore
# need their trainable params nested under ``self.net`` to be visible to the
# optimizer.  Mirrors OmniMoTModel's layout.
class _DummyModel(nn.Module):
    """Minimal model whose trainable params live under ``self.net``."""

    def __init__(self) -> None:
        super().__init__()
        self.net = _DummyNet()


class _DummyModelWithNoDecay(nn.Module):
    """Minimal model whose 2-D / 1-D params live under ``self.net``."""

    def __init__(self) -> None:
        super().__init__()
        self.net = _DummyNetWithNoDecay()


class _DummyLayer(nn.Module):
    """Transformer-like layer with matrix and one-dimensional parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.norm = nn.LayerNorm(4)


class _DummyLayeredModel(nn.Module):
    """Minimal model whose parameter names contain transformer layer indices."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.net = nn.Module()
        self.net.layers = nn.ModuleList([_DummyLayer() for _ in range(num_layers)])


class TestBuildOptimizerParamGroups:
    """Tests for _build_params_with_metadata."""

    def _fresh_model(self) -> _DummyModel:
        return _DummyModel()

    def test_no_keys_to_select_all_trainable(self):
        """When keys_to_select is empty, all params are trainable with default multiplier."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        groups = _group_by_lr(pairs)
        assert set(groups.keys()) == {BASE_LR}
        total_params = sum(1 for p in model.parameters())
        assert len(groups[BASE_LR]) == total_params

    def test_keys_to_select_filters_params(self):
        """Only params matching keys_to_select should be trainable."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=["sound2llm", "llm2sound"],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        assert len(pairs) == 2  # sound2llm.weight + llm2sound.weight

        frozen = [p for p in model.parameters() if not p.requires_grad]
        assert len(frozen) == 3  # moe_gen, time_embedder, sound_modality_embed

    def test_multiplier_creates_separate_groups(self):
        """lr_multipliers should split params into groups with correct multipliers."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={"sound2llm": 5.0, "llm2sound": 5.0},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        groups = _group_by_lr(pairs)

        assert {lr for lr, params in groups.items() if params} == {BASE_LR, BASE_LR * 5.0}
        assert len(groups[BASE_LR * 5.0]) == 2  # sound2llm + llm2sound
        assert len(groups[BASE_LR]) == 3  # moe_gen + time_embedder + sound_modality_embed

    def test_multiplier_with_keys_to_select(self):
        """Combining keys_to_select and lr_multipliers should filter then split."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=["sound2llm", "llm2sound", "moe_gen"],
            lr_multipliers={"sound2llm": 2.0, "llm2sound": 2.0},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        groups = _group_by_lr(pairs)

        assert len(pairs) == 3
        assert len(groups[BASE_LR * 2.0]) == 2  # sound2llm + llm2sound
        assert len(groups[BASE_LR]) == 1  # moe_gen

        frozen = [p for p in model.parameters() if not p.requires_grad]
        assert len(frozen) == 2  # time_embedder + sound_modality_embed

    def test_empty_groups_are_excluded(self):
        """Groups with no matching params should not appear in output."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=["moe_gen"],
            lr_multipliers={"sound2llm": 5.0},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        groups = _group_by_lr(pairs)
        non_empty = {lr: params for lr, params in groups.items() if params}
        assert len(non_empty) == 1
        assert BASE_LR in non_empty
        assert len(non_empty[BASE_LR]) == 1

    def test_multiple_distinct_multipliers(self):
        """Different patterns can have different multiplier values."""
        model = self._fresh_model()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={"sound2llm": 5.0, "llm2sound": 2.0, "time_embedder": 0.1},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=False,
        )
        groups = _group_by_lr(pairs)

        non_empty_lrs = sorted(lr for lr, params in groups.items() if params)
        assert non_empty_lrs == sorted([BASE_LR * 0.1, BASE_LR, BASE_LR * 2.0, BASE_LR * 5.0])

    def test_disable_weight_decay_splits_one_dim_params(self):
        """One-dimensional params should be flagged no-decay when requested."""
        model = _DummyModelWithNoDecay()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.1,
            disable_weight_decay_for_1d_params=True,
        )

        decay_params = [p for p, metadata in pairs if metadata.weight_decay > 0]
        no_decay_params = [p for p, metadata in pairs if metadata.weight_decay == 0]
        assert len(decay_params) == 1
        assert all(p.dim() >= 2 for p in decay_params)
        assert len(no_decay_params) == 2
        assert all(p.dim() < 2 for p in no_decay_params)

    def test_layerwise_weight_decay_multipliers_apply_only_to_one_dim_params(self) -> None:
        """Layer regexes should scale only one-dimensional AdamW parameters."""
        model = _DummyLayeredModel()
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.05,
            disable_weight_decay_for_1d_params=False,
            weight_decay_multipliers_for_1d_params={
                r"(?:^|\.)layers\.[01]\.": 1.1,
                r"(?:^|\.)layers\.[23]\.": 1.5,
            },
        )
        metadata_by_param_id = {id(param): metadata for param, metadata in pairs}

        for name, param in model.net.named_parameters():
            metadata = metadata_by_param_id[id(param)]
            if param.dim() >= 2:
                assert metadata.weight_decay == pytest.approx(0.05)
            elif name.startswith(("layers.0.", "layers.1.")):
                assert metadata.weight_decay == pytest.approx(0.055)
            else:
                assert metadata.weight_decay == pytest.approx(0.075)

    def test_weight_decay_skip_pattern_has_priority_over_multiplier(self) -> None:
        """Explicit skip patterns should still force matching 1-D params to zero WD."""
        model = _DummyLayeredModel(num_layers=1)
        pairs = _build_params_with_metadata(
            model,
            keys_to_select=[],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.05,
            disable_weight_decay_for_1d_params=False,
            weight_decay_skip_patterns=(r"\.norm\.bias$",),
            weight_decay_multipliers_for_1d_params={r"(?:^|\.)layers\.0\.": 1.5},
        )
        metadata_by_param_id = {id(param): metadata for param, metadata in pairs}
        params = dict(model.net.named_parameters())

        assert metadata_by_param_id[id(params["layers.0.norm.bias"])].weight_decay == 0
        assert metadata_by_param_id[id(params["layers.0.norm.weight"])].weight_decay == pytest.approx(0.075)
        assert metadata_by_param_id[id(params["layers.0.proj.weight"])].weight_decay == pytest.approx(0.05)

    def test_overlapping_weight_decay_multiplier_patterns_fail(self) -> None:
        """A 1-D parameter must not silently select one of multiple layer rules."""
        model = _DummyLayeredModel(num_layers=1)

        with pytest.raises(ValueError, match="matches multiple weight-decay multiplier patterns"):
            _build_params_with_metadata(
                model,
                keys_to_select=[],
                lr_multipliers={},
                base_lr=BASE_LR,
                base_weight_decay=0.05,
                disable_weight_decay_for_1d_params=False,
                weight_decay_multipliers_for_1d_params={
                    r"(?:^|\.)layers\.": 1.1,
                    r"(?:^|\.)layers\.0\.": 1.5,
                },
            )

    def test_unmatched_weight_decay_multiplier_pattern_fails(self) -> None:
        """A typo must not silently turn a weight-decay ablation into a baseline run."""
        model = _DummyLayeredModel(num_layers=1)

        with pytest.raises(ValueError, match="did not apply to any selected 1-D parameter"):
            _build_params_with_metadata(
                model,
                keys_to_select=[],
                lr_multipliers={},
                base_lr=BASE_LR,
                base_weight_decay=0.05,
                disable_weight_decay_for_1d_params=False,
                weight_decay_multipliers_for_1d_params={r"(?:^|\.)blocks\.0\.": 1.5},
            )

    def test_weight_decay_multiplier_matches_are_logged_on_rank_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Startup logs should show exactly which parameters receive each multiplier."""
        info_calls: list[tuple[str, bool]] = []

        def capture_info(message: str, rank0_only: bool = True) -> None:
            info_calls.append((message, rank0_only))

        monkeypatch.setattr(optimizer_module.log, "info", capture_info)
        _build_params_with_metadata(
            _DummyLayeredModel(num_layers=1),
            keys_to_select=[],
            lr_multipliers={},
            base_lr=BASE_LR,
            base_weight_decay=0.05,
            disable_weight_decay_for_1d_params=False,
            weight_decay_multipliers_for_1d_params={r"(?:^|\.)layers\.0\.": 1.5},
        )

        multiplier_calls = [call for call in info_calls if call[0].startswith("Applying weight-decay multiplier")]
        assert len(multiplier_calls) == 1
        message, rank0_only = multiplier_calls[0]
        assert "1.5x" in message
        assert "effective weight_decay=0.075" in message
        assert "layers.0.norm.weight" in message
        assert "layers.0.norm.bias" in message
        assert rank0_only is True

    def test_one_dim_disable_and_multiplier_rules_are_mutually_exclusive(self) -> None:
        """Zero-WD mode must not silently override requested nonzero multipliers."""
        model = _DummyLayeredModel(num_layers=1)

        with pytest.raises(ValueError, match="cannot be combined"):
            _build_params_with_metadata(
                model,
                keys_to_select=[],
                lr_multipliers={},
                base_lr=BASE_LR,
                base_weight_decay=0.05,
                disable_weight_decay_for_1d_params=True,
                weight_decay_multipliers_for_1d_params={r"(?:^|\.)layers\.0\.": 1.5},
            )

    @pytest.mark.parametrize("multiplier", [-1.0, float("inf"), float("nan")])
    def test_invalid_weight_decay_multipliers_fail(self, multiplier: float) -> None:
        """Weight-decay multipliers must produce finite non-negative group values."""
        model = _DummyLayeredModel(num_layers=1)

        with pytest.raises(ValueError, match="must be finite and non-negative"):
            _build_params_with_metadata(
                model,
                keys_to_select=[],
                lr_multipliers={},
                base_lr=BASE_LR,
                base_weight_decay=0.05,
                disable_weight_decay_for_1d_params=False,
                weight_decay_multipliers_for_1d_params={r"(?:^|\.)layers\.0\.": multiplier},
            )


def _all_param_groups(container) -> list[dict]:
    """Collect param_groups from all optimizers inside an OptimizersContainer."""
    return [pg for opt in container.optimizers for pg in opt.param_groups]


class TestLRSchedulersContainer:
    @staticmethod
    def _container(scheduler_count: int) -> LRSchedulersContainer:
        container = object.__new__(LRSchedulersContainer)
        container.schedulers = [
            torch.optim.lr_scheduler.LambdaLR(torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1), lambda _: 1.0)
            for _ in range(scheduler_count)
        ]
        return container

    @pytest.mark.parametrize(
        ("checkpoint_state", "scheduler_count"),
        [
            ({}, 2),
            ({"schedulers": [{}, {}]}, 1),
        ],
    )
    def test_scheduler_count_mismatch_explains_warm_start_exclusion(
        self,
        checkpoint_state: dict[str, Any],
        scheduler_count: int,
    ) -> None:
        container = self._container(scheduler_count)

        with pytest.raises(ValueError) as exc_info:
            container.load_state_dict(checkpoint_state)

        message = str(exc_info.value)
        assert "For same-job resume" in message
        assert "create a new run" in message
        assert "`checkpoint.load_path`" in message
        assert "add `scheduler` to `checkpoint.keys_not_to_resume`" in message

    def test_scheduler_migrates_param_group_lists_for_weight_decay_regrouping(self) -> None:
        """A WD regrouping should retain scheduler progress with new group lists."""
        old_container = object.__new__(OptimizersContainer)
        old_container.optimizers = [torch.optim.AdamW([{"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1}], lr=0.1)]
        old_scheduler = LRSchedulersContainer(old_container, lr_scheduler_type="constant")
        old_container.optimizers[0].step()
        old_scheduler.step()
        checkpoint_state = old_scheduler.state_dict()

        new_container = object.__new__(OptimizersContainer)
        new_container.optimizers = [
            torch.optim.AdamW(
                [
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1, "weight_decay": 0.05},
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1, "weight_decay": 0.075},
                ],
                lr=0.1,
            )
        ]
        new_scheduler = LRSchedulersContainer(new_container, lr_scheduler_type="constant")

        new_scheduler.load_state_dict(checkpoint_state)

        assert new_scheduler.schedulers[0].last_epoch == old_scheduler.schedulers[0].last_epoch
        assert new_scheduler.schedulers[0].base_lrs == [0.1, 0.1]
        assert new_scheduler.schedulers[0].get_last_lr() == [0.1, 0.1]

    @pytest.mark.parametrize("resume_lr", [0.1, 0.2])
    def test_dcp_resume_keeps_configured_tensor_and_float_lrs(self, tmp_path: Path, resume_lr: float) -> None:
        """Reloading scheduler progress must not overwrite the current run's base learning rates."""

        def build(lr: float) -> tuple[OptimizersContainer, LRSchedulersContainer]:
            model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
            # Use a CPU tensor LR to exercise the same in-place load as Dion's CUDA scalar.
            tensor_lr = torch.tensor(lr)  # []
            optimizers = OptimizersContainer.from_optimizers(
                model, [torch.optim.AdamW(model[0].parameters(), lr=tensor_lr), AdamH(model[1].parameters(), lr=2 * lr)]
            )
            schedulers = LRSchedulersContainer(
                optimizers,
                "wsd",
                warm_up_steps=0,
                total_steps=4,
                decay_steps=4,
                decay_type="linear",
                f_start=1.0,
                f_max=1.0,
                f_min=0.0,
            )
            return optimizers, schedulers

        optimizers, schedulers = build(0.1)
        for parameter in optimizers.model.parameters():
            parameter.grad = torch.ones_like(parameter)  # [2,2]
        optimizers.step()
        schedulers.step()
        dcp.save({"optim": optimizers, "scheduler": schedulers}, checkpoint_id=tmp_path, no_dist=True)

        restored, restored_scheduler = build(resume_lr)
        # A second load catches aliasing introduced by the first restore.
        for _ in range(2):
            dcp.load({"optim": restored, "scheduler": restored_scheduler}, checkpoint_id=tmp_path, no_dist=True)
            groups = _all_param_groups(restored)
            assert [float(group["lr"]) for group in groups] == pytest.approx([resume_lr * 0.75, 2 * resume_lr * 0.75])
            restored.step()
            restored_scheduler.step()
            assert [float(group["lr"]) for group in groups] == pytest.approx([resume_lr * 0.5, 2 * resume_lr * 0.5])

    def test_scheduler_migrates_changed_base_lrs_when_group_count_is_unchanged(self) -> None:
        """Equal group counts must not restore checkpoint LRs onto different current groups."""
        old_container = object.__new__(OptimizersContainer)
        old_container.optimizers = [
            torch.optim.AdamW(
                [
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1},
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.2},
                ],
                lr=0.1,
            )
        ]
        old_scheduler = LRSchedulersContainer(old_container, lr_scheduler_type="constant")
        old_container.optimizers[0].step()
        old_scheduler.step()
        checkpoint_state = old_scheduler.state_dict()

        new_container = object.__new__(OptimizersContainer)
        new_container.optimizers = [
            torch.optim.AdamW(
                [
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1},
                    {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.3},
                ],
                lr=0.1,
            )
        ]
        new_scheduler = LRSchedulersContainer(new_container, lr_scheduler_type="constant")

        new_scheduler.load_state_dict(checkpoint_state)
        new_container.optimizers[0].step()
        new_scheduler.step()

        assert new_scheduler.schedulers[0].base_lrs == [0.1, 0.3]
        assert new_scheduler.schedulers[0].get_last_lr() == [0.1, 0.3]
        assert [group["lr"] for group in new_container.optimizers[0].param_groups] == [0.1, 0.3]


class TestBuildOptimizerLRMultiplier:
    """Integration tests for build_optimizer with lr_multipliers."""

    def test_optimizer_param_groups_have_correct_lr(self):
        """build_optimizer should create param groups with scaled LR values."""
        model = _DummyModel()
        base_lr = 1e-4
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=base_lr,
            fused=True,
            lr_multipliers={"sound2llm": 5.0, "llm2sound": 5.0},
        )

        lrs = sorted(pg["lr"] for pg in _all_param_groups(container))
        assert base_lr in lrs
        assert base_lr * 5.0 in lrs

    def test_optimizer_without_multiplier_single_group(self):
        """Without lr_multipliers, all params share one group."""
        model = _DummyModel()
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=1e-4,
            fused=True,
        )

        all_groups = _all_param_groups(container)
        assert len(all_groups) == 1
        assert all_groups[0]["weight_decay"] == pytest.approx(0.01)

    def test_missing_optimizer_weight_decay_default_fails_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A newly supported optimizer must register its constructor's weight-decay default."""
        monkeypatch.delitem(_DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER, "adamw")

        with pytest.raises(ValueError, match="No default weight_decay is registered"):
            build_optimizer(
                _DummyModel(),
                optimizer_type="adamw",
                lr=BASE_LR,
                fused=True,
            )

        container = build_optimizer(
            _DummyModel(),
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.2,
            fused=True,
        )
        assert _all_param_groups(container)[0]["weight_decay"] == pytest.approx(0.2)

    def test_optimizer_with_keys_to_select_and_multiplier(self):
        """keys_to_select + lr_multipliers should work together."""
        model = _DummyModel()
        base_lr = 1e-4
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=base_lr,
            fused=True,
            keys_to_select=["sound2llm", "llm2sound", "moe_gen"],
            lr_multipliers={"sound2llm": 3.0, "llm2sound": 3.0},
        )

        all_groups = _all_param_groups(container)
        assert len(all_groups) == 2
        lrs = sorted(pg["lr"] for pg in all_groups)
        assert lrs[0] == pytest.approx(base_lr)
        assert lrs[1] == pytest.approx(base_lr * 3.0)

        total_opt_params = sum(len(pg["params"]) for pg in all_groups)
        assert total_opt_params == 3

    def test_optimizer_disables_weight_decay_for_one_dim_params(self):
        """One-dimensional params such as norm weights and biases should not use weight decay."""
        model = _DummyModelWithNoDecay()
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=1e-4,
            weight_decay=0.1,
            fused=True,
            disable_weight_decay_for_1d_params=True,
        )

        all_groups = _all_param_groups(container)
        decay_params = [
            p
            for param_group in all_groups
            if param_group["weight_decay"] == pytest.approx(0.1)
            for p in param_group["params"]
        ]
        no_decay_params = [
            p
            for param_group in all_groups
            if param_group["weight_decay"] == pytest.approx(0.0)
            for p in param_group["params"]
        ]

        assert len(decay_params) == 1
        assert all(p.dim() >= 2 for p in decay_params)
        assert len(no_decay_params) == 2
        assert all(p.dim() < 2 for p in no_decay_params)

    def test_optimizer_weight_decays_one_dim_params_by_default(self):
        """One-dimensional params use weight decay unless no-decay config is enabled."""
        model = _DummyModelWithNoDecay()
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=1e-4,
            weight_decay=0.1,
            fused=True,
        )

        all_groups = _all_param_groups(container)
        assert len(all_groups) == 1
        assert all_groups[0]["weight_decay"] == pytest.approx(0.1)
        assert len(all_groups[0]["params"]) == 3

    def test_lr_and_weight_decay_rules_form_complete_cartesian_groups(self) -> None:
        """LR and one-dimensional WD rules should compose without losing or duplicating params."""
        model = _DummyLayeredModel()
        container = build_optimizer(
            model,
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.05,
            fused=True,
            lr_multipliers={"layers.3.": 2.0},
            weight_decay_multipliers_for_1d_params={
                r"(?:^|\.)layers\.[01]\.": 1.1,
                r"(?:^|\.)layers\.[23]\.": 1.5,
            },
        )

        all_groups = _all_param_groups(container)
        group_metadata = {(group["lr"], round(group["weight_decay"], 10)) for group in all_groups}
        assert group_metadata == {
            (BASE_LR, 0.05),
            (BASE_LR, 0.055),
            (BASE_LR, 0.075),
            (BASE_LR * 2.0, 0.05),
            (BASE_LR * 2.0, 0.075),
        }
        optimizer_params = [param for group in all_groups for param in group["params"]]
        assert len(optimizer_params) == len(list(model.parameters()))
        assert len({id(param) for param in optimizer_params}) == len(optimizer_params)

    def test_configured_weight_decay_is_reapplied_after_checkpoint_load(self) -> None:
        """Checkpoint moments should load while current-config WD values win."""
        old_model = _DummyLayeredModel(num_layers=2)
        old_container = build_optimizer(
            old_model,
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.05,
            fused=True,
        )
        sum(param.sum() for param in old_model.parameters()).backward()
        old_container.step()
        checkpoint_state = old_container.state_dict()

        new_model = _DummyLayeredModel(num_layers=2)
        new_model.load_state_dict(old_model.state_dict())
        new_container = build_optimizer(
            new_model,
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.05,
            fused=True,
            weight_decay_multipliers_for_1d_params={r"(?:^|\.)layers\.1\.": 1.5},
        )
        new_container.load_state_dict(checkpoint_state)

        assert sorted(round(group["weight_decay"], 3) for group in _all_param_groups(new_container)) == [0.05, 0.075]
        assert len(new_container.optimizers[0].state) == len(list(new_model.parameters()))
        assert all("exp_avg" in state for state in new_container.optimizers[0].state.values())

    def test_configured_epsilon_is_reapplied_after_checkpoint_load(self) -> None:
        """Checkpoint moments should load while the current-config epsilon wins."""
        old_model = _DummyLayeredModel(num_layers=2)
        old_container = build_optimizer(
            old_model,
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.05,
            eps=1e-8,
            fused=True,
        )
        sum(param.sum() for param in old_model.parameters()).backward()
        old_container.step()
        checkpoint_state = old_container.state_dict()

        new_model = _DummyLayeredModel(num_layers=2)
        new_model.load_state_dict(old_model.state_dict())
        new_container = build_optimizer(
            new_model,
            optimizer_type="adamw",
            lr=BASE_LR,
            weight_decay=0.05,
            eps=1e-10,
            fused=True,
        )
        new_container.load_state_dict(checkpoint_state)

        assert all(group["eps"] == pytest.approx(1e-10) for group in _all_param_groups(new_container))
        assert len(new_container.optimizers[0].state) == len(list(new_model.parameters()))
        assert all("exp_avg" in state for state in new_container.optimizers[0].state.values())
