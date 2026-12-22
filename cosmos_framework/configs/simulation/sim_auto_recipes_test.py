# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the released Sim-Auto conversion and training configuration entry points."""

from pathlib import Path

import pytest
from omegaconf import DictConfig

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.core.registry import locate
from cosmos_framework.configs.simulation.common.auto_profiles import EXPERIMENT_NAMES
from cosmos_framework.inference.common.config import structure_config
from cosmos_framework.scripts.prepare_sim_auto_checkpoint import _load_transfer_auto_config
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline
from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_joint import (
    JointSelfForcingDMDExecutor,
    JointSelfForcingDMDPipeline,
)
from cosmos_framework.trainer.pipelines.interactive.sim_auto_models import SimAutoTeacherForcingDCMExecutor
from cosmos_framework.trainer.pipelines.interactive.tf_dcm import TeacherForcingDCMPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_transfer_auto_initializer_restores_released_multiview_mask(tmp_path: Path) -> None:
    fixture = (
        Path(__file__).parents[2] / "checkpoint/formats/tests/fixtures/Cosmos3-Nano-Transfer-Auto.b8dcc2f7.config.json"
    )
    (tmp_path / "config.json").write_bytes(fixture.read_bytes())
    config = _load_transfer_auto_config(tmp_path, tmp_path / "lidar_vae/diffusion_pytorch_model.safetensors")
    model = structure_config(config.model, DictConfig)
    mask = model.config.multiview_attention.mask
    assert tuple(mask.cross_view.temporal_window_bounds) == (-0.4, 0.0)
    assert mask.cross_view.attends_first_frame is False
    assert "same_view_temporal_window" not in mask


@pytest.mark.parametrize("stage, module", [(1, "stage1_tf"), (2, "stage2_tfdcm"), (3, "stage3_sfdmd")])
def test_sim_auto_stage_composes_with_training_schema(monkeypatch: pytest.MonkeyPatch, stage: int, module: str) -> None:
    for name, value in {
        "COSMOS_SIM_AUTO_LOCAL_BUNDLE": "/bundle",
        "RGB_VAE": "/rgb.pth",
        "LIDAR_VAE": "/lidar.safetensors",
        "QWEN_TOKENIZER": "/bundle/resources/tokenizer",
        "SIM_AUTO_STAGE0_CHECKPOINT": "/ckpt/stage0",
        "SIM_AUTO_STAGE1_CHECKPOINT": "/ckpt/stage1",
        "SIM_AUTO_STAGE2_CHECKPOINT_MODEL": "/ckpt/stage2/model",
        "SIM_AUTO_STAGE3_TEACHER_MODEL": "/ckpt/stage0/model",
    }.items():
        monkeypatch.setenv(name, value)
    overrides = ["--", f"experiment={EXPERIMENT_NAMES[stage]}"]
    if stage == 3:
        overrides.append("trainer.callbacks.dmd2_parity.output_path=/outputs/phase_metrics.jsonl")
    config = load_config(
        "cosmos_framework/configs/simulation/config.py",
        overrides,
        experiment_module=f"cosmos_framework.configs.simulation.experiment.auto.{module}",
    )
    pipeline, executor = {
        1: (InteractiveMoTPipeline, InteractiveMoTExecutor),
        2: (TeacherForcingDCMPipeline, SimAutoTeacherForcingDCMExecutor),
        3: (JointSelfForcingDMDPipeline, JointSelfForcingDMDExecutor),
    }[stage]
    for target, expected in ((config.model._target_, pipeline), (config.executor._target_, executor)):
        assert (locate(target) if isinstance(target, str) else target) is expected
    assert config.model.config.teacher_forcing_kv_implementation == "multiview_flex_kv"
    assert "deduplicate_cross_view" not in config.model.config.teacher_forcing_replay_policy
    assert config.model.config.compile.enabled is (stage != 3)
    if stage == 3:
        assert config.trainer.callbacks.dmd2_parity.output_path == "/outputs/phase_metrics.jsonl"
        assert config.model.config.fake_score_compile.enabled is True
        assert config.model.config.student_load_from.load_path == "/ckpt/stage2/model"
        assert config.model.config.teacher_load_from.load_path == "/ckpt/stage0/model"
    else:
        assert config.checkpoint.load_path == f"/ckpt/stage{stage - 1}"
