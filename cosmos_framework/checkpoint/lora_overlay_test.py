# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU unit and DCP roundtrip tests for ``checkpoint/lora_overlay.py``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.filesystem import FileSystemWriter

from cosmos_framework.checkpoint import dcp as dcp_module
from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER, CustomLoadPlanner, ModelWrapper
from cosmos_framework.checkpoint.lora_overlay import (
    LoRAOverlayConfig,
    build_lora_experiment_opts,
    iteration_dir_from_model_dir,
    load_lora_dcp_overlay,
    normalize_dcp_model_dir,
    plan_lora_overlay_keys,
    resolve_lora_source_namespace,
    validate_overlay_base_checkpoint,
    validate_overlay_lora_metadata,
)
from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
from cosmos_framework.runtime.transforms.lora import (
    LoraInjectedLinear,
    init_lora_weights_post_materialization,
    inject_lora_pre_fsdp,
    lora_b_l2_norm,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _ToyGenBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj_moe_gen = nn.Linear(8, 16, bias=False)
        self.k_proj_moe_gen = nn.Linear(8, 16, bias=False)
        self.other_linear = nn.Linear(8, 8, bias=False)
        self.register_buffer("expert_bias", torch.zeros(4, dtype=torch.float32))


class _ToyPipeline(nn.Module):
    def __init__(
        self,
        *,
        with_lora: bool,
        with_ema: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        rank: int = 4,
        alpha: float = 8.0,
        use_rslora: bool = False,
        targets: str = "q_proj_moe_gen,k_proj_moe_gen",
    ) -> None:
        super().__init__()
        self.net = _ToyGenBlock()
        if with_lora:
            inject_lora_pre_fsdp(
                self.net,
                lora_rank=rank,
                lora_alpha=alpha,
                lora_target_modules=targets,
                lora_use_rslora=use_rslora,
            )
        self.net = self.net.to(dtype=dtype)
        if with_lora:
            init_lora_weights_post_materialization(self.net)
        self.net_ema: _ToyGenBlock | None = None
        if with_ema:
            self.net_ema = _ToyGenBlock()
            if with_lora:
                inject_lora_pre_fsdp(
                    self.net_ema,
                    lora_rank=rank,
                    lora_alpha=alpha,
                    lora_target_modules=targets,
                    lora_use_rslora=use_rslora,
                )
            self.net_ema = self.net_ema.to(dtype=dtype)
            if with_lora:
                init_lora_weights_post_materialization(self.net_ema)
            for p in self.net_ema.parameters():
                p.requires_grad_(False)


def test_overlay_config_validation_and_paths() -> None:
    cfg = LoRAOverlayConfig(
        checkpoint_path=" s3://bucket/iter_000150 ",
        rank=16,
        alpha=32.5,
        target_modules=" q_proj_moe_gen , k_proj_moe_gen ",
    )
    assert cfg.checkpoint_path == "s3://bucket/iter_000150"
    assert cfg.alpha == 32.5
    assert cfg.target_modules == "q_proj_moe_gen,k_proj_moe_gen"
    assert normalize_dcp_model_dir("s3://bucket/iter_000150/") == "s3://bucket/iter_000150/model"
    assert iteration_dir_from_model_dir("s3://bucket/iter_000150/model") == "s3://bucket/iter_000150"

    with pytest.raises(ValueError, match="cannot be combined"):
        LoRAOverlayConfig(checkpoint_path="s3://bucket/iter_000150", zero_init=True)
    with pytest.raises(ValueError, match="requires either"):
        LoRAOverlayConfig()
    with pytest.raises(ValueError, match="lora_rank"):
        LoRAOverlayConfig(zero_init=True, rank=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        LoRAOverlayConfig(zero_init=True, alpha=-1.0)
    with pytest.raises(ValueError, match="lora_alpha"):
        LoRAOverlayConfig(zero_init=True, alpha=float("nan"))
    with pytest.raises(ValueError, match="quotes"):
        LoRAOverlayConfig(zero_init=True, target_modules="q_proj'bad")


def test_build_lora_experiment_opts_and_conflict_detection() -> None:
    cfg = LoRAOverlayConfig(
        checkpoint_path="/ckpt",
        rank=16,
        alpha=32.0,
        target_modules="q_proj_moe_gen,k_proj_moe_gen",
    )
    opts = build_lora_experiment_opts(cfg)
    assert opts == [
        "model.config.lora_enabled=True",
        "model.config.lora_rank=16",
        "model.config.lora_alpha=32",
        "model.config.lora_target_modules='q_proj_moe_gen,k_proj_moe_gen'",
    ]
    # Matching overrides are allowed.
    build_lora_experiment_opts(cfg, existing_opts=["model.config.lora_rank=16", "model.config.lora_alpha=32.0"])
    # Conflicting overrides fail loudly.
    with pytest.raises(ValueError, match="lora_enabled=False"):
        build_lora_experiment_opts(cfg, existing_opts=["model.config.lora_enabled=False"])
    with pytest.raises(ValueError, match="Conflicting LoRA rank"):
        build_lora_experiment_opts(cfg, existing_opts=["model.config.lora_rank=8"])
    with pytest.raises(ValueError, match="Conflicting LoRA alpha"):
        build_lora_experiment_opts(cfg, existing_opts=["model.config.lora_alpha=64"])
    with pytest.raises(ValueError, match="Conflicting LoRA target modules"):
        build_lora_experiment_opts(cfg, existing_opts=["model.config.lora_target_modules=q_proj_moe_gen"])


def test_resolve_lora_source_namespace_respects_prefer_ema_and_explicit() -> None:
    net_only_keys = ["net.q.lora_A.weight", "net.q.lora_B.weight", "net.expert_bias"]
    net_and_ema_keys = [*net_only_keys, "net_ema.q.lora_A.weight", "net_ema.q.lora_B.weight", "net_ema.expert_bias"]

    assert resolve_lora_source_namespace(net_only_keys, "auto", prefer_ema=True) == ("net", False)
    assert resolve_lora_source_namespace(net_only_keys, "net") == ("net", False)
    with pytest.raises(ValueError, match="net_ema"):
        resolve_lora_source_namespace(net_only_keys, "net_ema")

    assert resolve_lora_source_namespace(net_and_ema_keys, "auto", prefer_ema=True) == ("net_ema", True)
    assert resolve_lora_source_namespace(net_and_ema_keys, "auto", prefer_ema=False) == ("net", False)
    assert resolve_lora_source_namespace(net_and_ema_keys, "net_ema") == ("net_ema", True)
    assert resolve_lora_source_namespace(net_and_ema_keys, "net") == ("net", False)


def test_plan_lora_overlay_keys_full_consumption_and_full_checkpoint_escape_hatch() -> None:
    model_keys = [
        "net.q.weight",
        "net.q.lora_A.weight",
        "net.q.lora_B.weight",
        "net.expert_bias",
    ]
    net_only_meta = ["net.q.lora_A.weight", "net.q.lora_B.weight", "net.expert_bias"]
    plan = plan_lora_overlay_keys(model_keys, net_only_meta, "net")
    assert plan["lora_keys"] == ["net.q.lora_A.weight", "net.q.lora_B.weight"]
    assert plan["extra_keys"] == ["net.expert_bias"]

    # Unconsumed extra key in filtered checkpoint fails by default.
    with pytest.raises(ValueError, match="unconsumed key"):
        plan_lora_overlay_keys(model_keys, [*net_only_meta, "net.unknown_trained_head.weight"], "net")

    # Full-model checkpoint overlay allowed only when explicitly opted in.
    full_plan = plan_lora_overlay_keys(
        model_keys,
        [*net_only_meta, "net.q.weight", "net.unknown_base_weight"],
        "net",
        allow_full_checkpoint_overlay=True,
    )
    assert full_plan["lora_keys"] == ["net.q.lora_A.weight", "net.q.lora_B.weight"]
    assert full_plan["extra_keys"] == ["net.expert_bias"]


def test_validate_overlay_lora_metadata_checks_alpha_and_rslora() -> None:
    model = _ToyPipeline(with_lora=True, rank=4, alpha=8.0, use_rslora=False)
    assert validate_overlay_lora_metadata(model.net, None, checkpoint_path="/net_only") is False

    good_marker = {
        "lora_metadata": {
            "rank": 4,
            "alpha": 8.0,
            "use_rslora": False,
            "adapter_modules": ["k_proj_moe_gen", "q_proj_moe_gen"],
        }
    }
    assert validate_overlay_lora_metadata(model.net, good_marker, checkpoint_path="/with_metadata") is True

    with pytest.raises(ValueError, match="LoRA alpha mismatch"):
        validate_overlay_lora_metadata(
            model.net,
            {"lora_metadata": {**good_marker["lora_metadata"], "alpha": 16.0}},
            checkpoint_path="/with_metadata",
        )
    with pytest.raises(ValueError, match="use_rslora mismatch"):
        validate_overlay_lora_metadata(
            model.net,
            {"lora_metadata": {**good_marker["lora_metadata"], "use_rslora": True}},
            checkpoint_path="/with_metadata",
        )


def test_dcp_roundtrip_net_only_fp32_to_bf16_net_ema_and_zero_rejection(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # 1. Save base EMA checkpoint (without LoRA).
    base_reg = _ToyPipeline(with_lora=False, dtype=torch.bfloat16)
    base_ema = _ToyPipeline(with_lora=False, dtype=torch.bfloat16)
    with torch.no_grad():
        for p in base_reg.net.parameters():
            p.fill_(0.125)
        for p in base_ema.net.parameters():
            p.fill_(0.25)
        base_reg.net.expert_bias.fill_(1.0)
        base_ema.net.expert_bias.fill_(2.5)
    base_sd = {f"net.{k}": v for k, v in base_reg.net.state_dict().items()}
    base_sd.update({f"net_ema.{k}": v for k, v in base_ema.net.state_dict().items()})
    base_dir = tmp_path / "base" / "model"
    dcp.save(base_sd, storage_writer=FileSystemWriter(str(base_dir)), no_dist=True)

    # Load base EMA into bf16 LoRA model skipping only "lora_".
    target = _ToyPipeline(with_lora=True, dtype=torch.bfloat16, rank=4, alpha=8.0)
    sd = ModelWrapper(target).state_dict()
    dcp.load(
        sd,
        storage_reader=dcp.FileSystemReader(str(base_dir)),
        planner=CustomLoadPlanner(load_ema_to_reg=True, keys_to_skip_loading=["lora_"]),
        no_dist=True,
    )
    assert lora_b_l2_norm(target.net) == 0.0
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    base_out = target.net.q_proj_moe_gen(x)

    # 2. fp32 trainable-only DCP holding net.* only (no completion marker -> metadata_verified=False).
    net_only_src = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with torch.no_grad():
        for name, p in net_only_src.net.named_parameters():
            if "lora_A" in name:
                p.fill_(0.5)
            elif "lora_B" in name:
                p.fill_(0.25)
        net_only_src.net.expert_bias.fill_(2.5)
    net_only_sd = {
        f"net.{k}": v for k, v in net_only_src.net.state_dict().items() if "lora_" in k or "expert_bias" in k
    }
    net_only_dir = tmp_path / "net_only_iter_000150"
    dcp.save(net_only_sd, storage_writer=FileSystemWriter(str(net_only_dir / "model")), no_dist=True)

    summary = load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(net_only_dir)), prefer_ema=True)
    assert summary.weights_source == "net"
    assert summary.lora_keys_loaded == 4
    assert summary.extra_keys_loaded == 1
    assert summary.metadata_verified is False
    assert summary.lora_b_l2_norm > 0.0
    mod = target.net.q_proj_moe_gen
    assert isinstance(mod, LoraInjectedLinear)
    assert mod.lora_A.weight.dtype == torch.bfloat16
    assert torch.allclose(target.net.other_linear.weight, torch.full_like(target.net.other_linear.weight, 0.25))
    overlay_out = mod(x)
    assert torch.allclose(overlay_out, base_out + 2.0 * mod.lora_B(mod.lora_A(x)), atol=1e-2, rtol=1e-2)

    # 3. Zero lora_B checkpoint is rejected unless allow_zero_lora_b=True.
    zero_sd = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in net_only_sd.items()}
    zero_dir = tmp_path / "zero_lora"
    dcp.save(zero_sd, storage_writer=FileSystemWriter(str(zero_dir / "model")), no_dist=True)
    with pytest.raises(RuntimeError, match="left all lora_B weights at zero"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(zero_dir)))

    # 4. Checkpoint with both net.* and net_ema.* plus lora_metadata -> prefer_ema=True picks net_ema.
    net_ema_sd = {k: v.clone().fill_(0.125) for k, v in net_only_sd.items()}
    net_ema_sd.update({k.replace("net.", "net_ema."): v.clone().fill_(0.75) for k, v in net_only_sd.items()})
    net_ema_dir = tmp_path / "net_ema_iter_000006000"
    dcp.save(net_ema_sd, storage_writer=FileSystemWriter(str(net_ema_dir / "model")), no_dist=True)
    (net_ema_dir / COMPLETION_MARKER).write_text(
        json.dumps(
            {
                "components": ["model"],
                "world_size": 1,
                "lora_metadata": {
                    "rank": 4,
                    "alpha": 8.0,
                    "use_rslora": False,
                    "adapter_modules": ["k_proj_moe_gen", "q_proj_moe_gen"],
                },
            }
        )
    )
    net_ema_summary = load_lora_dcp_overlay(
        target, LoRAOverlayConfig(checkpoint_path=str(net_ema_dir)), prefer_ema=True
    )
    assert net_ema_summary.weights_source == "net_ema"
    assert net_ema_summary.metadata_verified is True
    assert torch.allclose(mod.lora_B.weight, torch.full_like(mod.lora_B.weight, 0.75))


def test_overlay_marker_read_error_is_raised_instead_of_skipping_the_metadata_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The marker records alpha=12 and the model is built with alpha=8. A readable marker refuses the load; a
    marker that cannot be read must not turn into "no metadata", which would load the adapters unverified."""
    from cosmos_framework.runtime.io import easy_io

    adapter_src = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=12.0)
    with torch.no_grad():
        for name, p in adapter_src.net.named_parameters():
            if "lora_" in name:
                p.fill_(0.5)
    adapter_sd = {f"net.{k}": v for k, v in adapter_src.net.state_dict().items() if "lora_" in k or "expert_bias" in k}
    adapter_dir = tmp_path / "adapter_iter_000000025"
    dcp.save(adapter_sd, storage_writer=FileSystemWriter(str(adapter_dir / "model")), no_dist=True)
    (adapter_dir / COMPLETION_MARKER).write_text(
        json.dumps(
            {
                "components": ["model"],
                "world_size": 1,
                "lora_metadata": {
                    "rank": 4,
                    "alpha": 12.0,
                    "use_rslora": False,
                    "adapter_modules": ["k_proj_moe_gen", "q_proj_moe_gen"],
                },
            }
        )
    )

    target = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with pytest.raises(ValueError, match="LoRA alpha mismatch"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(adapter_dir)))

    def failing_exists(*args: object, **kwargs: object) -> bool:
        raise ConnectionError("simulated object-store failure while reading checkpoint_complete.json")

    monkeypatch.setattr(easy_io, "exists", failing_exists)
    with pytest.raises(ConnectionError, match="simulated object-store failure"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(adapter_dir)))
    assert lora_b_l2_norm(target.net) == 0.0  # nothing was loaded


def test_end_to_end_write_filter_save_paired_with_inference_overlay_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save/load pairing: save via DistributedCheckpointer(model_save_key_filter) and load via overlay."""
    base_dir = tmp_path / "base" / "iter_000000100"
    base_model = _ToyPipeline(with_lora=False, with_ema=True, dtype=torch.float32)
    with torch.no_grad():
        for p in base_model.net.parameters():
            p.fill_(0.125)
        assert base_model.net_ema is not None
        for p in base_model.net_ema.parameters():
            p.fill_(0.375)
        base_model.net_ema.expert_bias.fill_(1.5)
    (base_dir / "model").mkdir(parents=True)
    dcp.save(
        ModelWrapper(base_model).state_dict(), storage_writer=FileSystemWriter(str(base_dir / "model")), no_dist=True
    )

    train_model = _ToyPipeline(with_lora=True, with_ema=True, dtype=torch.float32, rank=4, alpha=12.0)
    opt = torch.optim.SGD([p for p in train_model.parameters() if p.requires_grad], lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    scaler = SimpleNamespace(state_dict=lambda: {"scale": 1.0}, load_state_dict=lambda s: None)

    monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
    checkpointer = dcp_module.DistributedCheckpointer(
        CheckpointConfig(
            load_path=str(base_dir),
            load_training_state=False,
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            model_save_key_filter=["lora_", "expert_bias"],
            dcp_async_mode_enabled=False,
        ),
        JobConfig(project="t", group="t", name="t"),
        callbacks=None,
        disable_async=True,
    )
    checkpointer._local_dirname = str(tmp_path / "train_run" / "checkpoints")
    Path(checkpointer.save_dirname).mkdir(parents=True, exist_ok=True)
    assert checkpointer.load(train_model, opt, sched, scaler) == 0

    with torch.no_grad():
        train_model.net.q_proj_moe_gen.lora_A.weight.fill_(0.25)
        train_model.net.q_proj_moe_gen.lora_B.weight.fill_(0.5)
        assert train_model.net_ema is not None
        train_model.net_ema.q_proj_moe_gen.lora_A.weight.fill_(0.5)
        train_model.net_ema.q_proj_moe_gen.lora_B.weight.fill_(0.75)
        train_model.net_ema.expert_bias.fill_(4.0)

    checkpointer.save(train_model, opt, sched, scaler, iteration=25)
    saved_iter_dir = tmp_path / "train_run" / "checkpoints" / "iter_000000025"

    # Now load base EMA + overlay the saved filtered checkpoint into an inference model (no EMA module).
    infer_model = _ToyPipeline(with_lora=True, with_ema=False, dtype=torch.bfloat16, rank=4, alpha=12.0)
    sd = ModelWrapper(infer_model).state_dict()
    dcp.load(
        sd,
        storage_reader=dcp.FileSystemReader(str(base_dir / "model")),
        planner=CustomLoadPlanner(load_ema_to_reg=True, keys_to_skip_loading=["lora_"]),
        no_dist=True,
    )
    base_fp = dcp_module.compute_dcp_checkpoint_fingerprint(str(base_dir))
    # Omitting base_checkpoint_path on a fingerprinted filtered checkpoint refuses to bypass fingerprint check.
    with pytest.raises(ValueError, match="Cannot verify LoRA base_checkpoint_fingerprint"):
        load_lora_dcp_overlay(infer_model, LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)), prefer_ema=True)

    # Unbracketed standalone call checks on-disk base fingerprint and marks base_verified=False.
    summary = load_lora_dcp_overlay(
        infer_model,
        LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)),
        base_checkpoint_path=str(base_dir / "model"),
        base_load_ema_to_reg=True,
        prefer_ema=True,
    )
    assert summary.weights_source == "net_ema"
    assert summary.metadata_verified is True
    assert summary.base_verified is False
    assert torch.allclose(
        infer_model.net.other_linear.weight, torch.full_like(infer_model.net.other_linear.weight, 0.375)
    )
    assert torch.allclose(
        infer_model.net.q_proj_moe_gen.lora_B.weight,
        torch.full_like(infer_model.net.q_proj_moe_gen.lora_B.weight, 0.75),
    )
    assert torch.allclose(infer_model.net.expert_bias, torch.full_like(infer_model.net.expert_bias, 4.0))

    # Wrong alpha on inference model is caught by COMPLETION_MARKER lora_metadata written by the filtered save.
    wrong_alpha_model = _ToyPipeline(with_lora=True, with_ema=False, dtype=torch.bfloat16, rank=4, alpha=32.0)
    with pytest.raises(ValueError, match="LoRA alpha mismatch"):
        load_lora_dcp_overlay(
            wrong_alpha_model,
            LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)),
            base_checkpoint_path=str(base_dir / "model"),
            base_load_ema_to_reg=True,
            base_checkpoint_fingerprint=base_fp,
        )

    # Same base + bracketed fingerprint + matching EMA namespace passes with base_verified=True.
    matching_base_summary = load_lora_dcp_overlay(
        infer_model,
        LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)),
        base_checkpoint_path=str(base_dir / "model"),
        base_load_ema_to_reg=True,
        base_checkpoint_fingerprint=base_fp,
        prefer_ema=True,
    )
    assert matching_base_summary.metadata_verified is True
    assert matching_base_summary.base_verified is True

    wrong_ema_model = _ToyPipeline(with_lora=True, with_ema=False, dtype=torch.bfloat16, rank=4, alpha=12.0)
    with pytest.raises(ValueError, match="LoRA base weight namespace mismatch"):
        load_lora_dcp_overlay(
            wrong_ema_model,
            LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)),
            base_checkpoint_path=str(base_dir / "model"),
            base_load_ema_to_reg=False,
            prefer_ema=False,
        )
    assert lora_b_l2_norm(wrong_ema_model.net) == 0.0

    wrong_base_model = _ToyPipeline(with_lora=True, with_ema=False, dtype=torch.bfloat16, rank=4, alpha=12.0)
    other_base = tmp_path / "base" / "iter_000000200"
    with pytest.raises(ValueError, match="LoRA base checkpoint mismatch"):
        load_lora_dcp_overlay(
            wrong_base_model,
            LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir)),
            base_checkpoint_path=str(other_base / "model"),
            base_load_ema_to_reg=True,
            prefer_ema=True,
        )
    assert lora_b_l2_norm(wrong_base_model.net) == 0.0

    # Programmatic escape hatch permits overlaying onto a relocated/mirrored base copy.
    relocated_summary = load_lora_dcp_overlay(
        wrong_base_model,
        LoRAOverlayConfig(checkpoint_path=str(saved_iter_dir), allow_base_checkpoint_mismatch=True),
        base_checkpoint_path=str(other_base / "model"),
        base_load_ema_to_reg=True,
        prefer_ema=True,
    )
    assert relocated_summary.lora_b_l2_norm > 0.0
    assert relocated_summary.base_verified is False


def test_validate_overlay_base_checkpoint_preserves_s3_keys_and_handles_local_and_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = {
        "base_checkpoint_path": "s3://bucket/exp/checkpoints/iter_000352000/",
        "base_load_ema_to_reg": True,
        "base_checkpoint_fingerprint": "sha256:s3-base",
    }
    assert (
        validate_overlay_base_checkpoint(
            marker,
            base_checkpoint_path="s3://bucket/exp/checkpoints/iter_000352000/model/",
            base_load_ema_to_reg=True,
            current_base_fingerprint="sha256:s3-base",
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
        is True
    )
    # Legacy marker without base_checkpoint_fingerprint loads cleanly while marking base_verified=False.
    assert (
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": "s3://bucket/exp/checkpoints/iter_000352000/", "base_load_ema_to_reg": True},
            base_checkpoint_path="s3://bucket/exp/checkpoints/iter_000352000/model/",
            base_load_ema_to_reg=True,
            current_base_fingerprint="sha256:s3-base",
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
        is False
    )
    # Interior empty S3 segments (including before /model) identify different object keys and must not collapse.
    for distinct_base in (
        "s3://bucket//exp/checkpoints/iter_000352000/model/",
        "s3://bucket/exp/checkpoints/iter_000352000//model",
    ):
        with pytest.raises(ValueError, match="LoRA base checkpoint mismatch"):
            validate_overlay_base_checkpoint(
                marker,
                base_checkpoint_path=distinct_base,
                base_load_ema_to_reg=True,
                checkpoint_path="s3://bucket/lora/iter_000060",
            )
    # Warm-start K/V conversion recorded in marker is rejected even when base_checkpoint_path is None or EMA key absent.
    kv_conv_marker = {
        "base_checkpoint_path": "s3://bucket/exp/checkpoints/iter_000352000/",
        "base_kv_conversion": {"kv_init": None, "expanded_kv_heads": True, "initialized_kv_deltas": False},
    }
    for base_arg, ema_arg in (
        ("s3://bucket/exp/checkpoints/iter_000352000/model", True),
        (None, None),
        ("s3://bucket/exp/checkpoints/iter_000352000/model", None),
    ):
        with pytest.raises(ValueError, match="warm-start K/V conversion"):
            validate_overlay_base_checkpoint(
                kv_conv_marker,
                base_checkpoint_path=base_arg,
                base_load_ema_to_reg=ema_arg,
                checkpoint_path="s3://bucket/lora/iter_000060",
            )
    # Same base path but regular vs EMA weights mismatch must be rejected.
    with pytest.raises(ValueError, match="LoRA base weight namespace mismatch"):
        validate_overlay_base_checkpoint(
            marker,
            base_checkpoint_path="s3://bucket/exp/checkpoints/iter_000352000/model",
            base_load_ema_to_reg=False,
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
    # Relative vs absolute local base path resolves to the same directory.
    monkeypatch.chdir(tmp_path)
    assert (
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": "base/iter_1", "base_checkpoint_fingerprint": "sha256:local-base"},
            base_checkpoint_path=str(tmp_path / "base" / "iter_1" / "model"),
            current_base_fingerprint="sha256:local-base",
            checkpoint_path="./lora/iter_2",
        )
        is True
    )
    # Safetensors base directory named /model must not strip /model to falsely match its parent.
    with pytest.raises(ValueError, match="LoRA base checkpoint mismatch"):
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": "/base"},
            base_checkpoint_path="/base/model",
            base_is_safetensors=True,
            checkpoint_path="./lora/iter_2",
        )
    # Malformed base_checkpoint_path or base_load_ema_to_reg raises ValueError instead of skipping verification.
    with pytest.raises(ValueError, match="Malformed base_checkpoint_path"):
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": ["bad"]},
            base_checkpoint_path="/base/iter_1/model",
            checkpoint_path="./lora/iter_2",
        )
    with pytest.raises(ValueError, match="Malformed base_load_ema_to_reg"):
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": "/base/iter_1", "base_load_ema_to_reg": "true"},
            base_checkpoint_path="/base/iter_1/model",
            base_load_ema_to_reg=True,
            checkpoint_path="./lora/iter_2",
        )
    assert (
        validate_overlay_base_checkpoint(
            {"components": ["model"]},
            base_checkpoint_path="s3://bucket/exp/checkpoints/iter_000352000/model",
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
        is False
    )
    assert (
        validate_overlay_base_checkpoint(
            {"base_checkpoint_path": "s3://bucket/exp/checkpoints/iter_000352000/", "base_load_ema_to_reg": True},
            base_checkpoint_path=None,
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
        is False
    )
    with pytest.raises(ValueError, match="Cannot verify LoRA base_checkpoint_fingerprint"):
        validate_overlay_base_checkpoint(
            marker,
            base_checkpoint_path=None,
            checkpoint_path="s3://bucket/lora/iter_000060",
        )
    # Missing base_checkpoint_path in marker still enforces recorded base_load_ema_to_reg and fingerprint.
    with pytest.raises(ValueError, match="LoRA base weight namespace mismatch"):
        validate_overlay_base_checkpoint(
            {"base_checkpoint_fingerprint": "sha256:s3-base", "base_load_ema_to_reg": False},
            base_checkpoint_path="/base/iter_1/model",
            base_load_ema_to_reg=True,
            current_base_fingerprint="sha256:s3-base",
            checkpoint_path="/lora/iter_2",
        )


def test_local_overlay_reader_uses_framework_restricted_reader_and_rejects_unallowlisted_metadata(
    tmp_path: Path,
) -> None:
    """Local overlay reads must use checkpoint.storage.filesystem.FileSystemReader (allow-listed unpickling)."""
    import collections
    import pickle

    from cosmos_framework.checkpoint.lora_overlay import _open_overlay_storage_reader
    from cosmos_framework.checkpoint.storage.filesystem import (
        FileSystemReader as FrameworkFileSystemReader,
    )

    model_dir = tmp_path / "iter_000000001" / "model"
    model_dir.mkdir(parents=True)
    reader = _open_overlay_storage_reader(str(model_dir), None)
    assert isinstance(reader, FrameworkFileSystemReader)

    (model_dir / ".metadata").write_bytes(pickle.dumps(collections.Counter({"a": 1})))
    with pytest.raises(ValueError, match=r"forbidden global collections\.Counter") as direct_exc:
        reader.read_metadata()
    assert isinstance(direct_exc.value.__cause__, pickle.UnpicklingError)

    target = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with pytest.raises(ValueError, match=r"forbidden global collections\.Counter") as overlay_exc:
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(model_dir.parent)))
    assert isinstance(overlay_exc.value.__cause__, pickle.UnpicklingError)


def test_alias_named_model_and_mid_read_adapter_replacement_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers @vincentz follow-ups: (1) alias resolving to an iteration directory literally named 'model'
    must not strip '/model' a second time; (2) replacing the adapter between reading its completion marker
    and finishing dcp.load must fail instead of reporting stale metadata as verified."""
    from cosmos_framework.checkpoint import dcp as dcp_module
    from cosmos_framework.checkpoint.lora_overlay import capture_verified_base_fingerprint

    # 1. Symlink alias pointing to a real iteration dir literally named 'model' holding SAVING_MARKER.
    real_iter_named_model = tmp_path / "real" / "model"
    base_src = _ToyPipeline(with_lora=False, dtype=torch.float32)
    dcp.save(
        dcp_module.ModelWrapper(base_src).state_dict(),
        storage_writer=FileSystemWriter(str(real_iter_named_model / "model")),
        no_dist=True,
    )
    (real_iter_named_model / dcp_module.SAVING_MARKER).write_text("{}")
    alias = tmp_path / "base_alias"
    alias.symlink_to(real_iter_named_model)
    resolved_iter, resolved_model = dcp_module.resolve_dcp_iter_and_model_dirs(str(alias))
    assert resolved_iter == str(real_iter_named_model.resolve())
    assert resolved_model == str((real_iter_named_model / "model").resolve())
    with pytest.raises(RuntimeError, match=dcp_module.SAVING_MARKER):
        capture_verified_base_fingerprint(resolved_iter, model_dir=resolved_model, strip_model_suffix=False)

    # 2. Replacing the adapter checkpoint in place between completion-marker read and dcp.load fails loudly.
    src_a = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    src_b = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with torch.no_grad():
        for name, p in src_a.net.named_parameters():
            if "lora_" in name:
                p.fill_(0.25)
        for name, p in src_b.net.named_parameters():
            if "lora_" in name:
                p.fill_(0.9)
    sd_a = {f"net.{k}": v for k, v in src_a.net.state_dict().items() if "lora_" in k or "expert_bias" in k}
    sd_b = {f"net.{k}": v for k, v in src_b.net.state_dict().items() if "lora_" in k or "expert_bias" in k}

    adapter_dir = tmp_path / "swapped_adapter"
    dcp.save(sd_a, storage_writer=FileSystemWriter(str(adapter_dir / "model")), no_dist=True)
    orig_dcp_load = dcp.load
    swapped = {"done": False}

    def _swap_during_load(*args: object, **kwargs: object) -> object:
        if not swapped["done"]:
            swapped["done"] = True
            # Replace adapter checkpoint in place right before reading its tensors.
            dcp.save(sd_b, storage_writer=FileSystemWriter(str(adapter_dir / "model")), no_dist=True)
        return orig_dcp_load(*args, **kwargs)

    monkeypatch.setattr(dcp, "load", _swap_during_load)
    target = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with pytest.raises(RuntimeError, match="changed during load"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(adapter_dir)))


def test_plan_and_load_reject_matching_full_model_overlay_and_incomplete_or_nonfinite_checkpoints(
    tmp_path: Path,
) -> None:
    from cosmos_framework.checkpoint.dcp import DELETING_MARKER, SAVING_MARKER

    # 1. Full checkpoint with matching architecture must be rejected by default (no silent base overwrite),
    #    while bidirectional filter verification & source-qualified EMA extra keys work cleanly.
    full_keys = [
        "net.q_proj_moe_gen.weight",
        "net.q_proj_moe_gen.lora_A.weight",
        "net.q_proj_moe_gen.lora_B.weight",
        "net.other_linear.weight",
        "net.expert_bias",
    ]
    with pytest.raises(ValueError, match="frozen base parameter"):
        plan_lora_overlay_keys(full_keys, full_keys, "net", allow_full_checkpoint_overlay=False)
    allowed_plan = plan_lora_overlay_keys(full_keys, full_keys, "net", allow_full_checkpoint_overlay=True)
    assert allowed_plan["extra_keys"] == ["net.expert_bias"]
    assert "net.q_proj_moe_gen.weight" not in allowed_plan["selected_keys"]

    # Bidirectional filter check: missing expected filtered key or contradictory filter must fail.
    with pytest.raises(ValueError, match="missing 1 key\\(s\\) required by recorded model_save_key_filter"):
        plan_lora_overlay_keys(
            full_keys,
            ["net.q_proj_moe_gen.lora_A.weight", "net.q_proj_moe_gen.lora_B.weight"],
            "net",
            expected_key_filter=["lora_", "expert_bias"],
        )
    with pytest.raises(ValueError, match="outside recorded model_save_key_filter"):
        plan_lora_overlay_keys(
            full_keys,
            ["net.q_proj_moe_gen.lora_A.weight", "net.q_proj_moe_gen.lora_B.weight", "net.expert_bias"],
            "net",
            expected_key_filter=["expert_bias"],
        )
    # Source-qualified EMA filter exempts net_ema.other_linear.weight cleanly (R2-3).
    ema_plan = plan_lora_overlay_keys(
        full_keys,
        [
            "net_ema.q_proj_moe_gen.lora_A.weight",
            "net_ema.q_proj_moe_gen.lora_B.weight",
            "net_ema.other_linear.weight",
        ],
        "net_ema",
        expected_key_filter=["lora_", "net_ema.other_linear.weight"],
        disallowed_base_keys={"net.q_proj_moe_gen.weight", "net.other_linear.weight"},
    )
    assert ema_plan["extra_keys"] == ["net.other_linear.weight"]

    # Bare "model" relative path resolves to parent iteration directory (M8), and missing "model" in components fails.
    bare_iter = tmp_path / "bare_iter"
    (bare_iter / "model").mkdir(parents=True)
    prev_cwd = os.getcwd()
    try:
        os.chdir(bare_iter)
        assert iteration_dir_from_model_dir("model") == str(bare_iter)
    finally:
        os.chdir(prev_cwd)

    # 2. Malformed lora_metadata raises ValueError (never silently accepted).
    target = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    for bad_meta in (
        {},
        None,
        {"rank": 4.5, "alpha": 8.0, "use_rslora": False, "adapter_modules": ["k_proj_moe_gen", "q_proj_moe_gen"]},
        {"rank": 4, "alpha": 8.0, "use_rslora": "false", "adapter_modules": ["k_proj_moe_gen", "q_proj_moe_gen"]},
    ):
        with pytest.raises(ValueError, match="Malformed lora_metadata"):
            validate_overlay_lora_metadata(
                target.net,
                {"lora_metadata": bad_meta},
                checkpoint_path="/bad_meta",
            )

    # 3. Saving / deleting markers reject overlay load before reading shards.
    src = _ToyPipeline(with_lora=True, dtype=torch.float32, rank=4, alpha=8.0)
    with torch.no_grad():
        for name, p in src.net.named_parameters():
            if "lora_" in name:
                p.fill_(0.5)
    adapter_sd = {f"net.{k}": v for k, v in src.net.state_dict().items() if "lora_" in k or "expert_bias" in k}
    for marker_name in (SAVING_MARKER, DELETING_MARKER):
        dirty_dir = tmp_path / f"dirty_{marker_name}"
        dcp.save(adapter_sd, storage_writer=FileSystemWriter(str(dirty_dir / "model")), no_dist=True)
        (dirty_dir / marker_name).write_text("{}")
        with pytest.raises(RuntimeError, match=marker_name):
            load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(dirty_dir)))

    # 4. Non-finite lora_B weights are always rejected (even with allow_zero_lora_b=True).
    nan_sd = {k: (torch.full_like(v, float("nan")) if "lora_B" in k else v) for k, v in adapter_sd.items()}
    nan_dir = tmp_path / "nan_lora"
    dcp.save(nan_sd, storage_writer=FileSystemWriter(str(nan_dir / "model")), no_dist=True)
    with pytest.raises(RuntimeError, match="non-finite lora_B L2 norm"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(nan_dir), allow_zero_lora_b=True))

    # 5. Legacy checkpoint without model_save_key_filter containing an ordinary non-LoRA base parameter
    #    (net.other_linear.weight) must be rejected by default without overwriting the loaded base.
    with torch.no_grad():
        target.net.other_linear.weight.fill_(0.25)
    base_overwrite_sd = {
        **adapter_sd,
        "net.other_linear.weight": torch.full_like(src.net.other_linear.weight, 9.0),
    }
    base_overwrite_dir = tmp_path / "legacy_base_overwrite"
    dcp.save(base_overwrite_sd, storage_writer=FileSystemWriter(str(base_overwrite_dir / "model")), no_dist=True)
    with pytest.raises(ValueError, match="frozen base parameter"):
        load_lora_dcp_overlay(target, LoRAOverlayConfig(checkpoint_path=str(base_overwrite_dir)))
    assert torch.allclose(target.net.other_linear.weight, torch.full_like(target.net.other_linear.weight, 0.25))
