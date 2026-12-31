# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reinitialize a collapsed layer's regular gen post-attention RMSNorm weight (and optionally its MoE router gate) on warm start."""

from __future__ import annotations

import re
from collections.abc import Sequence

import torch
from typing_extensions import override

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


def _require_mot_pipeline(model: PipelineBase) -> MoTPipeline:
    if not isinstance(model, MoTPipeline):
        raise TypeError(f"PostAttentionNormWarmStart requires MoTPipeline, got {type(model).__name__}")
    return model


class PostAttentionNormWarmStart(Callback):
    """Reinitialize regular ``post_attention_layernorm_moe_gen.weight`` on warm start, with optional norm freeze and router gate reinit; same-job resumes stay intact."""

    source_checkpoint: str | None
    target_layer: int
    neighbor_layers: tuple[int, ...]
    freeze: bool
    reinit_gate: bool
    gate_init_std: float
    gate_init_seed: int

    def __init__(
        self,
        target_layer: int,
        neighbor_layers: Sequence[int],
        source_checkpoint: str | None = None,
        freeze: bool = False,
        reinit_gate: bool = False,
        gate_init_std: float = 0.001,
        gate_init_seed: int = 0,
    ) -> None:
        super().__init__()
        resolved_neighbors = tuple(int(layer) for layer in neighbor_layers)
        if not resolved_neighbors:
            raise ValueError("neighbor_layers must not be empty")
        if int(target_layer) in resolved_neighbors:
            raise ValueError(
                f"target_layer {target_layer} must not appear in neighbor_layers {list(resolved_neighbors)}"
            )
        if float(gate_init_std) <= 0.0:
            raise ValueError(f"gate_init_std must be positive, got {gate_init_std}")
        self.source_checkpoint = source_checkpoint.rstrip("/") if source_checkpoint is not None else None
        self.target_layer = int(target_layer)
        self.neighbor_layers = resolved_neighbors
        self.freeze = bool(freeze)
        self.reinit_gate = bool(reinit_gate)
        self.gate_init_std = float(gate_init_std)
        self.gate_init_seed = int(gate_init_seed)

    def _expected_warm_start_path(self) -> str | None:
        if self.source_checkpoint is not None:
            return self.source_checkpoint
        config = getattr(self, "config", None)
        ckpt_cfg = getattr(config, "checkpoint", None)
        load_path = getattr(ckpt_cfg, "load_path", None)
        if not load_path:
            return None
        resolved = str(load_path).rstrip("/")
        load_store = getattr(ckpt_cfg, "load_from_object_store", None)
        if load_store is not None and getattr(load_store, "enabled", False) and not resolved.startswith("s3://"):
            resolved = f"s3://{load_store.bucket}/{resolved}"
        return resolved

    def _is_same_job_resume(self) -> bool:
        trainer = getattr(self, "trainer", None)
        checkpointer = getattr(trainer, "checkpointer", None)
        return getattr(checkpointer, "resumed_checkpoint_path", None) is not None

    def _freeze_target_norm(self, model: PipelineBase, *, iteration: int | None = None) -> None:
        if not self.freeze:
            return
        mot_pipeline = _require_mot_pipeline(model)
        was_trainable = mot_pipeline.freeze_post_attention_norm(target_layer=self.target_layer)
        if was_trainable:
            suffix = f" at iteration {iteration}" if iteration is not None else ""
            log.info(
                f"Froze net.language_model.model.layers.{self.target_layer}.post_attention_layernorm_moe_gen.weight{suffix}"
            )

    @override
    def on_optimizer_init_end(self) -> None:
        if not self.freeze:
            return
        trainer = getattr(self, "trainer", None)
        executor = getattr(trainer, "executor", None)
        pipeline = getattr(executor, "pipeline", None)
        if pipeline is not None:
            self._freeze_target_norm(pipeline)

    @override
    @torch.no_grad()
    def on_load_checkpoint_end(
        self, model: PipelineBase, iteration: int = 0, checkpoint_path: str | None = None
    ) -> None:
        # Freeze before Trainer creates any DDP wrapper (which happens after checkpointer.load)
        # while still running after optimizer construction so DCP optimizer state remains aligned.
        self._freeze_target_norm(model, iteration=iteration)
        if self._is_same_job_resume():
            return
        expected_source = self._expected_warm_start_path()
        if checkpoint_path is None or expected_source is None:
            return
        loaded = checkpoint_path.rstrip("/")
        # DCP can expand a run directory to its latest iteration or epoch checkpoint.
        if (
            loaded != expected_source
            and re.fullmatch(re.escape(expected_source) + r"/+checkpoints/(?:iter_\d{9}|epoch_\d+)", loaded) is None
        ):
            return
        mot_pipeline = _require_mot_pipeline(model)
        mot_pipeline.warm_start_post_attention_norm(
            target_layer=self.target_layer,
            neighbor_layers=self.neighbor_layers,
        )
        log.info(
            f"Reinitialized net.language_model.model.layers.{self.target_layer}.post_attention_layernorm_moe_gen.weight "
            f"from neighbor layers {self.neighbor_layers} at warm-start checkpoint {expected_source}"
        )
        if self.reinit_gate:
            reset_expert_bias = mot_pipeline.reinit_moe_gen_gate(
                target_layer=self.target_layer,
                std=self.gate_init_std,
                seed=self.gate_init_seed,
            )
            log.info(
                f"Reinitialized net.language_model.model.layers.{self.target_layer}.mlp_moe_gen.gate.weight "
                f"(std={self.gate_init_std}, seed={self.gate_init_seed}, reset_expert_bias={reset_expert_bias}) "
                f"at warm-start checkpoint {expected_source}"
            )

    @override
    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        self._freeze_target_norm(model, iteration=iteration)
