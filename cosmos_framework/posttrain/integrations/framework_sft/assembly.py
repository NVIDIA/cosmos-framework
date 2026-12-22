# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Assemble a posttrain recipe around the canonical framework training owners."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.callbacks.base import ConfirmAsyncCheckpoint
from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core.config import JobConfig
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerExecutorConfig,
    ReasonerPipelineConfig,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline
from cosmos_framework.posttrain.checkpoint.io import resolve_run_ts
from cosmos_framework.posttrain.config.build import (
    build_backbone,
    build_optimizer,
    build_sft_lr_scheduler,
    resolve_pdims,
    resolve_policy_parallelism,
    resolve_precision,
    select_policy_backend,
)
from cosmos_framework.posttrain.config.rl import continuation_optimizer_identity, require_full_emergency_plan
from cosmos_framework.posttrain.config.sft import SFTConfig
from cosmos_framework.posttrain.data.packer.sft import build_sft_packer
from cosmos_framework.posttrain.entrypoints.sft import held_out_census, sft_policy_source, validate_config
from cosmos_framework.posttrain.integrations.framework_sft.callbacks import (
    SFTCheckpointArchiveCallback,
    SFTMetricsCallback,
    SFTStateCallback,
    SFTTerminationCallback,
    plain_identity,
)
from cosmos_framework.posttrain.integrations.framework_sft.data import ReasonerSFTLoader
from cosmos_framework.posttrain.integrations.framework_sft.loss import token_cross_entropy
from cosmos_framework.posttrain.integrations.framework_sft.model import ReasonerModelAdapter
from cosmos_framework.posttrain.roles.env.sft import build_sft_env
from cosmos_framework.posttrain.utils.dist import broadcast_from_rank0, rank_identical, run_rank_converged
from cosmos_framework.posttrain.utils.object_store import build_s3_client

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import TrainingConfig


def make_optimizer(model: ReasonerModelAdapter, optimizer_config: Any) -> OptimizersContainer:
    optimizer = build_optimizer(model.model, optimizer_config)
    return OptimizersContainer.from_optimizers(model.model, [optimizer])


def make_scheduler(optimizer: OptimizersContainer, optimizer_config: Any, schedule: Any, max_steps: int) -> Any:
    scheduler = build_sft_lr_scheduler(optimizer.optimizers[0], optimizer_config, schedule, max_steps)
    return scheduler or torch.optim.lr_scheduler.LambdaLR(optimizer.optimizers[0], lambda _step: 1.0)


def validate_framework_recipe(config: Any) -> SFTConfig:
    if config.rl.optimizer.checkpoint_master_weights:
        # The framework trainer checkpoints the optimizer itself and never reads the marker that tells LLMTrainer
        # whether a checkpoint carries FusedAdam masters.
        raise ValueError("Framework SFT does not support optimizer.checkpoint_master_weights")
    rl = validate_config(config)
    # This standalone entry never reads rl.trainer_backend; the framework trainer is selected by the entry itself,
    # so an explicit backend here is a silent no-op at best and a mistaken route at worst.
    if rl.trainer_backend != "posttrain":
        raise ValueError(
            f"entrypoints.sft_framework ignores rl.trainer_backend={rl.trainer_backend!r}; the embedded route is "
            "`python -m cosmos_framework.posttrain.entrypoints.sft ... rl.trainer_backend=framework`"
        )
    if rl.checkpoint_format != "dcp":
        raise ValueError("Framework SFT uses framework DCP; set rl.checkpoint_format=dcp explicitly")
    # rl.ce_backend='fused' is the HF dense Qwen3.5 root binding (model/fused_ce.py); the native builders return
    # logits only, and SFTConfig already refuses the fused backend together with MoE load balancing.
    if rl.ce_backend == "fused" and select_policy_backend(config).backend != "hf":
        raise ValueError(
            "Framework SFT ce_backend='fused' requires model_backend='hf' (the dense Qwen3.5 root binding)"
        )
    if getattr(rl, "init_from", ""):
        raise ValueError("Framework SFT does not support an init_from overlay")
    # With the local primary store, rl.upload archives it and keep_* prune it after archiving, as in the
    # existing entry (SFTCheckpointArchiveCallback). An object-store primary maps onto the framework's
    # direct DCP writes (checkpoint.save_to_object_store) under the same three rules the existing
    # checkpoint manager applies to direct mode: no secondary archive, no local retention, and (below)
    # DCP only. The framework derives the object key from the job path, so a custom prefix has no home.
    if uses_object_store(rl):
        if str(rl.checkpoint_store.prefix):
            raise ValueError(
                "Framework SFT writes object-store checkpoints under <project>/<group>/<name>/<run_ts>/checkpoints; "
                "leave rl.checkpoint_store.prefix empty"
            )
        if bool(getattr(rl.upload, "enabled", False)):
            raise ValueError(
                "checkpoint_store.backend='object_store' is mutually exclusive with upload.enabled=true; "
                "rl.upload archives a local-primary checkpoint"
            )
        if int(rl.keep_model_last) > 0 or (rl.keep_optim_last is not None and int(rl.keep_optim_last) > 0):
            raise ValueError(
                "checkpoint_store.backend='object_store' requires keep_optim_last=0 and keep_model_last=0; "
                "remote retention is unsupported"
            )
    if set(rl.checkpoint_components) != {"model", "optimizer", "training_state"}:
        raise ValueError("Framework SFT requires the complete training checkpoint components")
    # A termination trigger ends the loop at the step boundary and the trainer's end-of-training save
    # writes the full plan (SFTTerminationCallback), so the "run" plan cannot be honoured here.
    require_full_emergency_plan(
        rl,
        algorithm="framework SFT",
        reason="the framework trainer's end-of-training save after a termination trigger always writes the full "
        "plan (integrations/framework_sft/callbacks.py::SFTTerminationCallback)",
    )
    if rl.moe_lbl_method not in {"local", "global"}:
        raise ValueError("Framework SFT preserves the local/global MoE objectives")
    if rl.single_epoch:
        raise ValueError(
            "Standalone entrypoints.sft_framework does not support rl.single_epoch=True; "
            "use entrypoints.sft with rl.trainer_backend='framework'"
        )
    return rl


def uses_object_store(rl: SFTConfig) -> bool:
    """Whether the recipe selects the object store as its primary checkpoint store."""
    return str(getattr(rl.checkpoint_store, "backend", "local")) == "object_store"


def name_dir(config: Any) -> str:
    """Use the framework writer's directory before the run timestamp is appended."""
    return config.job.path_local


def resolve_framework_run_ts(config: Any, rl: SFTConfig) -> str:
    """The run-attempt timestamp that becomes the last segment of the framework job directory.

    Mirrors the existing entry's ``<name>/<run_ts>/checkpoints`` layout so evaluation tooling and the two
    entries' outputs stay interchangeable. An explicit ``rl.run_ts`` is adopted; ``rl.resume=auto`` continues
    the newest existing attempt (the framework then resumes from its ``latest_checkpoint.txt``); ``off`` and an
    explicit checkpoint path mint a fresh attempt (the path is warm-loaded with its full training state). A
    name directory that already holds a flat ``checkpoints/`` keeps the flat layout. With an object-store
    primary the bucket, not the local output tree, holds the checkpoints, so ``auto`` adopts the newest
    attempt prefix found there: a requeue on a host without the previous local directories must not mint a
    new timestamp and silently train from scratch. Call on rank 0 and broadcast: ranks must not mint
    timestamps independently.
    """
    if rl.run_ts:
        return str(rl.run_ts)
    request = "auto" if str(rl.resume) == "auto" else "off"
    if request == "auto" and uses_object_store(rl):
        remote = newest_remote_attempt(config, rl)
        if remote:
            return remote
    return resolve_run_ts(name_dir(config), request)


def remote_prefix_occupied(rl: SFTConfig, prefix: str) -> bool:
    """Whether any object exists under ``s3://<checkpoint_store.bucket>/<prefix>``."""
    client = build_s3_client(str(rl.checkpoint_store.credentials))
    response = client.list_objects_v2(Bucket=str(rl.checkpoint_store.bucket), Prefix=prefix, MaxKeys=1)
    return int(response.get("KeyCount", len(response.get("Contents", [])))) > 0


def newest_remote_attempt(config: Any, rl: SFTConfig) -> str:
    """The newest ``<run_ts>/`` attempt prefix under ``s3://<bucket>/<project>/<group>/<name>/``, or ``""``.

    The newest attempt is adopted whether or not it is resumable: ``run()`` refuses an occupied attempt that
    has no ``latest_checkpoint.txt`` instead of skipping to an older one, so an archive or an interrupted save
    is reported rather than silently bypassed or overwritten.
    """
    client = build_s3_client(str(rl.checkpoint_store.credentials))
    bucket = str(rl.checkpoint_store.bucket)
    prefix = f"{config.job.project}/{config.job.group}/{config.job.name}/"
    attempts: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, "Delimiter": "/", "MaxKeys": 1000}
        if token:
            kwargs["ContinuationToken"] = token
        response = client.list_objects_v2(**kwargs)
        for common in response.get("CommonPrefixes", []):
            name = str(common["Prefix"])[len(prefix) :].strip("/")
            if len(name) == 14 and name.isdecimal():
                attempts.append(name)
        if not response.get("IsTruncated"):
            break
        token = response["NextContinuationToken"]
    return max(attempts) if attempts else ""


def upload_spec(job: JobConfig, rl: SFTConfig) -> dict[str, str] | None:
    """The existing entry's upload destination: an explicit prefix, or the local checkpoint layout mirrored."""
    upload = getattr(rl, "upload", None)
    if upload is None or not bool(getattr(upload, "enabled", False)):
        return None
    return {
        "bucket": str(upload.bucket),
        "prefix": str(upload.prefix) or f"{job.path}/checkpoints",
        "credentials": str(upload.credentials),
    }


def retention_counts(rl: SFTConfig) -> tuple[int, int]:
    """``(keep_model_last, keep_optim_last)`` with the existing entry's local-store default.

    ``rl.keep_optim_last=None`` means "backend-aware default", which the existing checkpoint manager
    resolves to 1 for a local primary store (optimizer state only on the newest iteration) and to 0 for
    an object-store primary (no local copy to prune); an explicit ``0`` keeps every optimizer state.
    """
    if uses_object_store(rl):
        return 0, 0
    keep_optim_last = 1 if rl.keep_optim_last is None else int(rl.keep_optim_last)
    return int(rl.keep_model_last), keep_optim_last


def make_trainer_config(config: Any, rl: SFTConfig, run_ts: str = "") -> TrainingConfig:
    from cosmos_framework.configs.base.config import TrainingConfig

    executor_config = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
    executor_config.policy.use_weighted_ce = True
    executor_config.policy.weighted_ce_exponent = rl.ce_exponent
    executor_config.policy.normalize_weighted_ce_over_accumulation_window = rl.grad_accum > 1
    executor_config.lbl.coeff = rl.moe_lbl_coeff or None
    executor_config.lbl.method = rl.moe_lbl_method
    # Preserve the framework's optional Megatron default; annotations also cover CPU-only runtimes.
    arguments: dict[str, Any] = {
        "model": LazyDict({}),
        "dataloader_train": None,
        "dataloader_val": None,
        "optimizer": LazyDict(L(make_optimizer)(optimizer_config=rl.optimizer)),
        "scheduler": LazyDict(
            L(make_scheduler)(optimizer_config=rl.optimizer, schedule=rl.lr_schedule, max_steps=rl.max_steps)
        ),
        "executor": LazyDict(L(ReasonerExecutor)(config=executor_config, token_loss_fn=token_cross_entropy)),
    }
    result = TrainingConfig(**arguments)
    # The attempt directory is the framework job directory, so checkpoints land in
    # <project>/<group>/<name>/<run_ts>/checkpoints exactly as the existing entry writes them.
    job_name = f"{config.job.name}/{run_ts}" if run_ts else config.job.name
    result.job = JobConfig(project=config.job.project, group=config.job.group, name=job_name, wandb_mode="disabled")
    result.trainer.callbacks = LazyDict({})
    result.trainer.distributed_parallelism = "fsdp"
    result.trainer.max_iter = rl.max_steps
    result.trainer.grad_accum_iter = rl.grad_accum
    result.trainer.seed = rl.seed
    # The existing SFT entry leaves these backend flags to the caller. A fresh
    # TrainingConfig otherwise enables cuDNN benchmarking and changes real-image numerics.
    result.trainer.cudnn.deterministic = torch.backends.cudnn.deterministic
    result.trainer.cudnn.benchmark = torch.backends.cudnn.benchmark
    result.trainer.run_validation = rl.validation.enabled
    # Without a held-out source the trainer receives the cyclic training loader as
    # dataloader_val; a start-of-training validation pass over it would never finish.
    result.trainer.run_validation_on_start = rl.validation.enabled and rl.validation.before_training
    result.trainer.validation_iter = rl.validation.every_steps or (rl.max_steps + 1)
    result.trainer.max_val_iter = None
    result.trainer.straggler_detection.enabled = False
    result.checkpoint.type = {"_target_": DistributedCheckpointer}
    result.checkpoint.save_iter = rl.save_every or (rl.max_steps + 1)
    # The end-of-training save is also the emergency checkpoint after a termination trigger
    # (SFTTerminationCallback shortens the horizon to the current step), so it must stay enabled.
    result.checkpoint.save_on_train_end = True
    result.checkpoint.load_training_state = True
    # rl.save_async selects the framework's asynchronous DCP mode: each rank stages its shards in pinned shared
    # memory and a background process writes them while training continues; the per-rank dataloader pickles
    # and the completion marker/latest pointer keep their synchronous-mode ordering. ConfirmAsyncCheckpoint
    # (registered in run) reaps the result once per step so the archive/retention callback follows the write.
    result.checkpoint.dcp_async_mode_enabled = bool(rl.save_async)
    if uses_object_store(rl):
        # Direct DCP writes to s3://<bucket>/<project>/<group>/<name>/<run_ts>/checkpoints: the framework
        # derives the key from the job path, which is the existing entry's empty-prefix layout. Same-job
        # resume reads latest_checkpoint.txt through the same store, so no load store is configured.
        result.checkpoint.save_to_object_store.enabled = True
        result.checkpoint.save_to_object_store.bucket = str(rl.checkpoint_store.bucket)
        result.checkpoint.save_to_object_store.credentials = str(rl.checkpoint_store.credentials)
    if rl.resume not in {"auto", "off", ""}:
        if str(rl.resume).startswith("s3://"):
            raise ValueError("Framework SFT resume requires a local framework DCP checkpoint")
        result.checkpoint.load_path = str(rl.resume)
    checkpoints = Path(result.job.path_local) / "checkpoints"
    if rl.resume in {"off", ""} and checkpoints.exists() and any(checkpoints.iterdir()):
        raise FileExistsError("Fresh framework SFT must use a new job.name; existing checkpoints are preserved")
    return result


def continuation_identity(
    config: Any, rl: Any, train: ReasonerSFTLoader, validation: ReasonerSFTLoader | None
) -> dict[str, Any]:
    source, _ = sft_policy_source(config)
    selection = select_policy_backend(config)
    model_build = selection.native_spec if selection.native_spec is not None else selection.model_config
    model_build = OmegaConf.to_container(OmegaConf.structured(model_build, flags={"allow_objects": True}), resolve=True)
    fused = rl.ce_backend == "fused"
    return {
        "version": 1,
        "auxiliary_weighting": "objective_weight",
        # The fused backend computes CE with the framework's chunked kernel inside the FSDP root; the key is
        # present only for it, so every logits-backend checkpoint's identity is unchanged.
        "token_ce_kernel": "framework_fused_weighted_ce_chunked_v1" if fused else "posttrain_masked_chunked_fp32_v1",
        **({"ce_backend": "fused"} if fused else {}),
        "source": train.source.source_fingerprint,
        "validation_source": None if validation is None else validation.source.source_fingerprint,
        "packer": train.packer.validation_semantics_identity(),
        "model_source": source,
        "model_backend": selection.backend,
        "model_build": model_build,
        "precision": asdict(resolve_precision(config)),
        "ce_exponent": rl.ce_exponent,
        "moe_lbl_coeff": rl.moe_lbl_coeff,
        "moe_lbl_method": rl.moe_lbl_method,
        "serve_contract": rl.serve_contract,
        "micro_batch_size": rl.micro_batch_size,
        "grad_accum": rl.grad_accum,
        "world_size": dist.get_world_size(),
        "seed": rl.seed,
        "deterministic": rl.deterministic,
        "cudnn": {
            "deterministic": torch.backends.cudnn.deterministic,
            "benchmark": torch.backends.cudnn.benchmark,
        },
        "parallelism": resolve_policy_parallelism(config, dist.get_world_size()),
        # The fusedadam implementation spelling is folded (`config/rl.py::continuation_optimizer_identity`): a
        # checkpoint that recorded the implicit apex default continues on the TE default or an explicit apex.
        "optimizer": continuation_optimizer_identity(rl.optimizer),
        "schedule": asdict(rl.lr_schedule),
        "max_steps": rl.max_steps,
        "validation": {
            "enabled": rl.validation.enabled,
            "batch_size": rl.validation.batch_size,
            "seed": rl.validation.seed,
            "max_samples": rl.validation.max_samples,
            "every_steps": rl.validation.every_steps,
        },
    }


def make_pipeline(
    adapter: ReasonerModelAdapter,
    *,
    hf_config: Any,
    parallel_dims: Any,
    precision: str,
    ce_exponent: float,
    window_normalized: bool,
) -> ReasonerPipeline:
    """Own the adapter through ``ReasonerPipeline.from_model`` with the recipe's weighted-CE settings.

    A fused adapter already computes the framework's fused weighted CE inside the FSDP root; ``from_model``
    refuses to construct such a model itself, so the flag that makes the pipeline hand the labels to the
    forward is set on the owned config afterwards.
    """
    pipeline_config = ReasonerPipelineConfig(precision=precision)
    pipeline_config.policy.use_weighted_ce = True
    pipeline_config.policy.weighted_ce_exponent = ce_exponent
    pipeline_config.policy.normalize_weighted_ce_over_accumulation_window = window_normalized
    pipeline = ReasonerPipeline.from_model(
        adapter,
        config=pipeline_config,
        hf_config=hf_config,
        parallel_dims=parallel_dims,
        routing_metadata=adapter.routing_metadata,
    )
    if adapter.fused_ce_chunk_size is not None:
        pipeline.config.policy.enable_fused_weighted_ce = True
    return pipeline


def check_resume_source(
    source_dir: Path | str, rank: int, identity: dict[str, Any], backend_key: str | None = None
) -> None:
    """Refuse a resume source before model allocation when its identity or optimizer state cannot continue this run.

    The per-rank ``dataloader`` component carries the continuation identity; a mismatch names the differing
    keys. Retention (``rl.keep_optim_last``) may have removed ``optim/`` from an older iteration, which a
    full-state load would otherwise report as a bare missing-file error deep inside DCP. ``backend_key`` is
    the checkpointer's object-store backend when the source lives there (``CheckpointLoadSource.backend_key``).
    """
    source = str(source_dir).rstrip("/")
    state = easy_io.load(f"{source}/dataloader/rank_{rank}.pkl", file_format="pkl", backend_key=backend_key)
    saved = state.get("identity") if isinstance(state, dict) and state.get("version") == 1 else None
    if not isinstance(saved, (dict, DictConfig)):
        # Name what was read so a format mismatch is diagnosable without re-reading the store by hand.
        shape = (
            f"version={state.get('version')!r} keys={sorted(map(str, state))[:8]}"
            if isinstance(state, dict)
            else type(state).__name__
        )
        raise ValueError(f"Framework SFT checkpoint {source} carries no readable continuation identity ({shape})")
    # Checkpoints written before the callback stored plain containers carry an OmegaConf DictConfig.
    saved = plain_identity(saved)
    identity = plain_identity(identity)
    if saved != identity:
        differing = sorted(key for key in set(saved) | set(identity) if saved.get(key) != identity.get(key))
        raise ValueError(
            "Framework SFT checkpoint data/objective identity differs in: "
            + ", ".join(differing)
            + " (continue with the same data, model build, precision, batching, objective, optimizer, "
            "horizon and schedule)"
        )
    if not easy_io.isdir(f"{source}/optim", backend_key=backend_key):
        raise ValueError(
            f"{source} has no optimizer state (pruned by rl.keep_optim_last); resume from an iteration "
            "that still carries optim/"
        )


def run(config: Any) -> dict[str, Any]:
    from cosmos_framework.runtime.launch import init_runtime
    from cosmos_framework.trainer.trainer import Trainer

    rl = validate_framework_recipe(config)
    framework_config = make_trainer_config(config, rl)
    if rl.deterministic:
        from cosmos_framework.posttrain.utils.determinism import enable_determinism

        enable_determinism()
        framework_config.trainer.cudnn.deterministic = True
        framework_config.trainer.cudnn.benchmark = False
    # The process group does not exist before init_runtime, and one rank must mint the attempt
    # timestamp for all; the name-level directory therefore receives init_runtime's config dump and
    # log, and the attempt directory below it receives the checkpoints, metrics and recipe copies.
    init_runtime(framework_config)
    run_ts = str(broadcast_from_rank0(lambda: resolve_framework_run_ts(config, rl), context="SFT run_ts"))
    if run_ts:
        rl.run_ts = run_ts
        config.rl.run_ts = run_ts
        framework_config = make_trainer_config(config, rl, run_ts)
        if rl.deterministic:
            framework_config.trainer.cudnn.deterministic = True
            framework_config.trainer.cudnn.benchmark = False
    if dist.get_rank() == 0:
        from cosmos_framework.configs.core.lazy import LazyConfig

        os.makedirs(framework_config.job.path_local, exist_ok=True)
        LazyConfig.save_yaml(framework_config, str(Path(framework_config.job.path_local) / "config.yaml"))
        LazyConfig.save_pkl(config, str(Path(framework_config.job.path_local) / "sft_recipe.pkl"))
        LazyConfig.save_yaml(config, str(Path(framework_config.job.path_local) / "sft_recipe.yaml"))
    dist.barrier()
    rank, world = dist.get_rank(), dist.get_world_size()
    source, trust = sft_policy_source(config)
    packer = run_rank_converged(
        lambda: build_sft_packer(
            source,
            max_length=rl.max_length,
            processor_kwargs=rl.processor_kwargs,
            trust_remote_code=trust,
            mask_think_opener=rl.mask_think_opener,
            mask_inserted_reasoning_prefix=rl.mask_inserted_reasoning_prefix,
            chat_template=rl.chat_template,
        ),
        "Framework SFT packer construction",
    )
    training_source = run_rank_converged(
        lambda: build_sft_env(rl.data, rl.seed, rank=rank, world_size=world), "Framework SFT source construction"
    )
    train = ReasonerSFTLoader(training_source, packer, rl.micro_batch_size)
    validation = None
    if rl.validation.enabled:
        validation_source = run_rank_converged(
            lambda: build_sft_env(
                rl.validation.data,
                rl.validation.seed,
                rank=rank,
                world_size=world,
                training=False,
            ),
            "Framework SFT held-out source construction",
        )
        held_out_census(training_source, validation_source)
        validation = ReasonerSFTLoader(validation_source, packer, rl.validation.batch_size, rl.validation.max_samples)
    identity = continuation_identity(config, rl, train, validation)
    rank_identical(identity, "Framework SFT continuation identity")
    callbacks: dict[str, Any] = {
        "sft_state": L(SFTStateCallback)(loader=train, identity=identity),
        "sft_metrics": L(SFTMetricsCallback)(max_grad_norm=rl.optimizer.grad_clip_norm),
        "sft_termination": L(SFTTerminationCallback)(),
    }
    if rl.save_async:
        callbacks["confirm_async_checkpoint"] = L(ConfirmAsyncCheckpoint)()
    archive = upload_spec(framework_config.job, rl)
    keep_model_last, keep_optim_last = retention_counts(rl)
    if archive is not None or keep_model_last or keep_optim_last:
        callbacks["sft_archive"] = L(SFTCheckpointArchiveCallback)(
            upload=archive, keep_model_last=keep_model_last, keep_optim_last=keep_optim_last
        )
    framework_config.trainer.callbacks = LazyDict(callbacks)
    trainer = Trainer(framework_config)
    try:
        if not isinstance(trainer.checkpointer, DistributedCheckpointer):
            raise TypeError("Framework SFT requires the configured DistributedCheckpointer")
        _, checkpoint_source = trainer.checkpointer.keys_to_resume_during_load()
        if checkpoint_source is not None and checkpoint_source.same_job_resume and rl.resume in {"off", ""}:
            # make_trainer_config covers the local layout; an object-store attempt (explicit rl.run_ts) is
            # only visible through the checkpointer's latest pointer.
            raise FileExistsError("Fresh framework SFT must use a new job.name; existing checkpoints are preserved")
        if checkpoint_source is None and uses_object_store(rl):
            # No resumable pointer: the attempt prefix must be empty. An rl.upload archive of the same job
            # (iter_N/ without latest_checkpoint.txt) or an interrupted first save would otherwise be
            # overwritten by a run that starts from zero without any identity preflight.
            store_prefix = f"{framework_config.job.path}/checkpoints/"
            occupied = broadcast_from_rank0(
                lambda: remote_prefix_occupied(rl, store_prefix), context="SFT object-store attempt check"
            )
            if occupied:
                raise FileExistsError(
                    f"s3://{rl.checkpoint_store.bucket}/{store_prefix} holds objects but no latest_checkpoint.txt the "
                    "framework can resume from (an rl.upload archive or an interrupted save); refusing to train from "
                    "scratch over it — resume a framework attempt via rl.run_ts or use a new job.name"
                )
        if checkpoint_source is not None:
            run_rank_converged(
                lambda: check_resume_source(
                    checkpoint_source.path, rank, identity, backend_key=checkpoint_source.backend_key
                ),
                "Framework SFT resume identity preflight",
            )
        pdims = resolve_pdims(parallelism=resolve_policy_parallelism(config, world))
        fused = rl.ce_backend == "fused"
        if fused:
            from cosmos_framework.posttrain.model.fused_ce import enable_fused_ce, require_fused_ce_runtime

            # Refuse a missing Liger before the model loads, as the existing entry does.
            liger = require_fused_ce_runtime()
            logging.getLogger(__name__).info(
                f"Framework SFT fused CE: chunk_size={rl.fused_ce_chunk_size} liger-kernel={liger}"
            )
        policy = build_backbone(config, pdims=pdims)
        if fused:
            enable_fused_ce(policy)
        adapter = ReasonerModelAdapter(
            policy,
            collect_routing=bool(rl.moe_lbl_coeff),
            fused_ce_chunk_size=rl.fused_ce_chunk_size if fused else None,
            ce_exponent=rl.ce_exponent,
        )
        precision = resolve_precision(config).param
        if precision is None:
            raise ValueError("Framework SFT requires an explicit compute dtype")
        pipeline = make_pipeline(
            adapter,
            hf_config=policy.net.config,
            parallel_dims=pdims,
            precision=precision,
            ce_exponent=rl.ce_exponent,
            window_normalized=rl.grad_accum > 1,
        )
        from cosmos_framework.runtime.launch import set_random_seed

        set_random_seed(rl.seed, by_rank=True)
        trainer.train(
            pipeline,
            train.as_dataloader(),
            validation.as_dataloader() if validation else train.as_dataloader(),
        )
        termination = SFTTerminationCallback.installed(trainer)
        if termination.reason is not None:
            # Same contract as the existing entry: exit cleanly, report the trigger, and let the unchanged
            # command's rl.resume=auto pick the emergency checkpoint up after requeue.
            return {
                "final_step": termination.stopped_at,
                "preempted": termination.reason,
                "out_dir": framework_config.job.path_local,
            }
        return {
            "final_step": rl.max_steps,
            "out_dir": framework_config.job.path_local,
            "pipeline": type(pipeline).__module__ + "." + type(pipeline).__name__,
            "executor": type(trainer.executor).__module__ + "." + type(trainer.executor).__name__,
            "trainer": type(trainer).__module__ + "." + type(trainer).__name__,
            "checkpoint": type(trainer.checkpointer).__module__ + "." + type(trainer.checkpointer).__name__,
        }
    finally:
        trainer.checkpointer.finalize()
