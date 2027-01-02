# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Internal recipe-mode MoT checkpoint composition; public L3 remains separate."""

import importlib
import os
import re
import time
from typing import Any

import torch

from cosmos_framework.checkpoint.dcp import TEXT_VALUE_SCALE_PREFIX, ModelWrapper, _to_ema_key
from cosmos_framework.checkpoint.formats.huggingface import load_vfm_model
from cosmos_framework.checkpoint.loading import (
    _checkpoint_cache_group_lock,
    _CheckpointCacheAction,
    _is_safetensors_checkpoint,
    _load_model,
    _reload_pretrained_reasoner_after_checkpoint_load,
    _save_model,
    checkpoint_path_to_cached_path,
)
from cosmos_framework.checkpoint.lora_overlay import (
    LoRAOverlayConfig,
    LoRAOverlaySummary,
    build_lora_experiment_opts,
    capture_verified_base_fingerprint,
    load_lora_dcp_overlay,
)
from cosmos_framework.configs.base.config import get_config_module, override
from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.configs.core import instantiate
from cosmos_framework.inference.loading.mot import reconfigure_moe_backend
from cosmos_framework.model.mot.complementary_kv import split_kv_delta_name
from cosmos_framework.runtime.launch.process import set_random_seed
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.timers import timer
from cosmos_framework.runtime.transforms.lora import count_lora_modules, lora_b_l2_norm
from cosmos_framework.runtime.transforms.quantization import apply_quantization_inplace


def build_mot_checkpoint_execution(
    experiment_name: str,
    checkpoint_path: str | None = None,
    credential_path: str | None = None,
    enable_gcs_patch_in_boto3: bool = False,
    config_file: str = "cosmos_framework/configs/base/config.py",
    load_ema_to_reg: bool = False,
    parallelism_config: dict[str, Any] = {},
    compile_config: dict[str, Any] = {},
    quantization_config: dict[str, Any] = {},
    seed: int = 0,
    experiment_opts: list[str] = [],
    use_cache_checkpoint: bool = False,
    cache_checkpoint_rootdir: str | None = None,
    keys_to_skip_loading: list[str] | None = None,
    load_lidar_tokenizer: bool = True,
    experiment_module: str | None = None,
    moe_backend: str | None = None,
    lora_overlay: LoRAOverlayConfig | None = None,
) -> tuple[torch.nn.Module, Any, Any]:
    """
    Args:
        experiment_name: Experiment name.
        experiment_module: Register only this experiment module when loading a production recipe.
        checkpoint_path: Path to the checkpoint (local path or s3 URI).  Two
            on-disk formats are auto-detected:
              * **DCP** (default): a directory tree containing ``.metadata`` +
                ``*.distcp`` shards.  Loaded via
                :func:`torch.distributed.checkpoint.load`.  The legacy
                "weights live under ``<base>/model/``" convention is honored
                here — if ``checkpoint_path`` does not already end with
                ``/model``, ``/model`` is appended.
              * **safetensors**: a directory containing one or more
                ``*.safetensors`` shards in the native Cosmos3 VFM state-dict
                layout.  Loaded via
                :func:`cosmos_framework.checkpoint.formats.huggingface.load_vfm_model`.
                No ``/model`` suffix is appended.
        credential_path: Path to credentials file (if required for remote storage). Optional.
        enable_gcs_patch_in_boto3: Whether to enable the boto3 patch for GCS S3-compatibility.
            Applies to the DCP path only; ignored for safetensors (``easy_io`` handles
            GCS routing internally).
        config_file: Path to the config file used to construct the experiment/model.
        load_ema_to_reg: If True, load EMA weights into the regular (non-EMA) model parameters.
            Only supported for DCP checkpoints — safetensors VFM checkpoints carry a single
            weight set with no EMA branch, so this raises ``ValueError`` when paired with a
            safetensors source.
        parallelism_config: Dictionary of parallelism configuration options. Keys are applied to
            ``config.model.config.parallelism``.
        compile_config: Dictionary of torch.compile configuration options. Keys are applied to
            ``config.model.config.compile``.
        quantization_config: Post training quantization (PTQ) config for inference. Dictionary
            of quantization options (e.g. ``method``, ``include_regex``, ``exclude_regex``).
            Quantization is applied in-place on the model parameters. Only works when model
            sharding (FSDP) is disabled. When ``method`` resolves to ``None``,
            quantization is disabled. ``mxfp8`` and ``nvfp4`` require Blackwell;
            ``fp8`` also supports Hopper and Ada. Valid methods are ``fp8``,
            ``mxfp8``, and ``nvfp4``.
        seed: Random seed used for initialization (if applicable).
        experiment_opts: Extra experiment/config override options.
        use_cache_checkpoint: If True, locally save & read remote checkpoints to speed up repeated loads.
            The default cache path is $HOME/.cache/the internal repository/checkpoints/kv-validated-v3/<regular|ema>/<bucket>/<object key>.
            Learned text scales append -scale-exp or -scale-linear to the regular or ema directory name.
            Older cache namespaces are left intact but not reused. Cache reads and writes are
            bypassed when keys_to_skip_loading selects target K/V residual factors or text value scales.
            Applies to the DCP path only; for safetensors checkpoints a warning is logged
            and caching is skipped (the DCP write cache is not a meaningful round-trip for
            safetensors sources).
        cache_checkpoint_rootdir: Customizable root directory for checkpoint cache. Optional.
        keys_to_skip_loading: List of key substrings to skip when loading from checkpoint.
            Useful for loading pretrained checkpoints that are missing certain keys (e.g. action heads).
            For DCP this is forwarded as-is to ``CustomLoadPlanner`` (substring match).  For
            safetensors each substring is escaped and wrapped as ``.*<substring>.*`` so that
            ``load_vfm_model``'s ``re.fullmatch``-based ``skip_patterns`` reproduces the
            substring semantics one-for-one. This option is incompatible with CPU offload,
            which requires the checkpoint load to initialize every parameter.

        load_lidar_tokenizer: Keep the configured LiDAR tokenizer by default. RGB-only
            inference disables it after config resolution, before model construction.
        lora_overlay: Optional trainable-only LoRA DCP checkpoint to overlay onto the loaded base (or
            ``zero_init`` for injected adapters with ``lora_B == 0``). When set, LoRA is enabled in the
            experiment config (rank / alpha / target modules from the overlay when given), ``lora_`` keys are
            skipped in the base read, and after the base load (DCP or safetensors) the adapter checkpoint is
            streamed in by :func:`load_lora_dcp_overlay`; its receipt is stored on the pipeline as
            ``_lora_overlay_summary``. Not supported together with ``use_cache_checkpoint``, runtime
            quantization, NVFP4 / ModelOpt FP8 linear replacement, ``fsdp_cpu_offload`` or
            ``inference_cpu_initialization``; ``None`` (default) leaves the load unchanged.

        moe_backend: Inference routed-expert backend (see ``OmniSetupArgs.moe_backend``). ``None`` leaves every
            expert as configured. An explicit backend puts the model in eval mode after loading and applies it
            to every routed expert; experts selected for Hopper MegaMoE have their loaded canonical
            ``gate_up_proj`` rows reordered in place for the kernel before any forward.

    Returns:
        The loaded recipe pipeline, its configured executor, and the full root config
    """

    # Ensure checkpoint_path is provided
    if checkpoint_path is None:
        raise ValueError("'checkpoint_path' must be provided.")

    # LoRA overlay, argument-level guards: refuse unsupported combinations before the config or the model is built.
    effective_experiment_opts: list[str] = list(experiment_opts)
    effective_keys_to_skip: list[str] | None = list(keys_to_skip_loading) if keys_to_skip_loading is not None else None
    resolve_nvfp4: Any = None
    if lora_overlay is not None:
        from cosmos_framework.runtime.transforms.nvfp4 import resolve_legacy_nvfp4_mode

        resolve_nvfp4 = resolve_legacy_nvfp4_mode

        if use_cache_checkpoint:
            raise ValueError(
                "use_cache_checkpoint=True is not supported with lora_overlay; caching a LoRA-wrapped base "
                "would pollute the shared base checkpoint cache."
            )
        if QuantizationConfig(**quantization_config).method is not None:
            raise ValueError(
                "Runtime quantization (quantization_config.method) is not supported with unmerged lora_overlay."
            )
        if resolve_nvfp4(None) is not None:
            raise ValueError(
                "Legacy NVFP4 environment override (COSMOS3_NVFP4 / COSMOS3_W4A16_TORCHAO) is not supported "
                "with lora_overlay because NVFP4 linear replacement drops LoraInjectedLinear adapters."
            )
        lora_opts = build_lora_experiment_opts(lora_overlay, existing_opts=effective_experiment_opts)
        effective_experiment_opts = [*effective_experiment_opts, *lora_opts]
        prior_skip: list[str] = effective_keys_to_skip if effective_keys_to_skip is not None else []
        non_lora_skips = [s for s in prior_skip if s != "lora_"]
        if non_lora_skips:
            raise ValueError(
                f"Custom keys_to_skip_loading={non_lora_skips!r} is not supported with lora_overlay because "
                "skipping frozen base weights leaves the loaded base incomplete and unverified."
            )
        effective_keys_to_skip = ["lora_"]

    # Detect checkpoint format BEFORE applying any DCP-specific path
    # rewriting (the legacy "/model" suffix only makes sense for DCP).
    # ``_is_safetensors_checkpoint`` is a cheap directory listing that
    # short-circuits on the first hit and tolerates I/O failures (returns
    # False) so a bad path naturally falls through to the DCP code path
    # and produces the same error message it always did.
    is_safetensors = _is_safetensors_checkpoint(checkpoint_path, credential_path)
    base_iter_dir = checkpoint_path
    if not is_safetensors:
        from cosmos_framework.checkpoint.dcp import resolve_dcp_iter_and_model_dirs

        base_iter_dir, checkpoint_path = resolve_dcp_iter_and_model_dirs(checkpoint_path)

    config_module = get_config_module(config_file)
    make_config = importlib.import_module(config_module).make_config
    config = make_config() if experiment_module is None else make_config(experiment_module=experiment_module)
    config = override(config, ["--", f"experiment={experiment_name}"] + effective_experiment_opts)
    if not load_lidar_tokenizer:
        # Joint training loaders interpolate tokenizer properties. Resolve those
        # first, then avoid loading an unused LiDAR VAE for RGB-only inference.
        config.model.config.lidar_tokenizer = None

    if parallelism_config is not None:
        for key, value in parallelism_config.items():
            if hasattr(config.model.config.parallelism, key):
                setattr(config.model.config.parallelism, key, value)
            else:
                raise ValueError(f"Key {key} not found in config.model.config.parallelism")

    # LoRA overlay, config-level guards: right after the overrides and parallelism are applied, before
    # preserve_cpu_placement.
    if lora_overlay is not None:
        if getattr(config.model.config.parallelism, "fsdp_cpu_offload", False) or getattr(
            config.model.config.parallelism, "inference_cpu_initialization", False
        ):
            raise ValueError("LoRA overlay is not supported with fsdp_cpu_offload or inference_cpu_initialization.")
        if resolve_nvfp4(getattr(config.model.config, "nvfp4_linears", None)) is not None:
            raise ValueError(
                "config.model.config.nvfp4_linears is not supported with lora_overlay because NVFP4 linear "
                "replacement drops LoraInjectedLinear adapters."
            )
        cfg_quant = getattr(config.model.config, "quantization", None)
        if getattr(cfg_quant, "modelopt_fp8_checkpoint_path", None):
            raise ValueError(
                "ModelOpt FP8 linear swap (modelopt_fp8_checkpoint_path) is not supported with lora_overlay "
                "because it replaces LoraInjectedLinear modules on meta."
            )
        cfg_checkpoint = getattr(config, "checkpoint", None)
        if getattr(cfg_checkpoint, "kv_init", None) is not None:
            raise ValueError(
                "checkpoint.kv_init warm-start conversion is not supported with lora_overlay inference; "
                "load a base checkpoint whose K/V weights are already materialized."
            )
        if (
            getattr(config.model.config.parallelism, "context_parallel_shard_degree", 1) > 1
            and getattr(config.model.config, "attention_io_layout", None) == "replicated"
        ):
            raise ValueError(
                "LoRA overlay is not supported with attention_io_layout='replicated' under context parallelism "
                "(context_parallel_shard_degree > 1) because head-sharded output projection bypasses "
                "LoraInjectedLinear.forward(); use attention_io_layout='sequence_sharded' or cp_size=1."
            )

    preserve_cpu_placement = getattr(config.model.config.parallelism, "fsdp_cpu_offload", False) or getattr(
        config.model.config.parallelism, "inference_cpu_initialization", False
    )
    if preserve_cpu_placement and effective_keys_to_skip:
        raise ValueError(
            "CPU offload requires the checkpoint load to initialize every parameter; "
            "keys_to_skip_loading is not supported"
        )

    if compile_config is not None:
        for key, value in compile_config.items():
            if hasattr(config.model.config.compile, key):
                setattr(config.model.config.compile, key, value)
            else:
                raise ValueError(f"Key {key} not found in config.model.config.compile")

    quantization_config_obj = QuantizationConfig(**quantization_config)
    quantization_method = quantization_config_obj.method
    if quantization_method is not None:
        dp_shard_degree = config.model.config.parallelism.data_parallel_shard_degree
        if dp_shard_degree > 1:
            raise ValueError("Quantization is not supported for DP sharded models.")

    # Disable activation checkpointing for inference.
    config.model.config.activation_checkpointing.mode = "none"

    # Disable EMA for inference.
    config.model.config.ema.enabled = False
    config.executor.config.ema.enabled = False
    if hasattr(config.model.config, "load_teacher_weights"):
        log.info("Setting load_teacher_weights=False for inference to skip teacher checkpoint download.")
        config.model.config.load_teacher_weights = False
    if getattr(config.model.config, "student_load_from", None) is not None:
        log.info("Setting student_load_from=None for inference to skip train-time student warm-start download.")
        config.model.config.student_load_from = None

    if (
        config.model.config.exclude_reasoner_weights_from_checkpoint
        and not config.model.config.vlm_config.pretrained_weights.enabled
    ):
        log.info("Enabling pretrained reasoner weights because this checkpoint excludes the reasoner tower from DCP.")
        config.model.config.vlm_config.pretrained_weights.enabled = True

    config.validate()
    config.freeze()  # type: ignore

    set_random_seed(seed=seed, by_rank=True)

    torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
    torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark

    with timer("instantiate model"):
        # Config resolution materializes model.executor_config before the loader disables EMA.
        # Bind the current recipe policy in every mode without changing construction or checkpoint order.
        model = instantiate(config.model, executor_config=getattr(config, "executor").config)
        executor = instantiate(config.executor, pipeline=model)
        # Preserve CPU initialization for inference offload and FSDP's mixed
        # placement; a recursive CUDA move defeats both loading strategies.
        if not preserve_cpu_placement:
            model = model.cuda()  # type: ignore
        executor.on_train_start()

    verified_base_fingerprint: str | None = None
    if is_safetensors:
        # Validate DCP-only flags up front so the caller gets a clear error
        # instead of a silent no-op.
        if load_ema_to_reg:
            raise ValueError(
                "load_ema_to_reg=True is not supported for safetensors checkpoints — "
                "safetensors VFM checkpoints contain a single weight set with no EMA branch."
            )
        if use_cache_checkpoint:
            log.warning(
                "use_cache_checkpoint is ignored for safetensors checkpoints "
                "(the local cache is a DCP-format reshard optimization and does not "
                "round-trip through safetensors)."
            )

        # Translate DCP-style substring skips into regex fullmatch patterns
        # so load_vfm_model's regex contract reproduces the substring semantics.
        skip_patterns: list[str] | None = (
            [f".*{re.escape(s)}.*" for s in effective_keys_to_skip] if effective_keys_to_skip else None
        )

        # load_vfm_model expects the Cosmos3VFMNetwork directly.  In
        # OmniMoTModel this lives at ``.net``; for tests/standalone callers
        # that pass a Cosmos3VFMNetwork in directly, fall back to the model
        # itself.  ``parallel_dims`` is populated by ``set_up_parallelism()``
        # (called from ``on_train_start()`` above) — None for single-process
        # / non-distributed runs, which load_vfm_model accepts.
        vfm_network = getattr(model, "net", model)
        parallel_dims = getattr(model, "parallel_dims", None)

        log.info(f"Loading safetensors VFM checkpoint from {checkpoint_path}")
        start_time = time.time()
        load_vfm_model(
            model=vfm_network,
            checkpoint_path=checkpoint_path,
            credential_path=credential_path,
            parallel_dims=parallel_dims,
            skip_patterns=skip_patterns,
        )
        log.info(
            f"Successfully loaded safetensors VFM checkpoint from {checkpoint_path}; "
            f"time taken: {time.time() - start_time:.2f} seconds"
        )

    else:
        # DCP path with optional local cache reshard.
        def load_model(checkpoint_load_path: str) -> None:
            _load_model(
                model,
                checkpoint_path=checkpoint_load_path,
                credential_path=credential_path,
                enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
                load_ema_to_reg=load_ema_to_reg,
                keys_to_skip_loading=effective_keys_to_skip,
            )

        checkpoint_cache_path = None
        if use_cache_checkpoint and keys_to_skip_loading:
            # A target-shaped cache would persist initialized weights absent from the source.
            protected_keys = [
                _to_ema_key(key) if load_ema_to_reg else key
                for key in ModelWrapper(model).state_dict()
                if split_kv_delta_name(key) is not None or TEXT_VALUE_SCALE_PREFIX in key
            ]
            if any(pattern in key for key in protected_keys for pattern in keys_to_skip_loading):
                log.info("Bypassing checkpoint cache because K/V factors or text value scales are skipped.")
                use_cache_checkpoint = False
        if use_cache_checkpoint:
            scale = getattr(getattr(model, "net", model), "text_value_scale_moe_gen", None)
            checkpoint_cache_path = checkpoint_path_to_cached_path(
                checkpoint_path,
                cache_checkpoint_rootdir,
                load_ema_to_reg=load_ema_to_reg,
                text_value_scale_mode=getattr(scale, "parameterization", None),
            )

        if checkpoint_cache_path is None:
            is_http_base = checkpoint_path.strip().startswith(("http://", "https://"))
            bracket_base = lora_overlay is not None and not lora_overlay.zero_init and not is_http_base
            base_fp_before: str | None = None
            if bracket_base:
                base_fp_before = capture_verified_base_fingerprint(
                    base_iter_dir,
                    credential_path=credential_path,
                    model_dir=checkpoint_path,
                    strip_model_suffix=False,
                )
            load_model(checkpoint_path)
            if bracket_base:
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()
                base_fp_after = capture_verified_base_fingerprint(
                    base_iter_dir,
                    credential_path=credential_path,
                    model_dir=checkpoint_path,
                    strip_model_suffix=False,
                )
                if base_fp_after != base_fp_before:
                    raise RuntimeError(
                        f"Frozen base checkpoint {checkpoint_path!r} changed during inference base load "
                        f"(before={base_fp_before!r}, after={base_fp_after!r})."
                    )
                verified_base_fingerprint = base_fp_after

        else:
            cache_lock_path = f"{checkpoint_cache_path}.lock"
            cache_action = _CheckpointCacheAction.ERROR
            log.info(f"Acquiring checkpoint cache write lock: {cache_lock_path}")
            with _checkpoint_cache_group_lock(checkpoint_cache_path, cache_lock_path) as cache_action:
                if cache_action == _CheckpointCacheAction.POPULATE_CACHE:
                    load_model(checkpoint_path)
                    _save_model(
                        model,
                        checkpoint_path=checkpoint_cache_path,
                        save_reg_to_ema=load_ema_to_reg,
                    )

            if cache_action == _CheckpointCacheAction.LOAD_CACHE:
                load_model(checkpoint_cache_path)

        _reload_pretrained_reasoner_after_checkpoint_load(model)

    # Common post-base tail (covers both DCP and safetensors bases) before optional MoE reconfiguration and PTQ.
    if lora_overlay is not None:
        vfm_net = getattr(model, "net", model)
        lora_module_count = count_lora_modules(vfm_net)
        if lora_module_count == 0:
            raise RuntimeError("lora_overlay requested, but constructed model contains 0 LoraInjectedLinear modules.")
        initial_b_norm = lora_b_l2_norm(vfm_net)
        if initial_b_norm != 0.0:
            raise RuntimeError(
                f"Expected zero-initialized lora_B (L2 norm 0.0) after the base load, got {initial_b_norm:.6e}."
            )
        if lora_overlay.zero_init:
            model._lora_overlay_summary = LoRAOverlaySummary(
                checkpoint_path=None,
                model_path=None,
                weights_source_requested=lora_overlay.weights_source,
                weights_source="cold_zero_init",
                lora_keys_loaded=0,
                extra_keys_loaded=0,
                lora_module_count=lora_module_count,
                lora_b_l2_norm=0.0,
                metadata_verified=False,
                load_seconds=0.0,
            )
        else:
            use_iter_directly = not is_safetensors and (
                checkpoint_path != f"{base_iter_dir}/model" or os.path.basename(base_iter_dir.rstrip("/")) == "model"
            )
            overlay_base_path = base_iter_dir if use_iter_directly else checkpoint_path
            model._lora_overlay_summary = load_lora_dcp_overlay(
                model,
                lora_overlay,
                base_checkpoint_path=overlay_base_path,
                base_load_ema_to_reg=load_ema_to_reg,
                base_is_safetensors=is_safetensors,
                base_path_is_iter_dir=use_iter_directly,
                base_checkpoint_fingerprint=verified_base_fingerprint,
                base_credential_path=credential_path,
                enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
                prefer_ema=load_ema_to_reg,
            )

    if moe_backend is not None:
        # Both formats load canonical expert rows; Hopper MegaMoE selection only takes inference (eval) experts.
        model.eval()
        reconfigure_moe_backend(model, config.model.config.compile, moe_backend)

    if quantization_method is not None:
        # Replicated path: apply the (config-resident) recipe in place on the
        # unsharded (plain-tensor) params.
        apply_quantization_inplace(model, quantization_config_obj)

    return model, executor, config


def load_model_from_checkpoint(
    experiment_name: str,
    checkpoint_path: str | None = None,
    credential_path: str | None = None,
    enable_gcs_patch_in_boto3: bool = False,
    config_file: str = "cosmos_framework/configs/base/config.py",
    load_ema_to_reg: bool = False,
    parallelism_config: dict[str, Any] = {},
    compile_config: dict[str, Any] = {},
    quantization_config: dict[str, Any] = {},
    seed: int = 0,
    experiment_opts: list[str] = [],
    use_cache_checkpoint: bool = False,
    cache_checkpoint_rootdir: str | None = None,
    keys_to_skip_loading: list[str] | None = None,
    load_lidar_tokenizer: bool = True,
    experiment_module: str | None = None,
    moe_backend: str | None = None,
    lora_overlay: LoRAOverlayConfig | None = None,
) -> tuple[Any, Any]:
    """
    Args:
        experiment_name: Experiment name.
        experiment_module: Register only this experiment module when loading a production recipe.
        checkpoint_path: Path to the checkpoint (local path or s3 URI).  Two
            on-disk formats are auto-detected:
              * **DCP** (default): a directory tree containing ``.metadata`` +
                ``*.distcp`` shards.  Loaded via
                :func:`torch.distributed.checkpoint.load`.  The legacy
                "weights live under ``<base>/model/``" convention is honored
                here — if ``checkpoint_path`` does not already end with
                ``/model``, ``/model`` is appended.
              * **safetensors**: a directory containing one or more
                ``*.safetensors`` shards in the native Cosmos3 VFM state-dict
                layout.  Loaded via
                :func:`cosmos_framework.checkpoint.formats.huggingface.load_vfm_model`.
                No ``/model`` suffix is appended.
        credential_path: Path to credentials file (if required for remote storage). Optional.
        enable_gcs_patch_in_boto3: Whether to enable the boto3 patch for GCS S3-compatibility.
            Applies to the DCP path only; ignored for safetensors (``easy_io`` handles
            GCS routing internally).
        config_file: Path to the config file used to construct the experiment/model.
        load_ema_to_reg: If True, load EMA weights into the regular (non-EMA) model parameters.
            Only supported for DCP checkpoints — safetensors VFM checkpoints carry a single
            weight set with no EMA branch, so this raises ``ValueError`` when paired with a
            safetensors source.
        parallelism_config: Dictionary of parallelism configuration options. Keys are applied to
            ``config.model.config.parallelism``.
        compile_config: Dictionary of torch.compile configuration options. Keys are applied to
            ``config.model.config.compile``.
        quantization_config: Post training quantization (PTQ) config for inference. Dictionary
            of quantization options (e.g. ``method``, ``include_regex``, ``exclude_regex``).
            Quantization is applied in-place on the model parameters. Only works when model
            sharding (FSDP) is disabled. When ``method`` resolves to ``None``,
            quantization is disabled. ``mxfp8`` and ``nvfp4`` require Blackwell;
            ``fp8`` also supports Hopper and Ada. Valid methods are ``fp8``,
            ``mxfp8``, and ``nvfp4``.
        seed: Random seed used for initialization (if applicable).
        experiment_opts: Extra experiment/config override options.
        use_cache_checkpoint: If True, locally save & read remote checkpoints to speed up repeated loads.
            The default cache path is $HOME/.cache/the internal repository/checkpoints/kv-validated-v3/<regular|ema>/<bucket>/<object key>.
            Learned text scales append -scale-exp or -scale-linear to the regular or ema directory name.
            Older cache namespaces are left intact but not reused. Cache reads and writes are
            bypassed when keys_to_skip_loading selects target K/V residual factors or text value scales.
            Applies to the DCP path only; for safetensors checkpoints a warning is logged
            and caching is skipped (the DCP write cache is not a meaningful round-trip for
            safetensors sources).
        cache_checkpoint_rootdir: Customizable root directory for checkpoint cache. Optional.
        keys_to_skip_loading: List of key substrings to skip when loading from checkpoint.
            Useful for loading pretrained checkpoints that are missing certain keys (e.g. action heads).
            For DCP this is forwarded as-is to ``CustomLoadPlanner`` (substring match).  For
            safetensors each substring is escaped and wrapped as ``.*<substring>.*`` so that
            ``load_vfm_model``'s ``re.fullmatch``-based ``skip_patterns`` reproduces the
            substring semantics one-for-one. This option is incompatible with CPU offload,
            which requires the checkpoint load to initialize every parameter.

        load_lidar_tokenizer: Keep the configured LiDAR tokenizer by default. RGB-only
            inference disables it after config resolution, before model construction.
        lora_overlay: Optional trainable-only LoRA DCP checkpoint to overlay onto the loaded base (or
            ``zero_init`` for injected adapters with ``lora_B == 0``). When set, LoRA is enabled in the
            experiment config (rank / alpha / target modules from the overlay when given), ``lora_`` keys are
            skipped in the base read, and after the base load (DCP or safetensors) the adapter checkpoint is
            streamed in by :func:`load_lora_dcp_overlay`; its receipt is stored on the pipeline as
            ``_lora_overlay_summary``. Not supported together with ``use_cache_checkpoint``, runtime
            quantization, NVFP4 / ModelOpt FP8 linear replacement, ``fsdp_cpu_offload`` or
            ``inference_cpu_initialization``; ``None`` (default) leaves the load unchanged.

        moe_backend: Inference routed-expert backend (see ``OmniSetupArgs.moe_backend``). ``None`` leaves every
            expert as configured. An explicit backend puts the model in eval mode after loading and applies it
            to every routed expert; experts selected for Hopper MegaMoE have their loaded canonical
            ``gate_up_proj`` rows reordered in place for the kernel before any forward.

    Returns:
        The loaded executor and full root config
    """
    _pipeline, executor, full_root_config = build_mot_checkpoint_execution(
        experiment_name=experiment_name,
        checkpoint_path=checkpoint_path,
        credential_path=credential_path,
        enable_gcs_patch_in_boto3=enable_gcs_patch_in_boto3,
        config_file=config_file,
        load_ema_to_reg=load_ema_to_reg,
        parallelism_config=parallelism_config,
        compile_config=compile_config,
        quantization_config=quantization_config,
        seed=seed,
        experiment_opts=experiment_opts,
        use_cache_checkpoint=use_cache_checkpoint,
        cache_checkpoint_rootdir=cache_checkpoint_rootdir,
        keys_to_skip_loading=keys_to_skip_loading,
        load_lidar_tokenizer=load_lidar_tokenizer,
        lora_overlay=lora_overlay,
        experiment_module=experiment_module,
        moe_backend=moe_backend,
    )
    return executor, full_root_config
