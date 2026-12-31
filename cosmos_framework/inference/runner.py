# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Public API and CLI entry for published and training-checkpoint inference."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal

import tyro

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.checkpoint.lora_overlay import LoRAOverlayConfig, LoRAWeightsSource
from cosmos_framework.inference.batched_cfg_policy import BatchedCfgMode
from cosmos_framework.inference.inferencer import (
    Inferencer,
    _rank_world_size,
    require_matching_inference_mesh,
    sync_distributed_errors,
    validate_pass_options,
    validate_sampler,
)
from cosmos_framework.inference.loading.catalog import PUBLIC_MODELS
from cosmos_framework.inference.loading.catalog import flat_export_base as flat_export_base_of_document
from cosmos_framework.inference.loading.mot import MoEBackendChoice
from cosmos_framework.inference.preprocessing.omni_requests import (
    _CHECKPOINTS,
    ModelSize,
    OmniSampleOverrides,
    OmniSetupArgs,
    OmniSetupOverrides,
)
from cosmos_framework.inference.preprocessing.requests import (
    ARPostSaturationMode,
    AttentionIOLayout,
    CheckpointOverrides,
    CheckpointType,
    CompiledRegion,
    ConfigFileType,
    CudaGraphScope,
    ParallelismPreset,
    QuantizationGranularity,
    QuantizationMethod,
    SampleOutputs,
    Training,
)
from cosmos_framework.runtime.launch.script_init import is_rank0
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.contracts.inference import InferenceExecutionPort


def _lora_overlay_from_setup(setup: object) -> LoRAOverlayConfig | None:
    """Return the ``LoRAOverlayConfig`` a setup asks for, or ``None``; a setup object without
    ``build_lora_overlay_config`` asks for none."""
    builder = getattr(setup, "build_lora_overlay_config", None)
    if not callable(builder):
        return None
    result = builder()
    return result if isinstance(result, LoRAOverlayConfig) else None


def _training_inferencer(setup: OmniSetupArgs, *, experiment_module: str | None = None) -> Inferencer:
    """Adopt the public checkpoint loader's executor without constructing a second model."""
    import attrs
    import torch

    from cosmos_framework.checkpoint.registrations import register_checkpoints
    from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
    from cosmos_framework.configs.core.legacy_identities import translate_config_file
    from cosmos_framework.inference.loading.compile import (
        apply_original_compiler_settings,
        compile_config_from_switches,
    )
    from cosmos_framework.runtime.assembly import project_inference_config, save_config
    from cosmos_framework.runtime.manifests.mot_checkpoint import load_model_from_checkpoint
    from cosmos_framework.runtime.transforms.lora import count_lora_modules, lora_b_l2_norm

    lora_overlay = _lora_overlay_from_setup(setup)
    replica_size = setup.cp_size * setup.cfgp_size
    compile_config = compile_config_from_switches(
        use_torch_compile=setup.use_torch_compile,
        use_cuda_graphs=setup.use_cuda_graphs,
        cuda_graph_scope=setup.cuda_graph_scope,
        compiled_region=setup.compiled_region,
        compile_dynamic=setup.compile_dynamic,
        dp_shard_size=setup.dp_shard_size,
        cp_size=setup.cp_size,
        cfgp_size=setup.cfgp_size,
        ep_size=setup.ep_size,
        ar_post_saturation_mode=setup.ar_post_saturation_mode,
        device="cuda",
    )
    quantization_config = QuantizationConfig(
        method=setup.quantization_method,
        fp8_granularity=setup.quantization_fp8_granularity,
        include_regex=list(setup.quantization_include_regex),
        exclude_regex=list(setup.quantization_exclude_regex),
        mixed_precision_first_steps=setup.mixed_precision_first_steps,
        mixed_precision_last_steps=setup.mixed_precision_last_steps,
        mixed_precision_reasoner_policy=setup.mixed_precision_reasoner_policy,
        mixed_precision_w8a16_cache=setup.mixed_precision_w8a16_cache,
    )
    config_file = translate_config_file(str(setup.config_file))
    apply_original_compiler_settings()
    register_checkpoints()
    executor, config = load_model_from_checkpoint(
        experiment_name=setup.experiment,
        config_file=config_file,
        checkpoint_path=setup.checkpoint_path,
        credential_path=setup.credential_path or None,
        parallelism_config={
            "enable_inference_mode": True,
            "inference_cpu_initialization": setup.enable_cpu_offload or setup.enable_layerwise_offload,
            "fsdp_cpu_offload": setup.fsdp_cpu_offload,
            "fsdp_separate_reasoner_mlp": setup.fsdp_separate_reasoner_mlp,
            "data_parallel_shard_degree": setup.dp_shard_size,
            "data_parallel_replicate_degree": setup.dp_replicate_size,
            "context_parallel_shard_degree": setup.cp_size,
            "cfg_parallel_shard_degree": setup.cfgp_size,
            "expert_parallel_shard_degree": setup.ep_size,
            "vae_load_balance_group_size": 1 if setup.use_separate_pipeline_vision_decode_gpu else replica_size,
        },
        compile_config=attrs.asdict(compile_config),
        quantization_config=attrs.asdict(quantization_config),
        load_ema_to_reg=setup.use_ema_weights,
        experiment_opts=[
            *setup.experiment_overrides,
            f"model.config.rectified_flow_inference_config.scheduler_type={setup.sampler}",
            f"model.config.attention_io_layout={setup.attention_io_layout}",
            *_causal_cache_experiment_overrides(setup),
        ],
        use_cache_checkpoint=setup.checkpoint_cache_dir is not None,
        cache_checkpoint_rootdir=str(setup.checkpoint_cache_dir or ""),
        load_lidar_tokenizer=setup.sample_overrides.joint_generation is not False,
        lora_overlay=lora_overlay,
        experiment_module=experiment_module,
        moe_backend=setup.moe_backend,
    )
    executor.pipeline.eval()
    # The checkpoint must load plain Linear parameters before the optional NVFP4 conversion.
    if hasattr(executor.pipeline, "maybe_convert_linears_to_nvfp4"):
        executor.pipeline.maybe_convert_linears_to_nvfp4()
    if lora_overlay is not None:
        # Post-transform invariant: confirm LoRA overlay completed and no subsequent transform stripped adapters.
        overlay_summary = getattr(executor.pipeline, "_lora_overlay_summary", None)
        if overlay_summary is None:
            raise RuntimeError("LoRA overlay was requested, but executor.pipeline._lora_overlay_summary is missing.")
        vfm_net = getattr(executor.pipeline, "net", None)
        if isinstance(vfm_net, torch.nn.Module):
            if count_lora_modules(vfm_net) == 0:
                raise RuntimeError("LoRA adapters are absent from executor.pipeline.net after inference setup.")
            b_norm = lora_b_l2_norm(vfm_net)
            if not math.isfinite(b_norm):
                raise RuntimeError(f"Loaded LoRA adapters have non-finite lora_B L2 norm ({b_norm!r}) after setup.")
            if not lora_overlay.zero_init and not lora_overlay.allow_zero_lora_b and b_norm == 0.0:
                raise RuntimeError("Loaded LoRA adapters have zero lora_B L2 norm after inference setup.")
    save_config(config, setup.output_dir)
    from cosmos_framework.inference.loading.compile import apply_causal_multiview_compiler_settings
    from cosmos_framework.inference.loading.pipeline import install_loaded_post_saturation_mode

    install_loaded_post_saturation_mode(executor)
    apply_causal_multiview_compiler_settings(executor.pipeline.config)
    owner = Inferencer.from_executor(executor, config_view=project_inference_config(config))
    owner.checkpoint_path = setup.checkpoint_path
    owner.dp_shard_size = setup.dp_shard_size
    owner.cp_size = setup.cp_size
    owner.cfgp_size = setup.cfgp_size
    owner.ep_size = setup.ep_size
    owner.sampler = setup.sampler
    owner.use_torch_compile = setup.use_torch_compile
    owner.use_cuda_graphs = setup.use_cuda_graphs
    owner.cuda_graph_scope = setup.cuda_graph_scope
    owner.compiled_region = setup.compiled_region
    owner.compile_dynamic = setup.compile_dynamic
    owner.ar_post_saturation_mode = setup.ar_post_saturation_mode
    owner._setup_args = setup
    return owner


def _causal_cache_experiment_overrides(setup: OmniSetupArgs) -> list[str]:
    """The public ``--kv-cache-inference-size`` / ``--attention-sink-size`` switches as Hydra overrides of the model
    config (0 selects the full history, i.e. ``null``; None leaves the checkpoint's value)."""
    overrides: list[str] = []
    if setup.kv_cache_inference_size is not None:
        overrides.append(f"model.config.kv_cache_inference_size={setup.kv_cache_inference_size or 'null'}")
    if setup.attention_sink_size is not None:
        overrides.append(f"model.config.attention_sink_size={setup.attention_sink_size}")
    return overrides


def training_inferencer(setup: OmniSetupArgs, *, experiment_module: str | None = None) -> Inferencer:
    """Build inference from a training recipe through its existing checkpoint loader."""
    return _training_inferencer(setup, experiment_module=experiment_module)


def _published_checkpoint_source(
    setup: OmniSetupArgs | OmniSetupOverrides, *, revision: str | None, local_files_only: bool
) -> str | Path:
    """Resolve the declared HF repository and subfolder with the caller's download policy."""
    if not isinstance(setup, OmniSetupArgs) or setup.checkpoint_hf is None:
        return setup.checkpoint_path
    if revision is None and not local_files_only:
        return setup.download_checkpoint()

    from huggingface_hub import snapshot_download

    checkpoint = setup.checkpoint_hf
    prefix = PurePosixPath(checkpoint.subdirectory)
    root = snapshot_download(
        repo_id=checkpoint.repository,
        repo_type=checkpoint.repository_type.value,
        revision=checkpoint.revision if revision is None else revision,
        local_files_only=local_files_only,
        allow_patterns=[str(prefix / pattern) for pattern in (checkpoint.include or ("*",))],
        ignore_patterns=[str(prefix / pattern) for pattern in checkpoint.exclude],
    )
    source = Path(root) / checkpoint.subdirectory
    if not source.is_dir():
        raise FileNotFoundError(f"HF checkpoint subdirectory does not exist: {source}")
    return source


def _flat_export_fingerprint(path: Path) -> str:
    """Identify the flat export's content, not only its location: a later export written over the same path (the next
    iteration of a run) must not be served the conversion of the earlier one. The export's completion marker and the
    sizes / modification times of its top-level files are enough to tell two exports apart."""
    parts: list[str] = []
    marker = path / "checkpoint.json"
    if marker.is_file():
        parts.append(hashlib.sha256(marker.read_bytes()).hexdigest())
    for entry in sorted(path.iterdir()):
        if entry.is_file():
            stat = entry.stat()
            parts.append(f"{entry.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


# Bump when conversion changes for unchanged inputs. Version 2 preserves geometry caption metadata.
_FLAT_EXPORT_CACHE_VERSION = 2


def _diffusers_from_flat_export(
    setup: OmniSetupArgs | OmniSetupOverrides,
    source: str | Path,
    *,
    flat_export_base: str | None,
    revision: str | None,
    local_files_only: bool,
) -> Path | None:
    """Convert a flat Hugging Face export to the diffusers layout once, locally; None for any other checkpoint.

    legacy: ``Cosmos3OmniModel._load_model``'s non-diffusers branch also read the flat stage-1 export of
    ``export_model.py`` (``model.net.*`` safetensors, ``config.json["model"]``), which the registry names
    ``Cosmos3-Nano`` / ``Cosmos3-Super`` resolve to. The published Inferencer reads only the diffusers layout, so the
    flat export goes through the existing exporter (``tools/export/hf_snapshot.py``, the legacy conversion) with the
    frozen components of the published snapshot of the same name, into the checkpoint cache. A flat export given by
    path, which legacy loaded the same way, takes its frozen components from ``flat_export_base``; without one, from
    the published snapshot of the reasoner its own document names (``catalog.flat_export_base``).
    """
    path = Path(source).expanduser()
    if not path.is_dir() or (path / "transformer" / "config.json").is_file():
        return None
    if not (path / "model.safetensors.index.json").is_file():
        return None
    public = flat_export_base or PUBLIC_MODELS.get(str(setup.checkpoint_path))
    if public is None:
        public = flat_export_base_of_document(path)
        if public is not None:
            log.info(f"The flat export {path} names a reasoner published with {public}; completing it from there")
    if public is None:
        raise ValueError(
            f"{path} is a flat Hugging Face export whose document names no published reasoner; set flat_export_base "
            f"to the diffusers snapshot that supplies its frozen components (registry names use their own: "
            f"{', '.join(PUBLIC_MODELS)})."
        )
    base = DiffusersSnapshot.from_pretrained(public, revision=revision, local_files_only=local_files_only).path
    root = Path(setup.checkpoint_cache_dir or Path.home() / ".cache/cosmos-framework/checkpoints").expanduser()
    key = f"{_FLAT_EXPORT_CACHE_VERSION}|{path.resolve()}|{base.resolve()}|{_flat_export_fingerprint(path)}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    output = root / "diffusers" / f"{public.strip('/').replace('/', '--')}-{digest}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output.parent / f"{output.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (output / "export_summary.json").is_file():
            shutil.rmtree(output, ignore_errors=True)
            staging = output.parent / f"{output.name}.tmp-{os.getpid()}"
            shutil.rmtree(staging, ignore_errors=True)
            # The exporter is a tool, not an inference dependency: run it on this import root as its CLI.
            import_root = str(Path(__file__).resolve().parents[2])
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(filter(None, [import_root, os.environ.get("PYTHONPATH")])),
            }
            log.info(f"Converting the flat export {path} to the diffusers layout in {output}")
            command = [
                sys.executable,
                "-m",
                "cosmos_framework.tools.export.hf_snapshot",
                "--checkpoint",
                str(path),
            ]
            command += ["--base-snapshot", str(base), "--output", str(staging)]
            subprocess.run(command, env=env, check=True)
            os.replace(staging, output)
    return output


def create_inferencer(
    setup: OmniSetupArgs | OmniSetupOverrides,
    *,
    revision: str | None = None,
    device: str = "cuda",
    local_files_only: bool = False,
    executor: InferenceExecutionPort | None = None,
    flat_export_base: str | None = None,
    experiment_module: str | None = None,
    input_paths: list[Path] | None = None,
) -> Inferencer:
    """Use the original checkpoint-type dispatch for resident and file-based callers.

    Resolved OmniSetupArgs from evaluation are retained; the public runner may pass
    the same existing overrides before lazy published-checkpoint loading.
    ``flat_export_base`` names the diffusers snapshot that completes a flat export given by path.
    """
    setup = setup.model_copy(deep=True)
    parallelism_preset = setup.parallelism_preset if isinstance(setup, OmniSetupOverrides) else "latency"
    cpu_offload = setup.enable_cpu_offload or setup.enable_layerwise_offload
    if cpu_offload or setup.prefill_text_kv:
        from cosmos_framework.parallelism.context import get_world_size

        if setup.enable_cpu_offload and setup.enable_layerwise_offload:
            raise ValueError("Choose either component CPU offload or layerwise offload")
        if (
            max(
                setup.dp_shard_size,
                setup.dp_replicate_size,
                setup.cp_size,
                setup.cfgp_size,
                get_world_size(),
                int(os.environ.get("WORLD_SIZE", "1")),
            )
            > 1
        ):
            raise ValueError("CPU offload and text K/V prefill support single-GPU inference only")
        if setup.use_cuda_graphs:
            raise ValueError("CPU offload and text K/V prefill require --no-use-cuda-graphs")
        if cpu_offload and (setup.quantization_method is not None or setup.mixed_precision_w8a16_cache != "none"):
            raise ValueError(
                "CPU offload supports BF16 or checkpoint FP8 and requires --mixed-precision-w8a16-cache none"
            )
        # A single-GPU staging request must not infer extra FSDP ranks from resident model size.
        if setup.dp_shard_size == 0:
            setup.dp_shard_size = 1
    if executor is None and isinstance(setup, OmniSetupOverrides) and setup.checkpoint_path in _CHECKPOINTS:
        setup = setup.build_setup()
    checkpoint = setup if isinstance(setup, OmniSetupArgs) else None
    local_checkpoint = Path(setup.checkpoint_path).expanduser()
    if (local_checkpoint / "model").is_dir():
        local_checkpoint = local_checkpoint / "model"
    local_dcp = (local_checkpoint / ".metadata").exists() or any(local_checkpoint.glob("*.distcp"))
    remote_dcp = setup.checkpoint_path.startswith(("s3://", "http://", "https://"))
    if checkpoint is None and executor is None and (remote_dcp or local_dcp):
        checkpoint = CheckpointOverrides(
            checkpoint_path=setup.checkpoint_path,
            config_file=setup.config_file,
            experiment=setup.experiment,
            experiment_overrides=list(setup.experiment_overrides),
            credential_path=setup.credential_path,
            checkpoint_cache_dir=setup.checkpoint_cache_dir,
            use_ema_weights=setup.use_ema_weights,
            lora_checkpoint_path=setup.lora_checkpoint_path,
            lora_credential_path=setup.lora_credential_path,
            lora_weights_source=setup.lora_weights_source,
            lora_rank=setup.lora_rank,
            lora_alpha=setup.lora_alpha,
            lora_target_modules=setup.lora_target_modules,
            lora_zero_init=setup.lora_zero_init,
        ).build_checkpoint(checkpoints={})
    if checkpoint is not None and isinstance(setup, OmniSetupOverrides):
        setup = setup.model_copy(update=checkpoint.model_dump())
    if (
        executor is None
        and checkpoint is not None
        and checkpoint.checkpoint_type == CheckpointType.DCP
        and checkpoint.config_file_type == ConfigFileType.MODULE
    ):
        from cosmos_framework.parallelism.context import _maybe_init_distributed

        if revision is not None or device != "cuda" or local_files_only:
            log.warning(
                "The training DCP recipe loader uses its checkpoint path and configured CUDA placement; "
                "revision, device and local_files_only are not applied on this route."
            )
        _maybe_init_distributed()
        with sync_distributed_errors():
            # The native loader constructs its mesh before Inferencer.run reads the files.
            # With explicit CFG and sample skipping, check the fixed mesh against admitted requests.
            defer_radar_check = input_paths is not None and setup.skip_invalid_samples and setup.cfgp_size > 1
            radar_requested = False
            if not defer_radar_check:
                radar_requested = setup.sample_overrides.requests_radar()
                if (
                    not radar_requested
                    and input_paths is not None
                    and (setup.cfgp_size != 1 or setup.use_torch_compile)
                ):
                    radar_requested = any(
                        request.requests_radar()
                        for request in OmniSampleOverrides.from_files(input_paths, overrides=setup.sample_overrides)
                    )
            if isinstance(setup, OmniSetupOverrides):
                setup = setup.build_setup(
                    resolve_native_radar_mesh=radar_requested, experiment_module=experiment_module
                )
            elif radar_requested or input_paths is None:
                setup = setup.resolve_native_radar_mesh(
                    radar_requested=radar_requested,
                    world_size=_rank_world_size()[1],
                    experiment_module=experiment_module,
                )
        require_matching_inference_mesh(
            (setup.dp_shard_size, setup.dp_replicate_size, setup.cp_size, setup.cfgp_size, setup.ep_size)
        )
        owner = (
            training_inferencer(setup, experiment_module=experiment_module)
            if experiment_module is not None
            else training_inferencer(setup)
        )
        owner.parallelism_preset = parallelism_preset
    else:
        if _lora_overlay_from_setup(setup) is not None:
            raise ValueError(
                "LoRA DCP overlay (lora_checkpoint_path / lora_zero_init) is only supported on the "
                "training DCP MODULE recipe loader without an adopted executor."
            )
        # Resolved legacy setups may pin a different repository/subfolder/revision than the public alias.
        if (
            executor is None
            and revision is not None
            and isinstance(setup, OmniSetupArgs)
            and setup.checkpoint_hf is not None
        ):
            # Revalidate to discard a private download cache associated with the original revision.
            checkpoint_hf = type(setup.checkpoint_hf).model_validate(
                {**setup.checkpoint_hf.model_dump(), "revision": revision}
            )
            setup = setup.model_copy(update={"checkpoint_hf": checkpoint_hf})
        source = (
            _published_checkpoint_source(setup, revision=revision, local_files_only=local_files_only)
            if executor is None
            else setup.checkpoint_path
        )
        if executor is None:
            source = (
                _diffusers_from_flat_export(
                    setup,
                    source,
                    flat_export_base=flat_export_base,
                    revision=revision,
                    local_files_only=local_files_only,
                )
                or source
            )
        owner = Inferencer(
            source,
            revision=revision,
            device=device,
            local_files_only=local_files_only,
            executor=executor,
            parallelism_preset=parallelism_preset,
            dp_shard_size=setup.dp_shard_size,
            cp_size=setup.cp_size,
            cfgp_size=setup.cfgp_size,
            ep_size=setup.ep_size,
            fsdp_separate_reasoner_mlp=setup.fsdp_separate_reasoner_mlp,
            moe_backend=setup.moe_backend,
            sampler=setup.sampler,
            use_torch_compile=setup.use_torch_compile,
            use_cuda_graphs=setup.use_cuda_graphs,
            cuda_graph_scope=setup.cuda_graph_scope,
            compiled_region=setup.compiled_region,
            compile_dynamic=setup.compile_dynamic,
        )
    owner.ar_post_saturation_mode = setup.ar_post_saturation_mode
    if (cpu_offload or setup.prefill_text_kv) and owner.executor is not None:
        from cosmos_framework.inference.optimization.component_offload import install_text_prefill

        install_text_prefill(owner.executor.pipeline, setup, device)
    owner.attention_io_layout = setup.attention_io_layout
    owner.kv_cache_inference_size = setup.kv_cache_inference_size
    owner.attention_sink_size = setup.attention_sink_size
    owner._setup_args = setup
    return owner


def run_inference(
    input_paths: list[Path],
    output_dir: Path,
    *,
    checkpoint_path: str | Path = "nvidia/Cosmos3-Nano",
    credential_path: str = "credentials/<credential>.secret",
    checkpoint_cache_dir: Path | None = None,
    flat_export_base: str | None = None,
    use_ema_weights: bool = True,
    model_size: ModelSize | None = None,
    revision: str | None = None,
    config_file: Path | None = None,
    device: str = "cuda",
    local_files_only: bool = False,
    sample_overrides: OmniSampleOverrides | None = None,
    optimize_multiview_raw_pixel_memory: bool | None = None,
    pipeline: InferenceExecutionPort | None = None,
    keep_going: bool = False,
    resume: bool = False,
    skip_invalid_samples: bool = False,
    guardrails: bool = False,
    offload_guardrail_models: bool = False,
    experiment: str = "",
    experiment_overrides: list[str] | None = None,
    parallelism_preset: ParallelismPreset = "latency",
    dp_shard_size: int = 0,
    dp_replicate_size: int = 0,
    cp_size: int = 0,
    attention_io_layout: AttentionIOLayout = "sequence_sharded",
    kv_cache_inference_size: int | None = None,
    attention_sink_size: int | None = None,
    cfgp_size: int = 0,
    ep_size: int = 1,
    enable_cpu_offload: bool = False,
    enable_layerwise_offload: bool = False,
    quantization_method: QuantizationMethod | None = None,
    quantization_fp8_granularity: QuantizationGranularity = "per_row",
    mixed_precision_first_steps: int = 0,
    mixed_precision_last_steps: int = 0,
    prefill_text_kv: bool = False,
    fsdp_separate_reasoner_mlp: bool = False,
    moe_backend: MoEBackendChoice | None = None,
    sampler: Literal["unipc", "edm"] = "unipc",
    max_model_len: int | None = None,
    max_num_seqs: int | None = 1,
    condition_stream_encode: bool = False,
    use_batched_cfg: BatchedCfgMode = "auto",
    use_vae_decode_compile: bool = False,
    use_vae_encode_compile: bool = False,
    use_taehv_super_decoder: bool = False,
    use_separate_pipeline_vision_decode_gpu: bool = False,
    diffusion_cache: bool = False,
    diffusion_cache_thresh: float | None = None,
    diffusion_cache_residual_order: int | None = None,
    diffusion_cache_max_consecutive_cached: int | None = None,
    debug: bool = False,
    profile: bool = False,
    benchmark: bool = False,
    warmup: int = 0,
    num_iterations: int = 1,
    use_torch_compile: bool = True,
    use_cuda_graphs: bool = False,
    cuda_graph_scope: CudaGraphScope = "block",
    compiled_region: CompiledRegion = "all",
    compile_dynamic: bool = True,
    ar_post_saturation_mode: ARPostSaturationMode = "default",
    lora_checkpoint_path: str | None = None,
    lora_credential_path: str | None = None,
    lora_weights_source: LoRAWeightsSource = "auto",
    lora_rank: int | None = None,
    lora_alpha: float | None = None,
    lora_target_modules: str | None = None,
    lora_zero_init: bool = False,
) -> list[SampleOutputs]:
    """Run requests through the Inferencer lifecycle owner.

    DCP checkpoints with a MODULE recipe use the public training checkpoint loader.
    The recipe retains its configured pipeline and executor in inference mode.
    """
    from cosmos_framework.inference.optimization.diffusion_cache_setup import DiffusionCacheOptions

    # Preserve the standalone API's validation boundary before constructing the complete setup receipt.
    validate_pass_options(warmup=warmup, num_iterations=num_iterations, benchmark=benchmark)
    DiffusionCacheOptions(
        enabled=diffusion_cache,
        thresh=diffusion_cache_thresh,
        residual_order=diffusion_cache_residual_order,
        max_consecutive_cached=diffusion_cache_max_consecutive_cached,
    ).validate()
    setup = OmniSetupOverrides(
        checkpoint_path=str(checkpoint_path),
        config_file=str(config_file)
        if config_file is not None
        else "cosmos_framework/configs/base/config.py",
        experiment=experiment,
        experiment_overrides=list(experiment_overrides or []),
        output_dir=output_dir,
        credential_path=credential_path,
        checkpoint_cache_dir=checkpoint_cache_dir,
        use_ema_weights=use_ema_weights,
        lora_checkpoint_path=lora_checkpoint_path,
        lora_credential_path=lora_credential_path,
        lora_weights_source=lora_weights_source,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_target_modules=lora_target_modules,
        lora_zero_init=lora_zero_init,
        model_size=model_size,
        sample_overrides=sample_overrides or OmniSampleOverrides(),
        parallelism_preset=parallelism_preset,
        dp_shard_size=dp_shard_size,
        dp_replicate_size=dp_replicate_size,
        cp_size=cp_size,
        attention_io_layout=attention_io_layout,
        kv_cache_inference_size=kv_cache_inference_size,
        attention_sink_size=attention_sink_size,
        cfgp_size=cfgp_size,
        ep_size=ep_size,
        enable_cpu_offload=enable_cpu_offload,
        enable_layerwise_offload=enable_layerwise_offload,
        quantization_method=quantization_method,
        quantization_fp8_granularity=quantization_fp8_granularity,
        mixed_precision_first_steps=mixed_precision_first_steps,
        mixed_precision_last_steps=mixed_precision_last_steps,
        prefill_text_kv=prefill_text_kv,
        fsdp_separate_reasoner_mlp=fsdp_separate_reasoner_mlp,
        moe_backend=moe_backend,
        sampler=sampler,
        use_torch_compile=use_torch_compile,
        use_cuda_graphs=use_cuda_graphs,
        cuda_graph_scope=cuda_graph_scope,
        compiled_region=compiled_region,
        compile_dynamic=compile_dynamic,
        ar_post_saturation_mode=ar_post_saturation_mode,
        use_batched_cfg=use_batched_cfg,
        use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
        use_vae_decode_compile=use_vae_decode_compile,
        use_vae_encode_compile=use_vae_encode_compile,
        use_taehv_super_decoder=use_taehv_super_decoder,
        keep_going=keep_going,
        skip_invalid_samples=skip_invalid_samples,
        guardrails=guardrails,
        offload_guardrail_models=offload_guardrail_models,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        condition_stream_encode=condition_stream_encode,
        diffusion_cache=diffusion_cache,
        diffusion_cache_thresh=diffusion_cache_thresh,
        diffusion_cache_residual_order=diffusion_cache_residual_order,
        diffusion_cache_max_consecutive_cached=diffusion_cache_max_consecutive_cached,
        debug=debug,
        profile=profile,
        benchmark=benchmark,
        warmup=warmup,
        num_iterations=num_iterations,
    )
    owner = create_inferencer(
        setup,
        revision=revision,
        device=device,
        local_files_only=local_files_only,
        executor=pipeline,
        flat_export_base=flat_export_base,
        input_paths=input_paths,
    )
    if getattr(owner, "_config_view", None) is not None:
        # These values have already been consumed by the loader; config_view is authoritative for requests.
        config_file, experiment, experiment_overrides = None, "", None
        assert owner._setup_args is not None
        use_batched_cfg = owner._setup_args.use_batched_cfg
    return owner.run(
        input_paths,
        output_dir,
        config_file=config_file,
        sample_overrides=sample_overrides,
        optimize_multiview_raw_pixel_memory=optimize_multiview_raw_pixel_memory,
        keep_going=keep_going,
        resume=resume,
        skip_invalid_samples=skip_invalid_samples,
        guardrails=guardrails,
        offload_guardrail_models=offload_guardrail_models,
        experiment=experiment,
        experiment_overrides=experiment_overrides,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        use_batched_cfg=use_batched_cfg,
        use_vae_decode_compile=use_vae_decode_compile,
        use_vae_encode_compile=use_vae_encode_compile,
        use_taehv_super_decoder=use_taehv_super_decoder,
        use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
        diffusion_cache=diffusion_cache,
        diffusion_cache_thresh=diffusion_cache_thresh,
        diffusion_cache_residual_order=diffusion_cache_residual_order,
        diffusion_cache_max_consecutive_cached=diffusion_cache_max_consecutive_cached,
        debug=debug,
        profile=profile,
        benchmark=benchmark,
        warmup=warmup,
        num_iterations=num_iterations,
    )


@dataclass
class InferenceArgs:
    input: Annotated[list[Path], tyro.conf.arg(aliases=("-i", "--input-files"))]
    """Input JSON/JSONL/YAML request files, retaining original sample fields."""
    output: Annotated[Path, tyro.conf.arg(aliases=("-o", "--output-dir"))]
    """Output root; a sample's artifacts are written to <name>/ (``<name>/<output index>/`` when ``num_outputs > 1``)."""
    checkpoint_path: str = "nvidia/Cosmos3-Nano"
    """Public model alias, Hugging Face repository ID, local snapshot, or local/S3 training checkpoint."""
    credential_path: Training[str] = "credentials/<credential>.secret"
    """Path to S3 credentials file for remote checkpoint loading."""
    checkpoint_cache_dir: Path | None = None
    """Directory for caching S3 checkpoints and the Diffusers conversion of a flat export (default
    ``~/.cache/cosmos-framework/checkpoints``)."""
    flat_export_base: Training[str | None] = None
    """Diffusers snapshot (Hugging Face repository or local directory) that completes a flat export given by path."""
    use_ema_weights: Training[bool] = True
    """If True, use EMA weights. Otherwise, use regular weights."""
    model_size: Training[ModelSize | None] = None
    """Model size override for custom checkpoints."""
    revision: str | None = None
    config_file: Path | None = None
    """Optional exported inference configuration or MODULE recipe for a training checkpoint."""
    experiment: Training[str] = ""
    """Hydra experiment name."""
    experiment_overrides: Training[list[str]] = field(default_factory=list)
    """Hydra experiment overrides."""
    device: str = "cuda"
    local_files_only: bool = False
    keep_going: bool = False
    """If True, record per-sample errors as ``status='error'`` outputs and continue instead of raising them."""
    resume: bool = False
    """Reuse verified matching file outputs and retry missing or failed samples. By default, reruns regenerate.
    Timing runs always execute every pass. With --resume, mismatched or unverified successes require a fresh directory."""
    skip_invalid_samples: bool = False
    """If True, skip samples whose modality (e.g. action, sound) is not supported by the
    loaded model and emit a ``status='skip'`` output instead of raising. Useful for tests
    and examples that exercise multiple modalities against checkpoints with varying support."""
    guardrails: bool = True
    """Enable guardrails."""
    offload_guardrail_models: bool = False
    """Offload guardrail models to CPU."""
    debug: bool = False
    """If True, enable debug outputs."""
    profile: bool = False
    """Run profiler and save report to output directory."""
    benchmark: bool = False
    """If set, measures and reports inference runtime (disables tqdm)."""
    warmup: int = 0
    """Number of warmup generations before each sample."""
    num_iterations: int = 1
    """Number of benchmark generations to run after warmup."""
    parallelism_preset: ParallelismPreset = "latency"
    """Preset for automatic sharding."""
    dp_shard_size: int = 0
    """FSDP size."""
    dp_replicate_size: int = 0
    """Data parallel (replica) size; 0 derives it from the world size and ``dp_shard_size``."""
    enable_cpu_offload: bool = False
    """Keep one decoder pathway on GPU at a time (single GPU, CUDA graphs disabled)."""
    enable_layerwise_offload: bool = False
    """Stream decoder layers through two GPU slots (single GPU, CUDA graphs disabled)."""
    quantization_method: QuantizationMethod | None = None
    """Post-training quantization method for replicated model weights."""
    quantization_fp8_granularity: QuantizationGranularity = "per_row"
    """FP8 scale granularity."""
    mixed_precision_first_steps: int = 0
    """Number of initial denoising steps with A16 activations for FP8 weights."""
    mixed_precision_last_steps: int = 0
    """Number of final denoising steps with A16 activations for FP8 weights."""
    prefill_text_kv: bool = False
    """Prepare text K/V once before denoising. Both offload modes enable this implicitly."""

    fsdp_separate_reasoner_mlp: bool = False
    """Shard reasoner MLPs separately during inference, preserving the model's opt-in FSDP policy."""
    moe_backend: MoEBackendChoice | None = None
    """Routed-expert backend. Unset keeps the model config's backend (native by default)."""
    cp_size: int = 0
    """Context parallel size."""
    ep_size: int = 1
    """Expert parallel degree; must divide cp_size, so each EP group stays inside one CFG branch of one replica."""
    attention_io_layout: AttentionIOLayout = "sequence_sharded"
    """Tensor layout at the attention boundary under context parallelism: ``sequence_sharded`` keeps the surrounding
    projections/MLP on sequence shards (all-to-all before and after attention), ``replicated`` keeps the hidden states
    replicated and slices local heads at the attention."""
    cfgp_size: int = 0
    """CFG (Classifier Free Guidance) parallel size.

    If set to 1, runs conditional and unconditional guidance on the same GPU.
    If set to 2, parallelizes conditional and unconditional guidance onto two GPUs.
    """
    sampler: Literal["unipc", "edm"] = "unipc"
    """Solver selection of the original setup; only ``unipc`` runs on this route (``edm`` is rejected with the reason)."""
    plateau_schedule: Training[list[float] | None] = None
    """``CLEAN NOISY`` or ``CLEAN NOISY START`` in logit(sigma): sample UniPC on the log-SNR plateau grid with
    continuous timesteps instead of the shifted uniform grid (``--shift`` is then ignored; START defaults to the
    shift-6 grid's first step). Sets ``model.config.rectified_flow_inference_config.plateau_schedule`` for a training
    checkpoint loaded with ``--experiment``. Example: ``--plateau-schedule -1.35 5.65``."""
    use_torch_compile: bool = True
    """Whether to use torch compile."""
    use_cuda_graphs: bool = False
    """Whether to use CUDA graphs. The original marks this switch ``TODO: Doesn't work with t2v on H100``
    (``args.py:2812``); at the baseline the graphs fail on the editing requests (inductor ``NameError`` in
    ``cudagraph_trees``) on both sides, see ``task_records/RF-033-1.md``."""
    cuda_graph_scope: CudaGraphScope = "block"
    """CUDA-graph granularity for AR inference: "block" = one inductor CUDA-graph tree per decoder
    block; "forward" = one explicit graph per whole AR forward (static-shape KV path)."""
    compiled_region: CompiledRegion = "all"
    """Torch compile region."""
    compile_dynamic: bool = True
    """Compile with symbolic-shape kernels (maps to ``torch.compile(dynamic=...)``).

    Defaults to ``True`` for backward compatibility with training, which can
    see varying shapes across batches.  Setting to ``False`` produces faster
    kernels when the shapes are stable (e.g. single-prompt AR inference), at
    the cost of a recompile on shape change.
    """
    ar_post_saturation_mode: ARPostSaturationMode = "default"
    """AR inference execution mode once the rolling KV window is saturated: "default" keeps the global compile and
    CUDA-graph switches, "static-compile" and "cuda-graph" run the saturated forward on the static-shape path."""
    max_model_len: int | None = None
    """Maximum total tokens per batch.  When set, samples are packed into
    batches by token count."""
    max_num_seqs: int | None = 1
    """Maximum number of sequences per batch.  When set, samples are packed into
    batches by number of sequences."""
    condition_stream_encode: bool = False
    """Stream internal Transfer condition frames through the causal VAE one generation chunk at a time.

    Requires internal Transfer support (COSMOS_TRAINING=1). False preserves the legacy
    full-condition encode. Streaming batches use the standard max_num_seqs and max_model_len limits.
    """
    kv_cache_inference_size: int | None = None
    """Causal history window in latent frames; 0 selects full history, None preserves the checkpoint."""
    attention_sink_size: int | None = None
    """Number of initial latent frames retained by the causal cache; None preserves the checkpoint."""
    use_batched_cfg: BatchedCfgMode = "auto"
    """Run conditional and unconditional CFG branches as a single batched forward of
    size 2N instead of two sequential N-forwards. ``auto`` (the default) batches when
    one GPU's share of the batch's generated tokens is at most 5,000 per forward
    (context parallelism divides the count), never when guidance is 1.0, and only on
    the GPUs the ceiling was measured on (H100 SXM, GB200). ``on`` forces batching
    wherever it is legal; ``off`` runs the two branches sequentially. Batching
    increases peak activation memory. Bare ``--use-batched-cfg`` and
    ``--no-use-batched-cfg`` still select ``on`` and ``off``, respectively.
    Batching is overridden when cfg-parallel
    (``cfgp_size > 1``) is selected."""
    use_vae_encode_compile: bool = False
    """Whether to AOT-compile the Wan VAE encoder's chunks for the default sample resolution at startup."""
    use_vae_decode_compile: bool = False
    """Whether to statically compile steady-state Wan VAE decoder slices."""
    use_taehv_super_decoder: bool = False
    """Whether to replace the Wan 2.2 decoder with the TAEHV Super decoder."""
    use_separate_pipeline_vision_decode_gpu: bool = False
    """Whether to place pipeline vision decode on a spare local GPU when one is available."""
    diffusion_cache: bool = True
    """Enable the diffusion-time inference cache.
    Shared inference setup disables the cache by default. The inference CLI enables
    it by default; pass ``--no-diffusion-cache`` to disable it. Caching is based on
    SeaCache: Spectral-Evolution-Aware Cache for Accelerating Diffusion Models
    (https://arxiv.org/abs/2602.18993). Autoregressive and KV-cache generation
    bypass the cache automatically.
    """
    diffusion_cache_thresh: float | None = None
    """Accumulated relative-L1 threshold (``diffusion_cache_thresh``), shared by the
    conditional and unconditional pathways. Larger values allow more skipping at
    the cost of lower fidelity. ``None`` uses the ``DiffusionCache.Config`` default
    (0.25). Only takes effect when diffusion cache is enabled."""
    diffusion_cache_residual_order: int | None = None
    """Polynomial order for extrapolating the generation residual on a skipped step via
    Newton divided differences: 0 = constant reuse, 1 = linear, 2 = quadratic.
    ``None`` uses the default (1).  Only used when diffusion cache is enabled."""
    diffusion_cache_max_consecutive_cached: int | None = None
    """Maximum consecutive residual reuses per CFG pathway before forcing a full
    evaluation. ``0`` disables the limit and ``None`` uses the cache default (2).
    Only used when diffusion cache is enabled."""
    optimize_multiview_raw_pixel_memory: Annotated[bool | None, tyro.conf.arg(constructor=bool)] = None
    """Reduce peak multiview GPU memory by staging one camera at a time from CPU during VAE encoding.

    Omitting this flag keeps the sample JSON value, which defaults to disabled.
    """
    sample: tyro.conf.OmitArgPrefixes[OmniSampleOverrides] = field(default_factory=OmniSampleOverrides)
    lora_checkpoint_path: Training[str | None] = None
    """Optional trainable-only LoRA DCP checkpoint directory (local or s3://) overlaid onto checkpoint_path."""
    lora_credential_path: Training[str | None] = None
    """Optional S3 credentials file for lora_checkpoint_path (defaults to credential_path)."""
    lora_weights_source: Training[LoRAWeightsSource] = "auto"
    """Namespace to load from lora_checkpoint_path: 'auto' (follows base EMA preference), 'net', or 'net_ema'."""
    lora_rank: Training[int | None] = None
    """Optional LoRA rank override (defaults to the experiment / pipeline config value)."""
    lora_alpha: Training[float | None] = None
    """Optional LoRA alpha override (defaults to the experiment / pipeline config value)."""
    lora_target_modules: Training[str | None] = None
    """Optional comma-separated LoRA target modules override."""
    lora_zero_init: Training[bool] = False
    """Inject zero-initialized LoRA adapters (lora_B = 0) without loading an adapter checkpoint; the adapters then add
    nothing to the base model."""


def init_cli_logging(output_dir: Path) -> None:
    """Attach the console sink and the output directory's ``console.log`` / ``debug.log`` (the original script entry)."""
    from cosmos_framework.runtime.launch import script_init

    script_init._init_log_console()
    script_init.init_cli_console()
    # The CLI starts logging before request validation. A rejected rerun must not truncate prior logs.
    script_init.init_output_dir(output_dir, resume=(output_dir / "setup_args.json").is_file())


PLATEAU_SCHEDULE_OVERRIDE = "model.config.rectified_flow_inference_config.plateau_schedule="


def with_plateau_schedule(experiment_overrides: list[str], edges: list[float] | None) -> list[str]:
    """``experiment_overrides`` with ``edges`` as the plateau grid override, replacing any earlier one."""
    if edges is None:
        return list(experiment_overrides)
    if len(edges) not in (2, 3):
        raise ValueError(f"--plateau-schedule needs CLEAN NOISY [START], got {edges}")
    kept = [override for override in experiment_overrides if not override.startswith(PLATEAU_SCHEDULE_OVERRIDE)]
    return [*kept, f"{PLATEAU_SCHEDULE_OVERRIDE}[{','.join(repr(float(value)) for value in edges)}]"]


def _normalize_batched_cfg_flags(argv: list[str]) -> list[str]:
    """Translate the legacy Boolean switches without consuming explicit mode values."""
    normalized = argv.copy()
    for i, token in enumerate(argv):
        if token == "--":
            break
        if token in ("--no-use-batched-cfg", "--no_use_batched_cfg"):
            normalized[i] = "--use-batched-cfg=off"
        elif token in ("--use-batched-cfg", "--use_batched_cfg") and (
            i + 1 == len(argv) or argv[i + 1].startswith(("-", "sample:"))
        ):
            normalized[i] = "--use-batched-cfg=on"
    return normalized


def main() -> None:
    args = tyro.cli(InferenceArgs, args=_normalize_batched_cfg_flags(sys.argv[1:]), console_outputs=is_rank0())
    validate_sampler(args.sampler)
    validate_pass_options(warmup=args.warmup, num_iterations=args.num_iterations, benchmark=args.benchmark)
    init_cli_logging(args.output)
    log.debug(f"{args.__class__.__name__}({args})")
    outputs = run_inference(
        args.input,
        args.output,
        checkpoint_path=args.checkpoint_path,
        credential_path=args.credential_path,
        checkpoint_cache_dir=args.checkpoint_cache_dir,
        flat_export_base=args.flat_export_base,
        use_ema_weights=args.use_ema_weights,
        lora_checkpoint_path=args.lora_checkpoint_path,
        lora_credential_path=args.lora_credential_path,
        lora_weights_source=args.lora_weights_source,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        lora_zero_init=args.lora_zero_init,
        model_size=args.model_size,
        revision=args.revision,
        config_file=args.config_file,
        device=args.device,
        local_files_only=args.local_files_only,
        sample_overrides=args.sample,
        optimize_multiview_raw_pixel_memory=args.optimize_multiview_raw_pixel_memory,
        keep_going=args.keep_going,
        resume=args.resume,
        skip_invalid_samples=args.skip_invalid_samples,
        guardrails=args.guardrails,
        offload_guardrail_models=args.offload_guardrail_models,
        experiment=args.experiment,
        experiment_overrides=with_plateau_schedule(args.experiment_overrides, args.plateau_schedule),
        parallelism_preset=args.parallelism_preset,
        dp_shard_size=args.dp_shard_size,
        dp_replicate_size=args.dp_replicate_size,
        cp_size=args.cp_size,
        attention_io_layout=args.attention_io_layout,
        cfgp_size=args.cfgp_size,
        ep_size=args.ep_size,
        enable_cpu_offload=args.enable_cpu_offload,
        enable_layerwise_offload=args.enable_layerwise_offload,
        quantization_method=args.quantization_method,
        quantization_fp8_granularity=args.quantization_fp8_granularity,
        mixed_precision_first_steps=args.mixed_precision_first_steps,
        mixed_precision_last_steps=args.mixed_precision_last_steps,
        prefill_text_kv=args.prefill_text_kv,
        fsdp_separate_reasoner_mlp=args.fsdp_separate_reasoner_mlp,
        moe_backend=args.moe_backend,
        sampler=args.sampler,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        condition_stream_encode=args.condition_stream_encode,
        kv_cache_inference_size=args.kv_cache_inference_size,
        attention_sink_size=args.attention_sink_size,
        use_batched_cfg=args.use_batched_cfg,
        use_vae_decode_compile=args.use_vae_decode_compile,
        use_vae_encode_compile=args.use_vae_encode_compile,
        use_taehv_super_decoder=args.use_taehv_super_decoder,
        use_separate_pipeline_vision_decode_gpu=args.use_separate_pipeline_vision_decode_gpu,
        diffusion_cache=args.diffusion_cache,
        diffusion_cache_thresh=args.diffusion_cache_thresh,
        diffusion_cache_residual_order=args.diffusion_cache_residual_order,
        diffusion_cache_max_consecutive_cached=args.diffusion_cache_max_consecutive_cached,
        debug=args.debug,
        profile=args.profile,
        benchmark=args.benchmark,
        warmup=args.warmup,
        num_iterations=args.num_iterations,
        use_torch_compile=args.use_torch_compile,
        use_cuda_graphs=args.use_cuda_graphs,
        cuda_graph_scope=args.cuda_graph_scope,
        compiled_region=args.compiled_region,
        compile_dynamic=args.compile_dynamic,
        ar_post_saturation_mode=args.ar_post_saturation_mode,
    )
    from cosmos_framework.parallelism import context

    context.destroy_process_group()
    failed = [output for output in outputs if output.status == "error"]
    if failed:
        raise SystemExit("\n".join(f"{output.name}: {output.message}" for output in failed))
