# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Resolve the single-turn recipe's owned rollout service before its Ray actors start."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from cosmos_framework.posttrain.config.build import sampling_params, vllm_engine_kwargs

from cosmos_framework.posttrain.config.rl import (
    GRPO_ALGORITHMS,
    GRPOConfig,
    RolloutConfig,
    require_static_tp_rollout,
    require_weight_update_mode,
)
from cosmos_framework.posttrain.config.speculative import (
    effective_speculative_method,
    normalize_speculative_config,
    uses_block_verification,
)
from cosmos_framework.posttrain.control.loop.offload import configured_offload_cycle
from cosmos_framework.posttrain.roles.rollout import vllm_quantization
from cosmos_framework.posttrain.roles.rollout.serving.config import (
    R3_OPTIMIZATIONS,
    RuntimeConfig,
    require_servable_draft,
    require_static_tp,
    restore_r3_settings,
    runtime_arguments,
    runtime_topology,
    validate_runtime_image,
    validate_serving_output_directory,
)
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.processes import _flag
from cosmos_framework.posttrain.roles.rollout.vllm_weights import (
    _WEIGHTLESS_SPECULATIVE_METHODS,
    _draft_checkpoint_files,
)

_logger = logging.getLogger(__name__)


def _runtime_image(template: dict[str, Any]) -> str:
    image = template.get("image") or os.getenv("POSTTRAIN_CONTAINER_IMAGE") or os.getenv("CONTAINER_IMAGE")
    if not image:
        raise ValueError(
            "single-turn GRPO needs its shared runtime image: set POSTTRAIN_CONTAINER_IMAGE "
            "or supply runtime.image in rollout.service_config"
        )
    validate_runtime_image(image)
    return image


def _service_template(
    rollout: RolloutConfig,
    *,
    offload_cycle: bool,
    async_collection: bool,
    tp_shards: bool,
    disaggregated: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Preflight and launch must validate the same mesh, using the recipe's total TP degree."""
    path = getattr(rollout, "service_config", None)
    template = json.loads(Path(path).read_text()) if path else {}
    proxy = template.get("proxy", {})
    for key in ("multi_turn_session_routing", "multi_turn_eval_session_routing"):
        if key in proxy:
            raise ValueError(f"service_config proxy.{key} is controller-owned and unavailable to SingleTurn")
    mode = require_weight_update_mode(
        proxy.get("weight_update_mode"),
        async_enabled=async_collection,
        allow_unset=True,
        context="rollout.service_config",
    )
    if async_collection:
        proxy["weight_update_mode"] = mode
    runtime = template.get("runtime", {})
    _refuse_template_speculative_flags(runtime)
    runtime.update(
        tensor_parallel_size=rollout.tensor_parallel_size,
        weight_updates=True,
        sleep_level=rollout.sleep_level if offload_cycle else None,
    )
    _, tp, nodes = runtime_topology(runtime)
    if nodes > 1:
        sync_colocated = not async_collection and mode == "session_drain" and offload_cycle
        async_disaggregated = (
            async_collection and mode == "retract" and not offload_cycle and disaggregated is not False
        )
        if not (sync_colocated or async_disaggregated):
            raise ValueError(
                "single-turn multi-node TP requires either synchronous colocated training with "
                "rl.colocated_offload=true and proxy.weight_update_mode='session_drain', or "
                "disaggregated async training (rl.max_weight_staleness != 0) with "
                "proxy.weight_update_mode='retract' and without sleep_level"
            )
        if "model_path" in runtime and Path(runtime["model_path"]).resolve() != Path(rollout.name_or_path).resolve():
            raise ValueError("rollout.name_or_path and runtime.model_path must name the same checkpoint")
    if nodes > 1 or tp_shards:
        setting = "rl.weight_sync_tp_shards" if tp_shards else "runtime.nodes_per_replica > 1"
        require_static_tp_rollout(rollout, tp, setting)
        if nodes == 1:
            require_static_tp(runtime.get("engine_arguments", ()))
    return proxy, runtime


# vLLM 0.30.0 engine flags that set its SpeculativeConfig: ``--speculative-config`` (short ``-sc``) and the
# per-key ``--spec-method``/``--spec-model``/``--spec-tokens`` (``EngineArgs.create_speculative_config``).
_SPECULATIVE_ENGINE_FLAGS = frozenset({"--speculative-config", "-sc", "--spec-method", "--spec-model", "--spec-tokens"})


def _refuse_template_speculative_flags(runtime: dict[str, Any]) -> None:
    """Keep ``rollout.speculative_config`` the only way to configure speculative decoding.

    A flag in the service template's ``runtime.engine_arguments`` would reach the engines without the
    recipe checks (`_require_restorable_draft`). vLLM's parser also accepts an unambiguous prefix of a
    long flag, so a prefix of a reserved flag is refused too, and a dotted ``--speculative-config.<key>``, which
    vLLM merges into ``--speculative-config``. A malformed list gets `RuntimeConfig`'s error.
    """
    arguments = runtime_arguments("engine_arguments", runtime.get("engine_arguments", ()))
    flags = {_flag(argument).partition(".")[0] for argument in arguments if argument.startswith("-")}
    reserved = sorted(
        flag
        for flag in flags
        if flag in _SPECULATIVE_ENGINE_FLAGS
        or (flag.startswith("--spec") and any(name.startswith(flag) for name in _SPECULATIVE_ENGINE_FLAGS))
    )
    # Only the exact --config token expands a file that could inject speculative options.
    if "--config" in arguments:
        reserved.append("--config")
    if reserved:
        raise ValueError(
            f"runtime.engine_arguments in rollout.service_config sets {reserved}; configure speculative decoding "
            "with rollout.speculative_config, which served GRPO validates and forwards as --speculative-config"
        )


def _served_speculative_config(rollout: RolloutConfig) -> dict[str, Any]:
    """``rollout.speculative_config`` as the served engines receive it: a relative draft path that exists here is
    made absolute against the driver's working directory, since the engines start in the source root. A
    relative name that is not a local path (a Hub repository ID) passes through unchanged."""
    speculative = dict(rollout.speculative_config)
    draft = speculative.get("model")
    if isinstance(draft, str) and not Path(draft).is_absolute() and Path(draft).exists():
        speculative["model"] = str(Path(draft).resolve())
    return speculative


def _require_restorable_draft(rollout: RolloutConfig, *, offload_cycle: bool) -> None:
    """Refuse a speculative draft that the served level-2 offload cycle could not restore.

    A level-2 sleep discards every engine weight, the draft's included, and the weight sync writes only
    the target's. Each weights wake therefore reloads a separate draft checkpoint from disk on every
    tensor-parallel worker (`EngineControl.wake_up`); a draft inside the target checkpoint has no such
    source, and a draft that reload cannot restore (`_draft_checkpoint_files`) is refused here, before any
    engine starts. Level 1 keeps a host copy of every engine weight, the draft included.
    """
    if not (offload_cycle and rollout.sleep_level == 2 and rollout.speculative_config):
        return
    speculative = _served_speculative_config(rollout)
    # An omitted method is the one vLLM infers from the draft (`effective_speculative_method`).
    method = effective_speculative_method(speculative)
    if method in _WEIGHTLESS_SPECULATIVE_METHODS:
        return
    draft = speculative.get("model")
    if method == "mtp" or not draft or Path(draft).resolve() == Path(rollout.name_or_path).resolve():
        raise ValueError(
            f"served GRPO cannot restore the speculative draft (rollout.speculative_config.method={method!r}) "
            "after a level-2 sleep: only a separate draft checkpoint (rollout.speculative_config.model) is "
            "reloaded on wake. Set one, use rollout.sleep_level=1, or a method without draft weights "
            f"({', '.join(sorted(_WEIGHTLESS_SPECULATIVE_METHODS))})"
        )
    if not Path(draft).is_dir():
        raise ValueError(
            "rollout.speculative_config.model must be a local checkpoint directory, readable at the same path "
            f"on every rollout node, with sleep_level=2: each weights wake reloads the draft from it; got {draft!r}"
        )
    _draft_checkpoint_files(draft)


def _require_rl_compatible_speculation(rollout: RolloutConfig, rl: GRPOConfig) -> None:
    """Refuse speculative-decoding settings that fail or corrupt GRPO's rollout record (vLLM 0.30.0), before any
    service starts: the same draft checks the served runtime makes (`require_servable_draft`)."""
    speculative = rollout.speculative_config
    if not speculative:
        return
    routed_experts = str(rl.routing_replay) == "rollout"
    speculative = normalize_speculative_config(speculative)
    if speculative.get("enable_adaptive_verification") and routed_experts:
        raise ValueError(
            "rollout.speculative_config.enable_adaptive_verification=true cannot run with rl.routing_replay=rollout: "
            "vLLM 0.30.0 records the routed experts per accepted token, and that record fails under adaptive "
            "verification. Disable adaptive verification or set rl.routing_replay=off"
        )
    require_servable_draft(
        speculative,
        model_path=rollout.name_or_path,
        load_format=rollout.load_format,
        return_routed_experts=routed_experts,
        tensor_parallel_size=rollout.tensor_parallel_size,
    )


def validate_served_grpo(config: Any, rollout: RolloutConfig, rl: GRPOConfig, *, out_dir: str | None = None) -> bool:
    """Check the recipe and shared runtime. Return the installed R3 snapshot capability."""
    if config.grid.backend != "ray" or getattr(config, "algorithm", "grpo") not in (*GRPO_ALGORITHMS, "mopd"):
        raise ValueError("single-turn serving requires grid.backend=ray and a GRPO-family or MOPD recipe")
    if rl.weight_sync_r2r_broadcast:
        raise ValueError("served GRPO uses a direct weight stream for each replica")
    if rollout.dtype not in {"bfloat16", "bf16"}:
        raise ValueError("single-turn training serving currently loads bfloat16 weights")
    if any(value not in (None, rollout.revision) for value in (rollout.tokenizer_revision, rollout.processor_revision)):
        raise ValueError("served GRPO uses one model/tokenizer/processor revision")

    _require_restorable_draft(rollout, offload_cycle=configured_offload_cycle(config, rl))
    _require_rl_compatible_speculation(rollout, rl)
    if out_dir is not None:
        validate_serving_output_directory(Path(out_dir).resolve())
    async_collection = rl.max_weight_staleness != 0
    _, runtime = _service_template(
        rollout,
        offload_cycle=configured_offload_cycle(config, rl),
        async_collection=async_collection,
        tp_shards=rl.weight_sync_tp_shards,
        disaggregated=getattr(getattr(config, "grid", None), "gpu_placement", "colocated") == "disaggregated",
    )
    if rl.weight_sync_tp_shards:
        policy_shape_fn = getattr(getattr(config, "grid", None), "policy_shape", None)
        if callable(policy_shape_fn):
            policy_replicas, policy_ranks_per_replica = policy_shape_fn()
            total_policy_ranks = int(policy_replicas) * int(policy_ranks_per_replica)
            rollout_shape_fn = getattr(getattr(config, "grid", None), "rollout_shape", None)
            rollout_replicas = (
                int(rollout_shape_fn()[0]) if callable(rollout_shape_fn) else int(runtime.get("replicas", 1))
            )
            rollout_cells = rollout_replicas * rollout.tensor_parallel_size
            if total_policy_ranks < rollout_cells and total_policy_ranks % rollout.tensor_parallel_size != 0:
                if async_collection:
                    raise ValueError(
                        f"rl.weight_sync_tp_shards requires policy_ranks ({total_policy_ranks}) to be a multiple of "
                        f"rollout.tensor_parallel_size ({rollout.tensor_parallel_size}) or at least the total rollout "
                        f"cell count ({rollout_replicas} x {rollout.tensor_parallel_size} = {rollout_cells}) so each "
                        "policy rank feeds at most one TP shard"
                    )
                _logger.warning(
                    "rl.weight_sync_tp_shards=True with policy_ranks=%d is neither a multiple of "
                    "rollout.tensor_parallel_size=%d nor >= total rollout cells (%d x %d = %d): a policy rank "
                    "feeds mixed TP ranks, so synchronous session_drain negotiation will fall back to full "
                    "tensors (layout=full)",
                    total_policy_ranks,
                    rollout.tensor_parallel_size,
                    rollout_replicas,
                    rollout.tensor_parallel_size,
                    rollout_cells,
                )
    _runtime_image(runtime)
    # The service supervisor prepends the active interpreter's bin directory for its children.
    child_path = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("vllm-router", path=child_path) is None:
        raise ValueError("GRPO serving requires vllm-router on PATH; use the qualified posttrain runtime")
    if importlib.util.find_spec("orjson") is None:
        raise ValueError("GRPO serving requires orjson; use the qualified posttrain runtime")
    from transformers import AutoConfig

    from cosmos_framework.posttrain.config.build import select_policy_backend
    from cosmos_framework.posttrain.data.packer import _load_data_packer_factory, _select_packer_cls
    from cosmos_framework.posttrain.data.packer.base import DataPacker
    from cosmos_framework.posttrain.roles.rollout.serving.runtime.patch_vllm import apply_patch

    snapshot_supported = apply_patch(
        check=True,
        require_r3_snapshot=any(runtime.get(key) is True for key in R3_OPTIMIZATIONS),
        require_block_verification=uses_block_verification(rollout.speculative_config),
    )
    factory = getattr(getattr(config, "data_packer", None), "factory", "")
    if factory:
        packer_class = type(_load_data_packer_factory(factory)())
    else:
        selection = select_policy_backend(config)
        artifact = AutoConfig.from_pretrained(
            selection.model_id or rollout.name_or_path,
            revision=rollout.revision,
            trust_remote_code=selection.trust_remote_code,
        )
        packer_class = _select_packer_cls(artifact, model_backend=selection.backend)
    if not issubclass(packer_class, DataPacker):
        raise TypeError(f"single-turn serving requires a DataPacker, got {packer_class.__name__}")
    return snapshot_supported


def require_pending_single_turn_mode(resume_data: dict[str, Any], *, staleness: int, cursor_resume: str) -> None:
    """Refuse to drop a checkpointed single-turn FIFO queue on a synchronous or cursor-off resume."""
    from cosmos_framework.posttrain.checkpoint.single_turn import PENDING_BATCH

    if PENDING_BATCH not in resume_data:
        return
    if not staleness:
        raise ValueError("resuming a checkpoint with a pending GRPO FIFO batch requires rl.max_weight_staleness != 0")
    if cursor_resume == "off":
        raise ValueError("resuming a checkpoint with a pending GRPO FIFO batch requires rl.data.cursor_resume != 'off'")


@dataclass(frozen=True)
class SingleTurnService:
    path: Path
    runtime: RuntimeConfig
    model: str

    def r3_checkpoint_settings(self, *, snapshot_supported: bool) -> dict[str, bool] | None:
        """Freeze the resolved choices for this shared-image launch, including legacy fallback."""
        if not self.runtime.return_routed_experts:
            return None
        if self.runtime.requires_r3_patch and not snapshot_supported:
            raise ValueError("SingleTurn R3 settings require the vLLM R3 snapshot patch")
        return self.runtime.r3_settings(snapshot_supported=snapshot_supported)

    @classmethod
    def resolve(
        cls,
        rollout: RolloutConfig,
        *,
        replicas: int,
        offload_cycle: bool,
        out_dir: str,
        async_collection: bool = False,
        tp_shards: bool = False,
        record_routed_experts: bool = False,
        resume_trainer: dict[str, Any] | None = None,
        sampler_top_k: int = 0,
        trust_remote_code: bool = False,
    ) -> SingleTurnService:
        _require_restorable_draft(rollout, offload_cycle=offload_cycle)
        root = Path(out_dir).resolve()
        validate_serving_output_directory(root)
        proxy, runtime = _service_template(
            rollout, offload_cycle=offload_cycle, async_collection=async_collection, tp_shards=tp_shards
        )
        model = rollout.name_or_path
        model_path = Path(runtime.get("model_path", model))
        if not model_path.is_dir():
            from huggingface_hub import snapshot_download

            model_path = Path(snapshot_download(repo_id=model, revision=rollout.revision))
        if "model" in proxy and proxy["model"] != model and model_path.resolve() != Path(model).resolve():
            raise ValueError("single-turn service model must match rollout.name_or_path")
        # The same artifact and recipe packer own rendering on both single-turn backends.
        # Agent model families deliberately change the template to make multi-turn TITO continuations stable.
        proxy["model_family"] = f"{SingleTurn.__module__}:{SingleTurn.__name__}"
        sampling = sampling_params(rollout)
        sampling.pop("max_tokens")
        sampling["top_k"] = max(0, sampling["top_k"])
        directory = root / "serving" / uuid4().hex
        proxy.update(
            model=proxy.get("model", model),
            revision=rollout.revision or proxy.get("revision") or "main",
            output_dir=str(directory),
            max_model_len=rollout.max_model_len,
            max_tokens=rollout.max_tokens,
            sampling=sampling,
            sampler_top_k=sampler_top_k,
            trust_remote_code=trust_remote_code or rollout.trust_remote_code,
        )
        image = _runtime_image(runtime)
        # Ports and paths are deployment settings. Sampling and engine options come from this recipe.
        engine_args = list(runtime.get("engine_arguments", []))
        native = vllm_engine_kwargs(
            rollout,
            trust_remote_code=trust_remote_code,
            return_routed_experts=record_routed_experts,
            topk_logprobs=sampler_top_k,
        )
        if "speculative_config" in native:
            native["speculative_config"] = _served_speculative_config(rollout)
        # After template arguments, so the recipe decides. Publication resets the cache (`EngineControl.finish`).
        engine_args.append("--enable-prefix-caching" if rollout.enable_prefix_caching else "--no-enable-prefix-caching")
        if native.get("disable_custom_all_reduce"):
            engine_args.append("--disable-custom-all-reduce")
        for key in ("enforce_eager", "trust_remote_code", "enable_expert_parallel"):
            if native.get(key):
                engine_args.append("--" + key.replace("_", "-"))
        for key in (
            "moe_backend",
            "attention_config",
            "mm_encoder_attn_backend",
            "compilation_config",
            "speculative_config",
            "kv_cache_memory_bytes",
            "kv_cache_dtype",
            "max_logprobs",
        ):
            if key in native:
                value = native[key]
                engine_args.extend(
                    ["--" + key.replace("_", "-"), json.dumps(value) if isinstance(value, dict) else str(value)]
                )
        if rollout.limit_mm_per_prompt is not None:
            engine_args.extend(["--limit-mm-per-prompt", json.dumps(rollout.limit_mm_per_prompt)])
        engine_args.extend(vllm_quantization.engine_arguments(rollout.quantization))
        if rollout.async_scheduling is not None:
            engine_args.append("--async-scheduling" if rollout.async_scheduling else "--no-async-scheduling")
        runtime.update(
            image=image,
            model_path=str(model_path.resolve()),
            return_routed_experts=record_routed_experts,
            engine_metrics=rollout.engine_metrics,
            replicas=replicas,
            gpu_memory_utilization=rollout.gpu_memory_utilization,
            load_format=rollout.load_format,
            engine_arguments=engine_args,
        )
        runtime["max_num_seqs"] = rollout.max_num_seqs
        runtime["suffix_first_speculation"] = getattr(rollout, "suffix_first_speculation", False)
        if record_routed_experts and resume_trainer is not None:
            saved = resume_trainer.get("single_turn_r3")
            if saved is None and "single_turn_r3" in resume_trainer:
                raise ValueError("Invalid saved R3 scheduler settings")
            restore_r3_settings(runtime, saved)
        resolved = RuntimeConfig(**runtime)
        directory.mkdir(parents=True)
        path = directory / "service.json"
        path.write_text(json.dumps({"proxy": proxy, "runtime": runtime}, indent=2) + "\n")
        return cls(path, resolved, proxy["model"])
