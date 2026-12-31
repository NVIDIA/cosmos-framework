# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Runtime assembly for canonical Cosmos3 components."""

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import omegaconf
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.configs.core.registry import locate
from cosmos_framework.configs.core.serialization import serialize_config, unstructure_config
from cosmos_framework.contracts.inference import InferenceConfigView
from cosmos_framework.inference.config.caption_layout import (
    separate_view_text_caption_streams,
    uses_generation_geometry_captions,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.launch.script_init import is_rank0
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.registry import get_model_manifest

if TYPE_CHECKING:
    # Type-only: importing the training schema at module level would run the `TrainerConfig` class body (Trainer + training
    # callbacks under TRAINING) for every consumer of the generic assembly module (Liang Feng, tracked change 2026-09-21).
    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.parallelism.strategies.ep_backends import ExpertParallelBackendConfig


def build_from_manifest(config: Any, manifest_target: str) -> nn.Module:
    """Resolve a family before construction without recursively consuming model subconfigs."""
    manifest = locate(manifest_target)
    return manifest["build_model"](config)


def parallelize_model(
    model: nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
    ep_backend_config: "ExpertParallelBackendConfig | None" = None,
) -> nn.Module:
    """Select the raw model's registered family before any execution wrapping.

    ``ep_backend_config`` selects the expert-parallel communication backend; ``None`` keeps the
    family's default.
    """
    manifest = get_model_manifest(type(model))
    return manifest["parallelize"](
        model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
        ep_backend_config=ep_backend_config,
    )




# Generic training composition retains its original bindings. Legacy inference
# inputs (MODULE configs, full documents) compose through it in this process
# (inference/config/loader.py), as the original ConfigArgs routes did.


def load_config(
    config_file: str,
    experiment: str,
    *,
    overrides: list[str] = [],
    experiment_module: str | None = None,
) -> "Config":
    """Load config from config store.

    A supported legacy MODULE path (``configs.core.legacy_identities.LEGACY_CONFIG_FILES``) composes the
    framework module that registers the same experiments; the frozen tree is never imported on this route.
    """
    assert TRAINING
    from cosmos_framework.configs.base import config as config_helper
    from cosmos_framework.configs.core.legacy_identities import translate_config_file

    config_file = translate_config_file(config_file)

    # Registration and composition share the inference isolation lock. Holding
    # it only in override would let a concurrent factory register into the
    # temporary inference store and lose those registrations on restoration.
    with config_helper._HYDRA_LOCK:
        module_name = config_helper.get_config_module(config_file)
        make_config = importlib.import_module(module_name).make_config
        config = config_helper._call_config_factory(make_config, module_name, experiment_module)
        config = config_helper.override(config, ["--", f"experiment={experiment}", *overrides])
        return config


def project_inference_config(config: "Config") -> InferenceConfigView:
    """Project the composed training `Config` onto the fields inference reads (CONTRACTS "Inference config view")."""
    view = InferenceConfigView(
        model=unstructure_config(config.model),
        cudnn_deterministic=config.trainer.cudnn.deterministic,
        cudnn_benchmark=config.trainer.cudnn.benchmark,
        job_name=config.job.name,
    )
    # The dataloaders do not travel with this view. Preserve the trained caption layout.
    if separate_view_text_caption_streams(config):
        view["per_view_captions"] = True
        if uses_generation_geometry_captions(config):
            view["generation_geometry_captions"] = True
    return view


def load_inference_config_view(config_file: str, experiment: str, *, overrides: list[str] = []) -> InferenceConfigView:
    """Read inference values; compose legacy MODULE configs and full documents on the framework's config store."""
    from cosmos_framework.inference.config.loader import load_inference_config

    return load_inference_config(config_file, experiment, overrides=overrides)


def project_config_document(config_omegaconf: omegaconf.DictConfig) -> InferenceConfigView:
    """Validate explicit inference document values without loading training schemas."""
    from cosmos_framework.inference.config.document import project_inference_config_document

    return project_inference_config_document(config_omegaconf)


def save_config(config: Any, output_dir: Path) -> None:
    """Save config to output directory for debugging."""
    if not is_rank0():
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    config_file = output_dir / "config.yaml"
    serialize_config(config, config_file, invalid="ignore")
    log.info(f"Saved config to {config_file}")


class TextKVMemoryBindings(NamedTuple):
    """The model-layer callables of request-local text K/V reuse (``model/mot/inference_text_kv_memory.py``).

    RF-033-2 B: the shared sampling executor's policy (``trainer/pipelines/mot/text_kv_reuse.py``) reads them through
    this binding on every request, as ``build_net`` reaches model construction through this module, so trainer code
    imports no model module (OWNERSHIP_MAP: binding without widening model imports).
    """

    make_cache: Callable[[int], list[Any]]
    """``make_inference_text_kv_cache(num_layers)``: one empty per-layer cache stack for one guidance branch."""
    memory_state: Callable[[list[Any]], Any]
    """``InferenceTextKVMemoryState(cache)``: the per-call ``MemoryState`` over one cache stack."""
    install_dispatch: Callable[[nn.Module], list[tuple[nn.Module, object]]]
    """``install_inference_memory_attention_dispatch(net)``: returns the previous dispatchers for ``restore_dispatch``."""
    restore_dispatch: Callable[[list[tuple[nn.Module, object]]], None]
    """``restore_inference_attention_dispatch(previous)``."""


def text_kv_memory_bindings() -> TextKVMemoryBindings:
    """Bind the request-local text K/V memory callables of the canonical MoT model."""
    from cosmos_framework.model.mot import inference_text_kv_memory as memory

    return TextKVMemoryBindings(
        make_cache=memory.make_inference_text_kv_cache,
        memory_state=memory.InferenceTextKVMemoryState,
        install_dispatch=memory.install_inference_memory_attention_dispatch,
        restore_dispatch=memory.restore_inference_attention_dispatch,
    )


def has_noisy_tokens(modality_data: Any) -> bool:
    """The packed-modality predicate of the shared MoT executor, ``cosmos_framework.model.common.modeling_utils.has_noisy_tokens``.

    RW-13 S+R fix-forward (RW13FF-VTC-42): bound here, as ``text_kv_memory_bindings`` binds the text K/V memory, so
    ``executor.py`` imports no model module (``text_kv_reuse_test``'s layer guard) and no training manifest (the RF-030
    installed-wheel probe; ``runtime/manifests/mot_training.py`` imports ``cosmos_framework.trainer.optimization``). The model
    module is imported on the first call, never at this module's import time.
    """
    from cosmos_framework.model.common.modeling_utils import has_noisy_tokens as predicate

    return predicate(modality_data)


def __getattr__(name: str) -> Any:
    """Lazily bound model names (PEP 562), imported only when first read.

    RF-033-3: the request-local text K/V memory state class, which the verbatim diffusion-cache module
    (``inference/optimization/diffusion_cache.py``) tests with ``isinstance`` in ``_disables_caching`` to exempt the
    static text-K/V reuse from the AR / KV-cache bypass. Bound here like ``text_kv_memory_bindings`` so inference code
    imports no model module and nothing is imported at this module's import time.
    """
    if name == "InferenceTextKVMemoryState":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.InferenceTextKVMemoryState
    if name == "InferenceTextKVPrefill":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.InferenceTextKVPrefill
    if name == "UndKVCache":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.UndKVCache
    if name == "make_inference_text_kv_cache":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.make_inference_text_kv_cache
    if name == "install_inference_memory_attention_dispatch":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.install_inference_memory_attention_dispatch
    if name == "restore_inference_attention_dispatch":
        from cosmos_framework.model.mot import inference_text_kv_memory as memory

        return memory.restore_inference_attention_dispatch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
