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

"""The resident-caller facade of the inference route: the surface ``packages/cosmos3``'s ``OmniInference`` exposed.

Benchmarks, viewers and serving adapters hold one ``OmniInference`` for the life of a process and drive it with
caller-owned batches (``setup.get_inference_cls().create(setup)`` -> ``pipe.model_config`` ->
``pipe.generate_batch(chunk_args, merged_batch)``). This class keeps that surface and delegates every step to the
route's :class:`~cosmos_framework.inference.inferencer.Inferencer`, so the callers switch off the
legacy package without rewriting their loops. It adds no behaviour of its own.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from typing_extensions import Self

from cosmos_framework.inference.postprocessing import debug_data
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, OmniSetupArgs

if TYPE_CHECKING:
    from cosmos_framework.inference.inferencer import Inferencer
    from cosmos_framework.inference.preprocessing.requests import SampleOutputs


def _plain(value: Any) -> Any:
    """A nested plain-dict copy of a model config (attrs classes, OmegaConf nodes, namespaces, mappings)."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:  # pragma: no cover - omegaconf is a framework dependency
        DictConfig = ListConfig = ()  # type: ignore[assignment]
    if isinstance(value, (DictConfig, ListConfig)):
        # A model instantiated from a document with ``_recursive_: false`` keeps its config as an OmegaConf node.
        value = OmegaConf.to_container(value, resolve=False)
    if hasattr(value, "__attrs_attrs__"):
        from cosmos_framework.configs.core.serialization import unstructure_config

        return unstructure_config(value, invalid="ignore")
    if isinstance(value, SimpleNamespace):
        return {key: _plain(item) for key, item in vars(value).items()}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _view_from_model(model: Any, dtype: torch.dtype) -> dict[str, Any]:
    """The inference config view of a bare model: its own config plus the batch keys the route reads from settings.

    A real pipeline's config carries every key; a test stand-in's namespace may omit the ones the legacy batch entry
    read from the model object instead (``input_caption_key`` & co.), so those are mirrored from the model.
    """
    config = _plain(getattr(model, "config", None)) or {}
    for key in ("input_caption_key", "input_video_key", "input_image_key"):
        if key not in config and hasattr(model, key):
            config[key] = getattr(model, key)
    config.setdefault("precision", str(dtype).removeprefix("torch."))
    vlm = config.get("vlm_config")
    if isinstance(vlm, dict):
        vlm.setdefault("use_system_prompt", False)
    return {
        "model": {"config": config},
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "job_name": "resident",
    }


def _require_idle_model(model: Any) -> None:
    """Refuse batch generation while a live Bimanual session owns ``model`` (the session leaves a weak reference to
    itself on the model; ``bimanual_session.require_idle_bimanual_model`` applies the same rule on the session side)."""
    import weakref

    owner = getattr(model, "_active_bimanual_session", None)
    if isinstance(owner, weakref.ReferenceType):
        session = owner()
        if session is not None and not getattr(session, "closed", True):
            raise RuntimeError("Close the active Bimanual session before starting another generation")


class _ModelExecutor:
    """Present a bare model as the executor the route runs: ``pipeline`` is the model, every other attribute is its."""

    def __init__(self, model: Any) -> None:
        self.pipeline = model
        self.snapshot = None

    @property
    def dtype(self) -> torch.dtype:
        declared = getattr(self.pipeline, "dtype", None)
        if isinstance(declared, torch.dtype):
            return declared
        parameters = getattr(self.pipeline, "parameters", None)
        if callable(parameters):
            for parameter in parameters():
                if parameter.is_floating_point():
                    return parameter.dtype
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        declared = getattr(self.pipeline, "device", None)
        if declared is not None:
            return torch.device(declared)
        parameters = getattr(self.pipeline, "parameters", None)
        if callable(parameters):
            for parameter in parameters():
                return parameter.device
        return torch.device("cpu")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.pipeline, name)


class OmniInference:
    """Legacy-shaped handle over one loaded route model (legacy: ``packages/cosmos3/cosmos3/inference.py:3098``).

    ``model`` is the loaded pipeline (the legacy ``OmniMoTModel`` role), ``setup_args`` the resolved setup; both are
    plain attributes so the resident callers' tests can build stand-ins exactly as they built the legacy object
    (``OmniInference(setup_args=..., model=..., guardrails=None, _timer=None)``, ``object.__new__`` + ``pipe.model = ...``).
    """

    model: Any
    setup_args: OmniSetupArgs
    vae_decode_stream: torch.cuda.Stream | None = None
    per_view_captions: bool = False

    def __init__(
        self,
        *,
        setup_args: OmniSetupArgs,
        model: Any,
        guardrails: Any = None,
        _timer: Any = None,
        inferencer: Inferencer | None = None,
    ) -> None:
        self.setup_args = setup_args
        self.model = model
        self.guardrails = guardrails
        self._timer = _timer
        self._timer_context: list[str] = []
        self._inferencer = inferencer

    # legacy: common/inference.py:171 (``create`` -> ``_create``; the benchmarks' tests and the FlowEdit sampler
    # override or patch ``_create``, so the two-step construction stays).
    @classmethod
    def create(cls, setup_args: OmniSetupArgs, /) -> Self:
        """Load the setup's checkpoint through the route and wrap it."""
        return cls._create(setup_args)

    @classmethod
    def _create(cls, setup_args: OmniSetupArgs, /, **kwargs: Any) -> Self:
        from cosmos_framework.inference.runner import create_inferencer

        assert isinstance(setup_args, OmniSetupArgs)
        assert setup_args.output_dir is not None
        inferencer = create_inferencer(setup_args)
        if inferencer.executor is None:
            # A published checkpoint loads lazily on the first request; resident callers need the model now. The
            # route owns that load (one lifecycle for file requests and resident use); the facade only asks for it.
            inferencer.load_published(setup_args)
        executor = inferencer.executor
        model = getattr(executor, "pipeline", executor)
        return cls(
            setup_args=setup_args,
            model=model,
            guardrails=inferencer.guardrails,
            _timer=inferencer._timer,
            inferencer=inferencer,
            **kwargs,
        )

    @property
    def inferencer(self) -> Inferencer:
        """The route object this handle delegates to.

        A handle built around a bare model (the benchmarks' tests patch ``_create`` to hand in a mock
        ``OmniMoTModel``) adopts that model as its executor, as the legacy object drove the model it was given.
        """
        if self._inferencer is None:
            from cosmos_framework.inference.inferencer import Inferencer

            executor = _ModelExecutor(self.model)
            route = Inferencer.from_executor(executor, config_view=_view_from_model(self.model, executor.dtype))
            dims = getattr(self.model, "parallel_dims", None)
            if dims is not None:
                # The supplied model's mesh is the parallelism; the route must not re-derive one from a preset.
                route.dp_shard_size = int(getattr(dims, "dp_shard", 1) or 1)
                route.cp_size = int(dims.cp_size)
                route.cfgp_size = int(dims.cfgp_size)
            route._setup_args = self.setup_args
            route._timer = self._timer
            self._inferencer = route
        return self._inferencer

    @property
    def model_config(self) -> Any:
        return self.model.config

    # --- replica layout (legacy: inference.py:5790-5812) ---------------------------------------------------------
    @property
    def replica_size(self) -> int:
        dims = getattr(self.model, "parallel_dims", None)
        if dims is None:
            return 1
        return int(dims.cp_size) * int(dims.cfgp_size)

    @property
    def num_replicas(self) -> int:
        from cosmos_framework.inference.inferencer import _rank_world_size

        _, world_size = _rank_world_size()
        assert world_size % self.replica_size == 0
        return world_size // self.replica_size

    @property
    def replica_id(self) -> int:
        from cosmos_framework.inference.inferencer import _rank_world_size

        rank, _ = _rank_world_size()
        return rank // self.replica_size

    @property
    def index_in_replica(self) -> int:
        from cosmos_framework.inference.inferencer import _rank_world_size

        rank, _ = _rank_world_size()
        return rank % self.replica_size

    def should_process_sample(self, sample_args: OmniSampleArgs) -> bool:
        """Whether the sample should be processed by the current rank."""
        return sample_args.output_dir is not None and self.index_in_replica == 0

    # --- generation --------------------------------------------------------------------------------------------
    def create_batches(
        self, sample_args_list: Sequence[OmniSampleArgs]
    ) -> Iterator[tuple[list[OmniSampleArgs], dict[str, Any]]]:
        """Output-index, pack and prepare the samples on this replica (legacy: ``OmniInference.create_batches``)."""
        return self.inferencer.iter_batches(
            sample_args_list,
            max_model_len=self.setup_args.max_model_len,
            max_num_seqs=self.setup_args.max_num_seqs,
        )

    @torch.no_grad()
    def generate(self, sample_args_list: list[OmniSampleArgs]) -> list[SampleOutputs]:
        """Generate a list of samples (legacy: common/inference.py:179)."""
        outputs: list[SampleOutputs] = []
        for batch, data_batch in self.create_batches(sample_args_list):
            outputs.extend(self.generate_batch(batch, data_batch))
        return outputs

    @torch.no_grad()
    def generate_batch(
        self,
        sample_args_list: Sequence[OmniSampleArgs],
        data_batch: dict[str, Any],
        *,
        save_outputs: bool = True,
    ) -> list[SampleOutputs]:
        """Generate one caller-owned batch (legacy: inference.py:4246)."""
        # A live Bimanual session owns the cached causal decoder and the model's KV history; the batch entry waits
        # for it to close (public ``generate_batch``), whatever path reached this entry.
        _require_idle_model(self.model)
        assert all(isinstance(sa, OmniSampleArgs) for sa in sample_args_list)
        # One pass per call: the legacy ``generate`` loop owned profiling, warm-up and iteration counts, not this entry.
        return self.inferencer.generate_prepared_batch(
            list(sample_args_list), data_batch, save_outputs=save_outputs, profile=False, warmup=0, num_iterations=1
        )

    def open_bimanual_session(
        self,
        *,
        vision_path: Path,
        prompt: str,
        domain_name: str = "agibotworld",
        fps: int = 30,
        seed: int = 0,
        resolution: str = "480",
    ) -> Any:
        """Start an eager, single-process Bimanual session without a precomputed action file (public method).

        The session owner is the repository's ``inference.bimanual_session``; it reads the schema-5 contract from the
        selected checkpoint and streams through the route's causal receiver. See ``docs/bimanual_sessions.md``.
        """

        # The streaming session implementation is owned by the public repository.
        from cosmos_framework.inference.bimanual_session import open_bimanual_session

        _require_idle_model(self.model)
        return open_bimanual_session(
            self,
            vision_path=vision_path,
            prompt=prompt,
            domain_name=domain_name,
            fps=fps,
            seed=seed,
            resolution=resolution,
        )

    def get_timer_results(self) -> dict[str, Any] | None:
        if self._inferencer is None:
            return None
        return self._inferencer.get_timer_results()

    def _get_timer(self, func_name: str) -> Any:
        if self._inferencer is not None:
            return self._inferencer._get_timer(func_name)
        return contextlib.nullcontext()

    @classmethod
    def save_data(cls, data: dict[str, Any], *, output_dir: Path, output_name: str) -> list[Path]:
        """Save tensors as ``<output_name>.safetensors`` and the rest as ``<output_name>.pickle`` (legacy :3423)."""
        return debug_data.save_data(data, output_dir=output_dir, output_name=output_name)
