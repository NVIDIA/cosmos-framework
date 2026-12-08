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

"""Inference request, lifecycle, pipeline, and service boundaries."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypedDict, TypeVar

import torch
from typing_extensions import NotRequired

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from cosmos_framework.contracts.tokenizer import VideoTokenizerPort


@dataclass(frozen=True)
class LoadedPipelineComponents:
    """Loaded resources adopted by the shared pipeline's normal constructor.

    A lazy loader returns these resources after the pipeline selects inference
    mode. Existing distributed callers may also supply already-loaded objects.
    """

    network: torch.nn.Module
    video_tokenizer: "VideoTokenizerPort"
    text_tokenizer: "PreTrainedTokenizerBase"
    snapshot: Any
    sound_tokenizer: Any = None  # an AudioTokenizerPort when the family enables sound, else None
    lidar_tokenizer: Any = None  # native local-snapshot codec; None for models without LiDAR
    radar_tokenizer: Any = None  # native local-snapshot radar codec; None for models without radar (row 14)


_ConfigT = TypeVar("_ConfigT")


@dataclass(frozen=True)
class InferencePipelineConstruction(Generic[_ConfigT]):
    """Runtime inputs for the shared constructor, outside serialized training defaults.

    The loader receives the pipeline's owned, final config; it must not derive
    another architecture configuration from the checkpoint.
    """

    config: _ConfigT
    component_loader: Callable[[_ConfigT], LoadedPipelineComponents]


class InferenceRequest(Protocol):
    output_dir: Any
    model: str
    extra: dict[str, Any]
    name: str
    num_outputs: int
    seed: int | None
    tensors_file: Any | None
    pickle_file: Any | None


class InferenceConfigView(TypedDict):
    """Explicit model and runtime values consumed by inference.

    Legacy MODULE/experiment and full-document inputs are exported in their
    original environment. Published model documents use the existing shared
    cuDNN/job value definitions; no training configuration graph is rebuilt.
    """

    model: dict[str, Any]
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    job_name: str
    per_view_captions: NotRequired[bool]
    """Whether captions are tokenized separately per camera, derived before discarding training dataloaders."""


class InferenceModelSettings(Protocol):
    """The model configuration attributes consumed by request preprocessing."""

    resolution: str
    tokenizer: Any
    sound_gen: bool
    action_gen: bool
    vlm_config: Any


class InferenceResult(TypedDict, total=False):
    args: dict[str, Any]
    status: Literal["success", "error", "skip"]
    message: str | None
    stack_trace: str | None
    outputs: list[Any]


class InferenceLifecyclePort(Protocol):
    setup_args: Any
    model: torch.nn.Module
    guardrails: Any | None

    @property
    def model_config(self) -> Any: ...

    @classmethod
    def _create(cls, setup_args: Any, /, **kwargs: Any) -> Any: ...

    def create_batches(self, sample_args_list: Sequence[Any]) -> Iterator[tuple[list[Any], dict[str, Any]]]: ...

    def generate_batch(
        self,
        sample_args_list: Sequence[Any],
        data_batch: dict[str, Any],
        *,
        save_outputs: bool = True,
    ) -> list[Any]: ...

    @classmethod
    def create(cls, setup_args: Any, /) -> Any: ...

    def generate(self, sample_args_list: list[Any]) -> list[Any]: ...


class DiffusionPipelinePort(Protocol):
    def generate_samples_from_batch(
        self,
        data_batch: dict[str, Any],
        net: torch.nn.Module | None = None,
        sampler: Any | None = None,
        guidance: float = 1.5,
        guidance_interval: list[float] | None = None,
        velocity_postprocess_builder: Callable[..., Any] | None = None,
        seed: list[int] | int = 1,
        n_sample: int | None = None,
        has_negative_prompt: bool = False,
        num_steps: int = 35,
        shift: float = 5.0,
        sigma_max: float = 80.0,
        skip_text_tokens_for_cfg: bool = False,
        normalize_cfg: bool = False,
        use_batched_cfg: bool = False,
        upsample_task: str | None = None,
        upsample_max_new_tokens: int = 2048,
        upsample_temperature: float | None = 0.7,
        upsample_top_k: int | None = 20,
        upsample_top_p: float | None = 0.8,
        upsample_repetition_penalty: float = 1.0,
        upsample_presence_penalty: float = 0.0,
        upsample_seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, list[torch.Tensor]]: ...


class ReasonerPipelinePort(Protocol):
    def generate_reasoner_text(
        self,
        inputs: list[str],
        max_new_tokens: int,
        *,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        prompt_builder: Callable[[str], list[dict[str, Any]]] | None = None,
        do_sample: bool = False,
        temperature: float | None = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
    ) -> list[str]: ...


@dataclass(frozen=True)
class ARGenerationInputs:
    """What the Interactive executor's shared generation prep hands the AR loop (D-T4-14; RF-032-4 T4 block 1 S2).

    ``gen_data_clean`` is the clean generation data of one sample (the VAE-encoded vision items for the whole clip,
    ``[control, target]`` for ``video_transfer``, the fps tensor; a ``GenerationDataClean``, typed ``Any`` because contracts
    import no data module). ``cond_text_tokens`` / ``uncond_text_tokens`` are the conditional and unconditional caption tokens
    per sample (the original's ``_get_inference_text_tokens`` pair; the executor's prep never leaves the unconditional list
    ``None`` -- it is the empty caption when the request carries no negative prompt). ``condition_frame_indexes_vision`` is
    the conditioned latent prefix, empty when the request carries none.
    """

    gen_data_clean: Any
    cond_text_tokens: list[list[int]] | None
    uncond_text_tokens: list[list[int]] | None
    condition_frame_indexes_vision: list[int] = field(default_factory=list)
    # T4c (RF-032-4, D-T4c-4): the multiview arms read the prepared plans and, for a segmented (rolling-KV) student, the rolling prompt
    # schedule and the per-segment caption receipt the prep built as legacy ``prepare_rolling_prompt_schedule`` did (SIM:388-447).
    sequence_plans: list[Any] | None = (
        None  # the sample's SequencePlans after the control and caption plans (text_view_ids set)
    )
    rolling_prompt_schedule: Any | None = None  # RollingPromptSchedule for a rolling student, else None
    caption_chunk_metadata: list[dict[str, Any]] | None = (
        None  # {frame_range, source_frame_range, prompt, seed} per consumed segment
    )


class ARVideoExecutorPort(Protocol):
    """Executor-owned AR sampling surface (D-A, G6). Implemented by the Interactive executor the manifest builds; T4a adds
    generate_next_frame to that executor (T CM:3445; CM:934's AR generate_samples_from_batch is not declared since F11, 2026-10-30: the route enters through iter_ar_video and the shared executor hosts a same-named non-causal entry). build_memory_state and
    the seed already exist (InteractiveMoTExecutor executor.py:422; SelfForcingDMDExecutor self_forcing_dmd.py:3631 — G11).
    S2 (2026-10-29): every member below is on InteractiveMoTExecutor (ar_generation.InteractiveARGenerationOps + the prep
    hook); ``pipeline`` and the four members the driver calls beyond the sampling methods are declared here too."""

    pipeline: Any  # the canonical Pipeline the executor samples with (an ``ARVideoPipelineSurface``)

    def prepare_generation_inputs(  # D-T4-14; plain values as generate_latents takes them, ``control`` = CONTROL_REQUEST_KEYS
        self,
        prompt: str,
        *,
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        negative_prompt: str | None = None,
        system_prompt: str | None = None,
        conditioning_image: torch.Tensor | None = None,
        condition_frame_indexes_vision: Sequence[int] | None = None,
        control: Mapping[str, Any] | None = None,
        action: Sequence[Mapping[str, Any]] | None = None,  # T4b: the legacy action batch dict (one entry)
        multiview: Mapping[str, Any]
        | None = None,  # T4c-A: the executor's ``multiview=`` entry (camera-major Transfer)
        caption_chunk: Mapping[str, Any]
        | None = None,  # T4c-A: the consumed caption chunk (frame_start, frame_end, seed) of a rolling student
        lidar: Any | None = None,  # T4d J4: the admission's LidarARInputs of a joint camera + LiDAR sample (duck-typed)
    ) -> ARGenerationInputs: ...

    def _ar_kv_buffer_pool_for_generation(self) -> Any: ...  # CM:1908 (the executor-owned per-layer K/V workspaces)

    def _reset_ar_forward_cuda_graph_runtime_for_generation(self) -> None: ...  # CM:1893

    def generate_next_frame(
        self,
        packed_seq: Any,
        packed_seq_uncond: Any | None,
        curr_vision_latent: torch.Tensor,
        curr_action_latent: torch.Tensor | None,
        cond_text_tokens: list[int],
        uncond_text_tokens: list[int],
        gen_data_clean: Any,
        dual_kv_cache: list[Any],
        dual_kv_cache_uncond: list[Any] | None,
        guidance: float,
        num_steps: int,
        shift: float,
        seed: int,
        fps_vision_list: list[float],
        fps_action_list: list[float],
        frame_idx: int | None = None,
        cache_frame_idx: int | None = None,
        num_frames: int | None = None,
        normalize_cfg: bool = False,
        sampler_mode: str = "rf",
        distilled_num_steps: int | None = None,
        use_ar_rolling_path: bool = False,
        transfer_history_sink_tokens: int = 0,
        transfer_history_max_tokens: int | None = None,
        batched_ar: bool = False,
    ) -> torch.Tensor: ...

    def build_memory_state(self, packed_seq: Any, memory_info: dict) -> Any | None: ...  # executor.py:422

    def _seed_frame_into_kv_cache(  # self_forcing_dmd.py:3631 (host per G11); signature verbatim
        self,
        frame_latent: torch.Tensor,
        frame_idx: int,
        dual_kv_cache: list[Any],
        dual_kv_cache_uncond: list[Any] | None,
        cond_text_tokens: list[int] | list[list[int]] | None,
        uncond_text_tokens: list[int] | list[list[int]] | None,
        cond_cached_text_offset: int | list[int],
        uncond_cached_text_offset: int | list[int],
        curr_action_latent: torch.Tensor | None,
        action_domain_id: torch.Tensor | None,
        gen_data_clean: Any,
        fps_vision_list: list[float],
        fps_action_list: list[float],
        seed: int | list[int],
        cfg_active: bool,
        cfgp_enabled: bool,
        tcf: int,
        patch_size: int,
        action_dim: int,
        video_tc: bool,
        enable_fps_mod: bool,
        base_fps: float,
        modality_margin: int,
        use_ar_rolling_path: bool = False,
        position_frame_idx: int | list[int] | None = None,
        condition_frame_indexes_vision: list[int] | None = None,
        transfer_history_sink_tokens: int = 0,
        transfer_history_max_tokens: int | None = None,
        batched_ar: bool = False,
    ) -> None: ...

    def _make_multiview_transfer_ar_backend(self) -> Any: ...  # self_forcing_dmd.py:3626 (G11)

    def _get_ar_distilled_timestep_schedule(  # ar_layout.py:297 (InteractiveARScheduleOps mixin)
        self, distilled_num_steps: int | None = None, frame_idx: int | None = None, num_frames: int | None = None
    ) -> list[float]: ...


class MultiviewARBackendPort(Protocol):
    """The members of the landed multiview Transfer AR backend (``trainer/pipelines/interactive/self_forcing_ar_backend.py`` +
    ``ar_layout.MultiviewTransferARGeometry``) that the route's multiview AR loop calls (RF-032-4 T4c-A, plan section 12.2; the
    instance comes from ``ARVideoExecutorPort._make_multiview_transfer_ar_backend``). Type-only: the loop never constructs it.
    Keyword names re-pinned against the two files on 2026-10-30."""

    def build_prefill_pack(
        self,
        *,
        sequence_plans: list[Any],
        gen_data_clean: Any,
        text_tokens: list[list[int]],
        materialized_target_frame_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> Any: ...

    def create_session(
        self,
        *,
        prefill_pack: Any,
        num_views: int,
        frames_per_view: int,
        condition_count: int,
        cfg_active: bool,
        cfgp_enabled: bool,
        text_view_ids: list[int] | None = None,
    ) -> Any: ...

    def capture_control_cache(self, *, session: Any, conditional_pack: Any, unconditional_pack: Any | None) -> None: ...

    def prime_control_cache(
        self,
        *,
        session: Any,
        sequence_plans: list[Any],
        gen_data_clean: Any,
        conditional_text_tokens: list[list[int]],
        unconditional_text_tokens: list[list[int]] | None,
    ) -> None: ...

    def build_memory_layout(self, session: Any) -> Any: ...

    def build_current_pack(
        self,
        *,
        vision_latent: torch.Tensor,
        text_tokens: list[list[int]],
        text_view_ids: tuple[int, ...] | None,
        fps_vision: list[float],
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        memory_layout: Any,
        current_role: str,
        vision_view_ids: torch.Tensor | None = None,
    ) -> Any: ...

    def scatter_chunk(
        self,
        destination: torch.Tensor,
        chunk: torch.Tensor,
        *,
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        chunk_end: int,
    ) -> None: ...

    def commit_clean_chunk(
        self,
        *,
        session: Any,
        denoised_chunk: torch.Tensor,
        chunk_start: int,
        chunk_end: int,
        conditional_text_tokens: list[list[int]],
        unconditional_text_tokens: list[list[int]] | None,
        fps_vision: list[float],
    ) -> None: ...


class ARVideoPipelineSurface(Protocol):
    """What the AR driver calls on the canonical Pipeline (Yangyang G6: denoise / packing / backend / cache-construction /
    precision / decode only). Every member exists on InteractiveMoTPipeline at 0314129120f; nothing is added for T4."""

    def denoise(  # pipeline.py:411
        self,
        net: Any = None,
        data_batch_packed: Any = None,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
    ) -> dict: ...

    def _pack_input_sequence(  # pipeline.py:350
        self,
        sequence_plans: list[Any],
        input_text_indexes: list[list[int]],
        gen_data_clean: Any,
        input_timesteps: torch.Tensor,
        include_end_of_generation_token: bool = False,
        skip_text_tokens: bool = False,
        initial_mrope_temporal_offset: int | float = 0,
    ) -> Any: ...

    def pack_seed_history(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...  # pipeline.py:693 (12 positional params; pin verbatim at T4a)

    def _cast_generated_tokens_to_precision(self, packed_sequence: Any) -> None: ...  # pipeline.py:428
    def _cast_ar_action_tokens_to_projection_dtype(self, packed_seq: Any) -> None: ...  # pipeline.py:679

    # multiview AR delegates over the shared backend (pipeline.py:775-950); keyword-only as on the mother
    def _mv_ar_build_prefill_pack(
        self,
        backend: Any,
        *,
        sequence_plans: list[Any],
        gen_data_clean: Any,
        text_tokens: list[list[int]],
        materialized_target_frame_ranges: Any = None,
    ) -> Any: ...
    def _mv_ar_build_current_pack(
        self,
        backend: Any,
        *,
        vision_latent: torch.Tensor,
        text_tokens: list[list[int]],
        text_view_ids: tuple[int, ...] | None,
        fps_vision: list[float],
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        memory_layout: Any,
        current_role: Any,
        vision_view_ids: torch.Tensor | None = None,
    ) -> Any: ...
    def _mv_ar_capture_memory(
        self,
        backend: Any,
        *,
        pack: Any,
        cache: Any,
        memory_seq_len: int,
        write_indexes: torch.Tensor,
        write_offset: int,
        cache_write_indexes: torch.Tensor | None = None,
    ) -> None: ...
    def _mv_ar_capture_prefill(
        self, backend: Any, *, session: Any, pack: Any, destination: Any, memory_layout: Any
    ) -> None: ...
    def _mv_ar_make_memory(self, backend: Any, session: Any, *, branch: str = "conditional") -> Any: ...
    def _mv_ar_build_replay_pack_and_memory(
        self, backend: Any, *, context: Any, vision_latent: torch.Tensor, chunk_start: int, timestep: float
    ) -> tuple[Any, Any]: ...

    def decode(self, *args: Any, **kwargs: Any) -> Any: ...  # existing route decode path


class ARVideoPipelinePort(ARVideoPipelineSurface, Protocol):
    """The canonical Pipeline as the AR driver sees it (G6): the ``ARVideoPipelineSurface`` members only. The executor-owned
    sampling method (``generate_next_frame``) is ``ARVideoExecutorPort``'s (RF-032-4 T4
    block 1; the two methods this port carried until then moved there with their signatures verbatim)."""


class StreamingSessionPort(Protocol):
    def reset(self) -> None: ...


class GuardrailServicePort(Protocol):
    def run_safety_check(self, input: Any) -> tuple[bool, str]: ...


class InferenceExecutionPort(Protocol):
    """Non-owning generation entry backed by an existing canonical pipeline."""

    device: torch.device
    dtype: torch.dtype
    use_system_prompt: bool

    # RF-032-3 (D3): action-bearing calls return the anchored dict shape of
    # ``DiffusionPipelinePort.generate_samples_from_batch`` (``contracts/inference.py:127-155``, return type
    # ``dict[str, list[torch.Tensor]]``), the shape of the original
    # ``projects/cosmos3/cosmos3/models/omni_mot_model.py:3228`` (``return {"vision": ...}`` without denoised
    # actions) and ``:3959-3960`` (``"action"`` added when actions were denoised); vision-only calls keep the list.
    # Type declaration only, no new runtime result schema (SPEC S-6; record task_records/RF-032-3.md D3, VTC-005).
    def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]: ...


from typing_extensions import Self


class DiTInferenceTensorKwargs(TypedDict):
    device: str | torch.device
    dtype: torch.dtype


class DiTInferenceRFConfigPort(Protocol):
    @property
    def shift(self) -> int: ...


class DiTInferenceConfigPort(Protocol):
    @property
    def latent_downsample_factor(self) -> int: ...

    @property
    def state_ch(self) -> int: ...

    @property
    def num_classes(self) -> int: ...

    @property
    def null_class_id(self) -> int: ...

    @property
    def rectified_flow_training_config(self) -> DiTInferenceRFConfigPort: ...


class DiTNoiseSchedulerPort(Protocol):
    @property
    def config(self) -> dict[str, Any]: ...


class DiTRFInferenceMetadataPort(Protocol):
    @property
    def noise_scheduler(self) -> DiTNoiseSchedulerPort: ...


class DiTDecodePort(Protocol):
    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...


class DiTSamplingStatePort(Protocol):
    @property
    def config(self) -> DiTInferenceConfigPort: ...

    @property
    def net(self) -> torch.nn.Module: ...

    @property
    def precision(self) -> torch.dtype: ...

    @property
    def tensor_kwargs(self) -> DiTInferenceTensorKwargs: ...

    @property
    def rectified_flow_image(self) -> DiTRFInferenceMetadataPort: ...

    @property
    def tokenizer_vision_gen(self) -> DiTDecodePort: ...

    @property
    def SUPPORTED_SAMPLERS(self) -> tuple[str, ...]: ...

    def _get_resolution_int(self) -> int: ...

    def eval(self) -> Self: ...
