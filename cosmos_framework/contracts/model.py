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

"""Pure-model ports anchored to the current Cosmos3 model call sites."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol, TypedDict, TypeVar

import torch
from torch.distributed.device_mesh import DeviceMesh

if TYPE_CHECKING:
    from cosmos_framework.contracts.state import ReasonerKVCachePort

_SequencePackT = TypeVar("_SequencePackT")


class MTVQueryConfigPort(Protocol):
    """Read-only clip horizon from T's QueryEmbedderConfig."""

    @property
    def clip_frames(self) -> int: ...


class MTVInferenceConfigPort(Protocol):
    """The config capability read by the existing MTV evaluation functions."""

    @property
    def query_embedder(self) -> MTVQueryConfigPort: ...


class MTVInferenceModelPort(Protocol):
    """Type-only view of T's existing encode_video/decode_queries model surface.

    Optional query-cache and camera-readout attributes remain optional getattr
    capabilities of their caller; this view does not introduce requirements for them.
    """

    @property
    def training(self) -> bool: ...

    @property
    def config(self) -> MTVInferenceConfigPort: ...

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]: ...

    def encode_video(self, batch: dict[str, Any]) -> torch.Tensor: ...  # [B,T,3,H,W] -> [B,T*P,D]

    def decode_queries(
        self, video: torch.Tensor, memory_tokens: torch.Tensor, query: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]: ...


class LBLMetadataPort(Protocol):
    """Read-only view of the current load-balancing router statistics."""

    @property
    def num_tokens_per_expert(self) -> torch.Tensor: ...

    @property
    def num_tokens(self) -> torch.Tensor: ...

    @property
    def mean_router_prob_per_expert(self) -> torch.Tensor: ...

    @property
    def top_k(self) -> torch.Tensor: ...

    @property
    def sample_num_tokens_per_expert(self) -> torch.Tensor | None: ...

    @property
    def sample_num_tokens(self) -> torch.Tensor | None: ...

    @property
    def sample_router_prob_sum_per_expert(self) -> torch.Tensor | None: ...


class ModelOutputs(TypedDict, total=False):
    """Existing keys returned by the Cosmos3 VFM denoiser."""

    preds_vision: list[torch.Tensor]
    preds_lidar: list[torch.Tensor]
    preds_action: list[torch.Tensor]
    preds_sound: list[torch.Tensor]
    # MR-O Q-113 (CONTRACTS.md, ModelOutputs row): main T's declared extension; the network at T returns it when the
    # radar stream is configured (Cosmos3VFMNetwork.forward), and the T model reads it.
    preds_radar: list[torch.Tensor]
    last_hidden_state: torch.Tensor
    ce_preds: torch.Tensor
    lbl_metadata_und: LBLMetadataPort
    lbl_metadata_gen: LBLMetadataPort


class LocalInputShardPort(Protocol):
    """Type-only view of main a835c1bc4a7's LocalInputShard (rows one modality encodes into the local pack).

    RF-056 sync 4, owner decision RR-01 option A (provisional 2026-11-05, pending Area A review).
    """

    @property
    def source_rows(self) -> torch.Tensor: ...  # [M_local] or fixed [L] during capture

    @property
    def local_rows(self) -> torch.Tensor: ...  # [M_local] or [L]

    @property
    def valid_mask(self) -> torch.Tensor | None: ...  # [L] during capture

    @property
    def is_identity(self) -> bool: ...

    def write(self, buffer: torch.Tensor, values: torch.Tensor) -> None: ...  # buffer: [L,D], values: [M_local,D]


class LocalPredictionShardPort(Protocol):
    """Type-only view of main a835c1bc4a7's LocalPredictionShard (local projection rows and their gather).

    RF-056 sync 4, owner decision RR-01 option A (provisional 2026-11-05, pending Area A review).
    """

    @property
    def hidden_states(self) -> torch.Tensor: ...  # [M_local,D]

    @property
    def prediction_indices(self) -> torch.Tensor: ...  # [M_local]

    @property
    def local_rows(self) -> torch.Tensor: ...  # [M_local]

    @property
    def gather_rows(self) -> torch.Tensor: ...  # [M]

    @property
    def local_length(self) -> int: ...

    @property
    def cp_mesh(self) -> DeviceMesh: ...

    def gather(self, predictions: torch.Tensor) -> torch.Tensor: ...  # predictions: [M_local,O], returns: [M,O]


class ContextParallelInputPort(Protocol[_SequencePackT]):
    """Type-only view of main a835c1bc4a7's ContextParallelInput, the CP input ownership plan.

    The members the network reads: the local position IDs and stream length, row selection and local packing.
    RF-056 sync 4, owner decision RR-01 option A (provisional 2026-11-05, pending Area A review).
    """

    @property
    def position_ids(self) -> torch.Tensor: ...  # [L] or [3,L] for CP; original positions otherwise

    @property
    def local_length(self) -> int: ...

    def select(self, global_indices: torch.Tensor) -> LocalInputShardPort: ...  # global_indices: [M]

    def pack(self, hidden_states: torch.Tensor) -> _SequencePackT: ...  # hidden_states: [L,D]


class ContextParallelOutputPort(Protocol):
    """Type-only view of main a835c1bc4a7's ContextParallelOutput, the CP-local output routing.

    RF-056 sync 4, owner decision RR-01 option A (provisional 2026-11-05, pending Area A review).
    """

    @property
    def hidden_states(self) -> torch.Tensor: ...  # [L,D]

    def select(
        self,
        global_indices: torch.Tensor,  # [M]
        input_shard: LocalInputShardPort | None = None,
    ) -> LocalPredictionShardPort: ...


class SequenceExecutionPort(Protocol[_SequencePackT]):
    """Bound view of the current context-parallel sequence execution calls.

    RF-056 sync 4 (main a835c1bc4a7; owner decision RR-01 option A, provisional 2026-11-05, pending Area A review):
    ``prepare`` binds ``ContextParallelInput.from_packed`` and returns its ownership plan, ``localize`` binds
    ``ContextParallelOutput.from_packed``, and ``restore`` binds ``get_context_parallel_last_hidden_state``, whose
    ``correct_cp_gradients`` and ``bounded_memory`` keywords main removed.
    """

    @property
    def sequence_shard_size(self) -> int: ...

    def prepare(
        self,
        input_pack: _SequencePackT,
        position_ids: torch.Tensor,  # [N] or [3,N]
    ) -> ContextParallelInputPort[_SequencePackT]: ...

    def localize(self, packed_outputs: _SequencePackT) -> ContextParallelOutputPort: ...

    def restore(self, packed_outputs: _SequencePackT) -> torch.Tensor: ...  # returns: [N,hidden_size]


class ReplicatedAttentionIOProjectionPort(Protocol):
    """Bound view of the existing replicated attention output projection."""

    def __call__(
        self,
        local_und_attn: torch.Tensor,  # [0,H_local*D]
        local_gen_attn: torch.Tensor,  # [N_gen,H_local*D]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...  # [0,hidden_size], [N_gen,hidden_size]


class ReplicatedAttentionIOProjectionModelView(Protocol):
    """Read-only access to the existing projection parameters and CP mesh."""

    @property
    def hidden_size(self) -> int: ...

    @property
    def num_attention_heads(self) -> int: ...

    @property
    def num_key_value_heads(self) -> int: ...

    @property
    def head_dim(self) -> int: ...

    @property
    def o_proj_moe_gen(self) -> torch.nn.Linear: ...

    @property
    def replicated_attention_io_cp_mesh(self) -> DeviceMesh | None: ...


class SequencePackOpsPort(Protocol[_SequencePackT]):
    """Callable view of the current model-owned sequence-pack operations."""

    def from_mode_splits(
        self,
        causal_seq: torch.Tensor,
        full_only_seq: torch.Tensor,
        orig: _SequencePackT,
        is_sharded: bool | None = None,
    ) -> _SequencePackT: ...

    def from_und_gen_splits(
        self,
        und_seq: torch.Tensor,
        gen_seq: torch.Tensor,
        orig: _SequencePackT,
    ) -> _SequencePackT: ...

    def get_all_seq_unpadded(self, pack: _SequencePackT) -> torch.Tensor: ...

    def get_und_seq(self, pack: _SequencePackT) -> torch.Tensor: ...

    def get_gen_seq(self, pack: _SequencePackT) -> torch.Tensor: ...

    def get_causal_seq(self, pack: _SequencePackT) -> tuple[torch.Tensor, torch.Tensor]: ...

    def get_full_only_seq(self, pack: _SequencePackT) -> tuple[torch.Tensor, torch.Tensor]: ...

    def get_und_position_ids(
        self,
        position_ids: torch.Tensor,
        meta: _SequencePackT,
    ) -> torch.Tensor: ...

    def get_gen_position_ids(
        self,
        position_ids: torch.Tensor,
        meta: _SequencePackT,
    ) -> torch.Tensor: ...

    # RF-056 sync 4 (main a835c1bc4a7: context_parallel_inputs.py pads the stream position IDs with it; owner
    # decision RR-01 option A, provisional 2026-11-05, pending Area A review).
    def _pad_to_size(self, size: int, x: torch.Tensor, pad_value: int | float = 0) -> torch.Tensor: ...


class DenoiserPort(Protocol):
    """Generator forward path consumed by training pipelines and diffusion inference."""

    def forward(
        self,
        packed_seq: Any,
        memory: Any | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict[str, Any]: ...


class MoTTeacherForcedReasonerPort(Protocol):
    """Packed MoT teacher-forced call anchored to the causal-LM wrappers."""

    def teacher_forced_forward(
        self,
        pack: Any,
        attention_mask: Any,
        position_ids: torch.Tensor,
        natten_metadata_list: list[Any] | None = None,
        memory: Any | None = None,
    ) -> tuple[Any, dict[str, LBLMetadataPort]]: ...


class MoTCachedReasonerPort(Protocol):
    """MoT hidden-state prefill/decode call over an inference-owned KV cache."""

    def cached_hidden_state_forward(
        self,
        input_ids: torch.Tensor | None,
        cache: "ReasonerKVCachePort | None",
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor: ...


class OmniCompositionPort(Protocol):
    """Non-owning view of the current composed Omni model call surface."""

    def denoise(
        self,
        net: torch.nn.Module | None = None,
        data_batch_packed: Any | None = None,
        memory: Any | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict[str, Any]: ...

    def encode(self, state: torch.Tensor) -> torch.Tensor: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...

    def encode_lidar(self, state: torch.Tensor) -> torch.Tensor: ...

    def decode_lidar(self, latent: torch.Tensor) -> torch.Tensor: ...

    def encode_sound(self, waveform: torch.Tensor) -> torch.Tensor: ...

    def decode_sound(self, latent: torch.Tensor) -> torch.Tensor: ...

    def get_video_height_width(self) -> tuple[int, int]: ...

    def get_video_latent_height_width(self) -> tuple[int, int]: ...

    def get_num_video_latent_frames(self) -> int: ...

    def get_data_and_condition(
        self,
        data_batch: dict[str, torch.Tensor],
        vision_condition_indexes: list[list[int]] | None = None,
        retain_raw_state_vision: bool = True,
        balance_vae_encode: bool = False,
    ) -> Any: ...


class ModuleTargetSpec(Protocol):
    """Model classes and an optional pure selector for an existing module target."""

    @property
    def module_types(self) -> tuple[type[torch.nn.Module], ...]: ...

    @property
    def selector(self) -> Callable[[torch.nn.Module], bool] | None: ...


class ActivationCheckpointSpec(Protocol):
    """Repeated decoder blocks selected by the existing AC pass."""

    @property
    def target(self) -> ModuleTargetSpec: ...


class CompileTargetSpec(Protocol):
    """Separate decoder-module and VFM-method compilation requirements."""

    @property
    def target(self) -> ModuleTargetSpec: ...

    @property
    def methods(self) -> tuple[str, ...]: ...

    @property
    def fullgraph(self) -> bool: ...

    @property
    def dynamic(self) -> bool | Literal["compile_dynamic"]: ...


class FSDPSpec(Protocol):
    """Decoder and root wrapping targets with model-owned alternate forwards."""

    @property
    def decoder_target(self) -> ModuleTargetSpec: ...

    @property
    def root_target(self) -> ModuleTargetSpec: ...

    @property
    def decoder_forward_methods(self) -> tuple[str, ...]: ...

    @property
    def root_forward_methods(self) -> tuple[str, ...]: ...

    @property
    def share_mixed_precision_policy(self) -> bool: ...


class ContextParallelLayoutSpec(Protocol):
    """Existing attention I/O layout and its model-specific restrictions."""

    @property
    def attention_io_layout(self) -> Literal["sequence_sharded", "replicated"]: ...

    @property
    def attention_implementations(self) -> tuple[str, ...] | None: ...

    @property
    def local_head_output_projection(self) -> bool: ...


class ContextParallelSpec(Protocol):
    """Attention targets and the approved outer sequence-execution installation."""

    @property
    def attention_target(self) -> ModuleTargetSpec: ...

    @property
    def layouts(self) -> tuple[ContextParallelLayoutSpec, ...]: ...

    @property
    def sequence_execution_target(self) -> ModuleTargetSpec: ...

    @property
    def sequence_execution_attribute(self) -> str: ...


ParallelStage = Literal[
    "decoder_context_parallel",
    "decoder_activation_checkpoint",
    "decoder_compile",
    "decoder_fsdp",
    "vfm_method_compile",
    "root_fsdp",
]


class PassOrder(Protocol):
    """Relative order of the pinned target-specific passes, retaining their guards."""

    @property
    def before(self) -> ParallelStage: ...

    @property
    def after(self) -> ParallelStage: ...


class ParallelSpec(Protocol):
    """Declarative model metadata consumed by the parallelism engine."""

    @property
    def activation_checkpoint(self) -> ActivationCheckpointSpec | None: ...

    @property
    def compile(self) -> tuple[CompileTargetSpec, ...]: ...

    @property
    def fsdp(self) -> FSDPSpec | None: ...

    @property
    def context_parallel(self) -> ContextParallelSpec | None: ...

    @property
    def tensor_parallel(self) -> None: ...

    @property
    def ordering_constraints(self) -> tuple[PassOrder, ...]: ...
