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

"""Non-owning views of model, checkpoint, and EMA state owners."""

from collections.abc import Iterator, Mapping
from typing import Any, Protocol

import torch

# (gen_k, gen_v, und_k, und_v) returned by each compiled layer for the caller
# to write back into the cache outside the torch.compile boundary.
KVToStore = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class TextLayerCachePort(Protocol):
    # The caption results context-parallel attention exchanges once per chunk and then
    # reuses; it reads and writes exactly these three fields of the request-owned cache.
    # Q: [S_text,H_local,D]; K,V: [S_text,H_kv_local,D]
    exchanged: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    exchanged_normalized_k: torch.Tensor | None  # [S_text,H_kv_local,D]
    scattered_output: torch.Tensor | None  # [S_text_local,H,D]


class MemoryValuePort(Protocol):
    @property
    def text_cache(self) -> TextLayerCachePort | None: ...

    @property
    def supports_context_parallel_attention(self) -> bool: ...


class MemoryStatePort(Protocol):
    def init(self, hidden_states: dict[Any, Any], device: torch.device) -> None: ...

    def read_for_layer(self, layer_idx: int) -> MemoryValuePort: ...

    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None: ...

    def is_gen_only(self) -> bool: ...

    def requires_natten_metadata(self) -> bool: ...


class ReasonerKVCachePort(Protocol):
    @property
    def seq_len(self) -> int: ...

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class ModelStatePort(Protocol):
    parallel_dims: Any

    def state_dict(
        self,
        destination: dict[str, Any] | None = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]: ...

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any: ...

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, torch.nn.Parameter]]: ...


class CheckpointerPort(Protocol):
    def save(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> None: ...

    def load(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int: ...

    def finalize(self) -> None: ...


class EMAStatePort(Protocol):
    def update_average(self, model: Any, iteration: int | None = None) -> None: ...

    def copy_to(self, model: Any) -> None: ...

    def cache(self, parameters: Any, is_cpu: bool = False) -> None: ...

    def restore(self, parameters: Any) -> None: ...
