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

"""Family registration, construction choice and attention binding of the Interactive causal VFM network.

The causal network is the additive subclass of the canonical VFM network (M-1.35). The Interactive pipeline builds
it through the shared MoT build inside :func:`interactive_network_construction`, which substitutes the constructed
class as the source model did; the registry is keyed by the exact network class, so the subclass reuses the MoT
family's construction, parallelization policy, parallel spec and adapter unchanged. The pipeline's
``install_attention_dispatch`` hook calls :func:`install_interactive_attention_dispatch` (RF-035 C4: ``build_net``,
attention installation and model construction map to runtime manifests).
"""

from contextlib import AbstractContextManager
from typing import Any
from unittest.mock import patch

from torch import nn

import cosmos_framework.runtime.manifests.mot as omni_mot_model_module
from cosmos_framework.model.mot.causal.attention import dispatch_attention_with_memory
from cosmos_framework.model.mot.causal.flex_attention import (
    MultiviewTransferARCurrentRole as MultiviewTransferARCurrentRole,
)
from cosmos_framework.model.mot.causal.flex_attention import (
    MultiviewTransferARMemoryLayout as MultiviewTransferARMemoryLayout,
)
from cosmos_framework.model.mot.causal.flex_attention import (
    build_multiview_transfer_ar_memory_layout as build_multiview_transfer_ar_memory_layout,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    ARMemoryState as ARMemoryState,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    DualKVCache as DualKVCache,
)
from cosmos_framework.model.mot.causal.kv_cache import JointChunkMemory as JointChunkMemory
from cosmos_framework.model.mot.causal.kv_cache import (
    KVBufferPool as KVBufferPool,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    MemoryState as MemoryState,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    MultiviewARMemoryState as MultiviewARMemoryState,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    TeacherForcingMemoryState as TeacherForcingMemoryState,
)
from cosmos_framework.model.mot.causal.multiview_ar import JointARCache as JointARCache
from cosmos_framework.model.mot.causal.multiview_ar import JointARChunk as JointARChunk
from cosmos_framework.model.mot.causal.multiview_ar import (
    MultiviewTransferARKVCache as MultiviewTransferARKVCache,
)
from cosmos_framework.model.mot.causal.multiview_ar import (
    MultiviewTransferARReplayContext as MultiviewTransferARReplayContext,
)
from cosmos_framework.model.mot.causal.multiview_ar import (
    MultiviewTransferARSession as MultiviewTransferARSession,
)
from cosmos_framework.model.mot.causal.multiview_ar import joint_ar_chunks as joint_ar_chunks
from cosmos_framework.model.mot.causal.multiview_ar import (
    multiview_conditioned_prefix_length as multiview_conditioned_prefix_length,
)
from cosmos_framework.model.mot.causal.network import InteractiveCosmos3VFMNetwork
from cosmos_framework.model.mot.causal.network import (
    build_interactive_multiview_mask_items as build_interactive_multiview_mask_items,
)
from cosmos_framework.runtime.manifests.mot import MOT_MANIFEST
from cosmos_framework.runtime.registry import register_model_family

INTERACTIVE_MOT_MANIFEST = {
    **MOT_MANIFEST,
    "model_class": InteractiveCosmos3VFMNetwork,
    "from_config": InteractiveCosmos3VFMNetwork.from_config,
}

register_model_family(INTERACTIVE_MOT_MANIFEST)


def interactive_network_construction() -> AbstractContextManager[Any]:
    """Construct ``InteractiveCosmos3VFMNetwork`` in place of the canonical class for one shared MoT build."""
    return patch.object(
        omni_mot_model_module,
        "Cosmos3VFMNetwork",
        InteractiveCosmos3VFMNetwork,
    )


def install_interactive_attention_dispatch(net: nn.Module) -> None:
    """Install ``dispatch_attention_with_memory`` on every attention layer (``OmniMoTCausalModel.install_attention_dispatch``,
    omni_mot_causal_model.py:583-585).

    Legacy installs it from ``build_net`` (omni_mot_model.py:643) before ``set_up_parallelism`` wraps the layer's dispatch in the
    context-parallel module (``ContextParallelDispatch(wrapped_dispatch=...)`` parallelize_unified_mot.py:474,
    ``ARReplicatedIODispatch`` replicated_io.py:206). The route parallelizes in the shared loader first, so a wrapper already on
    the layer keeps its place and the memory dispatch becomes the innermost ``wrapped_dispatch`` -- legacy's object graph; its
    forward routes ``memory_value`` to it (A3, RF-032-4 §42.3 F1). A single-rank layer carries the function directly."""
    for layer in net.language_model.model.layers:
        attn = layer.self_attn
        current = attn.dispatch_attention_fn
        if not isinstance(current, nn.Module):
            attn.dispatch_attention_fn = dispatch_attention_with_memory
            continue
        innermost = current
        while isinstance(getattr(innermost, "wrapped_dispatch", None), nn.Module):
            innermost = innermost.wrapped_dispatch
        if not hasattr(innermost, "wrapped_dispatch"):
            raise TypeError(
                f"{type(current).__name__} on dispatch_attention_fn carries no wrapped_dispatch to receive "
                "dispatch_attention_with_memory."
            )
        innermost.wrapped_dispatch = dispatch_attention_with_memory
