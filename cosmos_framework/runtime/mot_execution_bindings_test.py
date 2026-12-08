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


"""Shared test helpers, no tests: the bindings of the retained test calls to the canonical execution policy.

The moved originals call ``parallelize_unified_mot`` and ``parallelize_vfm_network`` with their legacy signatures. These
bindings forward each call to the canonical policy. They live in this helper module rather than in a test module with
tests, so that a test which needs one does not import another test module's tests and collection (Area C review,
tracked change note 77863097); ``runtime/mot_execution_test.py`` checks that they forward the real objects. The ``_test.py``
name keeps the module test code (blueprint T-1, import layers I-1); it imports the MoT trunk, so it is in the Q-72
boundary and the overlay job lists it.
"""

from functools import partial
from types import SimpleNamespace

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.mot import parallelize as family
from cosmos_framework.model.mot import sequence_pack
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime import assembly as runtime_assembly
from cosmos_framework.runtime.manifests import mot as assembly


def parallelize_unified_mot(
    model: torch.nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
) -> torch.nn.Module:
    """Bind the retained raw-decoder test call to the canonical execution policy."""
    assembly.configure_torch_compiler()
    pack_ops = SimpleNamespace(
        from_mode_splits=sequence_pack.from_mode_splits,
        from_und_gen_splits=sequence_pack.from_und_gen_splits,
        get_und_seq=sequence_pack.get_und_seq,
        get_gen_seq=sequence_pack.get_gen_seq,
        get_all_seq_unpadded=sequence_pack.get_all_seq_unpadded,
        get_causal_seq=sequence_pack.get_causal_seq,
        get_full_only_seq=sequence_pack.get_full_only_seq,
        get_und_position_ids=sequence_pack.get_und_position_ids,
        get_gen_position_ids=sequence_pack.get_gen_position_ids,
    )
    return family.parallelize_unified_mot(
        model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
        sequence_cp_installer=partial(
            family.apply_cp,
            dispatch_factory=partial(assembly.build_context_parallel_dispatch, pack_ops=pack_ops),
        ),
        replicated_cp_installer=partial(
            assembly.install_replicated_attention_io_projection,
            installer=partial(
                assembly.apply_replicated_attention_io_cp,
                dispatch_factory=partial(assembly.build_ar_replicated_io_dispatch, pack_ops=pack_ops),
            ),
        ),
    )


def parallelize_vfm_network(
    model: torch.nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
) -> torch.nn.Module:
    """Keep the retained VFM call shape while selecting the canonical MoT manifest."""
    return runtime_assembly.parallelize_model(
        model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
    )
