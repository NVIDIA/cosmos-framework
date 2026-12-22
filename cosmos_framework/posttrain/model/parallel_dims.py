# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""posttrain ParallelDims — a thin adapter over the framework's ParallelDims so the RL infra and the
diffusion/VFM path share ONE mesh spec (``cosmos_framework.parallelism.mesh``) instead of
two that drift. It reuses the framework's mesh construction (``build_meshes``) + submesh accessors
(``dp_mesh`` / ``dp_shard_mesh`` / ``dp_shard_enabled`` / …) verbatim and adds only what the RL call
sites need:

  - ``build_device_mesh()`` — the name the RL sites use; delegates to the framework's ``build_meshes``.
  - ``tp`` / ``ep`` / ``pp`` factorization stubs, plus a guard that ``tp``/``ep``/``pp``/``cfgp``
    are ``1`` — the RL FSDP path (``model/parallelize.py``) implements only
    ``dp_replicate × dp_shard``, so any other axis must fail loud until that parallelism is actually
    wired (additive drop-in, spec §5). ``cfgp`` is a framework-native axis (CFG parallel) the RL path
    doesn't use yet, hence pinned to 1 here too.
  - ``cp`` (context parallel) with the framework's overlay semantics: it shares the data-parallel rank
    slots rather than consuming any, and each run of ``cp`` adjacent ranks holds the same samples.
    The native Qwen3-VL builder decides whether a role can consume it
    (``model/qwen3_vl.py::validate_qwen3_vl_parallelism``); the Hugging Face backend rejects it
    (``model/hf.py::build_hf_model``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cosmos_framework.parallelism.mesh import ParallelDims as _Cosmos3ParallelDims

_UNIMPLEMENTED_AXES = ("tp", "ep", "pp", "cfgp")


@dataclass
class ParallelDims(_Cosmos3ParallelDims):
    tp: int = 1
    ep: int = 1
    pp: int = 1

    def __post_init__(self) -> None:
        # RL path is data-parallel (dp_replicate × dp_shard) plus the CP overlay; every other axis is
        # unimplemented in model/parallelize.py, so fail loud rather than silently build an unused mesh
        # dim. Run before cosmos3's _validate so a bad axis is rejected with a clear RL-facing message.
        for name in _UNIMPLEMENTED_AXES:
            if getattr(self, name) != 1:
                raise ValueError(
                    f"ParallelDims.{name}={getattr(self, name)} is not implemented in the RL FSDP path "
                    f"(must be 1); only dp_replicate × dp_shard are wired in model/parallelize.py."
                )
        super().__post_init__()  # cosmos3: infer dp_shard/dp_replicate + validate dp × cp × cfgp
        if self.dp_shard % self.cp:
            raise ValueError(
                f"ParallelDims.cp={self.cp} must divide dp_shard={self.dp_shard}: a context-parallel group is a "
                "run of adjacent ranks and must stay inside one dp_replicate row"
            )

    def build_device_mesh(self, device_type: str = "cuda"):
        """The RL call-site name — delegates to cosmos3's ``build_meshes`` (which stores the meshes
        on the instance) and returns the HSDP ``dp`` mesh (``dp_replicate>1``) or the pure-FSDP
        ``dp_shard`` mesh, for signature parity with the old primitive (callers ignore the return)."""
        self.build_meshes(device_type)
        return self.dp_mesh if self.dp_replicate > 1 else self.dp_shard_mesh


def context_parallel_size(pdims: Any) -> int:
    """The context-parallel degree of a role's mesh; 1 without one."""
    return int(getattr(pdims, "cp", 1) or 1) if pdims is not None else 1
