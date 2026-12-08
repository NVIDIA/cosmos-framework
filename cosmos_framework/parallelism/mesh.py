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

"""Unified ParallelDims for Cosmos3 VFM and VLM (multi-mesh, overlay design).

Topology
--------
- ``dp_replicate * dp_shard == world_size`` — the dp dims partition all ranks.
- ``cp`` (context parallel) and ``cfgp`` (CFG parallel) are *overlay* axes:
  they do NOT consume FSDP rank slots.  ``cfgp * cp`` must divide
  ``world_size`` so the overlay grid is well-formed, but the same rank may
  appear in both a dp group AND a cp/cfgp group.

Three meshes are built (``dp_mesh`` always for training, the overlays depending
on which of their axes are >1):

================  ===========================================================
Mesh              Shape / dims
================  ===========================================================
``dp_mesh``       2-D ``(dp_replicate, dp_shard)`` for FSDP/HSDP
``cp_mesh``       1-D, size ``cp``    (context parallelism)
``cfgp_mesh``     1-D, size ``cfgp``  (CFG parallelism, inference-only)
================  ===========================================================

``dp_mesh`` keeps its singleton axes, so it stays 2-D even at ``dp_replicate == 1``.
``fully_shard`` call sites must therefore go through :func:`fsdp_mesh` rather than reading
``dp_mesh`` directly — see that function for what a 2-D mesh costs a pure-FSDP run.

Use cases
---------
- VLM training      — ``dp_shard`` (+ optional ``dp_replicate``); cp=cfgp=1.
- VFM training      — ``dp_shard`` (+ optional ``dp_replicate``) + optional cp.
- VFM inference     — ``dp_shard`` (optionally replicated) + cfgp/cp overlays.

FSDP wrapping for VLM ``HFModel`` instances lives in
``projects.cosmos3.cosmos3.models.parallelize_vlm``; MoT wrapping lives in
``projects.cosmos3.cosmos3.models.mot.parallelize_unified_mot``.  Both consume
``ParallelDims`` from this module.
"""

import math
from dataclasses import dataclass, field

from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from cosmos_framework.runtime.logging import log


@dataclass
class ParallelDims:
    """Unified multi-mesh parallel dimensions descriptor.

    Construct, then call :meth:`build_meshes` to allocate the underlying
    DeviceMeshes.  ``cp`` and ``cfgp`` are overlay axes that share rank slots
    with dp; the invariant ``dp_replicate * dp_shard == world_size`` always
    holds, regardless of cp/cfgp.

    Args:
        world_size:            Total number of ranks (typically WORLD_SIZE env var).
        dp_shard:              FSDP shard size.  Pass ``-1`` to auto-infer to
                               ``world_size`` (overlay semantics: cp/cfgp do NOT
                               consume the dp budget).
        dp_replicate:          HSDP replicate size.  Pass ``-1`` to auto-infer to
                               ``world_size // dp_shard``.
        cp:                    Positive context parallel size. Overlay axis; ``cp * cfgp``
                               must divide ``world_size``. The attention implementation
                               validates model-specific constraints such as query heads.
        cfgp:                  CFG parallel size in ``(1, 2)``.  Overlay axis,
                               inference-only (rejected at construction time
                               unless ``enable_inference_mode`` is True). Also is
                               used for only VFM to parallelize the conditional and
                               unconditional guidance.
        lb:                    VAE load-balancing group size, in ``[1, world_size]``.
                               Overlay axis like cp/cfgp (does not consume dp rank
                               slots), but independent of them: it groups ranks for a
                               one-off raw-video exchange before the VAE encode, not
                               for sharding the packed sequence, so it is built as its
                               own 1-D mesh rather than folded into the cp/cfgp mesh.
                               Only needs to divide ``world_size``, with no relation to
                               cp or cfgp required.
        enable_inference_mode: Selects inference-time semantics — ``cfgp`` may
                               be >1, and FSDP is enabled when sharding is requested
                               (``dp_shard > 1``) or when CPU offload requires FSDP
                               lifecycle hooks. Both may be enabled together. During
                               training, FSDP is enabled unconditionally (matching the
                               legacy VFM training path).
        fsdp_cpu_offload:      Inference-only. Keep each FSDP2 decoder-layer shard
                               on CPU between forward calls. This also forces FSDP2
                               wrapping when ``dp_shard == 1`` and requires a
                               checkpoint load that initializes every parameter.
        fsdp_separate_reasoner_mlp: Inference-only. Wrap each decoder block's ``mlp`` (reasoner
                               MLP) as its own FSDP2 unit so passes that skip it do not
                               gather its weights. Incompatible with CPU offload.
    """

    world_size: int
    dp_shard: int = -1
    dp_replicate: int = -1
    cp: int = 1
    cfgp: int = 1
    lb: int = 1
    enable_inference_mode: bool = False
    fsdp_cpu_offload: bool = False
    fsdp_separate_reasoner_mlp: bool = False
    fsdp_cpu_offload_blocks: int | None = None
    _meshes: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        # --- overlay range checks (run before division below) ---
        if self.fsdp_cpu_offload_blocks is not None and (not self.fsdp_cpu_offload or self.fsdp_cpu_offload_blocks < 1):
            raise ValueError("fsdp_cpu_offload_blocks requires fsdp_cpu_offload and a positive block count")
        if self.fsdp_cpu_offload and not self.enable_inference_mode:
            raise ValueError("fsdp_cpu_offload is supported only in inference mode")
        if self.fsdp_separate_reasoner_mlp and not self.enable_inference_mode:
            raise ValueError("fsdp_separate_reasoner_mlp is supported only in inference mode")
        if self.fsdp_separate_reasoner_mlp and self.fsdp_cpu_offload:
            raise ValueError("fsdp_separate_reasoner_mlp does not support fsdp_cpu_offload")
        if self.cp < 1:
            raise ValueError(f"CP (Context Parallelism) must be positive. got {self.cp}")
        if self.cfgp not in (1, 2):
            raise ValueError(f"CFGP (CFG Parallelism) must be 1 or 2. got {self.cfgp}")
        if not self.enable_inference_mode and self.cfgp > 1:
            raise ValueError(
                f"CFG (Guidance Parallelism) must be 1 when enable_inference_mode is False. got {self.cfgp}"
            )
        if self.lb < 1 or self.lb > self.world_size:
            raise ValueError(f"LB (VAE load-balance group size) must be in [1, world_size]. got {self.lb}")
        if self.world_size % self.lb != 0:
            raise ValueError(
                f"Invalid parallel dims: lb({self.lb}) does not evenly divide world_size({self.world_size})"
            )

        # --- dp_shard auto-infer / clamp ---
        # Overlay semantics: cp/cfgp do NOT consume FSDP rank slots, so the full
        # world is available to dp_shard.  Without auto-inference here, the
        # pre-unification call form derives a negative dp_replicate, flips
        # dp_enabled off, and silently disables FSDP for
        # data_parallel_shard_degree=-1 runs (e.g. test_smoke.py).
        if self.dp_shard <= 0:
            self.dp_shard = self.world_size
            log.info(f"dp_shard auto-inferred to world_size = {self.world_size}")
        elif self.dp_shard > self.world_size:
            # Clamp + warn rather than fail-fast: a mis-sized launch (e.g. an 8-way
            # FSDP config on a 4-GPU smoke) will silently run a different topology
            # than requested. Emit a loud warning so the regression is visible in
            # logs; future work should fail-fast at the call site instead.
            log.warning(
                f"dp_shard ({self.dp_shard}) > world_size ({self.world_size}); clamping dp_shard to world_size."
            )
            self.dp_shard = self.world_size

        # --- dp_replicate auto-infer ---
        assert self.dp_replicate == -1 or self.dp_replicate >= 1, "dp_replicate must be -1 or >=1."
        if self.dp_replicate < 0:
            log.info(
                "dp_replicate is set to -1, will be automatically determined based on "
                f"world_size {self.world_size} // dp_shard {self.dp_shard}."
            )
            self.dp_replicate = self.world_size // self.dp_shard
            log.info(f"dp_replicate is set to {self.dp_replicate}.")

        # --- partition checks ---
        rest = self.world_size // (self.cfgp * self.cp)
        if rest * self.cfgp * self.cp != self.world_size:
            raise ValueError(
                f"Invalid parallel dims: rest({rest}) * cfgp({self.cfgp}) * cp({self.cp}) "
                f"!= WORLD_SIZE({self.world_size})"
            )
        if self.dp_replicate * self.dp_shard != self.world_size:
            raise ValueError(
                f"Invalid parallel dims: dp_replicate({self.dp_replicate}) * "
                f"dp_shard({self.dp_shard}) != WORLD_SIZE({self.world_size})"
            )

    # --- mesh construction --------------------------------------------------

    def _build_mesh(self, device_type: str, dims: list[int], names: list[str]) -> "DeviceMesh":
        if len(dims) != len(names):
            raise ValueError("Dimensions and names must have the same length.")
        if any(d <= 0 for d in dims):
            raise ValueError(f"All mesh dimensions must be > 0. got dims: {dims}, names: {names}.")
        if math.prod(dims) != self.world_size:
            raise ValueError(f"Invalid parallel dims: prod({dims}) != WORLD_SIZE({self.world_size})")

        log.info(f"Building {len(dims)}-D device mesh with {names}, {dims}")
        return init_device_mesh(device_type, tuple(dims), mesh_dim_names=tuple(names))

    def build_meshes(self, device_type: str = "cuda") -> None:
        """Build the dp / cp / cfgp meshes.

        cp + cfgp are bundled into a single 3-D overlay mesh
        ``(rest, cfgp, cp)`` so they share the same backing process group;
        the dp mesh is a separate 2-D ``(dp_replicate, dp_shard)``.

        After this call, :attr:`mesh` may contain any subset of the keys
        ``'dp'``, ``'dp_shard'``, ``'dp_replicate'``, ``'cp'``, ``'cfgp'``
        depending on which axes are enabled.
        """
        self._meshes = {}

        if self.cfgp_enabled or self.cp_enabled:
            overlay_mesh = self._build_mesh(
                device_type,
                dims=[self.world_size // (self.cfgp * self.cp), self.cfgp, self.cp],
                names=["rest", "cfgp", "cp"],
            )
            if self.cfgp_enabled:
                self._meshes["cfgp"] = overlay_mesh["cfgp"]
            if self.cp_enabled:
                self._meshes["cp"] = overlay_mesh["cp"]

        if self.dp_enabled:
            self._meshes["dp"] = self._build_mesh(
                device_type,
                dims=[self.dp_replicate, self.dp_shard],
                names=["dp_replicate", "dp_shard"],
            )
            # Register a flattened DP mesh so DTensor can fuse reductions across both DP axes.
            self._meshes["dp"]._flatten(mesh_dim_name="dp_flat")
            # Pure FSDP uses a 1-D mesh, including the singleton CPU-offload
            # case. Passing the full 2-D (1, N) mesh selects FSDP2's HSDP path.
            if self.dp_shard_enabled or not self.dp_replicate_enabled:
                self._meshes["dp_shard"] = self._meshes["dp"]["dp_shard"]
            if self.dp_replicate_enabled:
                self._meshes["dp_replicate"] = self._meshes["dp"]["dp_replicate"]

        if self.lb_enabled:
            # A separate mesh, not folded into the cp/cfgp overlay: lb groups ranks for a
            # one-off data exchange unrelated to how the packed sequence is sharded, so it
            # has no reason to share that mesh's process group or its divisibility
            # constraints against cp/cfgp.
            self._meshes["lb"] = self._build_mesh(
                device_type,
                dims=[self.world_size // self.lb, self.lb],
                names=["lb_rest", "lb"],
            )["lb"]

    # --- mesh accessors -----------------------------------------------------

    @property
    def mesh(self) -> dict:
        """Read-only view of all built meshes.

        Empty until :meth:`build_meshes` is called.  After that, may contain
        any subset of ``'dp'``, ``'dp_shard'``, ``'dp_replicate'``, ``'cp'``,
        ``'cfgp'`` depending on which axes are enabled.  Prefer the named
        accessors (:attr:`dp_mesh`, :attr:`dp_shard_mesh`, …) over keying
        into this dict directly.
        """
        return self._meshes

    @property
    def dp_mesh(self) -> "DeviceMesh | None":
        """2-D ``(dp_replicate, dp_shard)`` mesh, or None if dp is not enabled."""
        return self._meshes.get("dp")

    @property
    def dp_shard_mesh(self) -> "DeviceMesh | None":
        """1-D mesh for pure FSDP, including a singleton FSDP unit, else None."""
        return self._meshes.get("dp_shard")

    @property
    def dp_replicate_mesh(self) -> "DeviceMesh | None":
        """1-D ``dp_replicate`` mesh, or None if dp_replicate is not enabled."""
        return self._meshes.get("dp_replicate")

    @property
    def cp_mesh(self) -> "DeviceMesh | None":
        return self._meshes.get("cp")

    @property
    def cfgp_mesh(self) -> "DeviceMesh | None":
        return self._meshes.get("cfgp")

    @property
    def lb_mesh(self) -> "DeviceMesh | None":
        return self._meshes.get("lb")

    # --- boolean flags ------------------------------------------------------

    @property
    def dp_enabled(self) -> bool:
        """Whether a dp mesh is built and the network is wrapped in FSDP2 units.

        Training is unconditional, degree 1 (a single-rank ``(1, 1)`` mesh) included: the
        wrap is also what installs the ``MixedPrecisionPolicy``, so skipping it where there
        is no cross-rank sharding to gain would leave nothing to cast the master parameters
        down to the compute dtype, silently making the master dtype the compute dtype.
        Inference installs no policy unless CPU offload is requested, so it keeps the
        degree-based test rather than pay for DTensor parameters it cannot use.
        """
        if self.enable_inference_mode:
            return self.dp_shard > 1 or self.fsdp_cpu_offload
        return True

    @property
    def dp_shard_enabled(self) -> bool:
        return self.dp_shard > 1

    @property
    def dp_replicate_enabled(self) -> bool:
        return self.dp_replicate > 1

    @property
    def cp_enabled(self) -> bool:
        return self.cp > 1

    @property
    def cfgp_enabled(self) -> bool:
        return self.cfgp > 1

    @property
    def lb_enabled(self) -> bool:
        return self.lb > 1

    # --- rank/size helpers --------------------------------------------------

    @property
    def cp_rank(self) -> int:
        return self._meshes["cp"].get_local_rank() if self.cp_enabled else 0

    @property
    def cp_size(self) -> int:
        return self._meshes["cp"].size() if self.cp_enabled else 1

    @property
    def cfgp_rank(self) -> int:
        return self._meshes["cfgp"].get_local_rank() if self.cfgp_enabled else 0

    @property
    def cfgp_size(self) -> int:
        return self._meshes["cfgp"].size() if self.cfgp_enabled else 1

    @property
    def lb_rank(self) -> int:
        return self._meshes["lb"].get_local_rank() if self.lb_enabled else 0

    @property
    def lb_size(self) -> int:
        return self._meshes["lb"].size() if self.lb_enabled else 1


def fsdp_mesh(parallel_dims: ParallelDims) -> "DeviceMesh | None":
    """Return the mesh to hand ``fully_shard``: 2-D for HSDP, 1-D for pure FSDP.

    ``fully_shard`` picks its reduction strategy from ``mesh.ndim`` ALONE, never from the
    dim sizes — a 2-D mesh always becomes ``HSDPMeshInfo``, and FSDP2's ``_is_hsdp`` is a
    plain ``isinstance`` check on it. Since :meth:`ParallelDims._build_mesh` keeps singleton
    axes, :attr:`ParallelDims.dp_mesh` is 2-D even when ``dp_replicate == 1``, so handing it
    over unconditionally puts a pure-FSDP run on the HSDP path: every gradient reduction then
    pays an ``all_reduce`` over a ONE-RANK group plus the ``all_reduce_stream.wait_stream``
    that guards it, per FSDP module per step. The gradients are still correct — a one-rank
    all-reduce is the identity — so the only symptom is unattributed per-step latency, which
    is why this is easy to introduce and hard to notice.

    Use this instead of reaching for a mesh attribute directly at a ``fully_shard`` call site.

    Returns:
        ``dp_mesh`` (2-D) when there is a real replicate axis, otherwise
        ``dp_shard_mesh`` (1-D), including singleton CPU offload. ``None`` when
        dp is disabled entirely, which callers are expected to have excluded.
    """
    if parallel_dims.dp_replicate_enabled:
        return parallel_dims.dp_mesh
    return parallel_dims.dp_shard_mesh
