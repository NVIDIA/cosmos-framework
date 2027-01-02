# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unified ParallelDims for Cosmos3 VFM and VLM (multi-mesh, overlay design).

Topology
--------
- ``dp_replicate * dp_shard == world_size`` — the dp dims partition all ranks
  for non-MoE parameters.
- ``dp_replicate_with_ep * dp_shard_with_ep * ep == world_size`` — when expert
  parallelism is active (``ep > 1``), MoE expert parameters use a separate mesh
  over the same ranks: experts are sharded on the ``ep`` axis, FSDP-sharded on
  the ``dp_shard_with_ep`` axis and replicated (HSDP) on the
  ``dp_replicate_with_ep`` axis.
- ``cp`` (context parallel) and ``cfgp`` (CFG parallel) are *overlay* axes:
  they do NOT consume DP or MoE rank slots.  ``cfgp * cp`` must divide
  ``world_size`` so the overlay grid is well-formed, but the same rank may
  appear in both a dp group, moe group, AND a cp/cfgp group.

Up to five meshes are built (DP always for training; others when enabled):

================  ===========================================================
Mesh              Shape / dims
================  ===========================================================
``dp_mesh``       2-D ``(dp_replicate, dp_shard)`` for FSDP/HSDP on non-MoE
                  parameters
``moe_mesh``      2-D ``(dp_shard, ep)``, or 3-D ``(dp_replicate, dp_shard, ep)``
                  when ``dp_replicate_with_ep > 1``, for expert parallelism +
                  FSDP/HSDP on MoE parameters (only when ``ep > 1``)
``cp_mesh``       1-D, size ``cp``    (context parallelism)
``cfgp_mesh``     1-D, size ``cfgp``  (CFG parallelism, inference-only)
================  ===========================================================

``dp_mesh`` keeps its singleton axes, so it stays 2-D even at ``dp_replicate == 1``.
``fully_shard`` call sites must therefore go through :func:`fsdp_mesh` rather than reading
``dp_mesh`` directly — see that function for what a 2-D mesh costs a pure-FSDP run.

Use cases
---------
- VLM training      — ``dp_shard`` (+ optional ``dp_replicate``) + optional cp; ep=cfgp=1.
- VFM training      — ``dp_shard`` (+ optional ``dp_replicate``) + optional cp/ep.
- VFM inference     — ``dp_shard`` (optionally replicated) + cfgp/cp overlays.

FSDP wrapping for VLM ``HFModel`` instances lives in
``projects.cosmos3.cosmos3.models.parallelize_vlm``; MoT wrapping (including the
EP code path that consumes ``moe_mesh``) lives in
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
    holds, regardless of cp/cfgp.  When ``ep > 1``, an independent mesh
    ``dp_replicate_with_ep * dp_shard_with_ep * ep == world_size`` is also enforced for MoE
    parameters — both meshes cover the same set of ranks but in
    different shapes.

    Args:
        world_size:            Total number of ranks (typically WORLD_SIZE env var).
        dp_shard:              FSDP shard size for non-MoE parameters.  Pass
                               ``-1`` to auto-infer to ``world_size`` (overlay
                               semantics: cp/cfgp do NOT consume the dp budget).
        dp_replicate:          HSDP replicate size.  Pass ``-1`` to auto-infer to
                               ``world_size // dp_shard``.
        dp_shard_with_ep:      FSDP shard size for MoE expert parameters when
                               EP is active.  Pass ``-1`` to auto-infer to
                               ``world_size // (ep * dp_replicate_with_ep)``.  Ignored
                               when ``ep == 1``.
        dp_replicate_with_ep:  HSDP replicate size for MoE expert parameters when EP is
                               active (``1``, the default, keeps them FSDP-only).
                               Ignored when ``ep == 1``.
        ep:                    Expert parallel size (``1`` to disable).  Shards
                               MoE expert weights across ``ep`` ranks; the
                               remaining FSDP shard happens on
                               ``dp_shard_with_ep``.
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
    dp_shard_with_ep: int = -1
    dp_replicate_with_ep: int = 1
    ep: int = 1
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
        if self.enable_inference_mode and self.ep > 1 and self.cp % self.ep:
            # EP groups are contiguous ranks and CP is the innermost overlay axis: EP | CP keeps each EP group in
            # one CFG branch, whose MoE call sequence may differ from the other branch's.
            raise ValueError("EP must divide CP; expert collectives cannot cross CFG branches or inference replicas.")
        if self.ep < 1:
            raise ValueError(f"EP (Expert Parallelism) must be >= 1. got {self.ep}")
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
            self.dp_replicate = self.world_size // self.dp_shard
            log.info(
                f"dp_replicate auto-inferred to world_size // dp_shard = "
                f"{self.world_size} // {self.dp_shard} = {self.dp_replicate}"
            )

        # --- dp_shard_with_ep / dp_replicate_with_ep auto-infer (only relevant when EP is on) ---
        # The MoE partition `dp_replicate_with_ep × dp_shard_with_ep × ep == world_size` is
        # independent of the non-MoE partition `dp_replicate × dp_shard`; the two meshes
        # cover the same ranks but in different shapes.
        if self.ep > 1:
            assert self.dp_shard_with_ep == -1 or self.dp_shard_with_ep >= 1, "dp_shard_with_ep must be -1 or >=1."
            assert self.dp_replicate_with_ep >= 1, "dp_replicate_with_ep must be >=1."
            if self.dp_shard_with_ep < 0:
                self.dp_shard_with_ep = self.world_size // (self.ep * self.dp_replicate_with_ep)
            log.info(
                f"Expert mesh: dp_replicate_with_ep={self.dp_replicate_with_ep}, "
                f"dp_shard_with_ep={self.dp_shard_with_ep}, ep={self.ep}"
            )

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
        if self.ep > 1:
            if self.dp_replicate_with_ep * self.dp_shard_with_ep * self.ep != self.world_size:
                raise ValueError(
                    f"Invalid parallel dims: dp_replicate_with_ep({self.dp_replicate_with_ep}) * "
                    f"dp_shard_with_ep({self.dp_shard_with_ep}) * ep({self.ep}) != WORLD_SIZE({self.world_size}). "
                    "Set expert_data_parallel_replicate_degree and expert_data_parallel_shard_degree (defaults 1 "
                    "and -1) for this topology: values from a training config may not fit an inference launch."
                )
            # Expert FSDP uses the world-wide MoE mesh, even when dense FSDP is
            # replica-local. Independent samples can execute different forward counts.
            if self.enable_inference_mode and self.dp_enabled and rest > 1:
                raise ValueError(
                    "EP with FSDP requires a single inference replica (CP * CFGP == WORLD_SIZE); "
                    "expert FSDP collectives cannot cross independent inference replicas."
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
        """Build the dp / moe / cp / cfgp / lb meshes.

        cp + cfgp are bundled into a single 3-D overlay mesh
        ``(rest, cfgp, cp)`` so they share the same backing process group;
        the dp mesh is a separate 2-D ``(dp_replicate, dp_shard)``, and the
        moe mesh (only when ``ep > 1``) is a separate 2-D
        ``(dp_shard_with_ep, ep)`` covering the same ranks with a different
        partition shape.

        After this call, :attr:`mesh` may contain any subset of the keys
        ``'dp'``, ``'dp_shard'``, ``'dp_replicate'``, ``'moe'``, ``'cp'``,
        ``'cfgp'`` depending on which axes are enabled.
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

        # MoE mesh: (dp_shard, ep) — expert weights are Shard(0) on "ep",
        # then FSDP Shard(2) (input features) on "dp_shard".  Note this "dp_shard" axis is
        # `dp_shard_with_ep`, distinct from the non-MoE `dp_shard` axis above; the two
        # meshes are independent partitions of the same world. A real expert replicate
        # axis adds an outer "dp_replicate" (HSDP); without one the mesh stays 2-D, so
        # existing runs keep their layout and mesh-dim names.
        if self.ep_enabled:
            dims, names = [self.dp_shard_with_ep, self.ep], ["dp_shard", "ep"]
            if self.dp_replicate_with_ep > 1:
                dims, names = [self.dp_replicate_with_ep, *dims], ["dp_replicate", *names]
            self._meshes["moe"] = self._build_mesh(device_type, dims=dims, names=names)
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
        any subset of ``'dp'``, ``'dp_shard'``, ``'dp_replicate'``, ``'moe'``,
        ``'cp'``, ``'cfgp'`` depending on which axes are enabled.  Prefer the
        named accessors (:attr:`dp_mesh`, :attr:`dp_shard_mesh`,
        :attr:`moe_mesh`, …) over keying into this dict directly.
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
    def moe_mesh(self) -> "DeviceMesh | None":
        """``(dp_shard, ep)`` mesh for MoE parameters, with an outer ``dp_replicate`` axis
        when ``dp_replicate_with_ep > 1``, or None if EP is not enabled.  Expert weights are
        ``Shard(0)`` on the ``ep`` axis and FSDP-sharded on the ``dp_shard`` axis.
        """
        return self._meshes.get("moe")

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
        """True if data parallelism is active (sharding > 1)."""
        return self.dp_shard > 1

    @property
    def dp_replicate_enabled(self) -> bool:
        """True if data parallelism is active (replication > 1)."""
        return self.dp_replicate > 1

    @property
    def ep_enabled(self) -> bool:
        """True if expert parallelism is active (``ep > 1``)."""
        return self.ep > 1

    @property
    def cp_enabled(self) -> bool:
        """True if context parallelism is active (``cp > 1``)."""
        return self.cp > 1

    @property
    def cfgp_enabled(self) -> bool:
        """True if CFG parallelism is active (``cfgp > 1``)."""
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
