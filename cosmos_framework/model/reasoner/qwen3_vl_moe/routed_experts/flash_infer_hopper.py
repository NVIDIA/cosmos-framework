# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Local BF16 pull-style MegaMoE for Hopper, pinned to FlashInfer 0e44b0e.

This is distinct from both CUTLASS grouped GEMM and the SM100 CuTeDSL drop.
EP is disabled; FSDP still gathers the enclosing block normally. Compiled calls
receive current weights and explicit mutable scratch, never cached TMA pointers.

``HopperRuntime`` runs experts whose ``gate_up_proj`` the inference loader reordered
in place into the kernel's row order after loading (``validate_loaded_layout`` gates
that choice), so FSDP all-gathers kernel-ordered rows and forward never repacks. There
is no other entry point: the backend is an explicit inference-loader choice.
"""

import itertools
import os
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from typing import Any

import torch
from packaging.version import Version

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import BackendUnavailable

NAME = "flash_infer_hopper_mega_moe"
_NEXT_HANDLE = itertools.count()


def validate_backend(device: torch.device, hidden: int, intermediate: int, *, num_experts: int, top_k: int) -> None:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise BackendUnavailable("Hopper BF16 pull-style MegaMoE requires SM90")
    if hidden % 256 or intermediate % 64:
        raise BackendUnavailable("Hopper BF16 MegaMoE requires hidden % 256 = 0 and intermediate % 64 = 0")
    if os.environ.get("MEGA_NO_DIST") != "1":
        raise BackendUnavailable("Set MEGA_NO_DIST=1 before importing Hopper MegaMoE (local experts, EP=1)")
    try:
        dsl_version = version("nvidia-cutlass-dsl")
    except PackageNotFoundError as error:
        raise BackendUnavailable("Hopper MegaMoE requires the optional nvidia-cutlass-dsl>=4.8.0 package") from error
    if Version(dsl_version) < Version("4.8.0"):
        # Importing this FlashInfer revision with the older FA4 SDK fails before
        # its supported-backend checks. Preserve native fallback before import.
        raise BackendUnavailable(f"Hopper MegaMoE requires nvidia-cutlass-dsl>=4.8.0, found {dsl_version}")
    from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel import MegaMoEHopperBf16Frontend

    del MegaMoEHopperBf16Frontend  # Verify the optional BF16 API before any weights load in its row order.
    _validate_cached_knobs(device, hidden, intermediate, num_experts, top_k)


def _validate_cache_contract(knobs: Mapping[str, Any]) -> None:
    if (
        knobs.get("in_kernel_fc2_reduce", False)
        or knobs.get("generate_c", False)
        or not knobs.get("apply_topk_in_fc1", True)
    ):
        raise BackendUnavailable(
            "Hopper MegaMoE cache must keep in_kernel_fc2_reduce=False, generate_c=False and apply_topk_in_fc1=True"
        )


def _validate_cached_knobs(device: torch.device, hidden: int, intermediate: int, num_experts: int, top_k: int) -> None:
    from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel.shim.hopper_bf16 import (
        BF16_KNOB_CACHE_DTYPE,
        BF16_KNOB_CACHE_SCALE_MODE,
    )
    from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel.shim.knob_cache import _matching_entries

    # The pinned lookup filters device/geometry but leaves token bucketing to
    # its caller. Validate every matching bucket before weights are reordered into kernel order;
    # the eventual input token count is not known while loading.
    entries = _matching_entries(
        dtype=BF16_KNOB_CACHE_DTYPE,
        fp8_scale_mode=BF16_KNOB_CACHE_SCALE_MODE,
        world_size=1,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        topk=top_k,
        max_tokens=0,
        device=torch.cuda.get_device_name(device),
    )
    for entry in entries:
        _validate_cache_contract(entry["knobs"])


def validate_loaded_layout(
    gate_up_proj: torch.Tensor,  # [E,2I,D], possibly an FSDP/HSDP DTensor
    down_proj: torch.Tensor,  # [E,D,I]
    *,
    activation: str,
    top_k: int,
) -> None:
    """Check, before reordering, that these parameters can hold and run the kernel's row order."""
    from torch.distributed.tensor import DTensor, Replicate, Shard

    for parameter in (gate_up_proj, down_proj):
        if parameter.device.type != "cuda" or parameter.dtype != torch.bfloat16:
            raise BackendUnavailable("Loaded Hopper MegaMoE experts require CUDA BF16 parameters")
        # HSDP may replicate across one mesh dimension and shard across another.
        # A permutation confined to complete experts commutes with either layout.
        shards = 1
        if isinstance(parameter, DTensor):
            for axis, placement in enumerate(parameter.placements):
                if isinstance(placement, Shard) and placement.dim == 0:
                    shards *= parameter.device_mesh.size(axis)
                elif not isinstance(placement, Replicate):
                    raise BackendUnavailable("Hopper MegaMoE parameters must shard along the expert dimension only")
        if parameter.shape[0] % shards:
            raise BackendUnavailable("Expert count must be divisible by the FSDP shard count")
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter  # [E/shards,...]
        if not local.is_contiguous():
            raise BackendUnavailable("Loaded Hopper MegaMoE experts require contiguous local expert shards")
    if activation != "silu":
        raise BackendUnavailable("Hopper MegaMoE requires SiLU")
    num_experts, _, hidden = gate_up_proj.shape
    validate_backend(gate_up_proj.device, hidden, down_proj.shape[2], num_experts=num_experts, top_k=top_k)


def interleave_gate_up(weight: torch.Tensor) -> torch.Tensor:  # [E,2I,D], gate rows then up rows
    """Reorder output-first gate/up rows into the Hopper MegaMoE kernel's eight-row [gate8,up8] groups.

    Output-first storage is already K-major (D stride 1), so only the row order of
    ``gate_up_proj`` differs from the kernel's ``w1``; ``down_proj [E,D,I]`` is used
    as stored. The permutation stays within each expert, so it commutes with
    expert-dimension FSDP/HSDP sharding.
    """
    experts, twice_intermediate, hidden = weight.shape
    rows = weight.reshape(experts, 2, twice_intermediate // 16, 8, hidden)  # [E,2,I/8,8,D]
    return rows.transpose(1, 2).reshape(experts, twice_intermediate, hidden)  # [E,2I,D], [gate8,up8] groups


def view_weights(
    gate: torch.Tensor,  # [E,2I,D], [gate8,up8] groups
    down: torch.Tensor,  # [E,D,I]
) -> tuple[torch.Tensor, torch.Tensor]:
    # FSDP parameters retain requires_grad even under no_grad(). DLPack rejects
    # those views; detach metadata only, retaining this invocation's storage.
    w1 = gate.detach().mT  # [E,D,2I], D stride 1
    w2 = down.detach().mT  # [E,I,D], I stride 1
    return w1, w2


@dataclass(frozen=True)
class _Kernel:
    frontend: Any
    compiled: Any
    kernel: Any


_KERNELS: dict[int, _Kernel] = {}


# ``cosmos3_moe``, not the legacy ``cosmos_moe``: see ``flash_infer.flashinfer_cutedsl_moe``.
@torch.library.custom_op(
    "cosmos3_moe::flashinfer_hopper_mega_moe",
    mutates_args={"staging_x", "staging_ids", "staging_scores", "output", "local_workspace", "shared_workspace"},
    device_types="cuda",
)
def hopper_mega_moe(
    x: torch.Tensor,  # [T,D]
    ids: torch.Tensor,  # [T,K], int64
    scores: torch.Tensor,  # [T,K], float32
    w1: torch.Tensor,  # [E,D,2I], K-major
    w2: torch.Tensor,  # [E,I,D], K-major
    staging_x: torch.Tensor,  # [T,D]
    staging_ids: torch.Tensor,  # [T,K]
    staging_scores: torch.Tensor,  # [T,K]
    output: torch.Tensor,  # [T,D]
    local_workspace: torch.Tensor,  # [L], uint8
    shared_workspace: torch.Tensor,  # [S], uint8
    handle: int,
) -> torch.Tensor:  # [T,D]
    from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel import MegaMoEHopperBf16Inputs
    from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel.shim.comm import _CompiledMega

    if x.shape != staging_x.shape or x.dtype != torch.bfloat16 or x.device != staging_x.device:
        raise ValueError("Input must match the prepared BF16 token/hidden shape and CUDA device")
    prepared = _KERNELS[handle]
    inputs = MegaMoEHopperBf16Inputs(staging_x, staging_ids, staging_scores, w1, w2, output)
    prepared.frontend._validate_inputs(inputs, num_tokens=x.shape[0])
    mega = _CompiledMega(
        compiled=prepared.compiled,
        kernel=prepared.kernel,
        local_workspace=local_workspace,
        shared_workspace=shared_workspace,
        symmetric_base=shared_workspace.data_ptr(),
        peer_offsets_list=(0,),
    )
    staging_x.copy_(x)  # [T,D]
    staging_ids.copy_(ids)  # [T,K]
    staging_scores.copy_(scores)  # [T,K]
    prepared.compiled(**prepared.frontend._build_mega_runtime_kwargs(inputs, mega))
    return output.clone()  # [T,D], workspace-owned output must not escape by alias


@hopper_mega_moe.register_fake
def _fake_hopper_mega_moe(
    x: torch.Tensor,  # [T,D]
    ids: torch.Tensor,  # [T,K]
    scores: torch.Tensor,  # [T,K]
    w1: torch.Tensor,  # [E,D,2I]
    w2: torch.Tensor,  # [E,I,D]
    staging_x: torch.Tensor,  # [T,D]
    staging_ids: torch.Tensor,  # [T,K]
    staging_scores: torch.Tensor,  # [T,K]
    output: torch.Tensor,  # [T,D]
    local_workspace: torch.Tensor,  # [L]
    shared_workspace: torch.Tensor,  # [S]
    handle: int,
) -> torch.Tensor:  # [T,D]
    return torch.empty(x.shape, device=x.device, dtype=x.dtype)  # [T,D]


def _release(buffer: Any, handle: int) -> None:
    torch.cuda.synchronize(buffer.x.device)
    _KERNELS.pop(handle, None)
    buffer.destroy()


class HopperWorkspace:
    """Exact-shape scratch and compiled code, with no retained expert weights."""

    buffer: Any
    handle: int
    _finalizer: weakref.finalize

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor, tokens: int, top_k: int) -> None:  # [E,D,2I], [E,I,D]
        from flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel import (
            MegaMoEHopperBf16Frontend,
            MegaMoEHopperBf16Inputs,
            get_symm_buffer_for_hopper_bf16_mega_moe,
        )

        experts, hidden, twice_intermediate = w1.shape
        # None looks up the persistent offline BF16 knob cache, then uses the
        # upstream heuristic. Never run a tuning sweep inside a model forward.
        buffer = get_symm_buffer_for_hopper_bf16_mega_moe(
            experts,
            tokens,
            top_k,
            hidden,
            twice_intermediate // 2,
            0,
            1,
            knobs=None,
            in_kernel_fc2_reduce=False,
            generate_c=False,
            apply_topk_in_fc1=True,
        )
        try:
            config = buffer._frontend.config
            # Cached correctness knobs can change the mutation/output contract.
            # This inference adapter uses the non-atomic top-k tail and no
            # training-only FC1 auxiliary output, matching its explicit scratch.
            _validate_cache_contract(
                {
                    "in_kernel_fc2_reduce": config.in_kernel_fc2_reduce,
                    "generate_c": config.generate_c,
                    "apply_topk_in_fc1": config.apply_topk_in_fc1,
                }
            )
            inputs = MegaMoEHopperBf16Inputs(
                buffer.x, buffer.topk_idx, buffer.topk_weights, w1, w2, buffer.output_activation
            )
            buffer._frontend.warmup(inputs)
            mega = buffer._frontend._mega
            self.handle = next(_NEXT_HANDLE)
            _KERNELS[self.handle] = _Kernel(
                MegaMoEHopperBf16Frontend(buffer._frontend.config), mega.compiled, mega.kernel
            )
        except Exception:
            buffer.destroy()
            raise
        self.buffer = buffer
        self._finalizer = weakref.finalize(self, _release, buffer, self.handle)
        self._finalizer.atexit = False

    def forward(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        x: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:  # weights [E,D,2I]/[E,I,D], x [T,D], routes [T,K]; returns [T,D]
        buffer = self.buffer
        mega = buffer._frontend._mega
        return hopper_mega_moe(
            x,
            ids.long(),
            scores.float(),
            w1,
            w2,
            buffer.x,
            buffer.topk_idx,
            buffer.topk_weights,
            buffer.output_activation,
            mega.local_workspace,
            mega.shared_workspace,
            self.handle,
        )  # [T,D]

    def close(self) -> None:
        self._finalizer()


_RUNTIMES: weakref.WeakValueDictionary[int, "HopperRuntime"] = weakref.WeakValueDictionary()


# ``cosmos3_moe``, not the legacy ``cosmos_moe``: see ``flash_infer.flashinfer_cutedsl_moe``.
@torch.library.custom_op("cosmos3_moe::flashinfer_hopper_mega_moe_loaded", mutates_args=(), device_types="cuda")
def hopper_loaded_moe(
    gate: torch.Tensor,
    down: torch.Tensor,
    x: torch.Tensor,
    scores: torch.Tensor,
    ids: torch.Tensor,
    handle: int,
) -> torch.Tensor:  # gate [E,2I,D] (gate8/up8 groups), down [E,D,I], x [T,D], routes [T,K]; returns [T,D]
    return _RUNTIMES[handle].forward(gate, down, x, scores, ids)  # [T,D]


@hopper_loaded_moe.register_fake
def _fake_hopper_loaded_moe(
    gate: torch.Tensor,
    down: torch.Tensor,
    x: torch.Tensor,
    scores: torch.Tensor,
    ids: torch.Tensor,
    handle: int,
) -> torch.Tensor:  # gate [E,2I,D] (gate8/up8 groups), down [E,D,I], x [T,D], routes [T,K]; returns [T,D]
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)  # [T,D]


class HopperRuntime:
    """Run experts whose parameters hold the kernel's row order, sharded or not.

    Shares three exact-shape workspaces across towers, never gathered weights:
    each call takes the module's current (possibly just FSDP-gathered) parameters.
    """

    name: str = NAME
    top_k: int
    _handle: int
    _workspaces: dict[tuple[Any, ...], HopperWorkspace]
    _stream: torch.cuda.Stream | None
    _lock: Any

    def __init__(self, top_k: int) -> None:
        self.top_k = top_k
        self._handle = next(_NEXT_HANDLE)
        _RUNTIMES[self._handle] = self
        self._workspaces = {}
        self._stream = None
        self._lock = Lock()

    def forward(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        hidden_states: torch.Tensor,
        scores: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:  # gate [E,2I,D] (gate8/up8 groups), down [E,D,I], x [T,D], routes [T,K]; returns [T,D]
        if torch.compiler.is_compiling():
            return hopper_loaded_moe(gate_up_proj, down_proj, hidden_states, scores, indices, self._handle)  # [T,D]
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Shared Hopper MegaMoE runtime cannot execute concurrent calls")
        try:
            from torch.distributed.tensor import DTensor

            if isinstance(gate_up_proj, DTensor) or isinstance(down_proj, DTensor):
                raise RuntimeError("FSDP must gather the enclosing block before Hopper MegaMoE execution")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Loaded Hopper MegaMoE does not support CUDA graphs")
            stream = torch.cuda.current_stream(gate_up_proj.device)
            if self._stream is not None and self._stream != stream:
                raise RuntimeError("Shared Hopper MegaMoE runtime requires the same CUDA device and stream")
            key = (gate_up_proj.device, tuple(gate_up_proj.shape), tuple(down_proj.shape), hidden_states.shape[0])
            with torch.cuda.device(gate_up_proj.device):
                w1, w2 = view_weights(gate_up_proj, down_proj)  # [E,D,2I], [E,I,D], current gathered storage
                workspace = self._workspaces.pop(key, None)
                if workspace is None:
                    # Conditional/unconditional text and generation use three
                    # token counts. Keep all resident; evict before a fourth.
                    if len(self._workspaces) == 3:
                        self._workspaces.pop(next(iter(self._workspaces))).close()
                    workspace = HopperWorkspace(w1, w2, hidden_states.shape[0], self.top_k)
                self._workspaces[key] = workspace
                self._stream = stream
                return workspace.forward(w1, w2, hidden_states, scores, indices)  # [T,D]
        finally:
            self._lock.release()

    def close(self) -> None:
        for workspace in self._workspaces.values():
            workspace.close()
        self._workspaces.clear()
        self._stream = None


_SHARED_RUNTIMES: weakref.WeakValueDictionary[tuple[Any, ...], HopperRuntime] = weakref.WeakValueDictionary()


def shared_runtime(
    num_experts: int, hidden_size: int, intermediate_size: int, top_k: int, device: torch.device
) -> HopperRuntime:
    """Return the runtime that experts of this geometry and device share, with its workspaces.

    Experts hold the runtime; it is released once no expert refers to it.
    """
    key = (num_experts, hidden_size, intermediate_size, top_k, device)
    runtime = _SHARED_RUNTIMES.get(key)
    if runtime is None:
        runtime = HopperRuntime(top_k)
        _SHARED_RUNTIMES[key] = runtime
    return runtime


def reorder_loaded_experts(
    gate_up_proj: torch.Tensor,  # [E,2I,D], canonical gate rows then up rows; possibly an FSDP/HSDP DTensor
    down_proj: torch.Tensor,  # [E,D,I]
    *,
    activation: str,
    top_k: int,
    expert_parallel: bool,
    use_cuda_graphs: bool,
) -> HopperRuntime:
    """Move loaded experts to this kernel's row order in place and return the runtime they share.

    Checks first that the experts can run the kernel, raising rather than falling back. Then reorders the local
    ``gate_up_proj`` shard into ``[gate8,up8]`` groups; the permutation stays within each expert and FSDP/HSDP shard
    the expert dimension, so this needs no communication and keeps no copy. ``down_proj`` is used as stored.
    """
    from torch.distributed.tensor import DTensor

    # Expert parallelism keeps each rank's experts sharded through forward and dispatches tokens between
    # ranks, so kernel-ordered rows would reach that native path; the layout check alone accepts such shards.
    if expert_parallel:
        raise BackendUnavailable("Expert parallelism requires the native MoE backend")
    if use_cuda_graphs:
        raise BackendUnavailable("Loaded Hopper MegaMoE does not support CUDA graphs")
    validate_loaded_layout(gate_up_proj, down_proj, activation=activation, top_k=top_k)
    with torch.no_grad():
        local = gate_up_proj.to_local() if isinstance(gate_up_proj, DTensor) else gate_up_proj  # [E/shards,2I,D]
        local.copy_(interleave_gate_up(local))  # [E/shards,2I,D], [gate8,up8] groups
    num_experts, twice_intermediate, hidden = gate_up_proj.shape
    return shared_runtime(num_experts, hidden, twice_intermediate // 2, top_k, gate_up_proj.device)
