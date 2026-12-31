# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Move a trainer's GPU state to host memory and back.

Two mechanisms with one interface (``offload`` / ``onload`` returning MiB moved):

- ``MemorySaverOffload``: the process was started with torch_memory_saver's preload hook, so every
  CUDA allocation it ever made is tracked; ``pause`` unmaps them all (after a host backup) and
  ``resume`` maps them back at the same addresses. Nothing in the process changes device or
  identity. Used for a trainer that owns its process, such as the GRPO policy actor.
- ``HostOffload``: public torch APIs only. Networks move with ``Module.to`` (FSDP2 keeps its sharded
  parameters consistent through that path), gradients by parking detached host copies, and optimizer
  moments by replacing the entries of ``optimizer.state`` with pinned host copies. Used when the
  trainer shares its process with a rollout that must keep running.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from cosmos_framework.posttrain.utils.profile import ProfileRecord

MEMORY_SAVER_ENABLE_ENV = "TMS_INIT_ENABLE"


def memory_saver_active() -> bool:
    """True when this process runs under torch_memory_saver's preload hook."""
    return os.environ.get(MEMORY_SAVER_ENABLE_ENV) == "1" and importlib.util.find_spec("torch_memory_saver") is not None


def memory_saver_env() -> dict[str, str] | None:
    """Environment that starts a fresh process under the preload hook, or None when unavailable.

    ``LD_PRELOAD`` must be in place before the interpreter starts, so this is for launching actors,
    not for the current process. The hook library links ``libcudart``, which lives in the CUDA
    runtime wheel rather than on the system library path.
    """
    if importlib.util.find_spec("torch_memory_saver") is None:
        return None
    from torch_memory_saver.utils import get_binary_path_from_package

    try:
        import nvidia.cuda_runtime as cuda_runtime

        cudart_dir = os.path.join(os.path.dirname(cuda_runtime.__file__), "lib")
    except ImportError:
        cudart_dir = ""
    library_path = ":".join(p for p in (cudart_dir, os.environ.get("LD_LIBRARY_PATH", "")) if p)
    return {
        "LD_PRELOAD": str(get_binary_path_from_package("torch_memory_saver_hook_mode_preload")),
        "LD_LIBRARY_PATH": library_path,
        MEMORY_SAVER_ENABLE_ENV: "1",
        "TMS_INIT_ENABLE_CPU_BACKUP": "1",
    }


@contextmanager
def untracked_allocation() -> Iterator[None]:
    """Allocate outside the memory saver so the memory stays mapped while the process is paused.

    Needed for buffers another process reads through CUDA IPC: IPC handles cannot be exported from
    saver-managed mappings. The allocator cache is emptied first so the allocation is a fresh
    ``cudaMalloc`` and not a cached segment that was already tracked. No-op without the saver.
    """
    if not memory_saver_active():
        yield
        return
    from torch_memory_saver import torch_memory_saver

    trim_device_memory()
    with torch_memory_saver.disable():
        yield


@contextmanager
def classic_cuda_segments() -> Iterator[None]:
    """Allocate in classic ``cudaMalloc`` segments while ``expandable_segments:True`` is configured.

    Needed for buffers this process exports over CUDA IPC and later frees. On a fabric-capable GPU
    (GB200) torch exports an expandable segment as a ``CUmemFabricHandle``, and torch 2.13 then
    fails to unmap it: ``empty_cache`` reads the handle as a file descriptor and raises
    ``std::get: wrong index for variant``. A classic segment is shared and freed through
    ``cudaIpcGetMemHandle`` / ``cudaFree`` instead. The allocator settings are process-wide, so an
    allocation on another thread inside this block also lands in a classic segment. A block cached
    earlier in an expandable segment is not reused while the setting is off (the allocator skips such
    blocks; checked on torch 2.13 by the GPU test), so the cache is not emptied here: emptying it would
    unmap cached expandable segments, the step that fails for exported ones. No-op when expandable
    segments are off, and on a torch build without the private allocator-settings API.
    """
    if not hasattr(torch._C, "_accelerator_getAllocatorSettings"):
        yield
        return
    settings = torch._C._accelerator_getAllocatorSettings()
    items = [item for item in settings.split(",") if item.strip()]
    expandable = [item for item in items if item.partition(":")[0].strip() == "expandable_segments"]
    if not expandable or expandable[-1].partition(":")[2].strip() != "True":
        yield
        return
    # A settings string may reset the options it omits: keep every other option, then restore verbatim.
    others = [item for item in items if item not in expandable]
    torch._C._accelerator_setAllocatorSettings(",".join([*others, "expandable_segments:False"]))
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(settings)


class MemorySaverOffload:
    """Pause/resume this whole process's CUDA memory through torch_memory_saver.

    While paused nothing in the process may touch the GPU: even a scratch allocation would be
    served from an unmapped segment. The loop guarantees that by calling nothing on the trainer
    between ``offload`` and ``onload``.
    """

    def __init__(self) -> None:
        from torch_memory_saver import torch_memory_saver

        torch_memory_saver.hook_mode = "preload"
        self._saver = torch_memory_saver
        self._paused = False
        self._bytes = 0

    @property
    def offloaded(self) -> bool:
        return self._paused

    def offload(
        self,
        modules: Iterable[torch.nn.Module] = (),
        *,
        optimizer: Any | None = None,
        grads_of: Iterable[torch.nn.Parameter] = (),
    ) -> float:
        """Pause every tracked allocation. The arguments are accepted for interface parity; the saver
        covers the whole process. Returns the MiB of live tensors at the time of the pause."""
        del modules, optimizer, grads_of
        if self._paused:
            return 0.0
        self._bytes = torch.cuda.memory_allocated()
        trim_device_memory()
        self._saver.pause()
        torch.cuda.synchronize()
        self._paused = True
        return self._bytes / 2**20

    def onload(self) -> float:
        if not self._paused:
            return 0.0
        self._saver.resume()
        torch.cuda.synchronize()
        self._paused = False
        return self._bytes / 2**20


def make_offload() -> "MemorySaverOffload | HostOffload":
    """The memory saver when this process was started under its hook, else the host mover."""
    return MemorySaverOffload() if memory_saver_active() else HostOffload()


def trim_device_memory(profile: ProfileRecord | None = None) -> None:
    """Return every fully free allocator segment to the driver so a colocated process can use it."""
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    if profile is not None:
        profile.checkpoint("copy_wait")
    torch.cuda.empty_cache()
    if profile is not None:
        profile.checkpoint("empty_cache")


def _local_bytes(tensor: torch.Tensor) -> int:
    """Bytes this rank actually stores: the local shard for a DTensor, the tensor otherwise."""
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    return local.numel() * local.element_size()


@dataclass(frozen=True)
class _ParkedDTensor:
    """Host-pinned local shard plus the DTensor metadata needed to rebuild it on restore."""

    host_local: torch.Tensor
    device_mesh: Any
    placements: Any
    shape: torch.Size
    stride: tuple[int, ...]


def _pinned_host_copy(tensor: torch.Tensor) -> torch.Tensor | _ParkedDTensor:  # [*shape] -> [*shape]
    if isinstance(tensor, DTensor):
        local = tensor.to_local()
        host_local = torch.empty_like(local, device="cpu", pin_memory=True)  # [*local.shape]
        host_local.copy_(local, non_blocking=True)  # [*local.shape]
        return _ParkedDTensor(
            host_local=host_local,
            device_mesh=tensor.device_mesh,
            placements=tensor.placements,
            shape=tensor.shape,
            stride=tensor.stride(),
        )
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)  # [*shape]
    host.copy_(tensor, non_blocking=True)  # [*shape]
    return host


def _restore_device_copy(parked: torch.Tensor | _ParkedDTensor, device: torch.device) -> torch.Tensor:
    if isinstance(parked, _ParkedDTensor):
        local = parked.host_local.to(device, non_blocking=True)  # [*local.shape]
        return DTensor.from_local(
            local,
            device_mesh=parked.device_mesh,
            placements=parked.placements,
            run_check=False,
            shape=parked.shape,
            stride=parked.stride,
        )
    return parked.to(device, non_blocking=True)


_Slot = tuple[dict | list, str | int]


def _optimizer_device_entries(optimizer: Any) -> list[list[_Slot]]:
    """Every CUDA tensor the optimizer (or ``OptimizersContainer``) owns, as ``(container, key)`` slots.

    Covers the per-parameter ``state`` (moments, steps, Hyperball radii), tensor-valued group options
    (capturable ``lr`` / ``step``), ``Dion2WithAuxAdamW``'s cached ``_dense_owner_radii``, and fp32
    master copies kept in ``param_groups_master`` by ``FusedAdam``. The model parameters listed in
    ``param_groups`` are the modules' own and are not included here. One tensor referenced from several
    slots is moved once, counted once, and restored to every slot so aliases survive the round trip.
    """
    slots: dict[int, list[_Slot]] = {}

    def record(container: dict | list, key: str | int, value: object) -> None:
        if torch.is_tensor(value) and value.is_cuda:
            slots.setdefault(id(value), []).append((container, key))

    members = getattr(optimizer, "optimizers", (optimizer,))
    for member in members:
        for state in member.state.values():
            for key, value in state.items():
                record(state, key, value)
        for group in member.param_groups:
            for key, value in group.items():
                if key != "params":
                    record(group, key, value)
        for group in getattr(member, "param_groups_master", None) or []:
            masters = group.get("params", [])
            for i, value in enumerate(masters):
                record(masters, i, value)
        owner_radii = getattr(member, "_dense_owner_radii", None)
        if isinstance(owner_radii, dict):
            for key, value in owner_radii.items():
                record(owner_radii, key, value)
    return list(slots.values())


class HostOffload:
    """Park networks, gradients and optimizer state on the host between GPU phases.

    ``offload`` records what moved and where it came from; ``onload`` reverses exactly that. Both
    are idempotent, and both return the MiB moved so the loop can report it.
    """

    def __init__(self) -> None:
        self._device: torch.device | None = None
        self._modules: list[torch.nn.Module] = []
        self._grads: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        self._states: list[list[_Slot]] = []
        self._bytes = 0

    @property
    def offloaded(self) -> bool:
        return self._device is not None

    def host_mib(self) -> float:
        return self._bytes / 2**20

    def offload(
        self,
        modules: Iterable[torch.nn.Module] = (),
        *,
        optimizer: Any | None = None,
        grads_of: Iterable[torch.nn.Parameter] = (),
    ) -> float:
        """Move ``modules`` (parameters, buffers and their grads), the listed grads and every tensor
        the optimizer owns to the host. Returns the MiB moved (0 when already offloaded or nothing is
        on a GPU)."""
        if self.offloaded:
            return 0.0
        profile = ProfileRecord("host_offload", memory=False)
        modules = list(modules)
        # Module.to already moves a module's own gradients along with its parameters.
        module_param_ids = {id(p) for module in modules for p in module.parameters()}
        grad_params = [
            p for p in grads_of if id(p) not in module_param_ids and p.grad is not None and p.grad.device.type == "cuda"
        ]
        states = _optimizer_device_entries(optimizer) if optimizer is not None else []
        device = next(
            (
                t.device
                for t in (*(p for m in modules for p in m.parameters()), *(p.grad for p in grad_params))
                if t.is_cuda
            ),
            None,
        )
        if device is None and states:
            container, key = states[0][0]
            device = container[key].device
        if device is None:
            return 0.0

        profile.checkpoint("bookkeeping")
        moved = 0
        for module in modules:
            moved += sum(_local_bytes(t) for t in (*module.parameters(), *module.buffers()) if t.is_cuda)
            moved += sum(_local_bytes(p.grad) for p in module.parameters() if p.grad is not None and p.grad.is_cuda)
            # Nonblocking D2H selects pinned host storage. trim_device_memory waits for the copies below.
            module.to("cpu", non_blocking=os.environ.get("POSTTRAIN_PINNED_HANDOFF", "1") == "1")
        profile.checkpoint("modules_submit")
        grads: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for param in grad_params:
            moved += _local_bytes(param.grad)
            # A GPU parameter cannot own a CPU ``.grad``. Keep the host copy here while the shared
            # policy stays on the GPU for the next rollout.
            grads.append((param, param.grad.detach().to("cpu")))  # [*param.shape]
            param.grad = None
        profile.checkpoint("gradients_submit")
        for aliases in states:
            container, key = aliases[0]
            moved += _local_bytes(container[key])
            host = _pinned_host_copy(container[key])  # [*state.shape]
            for container, key in aliases:
                container[key] = host
        profile.checkpoint("optimizer_submit")
        trim_device_memory(profile)

        self._device, self._modules, self._grads, self._states, self._bytes = (
            device,
            modules,
            grads,
            states,
            moved,
        )
        profile.emit(moved_mib=moved / 2**20)
        return moved / 2**20

    def discard_gradients(self) -> None:
        """Drop parked gradients so a later ``onload`` cannot restore an aborted accumulation window."""
        self._bytes -= sum(_local_bytes(grad) for _, grad in self._grads)
        self._grads.clear()

    def onload(self) -> float:
        """Move everything ``offload`` parked back to its device. Returns the MiB moved."""
        if not self.offloaded:
            return 0.0
        profile = ProfileRecord("host_onload", memory=False)
        device = self._device
        pinned = os.environ.get("POSTTRAIN_PINNED_HANDOFF", "1") == "1"
        for module in self._modules:
            module.to(device, non_blocking=pinned)
        profile.checkpoint("modules_submit")
        for param, grad in self._grads:
            param.grad = grad.to(param.device)  # [*param.shape]
        profile.checkpoint("gradients_submit")
        for aliases in self._states:
            container, key = aliases[0]
            restored = _restore_device_copy(container[key], device)  # [*state.shape]
            for container, key in aliases:
                container[key] = restored
        profile.checkpoint("optimizer_submit")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        profile.checkpoint("copy_wait")
        mib = self._bytes / 2**20
        self._device, self._modules, self._grads, self._states, self._bytes = None, [], [], [], 0
        profile.emit(moved_mib=mib)
        return mib
