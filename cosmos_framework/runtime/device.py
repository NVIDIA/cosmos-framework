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

"""Device, tensor-move, RNG, batch-size and host-thread helpers (imaginaire/utils/device.py, misc.py,
cosmos_framework/utils/rand_state.py, cosmos_framework/utils/host_threads.py)."""

from __future__ import annotations

import collections.abc
import functools
import gc
import math
import os
import pickle
import random
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, List, Tuple, Union

import numpy as np
import pynvml
import torch
from loguru import logger as logging

# ---- imaginaire/utils/device.py ----


def get_gpu_architecture() -> str:
    """
    Retrieves the GPU architecture of the available GPUs.

    Returns:
        str: The GPU architecture, which can be "H100", "A100", or "Other".
    """
    nvml_initialized = False
    try:
        pynvml.nvmlInit()
        nvml_initialized = True
        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            model_name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(model_name, bytes):
                model_name = model_name.decode("utf-8")
            print(f"GPU {i}: Model: {model_name}")

            # Check for specific models like H100 or A100
            if "H100" in model_name or "H200" in model_name:
                return "H100"
            elif "A100" in model_name:
                return "A100"
            elif "L40S" in model_name:
                return "L40S"
            elif "B200" in model_name:
                return "B200"
    except pynvml.NVMLError as error:
        print(f"Failed to get GPU info: {error}")
    finally:
        if nvml_initialized:
            pynvml.nvmlShutdown()

    # return "Other" incase of non hopper/ampere or error
    return "Other"


class GPUArchitectureNotSupported(Exception):
    """
    Custom exception raised when the expected GPU architecture is not supported.
    """

    pass


def print_gpu_mem(str=None):
    try:
        pynvml.nvmlInit()
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        logging.info(
            f"{str}: {meminfo.used / 1024 / 1024}/{meminfo.total / 1024 / 1024}MiB used ({meminfo.free / 1024 / 1024}MiB free)"
        )
    except pynvml.NVMLError as error:
        print(f"Failed to get GPU memory info: {error}")


def force_gc():
    print_gpu_mem()
    print("gc()")
    gc.collect()
    print_gpu_mem()
    print("empty cuda cache")
    # print(torch.cuda.memory_summary())
    print_gpu_mem()


def gpu0_has_80gb_or_less():
    try:
        pynvml.nvmlInit()
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        return meminfo.total / 1024 / 1024 / 1024 <= 80
    except pynvml.NVMLError as error:
        print(f"Failed to get GPU memory info: {error}")


class Device:


    _nvml_affinity_elements = math.ceil(os.cpu_count() / 64)  # type: ignore

    def __init__(self, device_idx: int):

        super().__init__()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)

    def get_name(self) -> str:

        return pynvml.nvmlDeviceGetName(self.handle)

    def get_cpu_affinity(self) -> list[int]:

        affinity_string = ""
        for j in pynvml.nvmlDeviceGetCpuAffinity(self.handle, Device._nvml_affinity_elements):
            # assume nvml returns list of 64 bit ints
            affinity_string = "{:064b}".format(j) + affinity_string
        affinity_list = [int(x) for x in affinity_string]
        affinity_list.reverse()  # so core 0 is in 0th element of list
        return [i for i, e in enumerate(affinity_list) if e != 0]


def with_torch_device(device):
    """
    Decorator factory that wraps a function to execute within a specific torch device context.

    This decorator ensures that all tensor allocations and operations within the decorated
    function use the specified device by default.

    Args:
        device: The torch device to use (e.g., 'cuda', 'cuda:0', 'cpu', or torch.device object).

    Returns:
        A decorator function that wraps the target function with the specified device context.

    Example:
        @with_torch_device('cuda:0')
        def create_tensors():
            x = torch.randn(10, 10)  # Will be created on cuda:0
            return x
    """
    import torch

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            with torch.device(device):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


# ---- imaginaire/utils/misc.py: to, arch_invariant_rand, get_data_batch_size ----
def to(
    data: Any,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
    copy: bool = False,
) -> Any:
    """Recursively cast data into the specified device, dtype, and/or memory_format.

    The input data can be a tensor, a list of tensors, a dict of tensors.
    See the documentation for torch.Tensor.to() for details.

    Args:
        data (Any): Input data.
        device (str | torch.device): GPU device (default: None).
        dtype (torch.dtype): data type (default: None).
        memory_format (torch.memory_format): memory organization format (default: torch.preserve_format).
        copy (bool): Always return tensors with their own storage, even if they already match the target. Use this
            when handing a snapshot to another thread: without it, tensors already on the target device are returned
            by reference and keep changing (default: False).

    Returns:
        data (Any): Data cast to the specified device, dtype, and/or memory_format.
    """
    assert device is not None or dtype is not None or memory_format is not None, (
        "at least one of device, dtype, memory_format should be specified"
    )

    if isinstance(data, torch.Tensor):
        if (
            memory_format == torch.channels_last
            and data.dim() != 4
            or memory_format == torch.channels_last_3d
            and data.dim() != 5
        ):
            memory_format = torch.preserve_format  # do not change the memory format
        is_cpu = (isinstance(device, str) and device == "cpu") or (
            isinstance(device, torch.device) and device.type == "cpu"
        )
        data = data.to(
            device=device,
            dtype=dtype,
            memory_format=memory_format,
            non_blocking=(not is_cpu),
            copy=copy,
        )
        return data
    elif isinstance(data, collections.abc.Mapping):
        return type(data)(
            {key: to(data[key], device=device, dtype=dtype, memory_format=memory_format, copy=copy) for key in data}
        )
    elif isinstance(data, collections.abc.Sequence) and not isinstance(data, (str, bytes)):
        return type(data)(
            [to(elem, device=device, dtype=dtype, memory_format=memory_format, copy=copy) for elem in data]
        )
    else:
        return data


def arch_invariant_rand(
    shape: List[int] | Tuple[int], dtype: torch.dtype, device: str | torch.device, seed: int | None = None
):
    """Produce a GPU-architecture-invariant randomized Torch tensor.

    Args:
        shape (list or tuple of ints): Output tensor shape.
        dtype (torch.dtype): Output tensor type.
        device (torch.device): Device holding the output.
        seed (int): Optional randomization seed.

    Returns:
        tensor (torch.tensor): Randomly-generated tensor.
    """
    # Create a random number generator, optionally seeded
    rng = np.random.RandomState(seed)

    # Generate random numbers using the generator
    random_array = rng.standard_normal(shape).astype(np.float32)  # Use standard_normal for normal distribution

    # Convert to torch tensor and return
    return torch.from_numpy(random_array).to(dtype=dtype, device=device)


def get_data_batch_size(data: dict[str, torch.Tensor] | torch.Tensor) -> int:
    """Get the batch size from a data batch, a (possibly hierarchical) dictionary of tensors.

    Args:
        data (dict[str, torch.Tensor]): Data batch (dictionary of tensors).

    Returns:
        batch_size (int): Data batch size.
    """

    def _get_batch_size(input_data: Any) -> Union[int, None]:
        """
        Helper function that recursively finds a tensor in the input data
        (could be a nested dictionary or list of tensors) and returns its batch size.
        """
        if isinstance(input_data, torch.Tensor):
            return len(input_data)
        elif isinstance(input_data, collections.abc.Mapping):
            for key, value in input_data.items():
                batch_size = _get_batch_size(value)
                if batch_size is not None:
                    return batch_size
        elif isinstance(input_data, (list, tuple)) and len(input_data) > 0:
            # Handle list/tuple of tensors (variable-length batches)
            # The batch size is the length of the list
            # We are verifying if input_data[0] is indeed a tensor. If so, return the length of the list.
            if isinstance(input_data[0], torch.Tensor):
                return len(input_data)
            # Recurse into first element if it's a nested structure
            return _get_batch_size(input_data[0])
        return None

    batch_size = _get_batch_size(data)
    if not isinstance(batch_size, int):
        raise ValueError(f"Batch size ({batch_size}) obtained from invalid data: {data}")
    return batch_size


# ---- projects/cosmos3/cosmos3/utils/host_threads.py ----
# Host CPU thread budget for the CPU-bound media work an inference rank does itself.
#
# ``torchrun`` starts every worker with ``OMP_NUM_THREADS=1`` when the variable is unset, so a
# rank's CPU tensor ops (antialiased resize, dtype conversion) run on one thread no matter how
# many cores the node has. For conditioning video that is most of the cost: on a GB200 node a
# 297-frame 1924x1084 control clip took ~6 s per rank to decode and resize at one thread each
# for FFmpeg and torch, and ~1 s with the rank's share of the cores, with bitwise-identical
# pixels (H.264 decoding is exact under threading, and the resize computes each output element
# independently of how the work is split).


def host_threads_per_local_rank() -> int:
    """This rank's share of the CPUs it may run on, assuming the node's ranks split its CPUs evenly.

    A rank may run on its affinity mask: the whole node under plain ``torchrun``, or its GPU's
    local CPUs once ``imaginaire.utils.distributed.init`` has pinned it (on a GB200 node, 70 of
    140 CPUs, shared with the neighbouring GPU's rank). The ranks sharing the mask are estimated
    as the node's ranks spread evenly over the node's CPUs, so both cases give 140 / 4 = 35.
    """
    allowed_cpus = len(os.sched_getaffinity(0))
    node_cpus = max(os.cpu_count() or allowed_cpus, allowed_cpus)
    ranks_sharing_mask = max(1, math.ceil(_ranks_per_node() * allowed_cpus / node_cpus))
    return max(1, allowed_cpus // ranks_sharing_mask)


@functools.cache
def _ranks_per_node() -> int:
    """How many ranks this node runs: ``LOCAL_WORLD_SIZE``, or one per GPU if that is more.

    Ray serving runs one single-GPU worker per GPU and reports ``LOCAL_WORLD_SIZE=1`` to each, so
    the variable alone would let every worker claim the whole node. NVML counts the node's GPUs
    regardless of ``CUDA_VISIBLE_DEVICES``.
    """
    local_world_size = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    try:
        pynvml.nvmlInit()
        node_gpus = pynvml.nvmlDeviceGetCount()
    except pynvml.NVMLError:
        node_gpus = 1
    return max(local_world_size, node_gpus)


@contextmanager
def torch_host_threads(num_threads: int) -> Iterator[None]:
    """Run torch's CPU intra-op work on ``num_threads`` threads, restoring the setting after."""
    previous = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


# ---- projects/cosmos3/cosmos3/utils/rand_state.py ----
def get_rand_state_dict() -> dict[str, torch.Tensor]:
    """
    Get the random state dictionary. used to save the random state to a checkpoint.
    """
    numpy_packed_len, numpy_packed_bytes = pack_numpy_state(np.random.get_state())
    random_packed_len, random_packed_bytes = pack_random_state(random.getstate())

    state = {
        "torch": torch.get_rng_state(),  # [N]
        "numpy_packed_len": torch.tensor(numpy_packed_len, dtype=torch.long),  # []
        "numpy_packed_bytes": torch.frombuffer(numpy_packed_bytes, dtype=torch.uint8),  # [MAX_PACKED_LEN]
        "random_packed_len": torch.tensor(random_packed_len, dtype=torch.long),  # []
        "random_packed_bytes": torch.frombuffer(random_packed_bytes, dtype=torch.uint8),  # [MAX_PACKED_LEN]
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state()  # [N]
    return state


def set_rand_state_dict(state_dict: dict[str, torch.Tensor]) -> None:
    """
    Set the random state dictionary. used to restore the random state from a checkpoint.
    """
    # Decode and validate both packed states before touching any generator, so a rejected checkpoint changes nothing.
    numpy_state = unpack_numpy_state(
        state_dict["numpy_packed_len"].item(), bytes(state_dict["numpy_packed_bytes"].tolist())
    )
    random_state = unpack_random_state(
        state_dict["random_packed_len"].item(), bytes(state_dict["random_packed_bytes"].tolist())
    )
    torch.set_rng_state(state_dict["torch"])
    if torch.cuda.is_available() or "torch_cuda" in state_dict:
        torch.cuda.set_rng_state(state_dict["torch_cuda"])
    np.random.set_state(numpy_state)
    random.setstate(random_state)


# MAX padding length for the random state
# numpy and python random state are based on Mersenne Twister algorithm and state has aprox 625 integers.
# When we convert this data through pickle generated output can be of variable size.
# Pad the output to a fixed size to ensure that the size of the random state is always the same.
# Fixed size buffer is required for DCP checkpoint functions as it uses pinned preallocated memory to copy the checkpoint data.
MAX_PACKED_LEN = 4096


def pad_packed_bytes(packed_bytes: bytes) -> bytearray:
    padded = packed_bytes.ljust(MAX_PACKED_LEN, b"\0")

    return bytearray(padded)


def pack_numpy_state(state: tuple[int, ...]) -> tuple[int, bytearray]:
    packed_bytes = pickle.dumps(state)
    return len(packed_bytes), pad_packed_bytes(packed_bytes)


def pack_random_state(state: tuple[int, ...]) -> tuple[int, bytearray]:
    packed_bytes = pickle.dumps(state)
    return len(packed_bytes), pad_packed_bytes(packed_bytes)


# Allow-listed unpickling of the packed RNG buffers (public cosmos-framework fix NVIDIA/cosmos-framework#418): a
# checkpoint can only reconstruct the MT19937 state tuples, never call code.
NUMPY_STATE_PICKLE_GLOBALS = frozenset(
    {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
    }
)
MT19937_KEY_LEN = 624


def _unpickle_packed_state(packed_len: int, packed_bytes: bytes, allowed_globals: frozenset[tuple[str, str]]) -> Any:
    from cosmos_framework.runtime.safe_unpickle import safe_loads

    max_len = min(MAX_PACKED_LEN, len(packed_bytes))
    if type(packed_len) is not int or not 0 < packed_len <= max_len:
        raise ValueError(f"Packed random state length {packed_len!r} is outside (0, {max_len}].")
    return safe_loads(bytes(packed_bytes[:packed_len]), allowed_globals)


def unpack_numpy_state(packed_len: int, packed_bytes: bytes) -> tuple[str, np.ndarray, int, int, float]:
    state = _unpickle_packed_state(packed_len, packed_bytes, NUMPY_STATE_PICKLE_GLOBALS)
    if type(state) is not tuple or len(state) != 5:
        raise ValueError("Numpy random state must be a 5-tuple.")
    algorithm, key, pos, has_gauss, cached_gaussian = state
    if type(algorithm) is not str or algorithm != "MT19937":
        raise ValueError(f"Numpy random state algorithm must be 'MT19937', got {algorithm!r}.")
    if type(key) is not np.ndarray or key.dtype != np.uint32 or key.shape != (MT19937_KEY_LEN,):
        raise ValueError(f"Numpy random state key must be a uint32 array of shape ({MT19937_KEY_LEN},).")
    if type(pos) is not int or not 0 <= pos <= MT19937_KEY_LEN:
        raise ValueError(f"Numpy random state position must be in [0, {MT19937_KEY_LEN}], got {pos!r}.")
    if type(has_gauss) is not int or has_gauss not in (0, 1):
        raise ValueError(f"Numpy random state has_gauss must be 0 or 1, got {has_gauss!r}.")
    if type(cached_gaussian) is not float:
        raise ValueError(f"Numpy random state cached gaussian must be a float, got {type(cached_gaussian)}.")
    return state


def unpack_random_state(packed_len: int, packed_bytes: bytes) -> tuple[int, tuple[int, ...], float | None]:
    state = _unpickle_packed_state(packed_len, packed_bytes, frozenset())
    if type(state) is not tuple or len(state) != 3:
        raise ValueError("Python random state must be a 3-tuple.")
    version, internal_state, gauss_next = state
    if type(version) is not int or version != 3:
        raise ValueError(f"Python random state version must be 3, got {version!r}.")
    if (
        type(internal_state) is not tuple
        or len(internal_state) != MT19937_KEY_LEN + 1
        or any(type(word) is not int or not 0 <= word < 2**32 for word in internal_state[:-1])
        or type(internal_state[-1]) is not int
        or not 0 <= internal_state[-1] <= MT19937_KEY_LEN
    ):
        raise ValueError(
            f"Python random state must hold {MT19937_KEY_LEN} uint32 words and a position in [0, {MT19937_KEY_LEN}]."
        )
    if gauss_next is not None and type(gauss_next) is not float:
        raise ValueError(f"Python random state gauss_next must be None or a float, got {type(gauss_next)}.")
    return state


if __name__ == "__main__":
    print("--- Initializing Seeds ---")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    random.seed(42)

    # random operations to advance the state from the initial seed
    for _ in range(10):
        _ = torch.randn(1)
        _ = np.random.standard_normal()
        _ = random.gauss(0, 1)

    print("Capturing state...")
    state_dict = get_rand_state_dict()

    # Ensure tensors are actually padded to fixed size
    assert state_dict["numpy_packed_bytes"].numel() == MAX_PACKED_LEN, (
        f"Numpy buffer size mismatch! Expected {MAX_PACKED_LEN}, got {state_dict['numpy_packed_bytes'].numel()}"
    )
    assert state_dict["random_packed_bytes"].numel() == MAX_PACKED_LEN, (
        f"Random buffer size mismatch! Expected {MAX_PACKED_LEN}, got {state_dict['random_packed_bytes'].numel()}"
    )
    print(f"State captured. Buffers verified at {MAX_PACKED_LEN} bytes.")

    # generate a sequence of random numbers immediately after saving.
    print("Generating Ground Truth Sequence (A)...")
    seq_a = []
    for _ in range(5):
        vals = (
            torch.randn(1).item(),
            np.random.rand(),
            np.random.uniform(),
            random.random(),
        )
        seq_a.append(vals)

    # modify the state by generating random numbers
    print("Modifying state (Generating junk)...")
    for _ in range(20):
        _ = torch.rand(1)
        _ = np.random.rand()
        _ = random.random()

    # restore the state
    print("Restoring random state...")
    set_rand_state_dict(state_dict)

    # If restore works, this must match Sequence A exactly.
    print("Generating Post-Restore Sequence (B)...")
    seq_b = []
    for _ in range(5):
        vals = (
            torch.randn(1).item(),
            np.random.rand(),
            np.random.uniform(),
            random.random(),
        )
        seq_b.append(vals)

    print("\n--- Verification Results ---")
    all_match = True
    for i, (truth, actual) in enumerate(zip(seq_a, seq_b)):
        # Compare all values in the tuple with small tolerance for float precision
        row_match = all(abs(t - a) < 1e-9 for t, a in zip(truth, actual))
        print(f"  Row {i}: {truth} vs {actual} - {row_match}")
        if row_match:
            print(f"Step {i}: MATCH ")
        else:
            print(f"Step {i}: MISMATCH ")
            print(f"  Expected: {truth}")
            print(f"  Actual:   {actual}")
            all_match = False

    if all_match:
        print("\n All random states (Torch, Numpy, Python) restored successfully.")
    else:
        raise RuntimeError("Test Failed: Random states did not match after restore.")
