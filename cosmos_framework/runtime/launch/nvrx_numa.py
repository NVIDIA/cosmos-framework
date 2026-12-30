# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Configure NVRX NUMA binding from the allocated node's CUDA-visible GPU topology."""

import json
import shutil
import subprocess
import sys

NVRX_NUMA_DOCUMENTATION: str = (
    "https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.1/"
    "docs/source/fault_tolerance/deployment.rst#numa-binding"
)


def gpus_per_numa(numa_nodes: list[int]) -> int:
    """Return the group size when local_rank // group_size matches every GPU's NUMA node.

    NVRX can represent equal consecutive GPU groups on consecutive NUMA IDs
    starting at zero. Reject uneven, interleaved, missing, or unknown affinity.
    """
    group_size = numa_nodes.count(0)
    if (
        not group_size
        or len(numa_nodes) % group_size
        or any(node != rank // group_size for rank, node in enumerate(numa_nodes))
    ):
        raise ValueError(f"CUDA-visible GPU NUMA layout {numa_nodes} cannot use NVRX's consecutive grouping")
    return group_size


def _visible_gpu_numa_nodes(environment: dict[str, str], workers_per_node: int) -> list[int]:
    """Match CUDA-visible UUIDs to nvidia-smi's CPU NUMA affinity, not GPU memory NUMA IDs."""

    def output(command: list[str]) -> str:
        return subprocess.run(command, env=environment, text=True, capture_output=True, check=True, timeout=30).stdout

    # Probe CUDA in a short-lived process: honor CUDA_VISIBLE_DEVICES and CUDA's
    # actual device ordering without initializing CUDA in the long-lived supervisor.
    visible = json.loads(
        output(
            [
                sys.executable,
                "-c",
                "import json,torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
                "for i in range(torch.cuda.device_count())]))",
            ]
        )
    )
    if (
        not isinstance(visible, list)
        or len(visible) != workers_per_node
        or not all(isinstance(uuid, str) for uuid in visible)
    ):
        raise ValueError(f"Expected {workers_per_node} CUDA-visible GPU UUIDs, got {visible}")
    inventory = output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"])
    uuid_by_index: dict[str, str] = {}
    for line in inventory.splitlines():
        index, uuid = line.split(",", 1)
        uuid_by_index[f"GPU{int(index.strip())}"] = uuid.strip().lower().removeprefix("gpu-")
    topology = output(["nvidia-smi", "topo", "-m"])
    header = next((line for line in topology.splitlines() if "NUMA Affinity" in line), None)
    if header is None:
        raise ValueError("nvidia-smi topo -m did not report NUMA Affinity")
    numa_column = -2 if "GPU NUMA ID" in header else -1
    numa_by_uuid: dict[str, int] = {}
    for line in topology.splitlines():
        fields = line.split()
        if line != header and fields and fields[0] in uuid_by_index:
            numa_by_uuid[uuid_by_index[fields[0]]] = int(fields[numa_column])
    return [numa_by_uuid[uuid.lower().removeprefix("gpu-")] for uuid in visible]


def configure_numa_binding(environment: dict[str, str], workers_per_node: int) -> None:
    """Set the supervisor's NUMA policy once per node, before execing NVRX.

    Preserve explicit settings. Otherwise detect a representable GPU layout;
    NVRX applies it before starting each worker, including every restart.
    Failed detection or missing numactl warns and leaves automatic binding unset.
    """
    if "NVRX_GPUS_PER_NUMA" in environment:
        return
    try:
        if shutil.which("numactl", path=environment.get("PATH")) is None:
            raise ValueError("numactl is not available in the container PATH")
        numa_nodes = _visible_gpu_numa_nodes(environment, workers_per_node)
        group_size = gpus_per_numa(numa_nodes)
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
        print(
            f"[nvrx] WARNING: Automatic NUMA binding is not configured: {error}. "
            "Continuing without NVRX NUMA binding. Configure NVRX_GPUS_PER_NUMA for "
            f"your hardware and visible GPU ordering; see {NVRX_NUMA_DOCUMENTATION}",
            file=sys.stderr,
            flush=True,
        )
        return
    environment["NVRX_GPUS_PER_NUMA"] = str(group_size)
    print(
        f"[nvrx] GPU NUMA affinity in CUDA order: {numa_nodes}; NVRX_GPUS_PER_NUMA={group_size}",
        flush=True,
    )
