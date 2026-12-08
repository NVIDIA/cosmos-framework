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

import gc
import os
import weakref
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import create_selective_checkpoint_contexts

from cosmos_framework.parallelism.strategies.activation_offloading import (
    ActivationOffloadContext,
    _check_cgroup_memory_headroom,
    _log_cgroup_setup_once,
    _logged_cgroup_setup_pids,
    _skip_warning_counts,
    _static_cgroup_memory,
    checkpoint_with_flattened_inputs,
    offload_checkpoint_inputs,
)

_MIB = 2**20


def _cgroup_memory_fixture(tmp_path: Path, *, v2: bool = True, mount_root: str = "/") -> tuple[Path, Path, Path]:
    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    cgroup_root = tmp_path / "cgroup"
    cgroup_root.mkdir()
    parent = cgroup_root / "job" if mount_root == "/" else cgroup_root
    leaf = parent / "worker"
    parent.mkdir(exist_ok=True)
    leaf.mkdir()
    if v2:
        (proc_root / "self" / "cgroup").write_text("0::/job/worker\n")
        (proc_root / "self" / "mountinfo").write_text(f"42 1 0:40 {mount_root} {cgroup_root} rw - cgroup2 cgroup rw\n")
        (parent / "memory.max").write_text(str(90 * _MIB))
        (parent / "memory.current").write_text(str(40 * _MIB))
        (leaf / "memory.max").write_text("max")
    else:
        (proc_root / "self" / "cgroup").write_text("12:memory:/job/worker\n")
        (proc_root / "self" / "mountinfo").write_text(
            f"42 1 0:40 {mount_root} {cgroup_root} rw - cgroup cgroup rw,memory\n"
        )
        (parent / "memory.limit_in_bytes").write_text(str(90 * _MIB))
        (parent / "memory.usage_in_bytes").write_text(str(40 * _MIB))
        (leaf / "memory.limit_in_bytes").write_text(str(2**63 - 4096))
    return proc_root, cgroup_root, parent


def _hybrid_cgroup_memory_fixture(tmp_path: Path) -> tuple[Path, Path]:
    proc_root, cgroup_root, _ = _cgroup_memory_fixture(tmp_path, v2=False, mount_root="/..")
    unified = tmp_path / "unified"
    (unified / "slurmd.service").mkdir(parents=True)
    (proc_root / "self" / "cgroup").write_text("0::/slurmd.service\n12:memory:/../worker\n")
    (proc_root / "self" / "mountinfo").write_text(
        f"41 1 0:39 / {unified} rw - cgroup2 cgroup rw\n42 1 0:40 /.. {cgroup_root} rw - cgroup cgroup rw,memory\n"
    )
    return proc_root, cgroup_root


def test_cgroup_guard_caches_limits_but_checks_live_headroom(tmp_path: Path) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path)
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None

    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert [limit.limit_bytes for limit in static.limits] == [90 * _MIB]

    # The job's fixed limit is cached, while its usage is sampled for each copy.
    (parent / "memory.max").write_text(str(120 * _MIB))
    (parent / "memory.current").write_text(str(75 * _MIB))
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "available=15728640 bytes" in shortfall[1]
    (parent / "memory.current").write_text(str(40 * _MIB))
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None
    (parent / "memory.current").write_text(str(71 * _MIB))
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None
    assert _static_cgroup_memory(os.getpid(), proc_root).limits == static.limits


def test_cgroup_setup_logs_paths_once_per_process(tmp_path: Path) -> None:
    proc_root, cgroup_root, parent = _cgroup_memory_fixture(tmp_path)
    _logged_cgroup_setup_pids.clear()
    with patch("cosmos_framework.parallelism.strategies.activation_offloading.log.info") as info:
        _log_cgroup_setup_once(proc_root)
        _log_cgroup_setup_once(proc_root)
    info.assert_called_once()
    message = info.call_args.args[0]
    assert "/job/worker" in message
    assert str(cgroup_root) in message
    assert str(parent / "memory.max") in message
    assert str(parent / "memory.current") in message
    assert "no matching visible mount" not in message
    assert info.call_args.kwargs == {"rank0_only": False}
    _logged_cgroup_setup_pids.clear()


def test_cgroup_guard_reads_v1_usage_and_skips_on_missing_data(tmp_path: Path) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path, v2=False)
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None
    (parent / "memory.usage_in_bytes").unlink()
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "cannot read" in shortfall[1]


def test_cgroup_guard_uses_v1_memory_controller_on_hybrid_system(tmp_path: Path) -> None:
    proc_root, cgroup_root = _hybrid_cgroup_memory_fixture(tmp_path)
    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert static.error is None
    assert [limit.usage_path for limit in static.limits] == [cgroup_root / "memory.usage_in_bytes"]
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None


def test_cgroup_guard_reports_v1_read_failure_on_hybrid_system(tmp_path: Path) -> None:
    proc_root, cgroup_root = _hybrid_cgroup_memory_fixture(tmp_path)
    (cgroup_root / "worker" / "memory.limit_in_bytes").unlink()
    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert static.limits == ()
    assert static.error == f"cannot read {cgroup_root / 'worker' / 'memory.limit_in_bytes'}"


@pytest.mark.parametrize("limit_text", [None, "invalid", "max"])
def test_cgroup_guard_skips_when_no_finite_limit_is_verified(tmp_path: Path, limit_text: str | None) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path)
    if limit_text is None:
        (parent / "memory.max").unlink()
    else:
        (parent / "memory.max").write_text(limit_text)
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None
    assert shortfall[0] == "unavailable"
    if limit_text == "max":
        assert "no verified finite" in shortfall[1]


def test_cgroup_guard_finds_namespace_mount_root(tmp_path: Path) -> None:
    proc_root, _, _ = _cgroup_memory_fixture(tmp_path, mount_root="/job")
    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert [limit.limit_bytes for limit in static.limits] == [90 * _MIB]


@pytest.mark.parametrize("v2", [False, True])
def test_cgroup_guard_resolves_namespace_root_with_mount_parent(tmp_path: Path, v2: bool) -> None:
    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    mount_point = tmp_path / "cgroup"
    leaf = mount_point / "task_3"
    other = mount_point / "task_10"
    leaf.mkdir(parents=True)
    other.mkdir()
    (leaf / "cgroup.procs").write_text(f"{os.getpid()}\n")
    (other / "cgroup.procs").write_text(f"{os.getpid() + 1}\n")
    if v2:
        (proc_root / "self" / "cgroup").write_text("0::/\n")
        (proc_root / "self" / "mountinfo").write_text(f"42 1 0:40 /.. {mount_point} rw - cgroup2 cgroup rw\n")
        limit_name, usage_name = "memory.max", "memory.current"
    else:
        (proc_root / "self" / "cgroup").write_text("12:memory:/\n")
        (proc_root / "self" / "mountinfo").write_text(f"42 1 0:40 /.. {mount_point} rw - cgroup cgroup rw,memory\n")
        limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
    (leaf / limit_name).write_text(str(60 * _MIB))
    (leaf / usage_name).write_text(str(10 * _MIB))
    (mount_point / limit_name).write_text(str(90 * _MIB))
    (mount_point / usage_name).write_text(str(40 * _MIB))

    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert static.error is None
    assert [limit.usage_path for limit in static.limits] == [leaf / usage_name, mount_point / usage_name]
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None


def test_cgroup_guard_does_not_guess_namespace_root_child(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    mount_point = tmp_path / "cgroup"
    leaf = mount_point / "task_3"
    leaf.mkdir(parents=True)
    (leaf / "cgroup.procs").write_text("99999999\n")
    (mount_point / "memory.max").write_text(str(90 * _MIB))
    (proc_root / "self" / "cgroup").write_text("0::/\n")
    (proc_root / "self" / "mountinfo").write_text(f"42 1 0:40 /.. {mount_point} rw - cgroup2 cgroup rw\n")

    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert static.limits == ()
    assert static.error == "no verified finite memory limit for this process's cgroup"


def test_cgroup_guard_preserves_namespace_parent_path(tmp_path: Path) -> None:
    proc_root, _, _ = _cgroup_memory_fixture(tmp_path, v2=False, mount_root="/..")
    (proc_root / "self" / "cgroup").write_text("12:memory:/../worker\n")
    static = _static_cgroup_memory(os.getpid(), proc_root)
    assert static.error is None
    assert [limit.limit_bytes for limit in static.limits] == [90 * _MIB]


def test_cgroup_guard_decodes_mountinfo_path(tmp_path: Path) -> None:
    proc_root, cgroup_root, _ = _cgroup_memory_fixture(tmp_path)
    renamed_root = tmp_path / "cgroup space"
    cgroup_root.rename(renamed_root)
    escaped_root = str(renamed_root).replace(" ", "\\040")
    (proc_root / "self" / "mountinfo").write_text(f"42 1 0:40 / {escaped_root} rw - cgroup2 cgroup rw\n")
    assert _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root) is None


def test_cgroup_guard_rejects_unmapped_mount(tmp_path: Path) -> None:
    proc_root, _, _ = _cgroup_memory_fixture(tmp_path)
    (proc_root / "self" / "mountinfo").write_text("42 1 0:40 /other /sys/fs/cgroup rw - cgroup2 cgroup rw\n")
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "no verified finite" in shortfall[1]


def test_cgroup_guard_skips_when_mountinfo_is_unreadable(tmp_path: Path) -> None:
    proc_root, _, _ = _cgroup_memory_fixture(tmp_path)
    (proc_root / "self" / "mountinfo").unlink()
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "cannot read" in shortfall[1]


def test_cgroup_guard_rejects_missing_ancestor_with_finite_child(tmp_path: Path) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path)
    (parent / "memory.max").unlink()
    (parent / "worker" / "memory.max").write_text(str(90 * _MIB))
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "cannot read" in shortfall[1]


def test_cgroup_guard_checks_each_finite_ancestor(tmp_path: Path) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path)
    leaf = parent / "worker"
    (leaf / "memory.max").write_text(str(50 * _MIB))
    (leaf / "memory.current").write_text(str(20 * _MIB))
    (parent / "memory.current").write_text(str(82 * _MIB))
    shortfall = _check_cgroup_memory_headroom(5 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and str(parent / "memory.current") in shortfall[1]

    (parent / "memory.current").write_text(str(50 * _MIB))
    (leaf / "memory.current").write_text(str(46 * _MIB))
    shortfall = _check_cgroup_memory_headroom(5 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and str(leaf / "memory.current") in shortfall[1]


def test_cgroup_guard_skips_unlimited_v1_cgroup(tmp_path: Path) -> None:
    proc_root, _, parent = _cgroup_memory_fixture(tmp_path, v2=False)
    (parent / "memory.limit_in_bytes").write_text(str(2**63 - 4096))
    shortfall = _check_cgroup_memory_headroom(10 * _MIB, 0.10, proc_root=proc_root)
    assert shortfall is not None and "no verified finite" in shortfall[1]


def test_insufficient_headroom_warns_and_keeps_gpu_tensor() -> None:
    activation = MagicMock(spec=torch.Tensor)
    activation.device = torch.device("cuda")
    activation.element_size.return_value = 2
    activation.nelement.return_value = 10 * _MIB
    context = ActivationOffloadContext()
    _skip_warning_counts.clear()
    with (
        patch(
            "cosmos_framework.parallelism.strategies.activation_offloading._check_cgroup_memory_headroom",
            return_value=("limit", "insufficient cgroup RAM"),
        ),
        patch(
            "cosmos_framework.parallelism.strategies.activation_offloading.torch.empty_like"
        ) as empty_like,
        patch("cosmos_framework.parallelism.strategies.activation_offloading.log.warning") as warning,
    ):
        assert context._pack(activation) is activation
        assert context._pack(activation) is activation
        assert context._pack(activation) is activation
    empty_like.assert_not_called()
    assert warning.call_count == 2  # Warn on the first and second skip, then back off.
    assert warning.call_args.kwargs == {"rank0_only": False}


def test_sufficient_headroom_allows_cpu_allocation() -> None:
    activation = MagicMock(spec=torch.Tensor)
    activation.device = torch.device("cuda")
    activation.element_size.return_value = 2
    activation.nelement.return_value = 10 * _MIB
    cpu_tensor = MagicMock(spec=torch.Tensor)
    context = ActivationOffloadContext(min_cgroup_memory_free_fraction=0.20)
    with (
        patch(
            "cosmos_framework.parallelism.strategies.activation_offloading._check_cgroup_memory_headroom"
        ) as check,
        patch(
            "cosmos_framework.parallelism.strategies.activation_offloading.torch.empty_like",
            return_value=cpu_tensor,
        ),
    ):
        assert context._pack(activation) == (cpu_tensor, activation.device)
    check.assert_called_once_with(20 * _MIB, 0.20)
    cpu_tensor.copy_.assert_called_once_with(activation, non_blocking=False)


class _PackedInputModule(torch.nn.Module):
    def forward(self, pack: dict[str, torch.Tensor]) -> torch.Tensor:  # pack["hidden"]: [N,D], returns []
        return pack["hidden"].square().sum()  # []


def test_offload_context_only_covers_checkpointed_module() -> None:
    ordinary_saves: list[torch.Tensor] = []
    checkpoint_saves: list[torch.Tensor] = []
    original_pack = ActivationOffloadContext._pack

    def pack(tensor: torch.Tensor) -> torch.Tensor:  # tensor: [4,4], returns [4,4]
        ordinary_saves.append(tensor)
        return tensor

    def unpack(tensor: torch.Tensor) -> torch.Tensor:  # tensor: [4,4], returns [4,4]
        return tensor

    def record_pack(
        self: ActivationOffloadContext, tensor: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.device]:
        checkpoint_saves.append(tensor)
        return original_pack(self, tensor)

    source = torch.ones(4, 4, requires_grad=True)  # [4,4]
    checkpointed = checkpoint_wrapper(torch.nn.Linear(4, 4))
    offload_checkpoint_inputs(checkpointed)
    with patch.object(ActivationOffloadContext, "_pack", record_pack), saved_tensors_hooks(pack, unpack):
        before = source.square()  # [4,4]
        saves_before_checkpoint = len(ordinary_saves)
        middle = checkpointed(source)  # [4,4]
        saves_after_checkpoint = len(ordinary_saves)
        after = source.square()  # [4,4]
        (before + middle + after).sum().backward()  # [4,4] -> []

    assert saves_before_checkpoint > 0
    assert checkpoint_saves
    assert saves_after_checkpoint == saves_before_checkpoint
    assert len(ordinary_saves) > saves_after_checkpoint


@pytest.mark.parametrize("compile_backend", [None, "eager"])
@pytest.mark.parametrize("selective", [False, True])
def test_nested_checkpoint_input_reaches_offload_hook(compile_backend: str | None, selective: bool) -> None:
    saved_shapes: list[tuple[int, ...]] = []

    def copy_pack(
        self: ActivationOffloadContext, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.device]:  # tensor: [N,D], returns [N,D] CPU copy
        saved_shapes.append(tuple(tensor.shape))
        return tensor.detach().clone(), tensor.device  # [N,D] copied payload

    base = torch.ones(8, 8, requires_grad=True)  # [N,D]
    hidden = base * 2  # [N,D], non-leaf checkpoint input
    hidden_ref = weakref.ref(hidden)
    checkpoint_options: dict[str, Any] = {}
    if selective:
        checkpoint_options["context_fn"] = lambda: create_selective_checkpoint_contexts([])
    checkpointed: torch.nn.Module = checkpoint_wrapper(
        _PackedInputModule(),
        checkpoint_fn=checkpoint_with_flattened_inputs,
        preserve_rng_state=True,
        determinism_check="default",
        **checkpoint_options,
    )
    if compile_backend is not None:
        checkpointed = torch.compile(checkpointed, fullgraph=True, backend=compile_backend)
    offload_checkpoint_inputs(checkpointed)

    with patch.object(ActivationOffloadContext, "_pack", copy_pack):
        output = checkpointed({"hidden": hidden})  # []
        del hidden
        gc.collect()
        assert hidden_ref() is None
        output.backward()

    assert (8, 8) in saved_shapes
    assert base.grad is not None
    assert torch.allclose(base.grad, torch.full_like(base, 8))  # [N,D]
