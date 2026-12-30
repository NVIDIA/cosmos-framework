# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""NIXL weight transport: availability probing, lazy imports, and the mover surface.

Everything here must pass on a machine with NO ray / nixl / cuda-python / cupy — that is
the training container, and it is the whole point of the lazy-import discipline.
"""

from __future__ import annotations

import importlib
import pathlib

import pytest


@pytest.mark.L0
@pytest.mark.CPU
def test_module_imports_without_ray_or_nixl():
    # The training container has NO ray, nixl, cuda-python or cupy. Importing this module must
    # still succeed, or every posttrain run breaks the moment workers/ touches it.
    mod = importlib.import_module("cosmos_framework.posttrain.workers.nixl")
    assert hasattr(mod, "nixl_available")


@pytest.mark.L0
@pytest.mark.CPU
def test_nixl_available_reports_rather_than_raises():
    from cosmos_framework.posttrain.workers import nixl as N

    ok, reason = N.nixl_available()
    assert isinstance(ok, bool)
    if not ok:
        assert reason, "unavailability must explain itself"


@pytest.mark.L0
@pytest.mark.CPU
def test_get_fails_loud_when_unavailable():
    from cosmos_framework.posttrain.workers import nixl as N

    ok, _ = N.nixl_available()
    if ok:
        pytest.skip("ray+nixl present; the fail-loud path is not reachable here")
    with pytest.raises(RuntimeError, match="NIXL transport unavailable"):
        N.NixlTransport.get()


@pytest.mark.L0
@pytest.mark.CPU
def test_mover_registers_itself_under_the_nixl_hint():
    import cosmos_framework.posttrain.workers.nixl as N
    from cosmos_framework.posttrain.comm.transfer import movers as M

    assert M._HINT_MOVERS.get("nixl") is N.NixlWeightMover


@pytest.mark.L0
@pytest.mark.CPU
def test_mover_surface_matches_the_staged_contract():
    import cosmos_framework.posttrain.workers.nixl as N
    from cosmos_framework.posttrain.comm.transfer.mover import STAGED

    # STAGED, not COLLECTIVE: NIXL is one-sided, so pull_stream_from_peer takes the
    # synchronous per-bucket branch and never enters the broadcast path.
    assert N.NixlWeightMover.lifetime == STAGED
    assert N.NixlWeightMover.tensors_only is True


@pytest.mark.L0
@pytest.mark.CPU
def test_transport_reuses_recycled_probe_buffer() -> None:
    from cosmos_framework.posttrain.workers.nixl import NixlTransport

    class _Buffer:
        @staticmethod
        def numel() -> int:
            return 1024

    transport = NixlTransport()
    buffer = _Buffer()
    keepalive = object()
    transport.recycle_buffer(buffer, keepalive)
    got_buffer, got_keepalive = transport.new_buffer(512)
    assert got_buffer is buffer
    assert got_keepalive is keepalive
    assert transport._spare_buffer is None


@pytest.mark.L0
@pytest.mark.CPU
def test_transport_releases_probe_buffer_smaller_than_model_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.workers.nixl import NixlTransport

    class _Buffer:
        @staticmethod
        def numel() -> int:
            return 512

    transport = NixlTransport()
    buffer = _Buffer()
    keepalive = object()
    released: list[tuple[object, object]] = []
    transport.recycle_buffer(buffer, keepalive)
    monkeypatch.setattr(transport, "release_buffer", lambda buf, keep: released.append((buf, keep)))
    transport.reserve(1024)
    assert released == [(buffer, keepalive)]
    assert transport._spare_buffer is None


@pytest.mark.L0
@pytest.mark.CPU
def test_transport_rejects_a_second_recycled_probe_buffer() -> None:
    from cosmos_framework.posttrain.workers.nixl import NixlTransport

    transport = NixlTransport()
    transport.recycle_buffer(object(), object())
    with pytest.raises(RuntimeError, match="already holds a recycled probe buffer"):
        transport.recycle_buffer(object(), object())


@pytest.mark.L0
@pytest.mark.CPU
def test_resolve_mover_selects_it_by_hint():
    import cosmos_framework.posttrain.workers.nixl as N  # noqa: F401  (registers the hint)
    from cosmos_framework.posttrain.comm.transfer.movers import resolve_mover

    got = resolve_mover(relationship="cross_device", plane="weight", capability="tensor", hint="nixl")
    assert isinstance(got, N.NixlWeightMover)


@pytest.mark.L0
@pytest.mark.CPU
def test_fetch_rejects_a_handle_with_no_ref():
    import cosmos_framework.posttrain.workers.nixl as N

    with pytest.raises(ValueError, match="ObjectRef"):
        N.NixlWeightMover().fetch(None)


@pytest.mark.L0
@pytest.mark.CPU
def test_cross_device_still_fails_loud_without_nixl():
    # The existing guidance must survive verbatim when NIXL is not requested -- silently
    # falling back to a comm-less NcclMover would hang at the first push, not error.
    from cosmos_framework.posttrain.control.placement.colocate import _cross_device_transport

    hint, reason = _cross_device_transport(None)
    assert hint is None
    assert "init_weight_plane" in reason


@pytest.mark.L0
@pytest.mark.CPU
def test_cross_device_resolves_to_nixl_when_enabled_and_available():
    from cosmos_framework.posttrain.control.placement.colocate import _cross_device_transport
    from cosmos_framework.posttrain.workers.nixl import nixl_available

    ok, _ = nixl_available()
    hint, reason = _cross_device_transport("nixl")
    if ok:
        assert hint == "nixl" and reason == ""
    else:
        # Requested but unavailable must name the missing piece, not fall back silently.
        assert hint is None and "unavailable" in reason


@pytest.mark.L0
@pytest.mark.CPU
def test_warm_nixl_skips_the_cuda_transport_on_cpu_placed_actors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU-placed actor warms only Ray's NIXL agent; a GPU-assigned actor also binds the CUDA transport."""
    pytest.importorskip("ray")
    from unittest.mock import MagicMock

    from cosmos_framework.posttrain.workers import data_pool, nixl
    from cosmos_framework.posttrain.workers import ray as ray_workers

    transport = MagicMock(name="NixlTransport")
    monkeypatch.setattr(nixl.NixlTransport, "get", classmethod(lambda cls: transport))
    manager = MagicMock(name="tensor_transport_manager")
    rdt_util = importlib.import_module("ray.experimental.rdt.util")
    monkeypatch.setattr(rdt_util, "get_tensor_transport_manager", lambda backend: manager)
    host = object.__new__(ray_workers._HostImpl)

    monkeypatch.setattr(data_pool, "actor_cuda_accessible", lambda: False)
    host.warm_nixl()
    manager.get_nixl_agent.assert_called_once_with()
    transport.warmup.assert_not_called()

    monkeypatch.setattr(data_pool, "actor_cuda_accessible", lambda: True)
    host.warm_nixl()
    transport.warmup.assert_called_once_with()
    manager.get_nixl_agent.assert_called_once_with()


@pytest.mark.L0
@pytest.mark.CPU
def test_nixl_runtime_contracts_are_pinned_and_launchers_do_not_install() -> None:
    from cosmos_framework.posttrain.utils.nixl_preflight import _runtime_contract, cuda_family

    assert _runtime_contract("cu12-1.3.2") == (
        {
            "cuda-bindings": "12.9.4",
            "cuda-python": "12.9.4",
            "cupy-cuda12x": "13.6.0",
            "fastrlock": "0.8.3",
            "nixl": "1.3.2",
            "nixl-cu12": "1.3.2",
            "ray": "2.56.1",
        },
        "12.8",
    )
    assert _runtime_contract("cu13-1.3.2") == (
        {
            "cuda-bindings": "13.0.3",
            "cuda-python": "13.0.3",
            "cupy-cuda13x": "13.6.0",
            "fastrlock": "0.8.3",
            "nixl": "1.3.2",
            "nixl-cu13": "1.3.2",
            "ray": "2.56.1",
        },
        "13.",
    )
    assert _runtime_contract("cu13-1.4.1") == (
        {
            "cuda-bindings": "13.0.3",
            "cuda-python": "13.0.3",
            "cupy-cuda13x": "13.6.0",
            "fastrlock": "0.8.3",
            "nixl": "1.4.1",
            "nixl-cu13": "1.4.1",
            "ray": "2.56.1",
        },
        "13.",
    )
    assert cuda_family("cu128") == cuda_family("cu12") == "cu12"
    assert cuda_family("cu130") == cuda_family("cu13") == "cu13"
    with pytest.raises(ValueError, match="unsupported POSTTRAIN_NIXL_CUDA_FLAVOR"):
        cuda_family("cu11")
    with pytest.raises(ValueError, match="no NIXL runtime contract 'cu12-1.4.1'"):
        _runtime_contract("cu12-1.4.1")


@pytest.mark.L0
@pytest.mark.CPU
def test_nixl_preflight_validates_ucx_declarations() -> None:
    from cosmos_framework.posttrain.utils.nixl_preflight import _ucx_declaration_failures, _ucx_module_failures

    assert _ucx_declaration_failures("rc_mlx5,cuda_copy,tcp", "mlx5_0:1,eth0") == []
    failures = _ucx_declaration_failures("rc_mlx5", "all")
    assert any("tcp" in failure for failure in failures)
    assert any("CUDA transport" in failure for failure in failures)
    assert any("UCX_NET_DEVICES" in failure for failure in failures)
    assert _ucx_module_failures("") == ["UCX_MODULE_DIR must select the baked UCX plugin directory"]


@pytest.mark.L0
@pytest.mark.CPU
def test_nixl_preflight_requires_a_cuda_ucx_plugin(tmp_path: pathlib.Path) -> None:
    from cosmos_framework.posttrain.utils.nixl_preflight import _ucx_module_failures

    assert "does not exist" in _ucx_module_failures(str(tmp_path / "missing"))[0]
    assert "no libuct_cuda.so" in _ucx_module_failures(str(tmp_path))[0]
    (tmp_path / "libuct_cuda.so.0").touch()
    assert _ucx_module_failures(str(tmp_path)) == []


@pytest.mark.L0
@pytest.mark.CPU
def test_slot_ring_waits_on_each_slots_own_last_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slot is handed out again only after the RDT object IT last published is freed.

    `wait_tensor_freed` keys on the published tensor object, so waiting on another slot's view, or
    on none, lets the next gather overwrite bytes a rollout lane may still be reading, with no
    error on either side. Driven through the real mover against a fake `ray` and transport on CPU.
    """
    import sys
    import types

    import torch

    import cosmos_framework.posttrain.workers.nixl as nixl
    from cosmos_framework.posttrain.comm.transfer.flat import flat_nbytes_for_manifest

    waited: list = []
    published: list = []
    fake_ray = types.ModuleType("ray")
    fake_exp = types.ModuleType("ray.experimental")
    fake_ray.put = lambda tensors, _tensor_transport: published.append(tensors[0]) or len(published)
    fake_exp.wait_tensor_freed = lambda tensor, timeout: waited.append(tensor)
    fake_ray.experimental = fake_exp
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.experimental", fake_exp)

    allocations: list[int] = []
    transport = types.SimpleNamespace(
        reserved=1 << 20,
        reserve=lambda nbytes: None,
        new_buffer=lambda nbytes: allocations.append(nbytes) or (torch.zeros(nbytes, dtype=torch.uint8), object()),
    )
    monkeypatch.setattr(nixl.NixlTransport, "get", classmethod(lambda cls: transport))

    small = [("a.weight", (4, 8), "torch.bfloat16")]
    large = [("b.weight", (8, 8), "torch.float32")]
    mover = nixl.NixlWeightMover()
    mover.reserve([small, large])
    stride = flat_nbytes_for_manifest(large)

    def publish(entries: list, slot: int) -> torch.Tensor:
        for view in mover.stage_target(entries, slot, 2, "cpu").values():
            view.fill_(slot + 1)
        handle = mover.publish_slot(slot)
        assert handle.meta["plan"][0][0] == entries[0][0]
        return published[-1]

    slot0 = publish(small, 0)
    slot1 = publish(large, 1)
    assert waited == [], "neither slot had published before"
    assert slot1.data_ptr() == mover._buf.data_ptr() + stride, "slot 1 is a view at its own offset"
    assert slot1.view(torch.float32).eq(2).all()

    publish(large, 0)
    assert waited == [slot0], "slot 0 must wait for exactly the object slot 0 published"
    outstanding = {id(slot1), id(published[-1])}
    mover.stage({"c.weight": torch.ones(8, 8)})
    assert {id(tensor) for tensor in waited[1:]} == outstanding, "stage waits on every slot before packing"
    assert allocations == [2 * stride], "the ring is one registration of two strides"


@pytest.mark.L0
@pytest.mark.CPU
def test_target_buffer_view_is_persisted_not_passed_inline(monkeypatch):
    """`set_target_for_ref` stores WEAK references, so the tensor handed to it must be kept
    alive by the mover. Passing `self._recv[:need]` inline hands Ray a temporary that nothing
    references — Ray then silently allocates and registers a fresh receive buffer on every
    fetch (no error, 1.3x on GPU / ~9x on host memory). Holding the PARENT is not enough: the
    weak ref is to the view, so the view object itself must be cached.

    Driven through the real `fetch` against a fake `ray`, so the mistake is caught by its actual
    signature — the target dying — rather than by how the call site happens to be spelled.
    `_recv` is pre-seeded with CPU memory purely to keep this off the GPU; the device choice is
    not what is under test, the lifetime of the handed-out object is.
    """
    import gc
    import sys
    import types
    import weakref

    import torch

    from cosmos_framework.posttrain.comm.transfer.flat import flat_nbytes, flat_plan
    from cosmos_framework.posttrain.comm.transfer.mover import MoveHandle
    from cosmos_framework.posttrain.workers.nixl import NixlWeightMover

    obj = {"a.weight": torch.zeros(4, 8, dtype=torch.bfloat16), "a.norm": torch.zeros(8)}
    plan = flat_plan(obj)
    need = flat_nbytes(plan)
    landed = torch.zeros(need, dtype=torch.uint8)

    seen: list = []
    fake_ray = types.ModuleType("ray")
    fake_exp = types.ModuleType("ray.experimental")
    fake_ray.get = lambda ref: [landed]
    # Exactly what Ray does: keep a WEAK reference to the target and nothing more.
    fake_exp.set_target_for_ref = lambda ref, targets: seen.append(weakref.ref(targets[0]))
    fake_ray.experimental = fake_exp
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.experimental", fake_exp)

    mover = NixlWeightMover()
    mover._recv = torch.empty(need, dtype=torch.uint8)  # see docstring: keeps the test on CPU
    out = mover.fetch(MoveHandle(kind="nixl", payload=object(), meta={"plan": plan}))
    assert set(out) == set(obj)

    gc.collect()
    assert seen, "fetch must hand a target buffer to set_target_for_ref"
    assert seen[0]() is not None, (
        "the tensor passed to set_target_for_ref was collected the moment fetch returned. Ray "
        "keeps only a weak ref, so it will silently allocate and register a fresh receive buffer "
        "on every fetch — cache the VIEW on the mover instead of slicing inline."
    )
    assert seen[0]() is mover._target, "the persisted view must be the one Ray was given"


@pytest.mark.L0
@pytest.mark.CPU
def test_mover_implements_consumer_done():
    """`WeightSync.apply_bucket_state` drains the consumer via an OPTIONAL `consumer_done` hook
    (`getattr(self.mover, "consumer_done", None)`), so a mover without one silently skips the
    drain -- there is no error and no signal.

    NixlWeightMover needs it: `carve` returns views into `self._recv`, the sink's copies out of
    those views are async, and the next bucket's `ray.get` writes the same buffer via a
    one-sided transfer that is not ordered against this process's torch stream. Ray does not
    cover it -- `wait_fetch_complete` polls NIXL transfer state, and the only CUDA sync in
    ray.experimental.rdt is on the send path (cuda_ipc_transport, by contrast, orders with
    CUDA events)."""
    import cosmos_framework.posttrain.workers.nixl as N

    assert callable(getattr(N.NixlWeightMover, "consumer_done", None)), (
        "NixlWeightMover must implement consumer_done; apply_bucket_state skips the drain "
        "silently when the hook is absent"
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.55.0", (2, 55, 0)),
        ("2.55.1", (2, 55, 1)),
        ("2.56.1", (2, 56, 1)),
        ("2.55.1rc0", (2, 55, 1)),  # rc: filtering used to yield (2, 55) -> "below floor"
        ("2.55.0+cu12", (2, 55, 0)),  # local build: same
        ("2.55", (2, 55, 0)),  # short: 2.55 means 2.55.0
        ("3.0.0.dev0", (3, 0, 0)),
    ],
)
def test_version_parsing_never_shortens_the_tuple(version, expected):
    """Tuple comparison is length-sensitive -- `(2, 55) < (2, 55, 0)` -- so dropping a
    non-numeric component reports a NEWER ray as below MIN_RAY, with a self-contradictory
    message, and `_cross_device_transport` turns that into a bind-time refusal. Every parse must
    yield exactly three components."""
    from cosmos_framework.posttrain.workers.nixl import MIN_RAY, _release

    got = _release(version)
    assert got == expected, f"{version} parsed to {got}, expected {expected}"
    assert len(got) == 3
    if version.startswith(("2.56.1", "3.")):
        assert got >= MIN_RAY, f"{version} must satisfy MIN_RAY={MIN_RAY}, got {got}"
    elif version.startswith("2.55"):
        assert got < MIN_RAY


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_transport_hint_is_rejected_by_name():
    """`weight_sync_transport == "nixl"` folded every typo into "no transport requested", which
    then emitted the NCCL guidance telling the caller to pass `weight_sync_transport='nixl'` --
    advice they had just followed. The hint must be validated as a NAME."""
    from cosmos_framework.posttrain.control.placement.colocate import _check_transport_hint

    _check_transport_hint("nixl")  # registered (the import inside registers it)
    for bad in ("NIXL", "ucx", "nixl "):
        with pytest.raises(ValueError, match="unknown weight_sync_transport"):
            _check_transport_hint(bad)


@pytest.mark.L0
@pytest.mark.CPU
def test_cross_device_transport_takes_the_string_not_a_bool():
    """Signature guard: collapsing to a bool at the call site is what made movers.py's good
    diagnostic unreachable from bind."""
    import inspect

    from cosmos_framework.posttrain.control.placement.colocate import _cross_device_transport

    (param,) = inspect.signature(_cross_device_transport).parameters.values()
    assert "str" in str(param.annotation), f"expected a string hint, got {param.annotation}"
    hint, reason = _cross_device_transport(None)
    assert hint is None and "init_weight_plane" in reason


class _NotSupported(Exception):
    pass


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("fabric", "expected"),
    [
        (None, False),  # NVML: fabric info not supported (PCIe, older GPUs)
        ((3, bytes(16)), False),  # COMPLETED but no cluster: no multi-node domain
        ((1, bytes([7]) * 16), False),  # not COMPLETED
        ((3, bytes([7]) * 16), True),  # COMPLETED with a cluster UUID: MNNVL
    ],
)
def test_in_nvlink_fabric_follows_nvml_fabric_state(monkeypatch: pytest.MonkeyPatch, fabric, expected) -> None:
    import ctypes
    import sys
    import types

    import torch

    from cosmos_framework.posttrain.workers import nixl as N

    calls: list[str] = []

    class Info(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint), ("clusterUuid", ctypes.c_ubyte * 16), ("state", ctypes.c_uint)]

    def get_info(handle, ref):
        assert handle == "handle"
        info = ref._obj  # passed by reference, as the C API requires
        assert info.version == 2
        if fabric is None:
            raise _NotSupported()
        info.state = fabric[0]
        info.clusterUuid[:] = list(fabric[1])

    def get_handle(uuid):
        assert uuid == b"GPU-0000"  # the GPU- prefix is added once
        return "handle"

    fake = types.SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=get_handle,
        c_nvmlGpuFabricInfoV_t=Info,
        nvmlGpuFabricInfo_v2=2,
        nvmlDeviceGetGpuFabricInfoV=get_info,
        NVMLError_NotSupported=_NotSupported,
        NVML_GPU_FABRIC_STATE_COMPLETED=3,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: types.SimpleNamespace(uuid="0000"))

    assert N._in_nvlink_fabric(0) is expected
    assert calls == ["init", "shutdown"]


def _fake_cuda_runtime(monkeypatch: pytest.MonkeyPatch, *, fabric_attr: int, create_result: str) -> list[str]:
    """Stand in for cuda-python, cupy and the torch device calls `_fabric_buffer` makes, and record
    which driver allocators it calls. Any driver call not listed here raises AttributeError."""
    import sys
    import types

    import torch

    calls: list[str] = []
    ok, not_permitted = "CUDA_SUCCESS", "CUDA_ERROR_NOT_PERMITTED"

    def record(name, *ret):
        def call(*_args):
            calls.append(name)
            return ret

        return call

    def prop():
        return types.SimpleNamespace(location=types.SimpleNamespace(), allocFlags=types.SimpleNamespace())

    driver = types.SimpleNamespace(
        CUresult=types.SimpleNamespace(CUDA_SUCCESS=ok, CUDA_ERROR_NOT_PERMITTED=not_permitted),
        CUdevice_attribute=types.SimpleNamespace(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED="fabric"),
        CUmemAllocationProp=prop,
        CUmemAllocationType=types.SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED="pinned"),
        CUmemAllocationHandleType=types.SimpleNamespace(CU_MEM_HANDLE_TYPE_FABRIC="fabric"),
        CUmemLocationType=types.SimpleNamespace(CU_MEM_LOCATION_TYPE_DEVICE="device"),
        CUmemAllocationGranularity_flags=types.SimpleNamespace(CU_MEM_ALLOC_GRANULARITY_MINIMUM="min"),
        cuDeviceGetAttribute=record("cuDeviceGetAttribute", ok, fabric_attr),
        cuMemAlloc=record("cuMemAlloc", ok, 0x1000),
        cuMemGetAllocationGranularity=record("cuMemGetAllocationGranularity", ok, 1 << 21),
        cuMemCreate=record("cuMemCreate", not_permitted if create_result == "not_permitted" else ok, "handle"),
    )
    bindings = types.SimpleNamespace(driver=driver)
    monkeypatch.setitem(sys.modules, "cuda", types.SimpleNamespace(bindings=bindings))
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    cupy_cuda = types.SimpleNamespace(UnownedMemory=lambda *a, **k: "mem", MemoryPointer=lambda *a: "memptr")
    monkeypatch.setitem(
        sys.modules, "cupy", types.SimpleNamespace(cuda=cupy_cuda, uint8="uint8", ndarray=lambda *a, **k: "arr")
    )
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: None)
    monkeypatch.setattr(torch, "as_tensor", lambda arr, device: ("tensor", device))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return calls


@pytest.mark.L0
@pytest.mark.CPU
def test_fabric_buffer_outside_fabric_uses_plain_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """H200 HGX: the driver reports fabric-handle support, but NVML places the GPU in no NVLink
    domain. Plain memory, and no fabric allocation is attempted."""
    from cosmos_framework.posttrain.workers import nixl as N

    calls = _fake_cuda_runtime(monkeypatch, fabric_attr=1, create_result="not_permitted")
    monkeypatch.setattr(N, "_in_nvlink_fabric", lambda dev: False)

    tensor, keepalive = N._fabric_buffer(4096)

    assert tensor == ("tensor", "cuda:0")
    assert keepalive == (None, 0x1000, 4096)  # no VMM handle: `_release_fabric` takes the cuMemFree path
    assert "cuMemCreate" not in calls
    assert calls.count("cuMemAlloc") == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_fabric_buffer_refused_inside_fabric_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside an NVLink domain a refused fabric allocation (no IMEX channel) must fail loudly, not
    fall back to plain memory that would move weights over RDMA."""
    from cosmos_framework.posttrain.workers import nixl as N

    calls = _fake_cuda_runtime(monkeypatch, fabric_attr=1, create_result="not_permitted")
    monkeypatch.setattr(N, "_in_nvlink_fabric", lambda dev: True)

    with pytest.raises(RuntimeError, match="IMEX channel"):
        N._fabric_buffer(4096)

    assert "cuMemCreate" in calls
    assert "cuMemAlloc" not in calls
