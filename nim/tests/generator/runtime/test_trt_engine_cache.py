# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""TensorRT engine cache, build locking, recovery and sleep/wake, with a fake ``tensorrt``.

The CUDA calls the engine wrapper makes are replaced, so only torch itself is required.
"""

import contextlib
import multiprocessing
import os
import sys
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytriton")
from cosmos3_serving.generator.runtime.guardrails import trt

GOOD = b"PLAN-ok"


class FakeContext:
    def __init__(self):
        self.shape_ok = True

    def set_input_shape(self, name, shape):
        return self.shape_ok and shape[0] <= 4


class FakeEngine:
    num_io_tensors = 2

    def get_tensor_name(self, i):
        return ["x", "y"][i]

    def get_tensor_mode(self, name):
        return "in" if name == "x" else "out"

    def get_tensor_dtype(self, name):
        return "f32"

    def create_execution_context(self, strategy):
        return FakeContext()


class FakeRuntime:
    def __init__(self, logger):
        pass

    def deserialize_cuda_engine(self, plan):
        return FakeEngine() if plan == GOOD else None


class FakeStream:
    def __init__(self, device=None):
        self.syncs = 0
        self.on_sync = None

    def synchronize(self):
        self.syncs += 1
        if self.on_sync:
            self.on_sync()

    cuda_stream = 0

    def wait_stream(self, other):
        pass


def _fake_tensorrt():
    trt = types.ModuleType("tensorrt")
    trt.__version__ = "0.0.fake"
    trt.Logger = type("Logger", (), {"WARNING": 0, "__init__": lambda self, level: None})
    trt.Runtime = FakeRuntime
    trt.ExecutionContextAllocationStrategy = types.SimpleNamespace(USER_MANAGED=1)
    trt.TensorIOMode = types.SimpleNamespace(INPUT="in", OUTPUT="out")
    for name in ("float16", "float32", "uint8", "int8", "int32", "int64", "bool"):
        setattr(trt, name, "f32" if name == "float32" else name)
    return trt


@pytest.fixture
def trt_mod(monkeypatch):
    """The engine wrapper module with a fake tensorrt, CPU stand-ins for CUDA and a counting build."""
    module = trt
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_tensorrt())

    props = types.SimpleNamespace(name="Fake GPU", major=9, minor=0, multi_processor_count=1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())

    monkeypatch.setattr(module, "builds", [], raising=False)
    monkeypatch.setattr(module, "build_seconds", 0.0, raising=False)
    monkeypatch.setattr(module, "next_plan", GOOD, raising=False)

    def build(self):
        module.builds.append(os.getpid())
        time.sleep(module.build_seconds)
        return module.next_plan

    monkeypatch.setattr(module.TrtModel, "_build", build)
    return module


class Engine:
    """Component factory bound to one cache directory and checkpoint."""

    PROFILE = ((1, 8), (2, 8), (4, 8))

    def __init__(self, trt_mod, tmp_path):
        self.mod = trt_mod
        self.cache = tmp_path / "cache"
        self.onnx = tmp_path / "model.onnx"
        self.onnx.write_bytes(b"weights")

    def make(self):
        return self.mod.TrtModel(self.onnx, self.cache, device="cpu", profile=self.PROFILE)

    def plan(self):
        return self.mod.plan_path(
            self.cache,
            self.mod.engine_fingerprint(
                "TrtModel", self.onnx, self.PROFILE, torch.device("cpu"), "0.0.fake"
            ),
        )


@pytest.fixture
def engine(trt_mod, tmp_path):
    return Engine(trt_mod, tmp_path)


def test_first_start_builds_and_caches_then_reuses(engine):
    comp = engine.make()
    assert engine.plan().read_bytes() == GOOD
    assert len(engine.mod.builds) == 1
    engine.make()
    assert len(engine.mod.builds) == 1
    assert comp.max_batch == 4


def test_plan_is_synced_to_disk_before_it_is_renamed(engine, monkeypatch):
    synced = []
    real_fsync = os.fsync

    def fsync(fd):
        synced.append(os.fstat(fd).st_size)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    engine.make()
    assert synced[0] == len(GOOD)


def test_concurrent_threads_build_once_and_the_second_loads_the_plan(engine):
    engine.mod.build_seconds = 0.3
    comps, errors = [], []

    def start():
        try:
            comps.append(engine.make())
        except Exception as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert len(comps) == 2 and all(c._ctx is not None for c in comps)
    assert len(engine.mod.builds) == 1


def test_concurrent_processes_build_once(engine):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork so the child keeps the fake tensorrt")
    engine.mod.build_seconds = 0.3
    ctx = multiprocessing.get_context("fork")
    counter = ctx.Value("i", 0)
    marker = engine.cache.parent / "builds"

    def child(ok):
        # Builds are recorded on disk: the module list is per process.
        real_build = engine.mod.TrtModel._build

        def counted(self):
            with open(marker, "a") as fh:
                fh.write("x")
            return real_build(self)

        engine.mod.TrtModel._build = counted
        try:
            engine.make()
            with ok.get_lock():
                ok.value += 1
        finally:
            os._exit(0)

    procs = [ctx.Process(target=child, args=(counter,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    assert counter.value == 2
    assert marker.read_text() == "x"


@pytest.mark.parametrize("bad", [b"", b"PLAN-trunc"])
def test_unreadable_cached_plan_is_rebuilt_once(engine, bad):
    engine.cache.mkdir()
    engine.plan().write_bytes(bad)
    comp = engine.make()
    assert comp._ctx is not None
    assert len(engine.mod.builds) == 1
    assert engine.plan().read_bytes() == GOOD


def test_failed_rebuild_stops_with_a_clear_error(engine):
    engine.cache.mkdir()
    engine.plan().write_bytes(b"corrupt")
    engine.mod.next_plan = b"still-corrupt"
    with pytest.raises(RuntimeError, match="Cannot deserialize TensorRT plan"):
        engine.make()
    assert len(engine.mod.builds) == 1


def test_fresh_build_that_does_not_load_is_not_rebuilt_again(engine):
    engine.mod.next_plan = b"bad"
    with pytest.raises(RuntimeError, match="Cannot deserialize"):
        engine.make()
    assert len(engine.mod.builds) == 1


def test_rejected_plan_replaced_by_another_process_is_reused(engine):
    comp = engine.make()
    engine.plan().write_bytes(GOOD + b"-newer")  # what another process rebuilt meanwhile
    plan, built = comp._read_or_build_plan(reject=b"old-bad-plan")
    assert (plan, built) == (GOOD + b"-newer", False)
    assert len(engine.mod.builds) == 1


def test_input_outside_the_profile_is_rejected(engine):
    comp = engine.make()
    comp._input = "x"
    with pytest.raises(ValueError, match="outside profile"):
        comp.infer(torch.zeros(5, 8))


def test_sleep_synchronises_then_drops_the_engine_and_wake_up_reloads_the_plan(engine):
    comp = engine.make()
    stream = comp._stream
    seen = []
    stream.on_sync = lambda: seen.append(comp._ctx is not None)

    comp.sleep()

    assert seen == [True]  # synchronised while the engine was still held
    assert comp._ctx is None and comp._engine is None and comp._runtime is None
    with pytest.raises(RuntimeError, match="asleep"):
        comp.infer(torch.zeros(1, 8))

    comp.wake_up()
    assert comp._ctx is not None and comp._stream is stream
    assert len(engine.mod.builds) == 1


def test_wake_up_never_builds_when_the_plan_is_gone(engine):
    comp = engine.make()
    comp.sleep()
    engine.plan().unlink()
    with pytest.raises(RuntimeError, match="never rebuilt while waking up"):
        comp.wake_up()
    assert comp._ctx is None
    assert len(engine.mod.builds) == 1


def test_wake_up_never_rebuilds_a_corrupt_plan(engine):
    comp = engine.make()
    comp.sleep()
    engine.plan().write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="Cannot deserialize"):
        comp.wake_up()
    assert len(engine.mod.builds) == 1


@pytest.fixture
def read_only_cache(engine):
    """The cache directory made read-only, as on a read-only mount."""
    engine.cache.mkdir()

    def seal():
        engine.cache.chmod(0o555)

    yield seal
    engine.cache.chmod(0o755)


def test_read_only_cache_with_a_prebuilt_plan_loads_without_locking(engine, read_only_cache):
    engine.plan().write_bytes(GOOD)
    read_only_cache()
    comp = engine.make()
    comp.sleep()
    comp.wake_up()
    assert comp._ctx is not None
    assert engine.mod.builds == []
    assert not engine.plan().with_suffix(".lock").exists()


needs_non_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions"
)


@needs_non_root
def test_read_only_cache_without_a_plan_asks_for_a_writable_volume(engine, read_only_cache):
    read_only_cache()
    with pytest.raises(RuntimeError, match="requires a writable"):
        engine.make()
    assert engine.mod.builds == []


@needs_non_root
def test_read_only_cache_with_a_corrupt_plan_asks_for_a_writable_volume(engine, read_only_cache):
    engine.plan().write_bytes(b"corrupt")
    read_only_cache()
    with pytest.raises(RuntimeError, match="is not writable"):
        engine.make()
    assert engine.mod.builds == []
    assert engine.plan().read_bytes() == b"corrupt"


@needs_non_root
def test_unwritable_cache_with_a_leftover_lock_file_fails_before_building(engine, read_only_cache):
    engine.plan().with_suffix(".lock").touch()
    read_only_cache()
    with pytest.raises(RuntimeError, match="is not writable"):
        engine.make()
    assert engine.mod.builds == []
