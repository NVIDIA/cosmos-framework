# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Building blocks for runtime models: Triton serving and GPU offloading."""

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress

import torch
from pytriton.client import FuturesModelClient

logger = logging.getLogger(__name__)

# Serializes work that must not interleave on one GPU, such as session creation
# and lazy cuBLAS workspace allocation.
DEVICE_LOCKS = {torch.device("cuda", index): threading.Lock() for index in range(torch.cuda.device_count())}


class TritonModel:
    """A model bound to the runtime's Triton server under its class name and called through it."""

    _triton_url: str | None = None
    _clients = threading.local()

    @classmethod
    def bind_instances(cls, triton, instances, **kwargs):
        """Serve ``instances`` (e.g. one per GPU) as this class's Triton model."""
        cls._triton_url = getattr(triton, "_url", cls._triton_url)
        return triton.bind(model_name=cls.__name__, infer_func=instances, strict=True, **kwargs)

    @classmethod
    def infer_sample(cls, *, timeout_s: float = 60, **inputs):
        """Run one request through Triton; clients are cached per calling thread."""
        if cls._triton_url is None:
            raise ValueError(f"Bind the {cls.__name__} model to Triton before querying it.")
        clients = getattr(cls._clients, "by_key", None)
        if clients is None:
            clients = cls._clients.by_key = {}
        key = (cls._triton_url, cls.__name__, float(timeout_s))
        if key not in clients:
            clients[key] = FuturesModelClient(cls._triton_url, cls.__name__, inference_timeout_s=timeout_s)
        return clients[key].infer_sample(**inputs).result()


class OffloadingError(Exception):
    """An offloading transition was requested in the wrong state."""


class Offloadable:
    """A model that can release its GPU memory ("sleep") and reload it ("wake up").

    Subclasses implement ``_sleep`` and ``_wake_up``. Transitions run either
    synchronously or in the background via ``start_*``/``await_*``; a single
    worker thread runs background transitions in order.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._state_lock = threading.RLock()
        self._is_asleep = False
        self._sleep_future: Future | None = None
        self._wake_up_future: Future | None = None

    def _sleep(self) -> None:
        raise NotImplementedError

    def _wake_up(self) -> None:
        raise NotImplementedError

    def sleep(self) -> None:
        with self._state_lock:
            try:
                self._require_state(asleep=False)
                self._sleep()
                self._is_asleep = True
            finally:
                if _succeeded(self._sleep_future):
                    self._sleep_future = None

    def wake_up(self) -> None:
        with self._state_lock:
            try:
                self._require_state(asleep=True)
                self._wake_up()
                self._is_asleep = False
            finally:
                if _succeeded(self._wake_up_future):
                    self._wake_up_future = None

    def start_sleep(self) -> Future:
        with self._state_lock:
            self._require_no_transition()
            self._require_state(asleep=False)
            self._sleep_future = self._executor.submit(self.sleep)
            return self._sleep_future

    def start_wake_up(self) -> Future:
        with self._state_lock:
            self._require_no_transition()
            self._require_state(asleep=True)
            self._wake_up_future = self._executor.submit(self.wake_up)
            return self._wake_up_future

    def await_sleep(self) -> None:
        with self._state_lock:
            future = self._sleep_future
            if future is None:
                if self._is_asleep:
                    return
                raise OffloadingError("Cannot await sleep before starting it.")
        try:
            future.result()
        finally:
            with self._state_lock:
                self._sleep_future = None

    def await_wake_up(self) -> None:
        with self._state_lock:
            future = self._wake_up_future
            if future is None:
                if not self._is_asleep:
                    return
                raise OffloadingError("Cannot await wake up before starting it.")
            self._wake_up_future = None
        future.result()

    def ensure_awake(self) -> None:
        """Finish a pending wake-up, or wake up now if asleep."""
        with suppress(OffloadingError):
            self.await_wake_up()
        with suppress(OffloadingError):
            self.wake_up()

    def _require_state(self, *, asleep: bool) -> None:
        if self._is_asleep != asleep:
            state = "asleep" if self._is_asleep else "awake"
            raise OffloadingError(f"Operation not permitted: the component is already {state}.")

    def _require_no_transition(self) -> None:
        if self._sleep_future is not None:
            raise OffloadingError("A sleep operation is already in progress.")
        if self._wake_up_future is not None:
            raise OffloadingError("A wake up operation is already in progress.")


def _succeeded(future: Future | None) -> bool:
    return future is not None and future.done() and future.exception() is None
