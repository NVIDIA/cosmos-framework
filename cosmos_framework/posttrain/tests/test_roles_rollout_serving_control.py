# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lost control replies require native worker receipts, not a repeated sleep or scheduler status."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension
from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Worker(PosttrainWeightExtension):
    def __init__(self, *, fails: bool = False, draft_tensors: int = 0) -> None:
        self.fails: bool = fails
        self.calls: int = 0
        self.draft_tensors: int = draft_tensors
        self.reloads: int = 0
        # (method, timeout) of every collective RPC this worker answered.
        self.rpcs: list[tuple[str, float]] = []

    def posttrain_reload_draft(self) -> str:
        self.reloads += 1
        return json.dumps(self.draft_tensors)

    def sleep(self, level: int) -> None:
        self.calls += 1
        if self.fails:
            raise RuntimeError("native GPU release failed")


@contextmanager
def _engine(
    *,
    fails: bool = False,
    draft_tensors: tuple[int, int] = (0, 0),
    reloads_draft: bool = False,
    draft_unloaded: bool = False,
    update_timeout: float = 900.0,
) -> Iterator[tuple[EngineControl, list[_Worker]]]:
    native = [_Worker(fails=fails and rank == 1, draft_tensors=draft_tensors[rank]) for rank in range(2)]
    wakes: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path.startswith("/sleep"):
                try:
                    for worker in native:
                        worker.sleep(2)
                except RuntimeError:
                    pass
                self.close_connection = True
                return
            elif self.path.startswith("/wake_up"):
                wakes.append(self.path)
                result = None
            else:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                for worker in native:
                    worker.rpcs.append((request["method"], request["timeout"]))
                result = {"results": [getattr(worker, request["method"])(*request["args"]) for worker in native]}
            body = json.dumps(result).encode() if result is not None else b""
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Sleep uses only HTTP; the native weight-transfer client is loaded lazily.
    control = EngineControl(
        f"http://127.0.0.1:{server.server_port}",
        tensor_parallel_size=len(native),
        update_timeout=update_timeout,
        reloads_draft=reloads_draft,
        draft_unloaded=draft_unloaded,
    )
    try:
        yield control, native
    finally:
        control.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_native_sleep_completes_once_even_when_its_http_reply_is_lost() -> None:
    with _engine() as (control, workers):
        control.sleep(2)
        assert [worker.calls for worker in workers] == [1, 1]


def test_one_worker_without_a_release_receipt_cannot_recover_a_lost_reply() -> None:
    with _engine(fails=True) as (control, workers):
        with pytest.raises(RuntimeError, match="did not confirm GPU release"):
            control.sleep(2)
        assert [worker.calls for worker in workers] == [1, 1]


def test_level2_weights_wake_reloads_the_draft_on_every_worker_before_a_weight_stream() -> None:
    """The weight sync never writes the draft, so a level-2 wake restores it from its checkpoint first."""
    with _engine(draft_tensors=(12, 12), reloads_draft=True) as (control, workers):
        control.sleep(2)
        control.wake_up(("kv_cache",))
        assert [worker.reloads for worker in workers] == [0, 0]
        with pytest.raises(RuntimeError, match="reload its draft before a weight stream"):
            control.start(False, "fence", None)
        control.wake_up(("weights",))
        assert [worker.reloads for worker in workers] == [1, 1]
        control.wake_up(None)  # already restored: no second reload
        assert [worker.reloads for worker in workers] == [1, 1]


def test_a_dummy_built_engine_reads_its_draft_before_its_first_weight_stream() -> None:
    """``load_format=dummy`` builds the draft without its checkpoint; nothing but this read ever loads it."""

    class Reached(Exception):
        pass

    def stream(control: EngineControl) -> list[str]:
        """Start a weight stream up to its first call after any draft read; the methods called on the workers."""
        methods: list[str] = []
        native_rpc = control.rpc

        def rpc(method: str, timeout: float | None = None, *, args: tuple = ()) -> list[Any]:
            methods.append(method)
            if method != "posttrain_reload_draft":
                raise Reached
            return native_rpc(method, timeout, args=args)

        control.rpc = rpc  # type: ignore[method-assign]
        with pytest.raises(Reached):
            control.start(False, "fence", None)
        control.rpc = native_rpc  # type: ignore[method-assign]
        return methods

    # An engine that never slept: the first stream reads the draft, a later one does not.
    with _engine(draft_tensors=(12, 12), reloads_draft=True, draft_unloaded=True) as (control, workers):
        assert stream(control) == ["posttrain_reload_draft", "posttrain_capture_loads"]
        assert stream(control) == ["posttrain_capture_loads"]
        assert [worker.reloads for worker in workers] == [1, 1]
    # An engine that slept first: the weights wake reads it, once.
    with _engine(draft_tensors=(12, 12), reloads_draft=True, draft_unloaded=True) as (control, workers):
        control.sleep(2)
        control.wake_up(("weights",))
        assert stream(control) == ["posttrain_capture_loads"]
        assert [worker.reloads for worker in workers] == [1, 1]
    # An engine built from its checkpoints reads nothing.
    with _engine(draft_tensors=(12, 12), reloads_draft=True) as (control, workers):
        assert stream(control) == ["posttrain_capture_loads"]
        assert [worker.reloads for worker in workers] == [0, 0]


def test_level1_wake_keeps_the_host_copy_of_the_draft() -> None:
    with _engine(draft_tensors=(12, 12), reloads_draft=True) as (control, workers):
        control.sleep(1)
        control.wake_up(None)
        assert [worker.reloads for worker in workers] == [0, 0]


def test_draft_reload_that_differs_across_tensor_parallel_workers_fails_and_stays_pending() -> None:
    with _engine(draft_tensors=(12, 0), reloads_draft=True) as (control, workers):
        control.sleep(2)
        with pytest.raises(RuntimeError, match="different speculative draft tensor counts"):
            control.wake_up(None)
        with pytest.raises(RuntimeError, match="reload its draft before a weight stream"):
            control.start(False, "fence", None)


def test_level2_wake_of_an_engine_without_a_draft_sends_no_reload() -> None:
    """Only engines with a draft (``ServingConfig.speculative_draft``) arm the reload."""
    with _engine() as (control, workers):
        control.sleep(2)
        control.wake_up(("weights",))
        control.wake_up(None)
        assert [worker.reloads for worker in workers] == [0, 0]
        assert "posttrain_reload_draft" not in {method for method, _ in workers[0].rpcs}


def test_draft_reload_takes_the_update_timeout_that_bounds_the_publication_calls() -> None:
    """``ProxyWeightClient`` sizes its client timeouts from update/control timeouts; the reload is a weight load."""
    with _engine(draft_tensors=(12, 12), reloads_draft=True, update_timeout=37.0) as (control, workers):
        control.sleep(2)
        control.wake_up(("weights",))
        assert ("posttrain_reload_draft", 37.0) in workers[0].rpcs


def test_worker_reloads_only_a_separate_unquantized_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each TP worker reports its reloaded tensor count, 0 without a draft, and refuses an unrestorable draft."""
    from cosmos_framework.posttrain.roles.rollout import vllm_weights

    worker = _Worker()
    worker.vllm_config = SimpleNamespace(speculative_config=None)
    assert json.loads(PosttrainWeightExtension.posttrain_reload_draft(worker)) == 0
    draft = SimpleNamespace(model="/draft", quantization=None, use_mla=False)
    target = SimpleNamespace(model="/target", model_weights="")
    worker.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark", draft_model_config=draft, target_model_config=target)
    )
    monkeypatch.setattr(vllm_weights, "_vllm_reload_draft_weights", lambda _worker: 7)
    assert json.loads(PosttrainWeightExtension.posttrain_reload_draft(worker)) == 7
    monkeypatch.setattr(vllm_weights, "_vllm_reload_draft_weights", lambda _worker: 0)
    with pytest.raises(RuntimeError, match="no live draft module"):
        PosttrainWeightExtension.posttrain_reload_draft(worker)
    draft.model = "/target"
    with pytest.raises(ValueError, match="uses draft weights from the target"):
        PosttrainWeightExtension.posttrain_reload_draft(worker)
