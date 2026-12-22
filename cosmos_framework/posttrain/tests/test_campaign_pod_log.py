# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``campaign/pod_log.py``: a worker's pod log is appended to the store and read back by the fleet."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from cosmos_framework.posttrain.campaign import pod_log
from cosmos_framework.posttrain.tests.helpers.campaign_store_fake import FakeCampaignStore

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_KEY = "_work/logs/demo-w000-a00/host-1700000000"


class FlakyStore(FakeCampaignStore):
    def __init__(self) -> None:
        super().__init__()
        self.down = False

    def put(self, key: str, body: bytes) -> None:
        if self.down:
            raise ConnectionError("503 Slow Down")
        super().put(key, body)


def _joined(store: FakeCampaignStore, prefix: str = _KEY) -> bytes:
    return b"".join(store.read(key) or b"" for key in store.keys(prefix))


def test_each_ship_appends_only_new_bytes_as_contiguous_segments(tmp_path):
    path, store = tmp_path / "pod.log", FakeCampaignStore()
    shipper = pod_log.LogShipper(store, str(path), _KEY, log=pytest.fail)
    assert shipper.ship() and store.keys() == [], "no log yet is not a failure"
    path.write_bytes(b"[boot] fetching\n")
    shipper.ship()
    shipper.ship()
    with path.open("ab") as f:
        f.write("[collect] plan mismatch — ok\n".encode())
    shipper.ship()
    assert store.keys() == [f"{_KEY}/000000-000000000000.log", f"{_KEY}/000001-000000000016.log"]
    assert _joined(store) == path.read_bytes()


def test_a_failed_upload_is_retried_from_the_same_offset_and_reported_once(tmp_path):
    path, store, said = tmp_path / "pod.log", FlakyStore(), []
    shipper = pod_log.LogShipper(store, str(path), _KEY, log=said.append)
    path.write_bytes(b"one\n")
    store.down = True
    assert not shipper.ship() and not shipper.ship()
    with path.open("ab") as f:
        f.write(b"two\n")
    store.down = False
    assert shipper.ship()
    assert store.keys() == [f"{_KEY}/000000-000000000000.log"] and _joined(store) == b"one\ntwo\n"
    assert len(said) == 1 and "503" in said[0]


def test_the_fleet_reads_the_tail_of_the_jobs_latest_boot(tmp_path):
    store = FakeCampaignStore()
    store.put("_work/logs/demo-w000-a00/host-a-100/000000-000000000000.log", b"old boot 403 Forbidden\n")
    store.put("_work/logs/demo-w000-a00/host-b-200/000000-000000000000.log", b"x" * 10)
    store.put("_work/logs/demo-w000-a00/host-b-200/000001-000000000010.log", b"NoSuchKey\n")
    store.put("_work/logs/demo-w000-a01/host-c-300/000000-000000000000.log", b"another job\n")
    assert pod_log.read_log(store, "demo-w000-a00") == "x" * 10 + "NoSuchKey\n"
    assert pod_log.read_log(store, "demo-w000-a00", tail=4) == "Key\n"
    assert pod_log.read_log(store, "demo-w001-a00") is None


def _child(tmp_path, body: str) -> list[str]:
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(body))
    return [sys.executable, str(script)]


def test_run_ships_the_last_lines_and_returns_the_workers_exit_code(tmp_path):
    path, store = tmp_path / "pod.log", FakeCampaignStore()
    command = _child(
        tmp_path,
        f"""
        import time
        with open({str(path)!r}, "a") as f:
            for i in range(3):
                f.write(f"line {{i}}\\n"); f.flush(); time.sleep(0.05)
            f.write("[collect] plan mismatch\\n")
        raise SystemExit(7)
        """,
    )
    shipper = pod_log.LogShipper(store, str(path), _KEY)
    assert pod_log.run(command, shipper, interval_s=0.02, settle_s=0.0) == 7
    assert _joined(store) == path.read_bytes() and _joined(store).endswith(b"plan mismatch\n")


def test_a_stop_signal_reaches_the_worker_and_its_last_words_are_shipped(tmp_path):
    path, ready, store = tmp_path / "pod.log", tmp_path / "ready", FakeCampaignStore()
    command = _child(
        tmp_path,
        f"""
        import pathlib, signal, time
        def stop(*_):
            with open({str(path)!r}, "a") as f:
                f.write("stopping on SIGTERM\\n")
            raise SystemExit(143)
        signal.signal(signal.SIGTERM, stop)
        pathlib.Path({str(ready)!r}).touch()
        time.sleep(30)
        """,
    )
    shipper = pod_log.LogShipper(store, str(path), _KEY)
    sent = []

    def ship() -> bool:
        if ready.exists() and not sent:
            sent.append(signal.SIGTERM)
            signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM)
        return pod_log.LogShipper.ship(shipper)

    shipper.ship = ship
    before = signal.getsignal(signal.SIGTERM)
    assert pod_log.run(command, shipper, interval_s=0.05, settle_s=0.0) == 143
    assert _joined(store) == b"stopping on SIGTERM\n"
    assert signal.getsignal(signal.SIGTERM) is before, "the wrapper restores the handlers it replaced"


class HangingStore(FakeCampaignStore):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def put(self, key: str, body: bytes) -> None:
        self.release.wait()


@pytest.mark.parametrize("in_flight", [False, True], ids=["final", "periodic"])
def test_an_upload_that_hangs_does_not_hold_the_exit_past_its_budget(tmp_path, in_flight):
    path, store = tmp_path / "pod.log", HangingStore()
    path.write_bytes(b"[boot] checked out\n")
    command = _child(tmp_path, "import time; time.sleep(0.3)" if in_flight else "pass")
    shipper = pod_log.LogShipper(store, str(path), _KEY)
    started = time.monotonic()
    try:
        assert pod_log.run(command, shipper, interval_s=0.05, settle_s=0.0, final_s=0.2) == 0
        assert time.monotonic() - started < 2.0
    finally:
        store.release.set()


def test_a_killed_worker_exits_with_the_shells_code_for_its_signal(tmp_path):
    command = _child(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    shipper = pod_log.LogShipper(FakeCampaignStore(), str(tmp_path / "pod.log"), _KEY)
    assert pod_log.run(command, shipper, interval_s=0.05, settle_s=0.0) == 128 + signal.SIGKILL


def test_main_ships_under_the_jobs_boot_prefix(tmp_path, monkeypatch):
    from cosmos_framework.posttrain.roles.env import campaign_store

    store, built = FakeCampaignStore(), []
    monkeypatch.setattr(campaign_store, "build_campaign_store", lambda **kw: built.append(kw) or store)
    path = tmp_path / "pod.log"
    path.write_bytes(b"[boot] checked out\n")
    code = pod_log.main(
        ["--log", str(path), "--store", "s3://bucket/c", "--job", "demo-w000-a00", "--", sys.executable, "-c", "pass"]
    )
    assert code == 0 and built == [{"uri": "s3://bucket/c", "credentials": None}]
    assert pod_log.read_log(store, "demo-w000-a00") == "[boot] checked out\n"
    with pytest.raises(SystemExit):
        pod_log.main(["--log", str(path), "--store", "s3://bucket/c", "--job", "demo-w000-a00"])


def test_the_pods_tee_and_the_wrapper_ship_the_whole_log_including_the_boot_lines(tmp_path):
    log, out = tmp_path / "pod.log", tmp_path / "shipped"
    driver = textwrap.dedent(
        f"""
        import sys
        from cosmos_framework.posttrain.campaign import pod_log
        from cosmos_framework.posttrain.roles.env import campaign_store
        from cosmos_framework.posttrain.tests.helpers.campaign_store_fake import FakeCampaignStore
        store = FakeCampaignStore()
        campaign_store.build_campaign_store = lambda **kw: store
        code = pod_log.main(sys.argv[1:])
        open({str(out)!r}, "w").write(pod_log.read_log(store, "demo-w000-a00") or "")
        sys.exit(code)
        """
    )
    worker = "import sys; print('worker out'); print('Traceback: plan mismatch', file=sys.stderr); sys.exit(3)"
    script = f"""
        set -euo pipefail
        POD_LOG={log}
        exec > >(tee -a "$POD_LOG") 2>&1
        echo "[boot] checked out"
        exec {sys.executable} -c {shlex.quote(driver)} --log "$POD_LOG" --store s3://bucket/c --job demo-w000-a00 \\
          --interval-s 0.05 -- {sys.executable} -c {shlex.quote(worker)}
    """
    done = subprocess.run(["bash", "-c", textwrap.dedent(script)], env={**os.environ, "PYTHONPATH": os.getcwd()})
    assert done.returncode == 3
    shipped = out.read_text().splitlines()
    assert shipped[0] == "[boot] checked out" and shipped[1].startswith("[pod-log] shipping")
    assert sorted(shipped[2:]) == ["Traceback: plan mismatch", "worker out"], "the worker's last lines, via tee"
    assert out.read_text() == log.read_text()


def test_a_store_the_wrapper_cannot_reach_does_not_keep_the_worker_from_running(tmp_path, monkeypatch):
    from cosmos_framework.posttrain.roles.env import campaign_store

    def unreachable(**kw):
        raise FileNotFoundError("credentials/<credential>.secret")

    def execvp(path, argv):
        raise SystemExit(argv)

    monkeypatch.setattr(campaign_store, "build_campaign_store", unreachable)
    monkeypatch.setattr(pod_log.os, "execvp", execvp)
    with pytest.raises(SystemExit) as replaced:
        pod_log.main(
            ["--log", str(tmp_path / "pod.log"), "--store", "s3://bucket/c", "--job", "j", "--", "worker", "--x"]
        )
    assert replaced.value.code == ["worker", "--x"]
