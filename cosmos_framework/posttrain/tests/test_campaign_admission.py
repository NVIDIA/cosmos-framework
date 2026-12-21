# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The admission ledger charges every job not known to have ended, and survives a restart."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.campaign.admission import Ledger, LedgerBusy
from cosmos_framework.posttrain.campaign.platform import Job, Phase

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

HOLDS = {"shared_failure_jobs": 2, "max_create_errors": 3}


@pytest.fixture
def ledger(tmp_path):
    led = Ledger.open(str(tmp_path / "ledger.json"), prefix="demo")
    yield led
    led.close()


def test_an_attempt_is_spent_at_reservation_and_survives_a_restart(tmp_path):
    path = str(tmp_path / "ledger.json")
    led = Ledger.open(path, prefix="demo")
    assert [led.reserve(0, now=0.0), led.reserve(1, now=0.0)] == ["demo-w000-a00", "demo-w001-a00"]
    led.close()

    again = Ledger.open(path, prefix="demo")
    assert again.charged() == 2 and again.free_slots(max_jobs=3, max_attempts=2) == [2]
    again.observe([Job("demo-w000-a00", Phase.ENDED)], now=10.0, never_created_s=600)
    assert again.reserve(0, now=10.0) == "demo-w000-a01", "a name is never reused"
    assert again.free_slots(max_jobs=3, max_attempts=2) == [2]


def test_a_second_fleet_on_one_ledger_is_refused(tmp_path):
    path = str(tmp_path / "ledger.json")
    led = Ledger.open(path, prefix="demo")
    with pytest.raises(LedgerBusy):
        Ledger.open(path, prefix="demo")
    led.save()
    led.close()
    with pytest.raises(ValueError, match="ledger of fleet 'demo'"):
        Ledger.open(path, prefix="other")


@pytest.mark.parametrize("phase", [Phase.QUEUED, Phase.RUNNING, Phase.UNKNOWN], ids=lambda p: p.value)
def test_every_job_not_known_to_have_ended_is_charged(ledger, phase):
    ledger.reserve(0, now=0.0)
    ledger.reserve(1, now=0.0)
    ledger.observe([Job("demo-w000-a00", phase)], now=1.0, never_created_s=600)
    assert ledger.charged() == 2, "a listed job and an unconfirmed create are both charged"


def test_an_unknown_state_holds_admission_until_it_is_known(ledger):
    ledger.reserve(0, now=0.0)
    ledger.observe([Job("demo-w000-a00", Phase.UNKNOWN)], now=1.0, never_created_s=600)
    assert ledger.holds(**HOLDS) == ["demo-w000-a00 is in an unknown state"]
    ledger.observe([Job("demo-w000-a00", Phase.RUNNING)], now=2.0, never_created_s=600)
    assert ledger.holds(**HOLDS) == []


def test_a_failed_create_is_released_only_after_two_late_absences(ledger):
    name = ledger.reserve(0, now=0.0)
    ledger.create_failed(name, "HTTP 500")
    ledger.observe([], now=599.0, never_created_s=600)
    ledger.observe([], now=600.0, never_created_s=600)
    assert ledger.charged() == 1, "an absence before never_created_s does not count"
    ledger.observe([], now=700.0, never_created_s=600)
    assert ledger.charged() == 0 and ledger.reservations()[name].phase == "never_created"
    assert ledger.free_slots(max_jobs=1, max_attempts=1) == [], "the attempt stays spent"


def test_a_released_create_that_is_listed_late_is_charged_again(ledger):
    name = ledger.reserve(0, now=0.0)
    ledger.create_failed(name, "timeout")
    ledger.observe([], now=600.0, never_created_s=600)
    ledger.observe([], now=700.0, never_created_s=600)
    retry = ledger.reserve(0, now=700.0)
    ledger.observe([Job(name, Phase.RUNNING), Job(retry, Phase.QUEUED)], now=800.0, never_created_s=600)
    assert ledger.charged() == 2
    assert ledger.free_slots(max_jobs=2, max_attempts=3) == [1], "slot 0 is busy and no attempt is reused"


def test_a_create_that_errored_but_happened_is_charged(ledger):
    name = ledger.reserve(0, now=0.0)
    ledger.create_failed(name, "timeout")
    ledger.observe([], now=700.0, never_created_s=600)
    ledger.observe([Job(name, Phase.QUEUED)], now=800.0, never_created_s=600)
    ledger.observe([], now=900.0, never_created_s=600)
    assert ledger.reservations()[name].phase == "ended", "listed once, then gone: it ended"


def test_a_shared_failure_holds_only_once_it_ends_two_jobs(ledger):
    for slot in range(3):
        ledger.reserve(slot, now=0.0)
    ledger.record("demo-w000-a00", "shared", "403")
    ledger.record("demo-w000-a00", "shared", "403")
    assert ledger.holds(**HOLDS) == []
    ledger.record("demo-w001-a00", "shared", "403")
    assert ledger.holds(**HOLDS) == ["403 ended 2 jobs (demo-w000-a00, demo-w001-a00)"]
    ledger.clear("403")
    assert ledger.holds(**HOLDS) == []
    with pytest.raises(KeyError):
        ledger.clear("NoSuchKey")


def test_an_integrity_failure_latches_until_cleared(ledger):
    ledger.reserve(0, now=0.0)
    ledger.record("demo-w000-a00", "integrity", "plan mismatch")
    assert ledger.latch == "demo-w000-a00: plan mismatch"
    assert ledger.holds(**HOLDS) == ["integrity failure: demo-w000-a00: plan mismatch"]
    ledger.clear("integrity")
    assert ledger.latch is None


def test_a_run_of_failed_creates_holds_and_a_success_resets_it(ledger):
    for slot in range(3):
        ledger.create_failed(ledger.reserve(slot, now=0.0), "HTTP 429")
    assert ledger.holds(**HOLDS) == ["3 creates failed in a row"]
    ledger.created(ledger.reserve(3, now=0.0))
    assert ledger.holds(**HOLDS) == []


def test_a_restarted_ledger_adopts_listed_jobs_it_has_no_record_of(ledger):
    ledger.observe(
        [Job("demo-w004-a02", Phase.RUNNING), Job("demo-other", Phase.RUNNING), Job("demox-w000-a00", Phase.RUNNING)],
        now=0.0,
        never_created_s=600,
    )
    assert list(ledger.reservations()) == ["demo-w004-a02"]
    assert ledger.reserve(4, now=1.0) == "demo-w004-a03"


def test_a_reservation_a_crashed_fleet_never_sent_is_released_after_two_late_absences(tmp_path):
    path = str(tmp_path / "ledger.json")
    led = Ledger.open(path, prefix="demo")
    name = led.reserve(0, now=0.0)  # saved; the fleet died before create_job or create_failed
    led.close()
    again = Ledger.open(path, prefix="demo")
    again.observe([], now=600.0, never_created_s=600)
    again.observe([], now=700.0, never_created_s=600)
    assert again.charged() == 0 and again.reservations()[name].phase == "never_created"
    assert again.reserve(0, now=800.0) == "demo-w000-a01", "its name is not reused"
    again.close()


def test_slot_and_attempt_numbers_beyond_the_name_padding_are_still_counted(ledger):
    name = ledger.reserve(1000, now=0.0)
    assert name == "demo-w1000-a00"
    ledger.observe([Job(name, Phase.RUNNING)], now=1.0, never_created_s=600)
    assert ledger.reservations()[name].phase == "running"
    ledger.observe([Job(name, Phase.ENDED)], now=2.0, never_created_s=600)
    assert ledger.charged() == 0
    ledger.observe([Job("demo-w001-a100", Phase.RUNNING)], now=3.0, never_created_s=600)
    assert ledger.reserve(1, now=4.0) == "demo-w001-a101"


def test_the_pinned_commit_survives_a_restart_and_cannot_change(tmp_path):
    path = str(tmp_path / "ledger.json")
    led = Ledger.open(path, prefix="demo")
    led.pin_code_ref("a" * 40)
    led.save()
    led.close()
    again = Ledger.open(path, prefix="demo")
    assert again.code_ref == "a" * 40
    again.pin_code_ref("a" * 40)
    with pytest.raises(ValueError, match="workers run a+, not b+"):
        again.pin_code_ref("b" * 40)
    again.close()
