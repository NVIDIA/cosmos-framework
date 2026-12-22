# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Failure classification: shared setup failures and campaign integrity failures, never numbers."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.campaign.startup_failure import classify, failure_category

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("403 Forbidden: storage request", "403"),
        ("HTTP/1.1 401 Unauthorized", "401"),
        ("botocore AccessDenied (403) on HeadObject", "403"),
        ("[stage] credential rejected with 401", "401"),
        ("[stage] credential written to /root/.config\n[2,403,862ms] [Kit] frame", None),
        ("[2,403,862ms] [Kit] credential cache warm", None),
        ("Authentication ok\nversion 1.403.0", None),
        ("digest a7e403f1 authentication", None),
        ("Forbidden\n403", None),
        ("version 1.403.0; memory 401 MiB", None),
    ],
    ids=[f"case{i}" for i in range(10)],
)
def test_an_auth_failure_needs_the_code_and_an_auth_word_on_one_line(text, category):
    assert failure_category(text) == category


def test_shared_failures_are_found_by_marker_and_task_outcomes_are_not():
    assert failure_category("CUDA error: no kernel image is available") == "no kernel image"
    assert failure_category("OSError: [Errno 28] No space left on device") == "No space left on device"
    assert failure_category("episode failed; success=0.0") is None


def test_an_integrity_failure_outranks_a_shared_one():
    text = "ValueError: plan mismatch at /mnt/eval/results/c: ...\nAccessDenied (403) reading the index"
    assert classify(text) == ("integrity", "plan mismatch")
    assert classify("AccessDenied (403) reading the index") == ("shared", "403")
    assert classify("Traceback: ZeroDivisionError") is None
    assert classify("custom fatal", integrity=["custom fatal"]) == ("integrity", "custom fatal")
