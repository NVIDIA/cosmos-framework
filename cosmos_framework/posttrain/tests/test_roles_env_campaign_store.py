# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``ObjectCampaignStore`` on an in-memory S3 client: keys, exclusion, clock and verified uploads."""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("botocore")

from cosmos_framework.posttrain.embodied.campaign_store import ExclusionError, prove_exclusion
from cosmos_framework.posttrain.roles.env.campaign_store import ObjectCampaignStore
from cosmos_framework.posttrain.tests.helpers.object_store_fake import FakeS3Client
from cosmos_framework.posttrain.utils import object_store

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _store(client: FakeS3Client) -> ObjectCampaignStore:
    return ObjectCampaignStore("s3://bucket/campaigns/c1", credentials="unused.json", client=client)


def test_keys_are_relative_to_the_campaign_prefix():
    client = FakeS3Client()
    store = _store(client)
    assert store.create("_work/plan.sha1", b"plan")
    assert not store.create("_work/plan.sha1", b"other")
    assert client.objects["campaigns/c1/_work/plan.sha1"][0] == b"plan"
    assert store.read("_work/plan.sha1") == b"plan" and store.read("missing") is None
    assert [k for k, _ in store.list("_work/")] == ["_work/plan.sha1"]
    assert store.uri("_index/t/p.json") == "s3://bucket/campaigns/c1/_index/t/p.json"
    prove_exclusion(store)


def test_the_exclusion_probe_refuses_a_store_that_ignores_the_create_precondition():
    client = FakeS3Client()
    client.conditional_puts_ignored = True
    with pytest.raises(ExclusionError, match="accepted a second create-only write"):
        prove_exclusion(_store(client))
    conditional = [key for _, key, extra in client.uploads if "/_work/probes/" in key and extra.get("IfNoneMatch")]
    assert len(conditional) == 2, "both creates reach the store's precondition"


def test_now_and_listed_times_come_from_the_store_clock():
    client = FakeS3Client()
    store = _store(client)
    store.put("a", b"")
    client.clock += timedelta(seconds=90)
    (_, updated), now = store.list("a")[0], store.now()
    assert now - updated == 90.0


def test_upload_verifies_every_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client = FakeS3Client()
    monkeypatch.setattr(object_store, "build_s3_client", lambda _credentials: client)
    (tmp_path / "a.bin").write_bytes(b"payload")
    files = {"a.bin": hashlib.sha256(b"payload").hexdigest()}
    _store(client).upload(str(tmp_path), files, "_blobs/p")
    assert client.objects["campaigns/c1/_blobs/p/a.bin"][0] == b"payload"

    client.corrupt_uploads = True
    with pytest.raises(RuntimeError, match="verification"):
        _store(client).upload(str(tmp_path), files, "_blobs/q")
