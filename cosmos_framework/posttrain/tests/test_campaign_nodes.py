# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Node placement denies nodes holding a known-bad card, and fails open."""

from __future__ import annotations

import json

import pytest

from cosmos_framework.posttrain.campaign.nodes import allowed_nodes, denied_nodes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

LIVE = [f"node-{i:02d}" for i in range(40)]


def _registry(tmp_path, entries) -> str:
    path = tmp_path / "isaac_bad_cards.json"
    path.write_text(json.dumps({"_comment": "fleet state", "bad_uuids": entries}))
    return str(path)


def test_a_node_holding_any_registered_bad_card_is_denied(tmp_path):
    path = _registry(
        tmp_path,
        {
            "GPU-a": {"provenance": "probe", "node": "node-03"},
            "GPU-b": {"provenance": "lepton_xid", "node": "node-03"},
            "GPU-c": {"provenance": "eval_fail", "node": "unresolved"},
            "GPU-d": {"provenance": "lepton_xid", "node": "node-07"},
        },
    )
    assert denied_nodes(path) == {"node-03": "bad card GPU-a (probe)", "node-07": "bad card GPU-d (lepton_xid)"}
    assert allowed_nodes(LIVE, denied_nodes(path)) == [n for n in LIVE if n not in ("node-03", "node-07")]


@pytest.mark.parametrize(
    "content",
    [None, "not json", "[1, 2]", '{"bad_uuids": null}', '{"bad_uuids": []}'],
    ids=["missing", "garbage", "list", "null-cards", "list-cards"],
)
def test_an_unusable_registry_denies_nothing(tmp_path, content):
    path = tmp_path / "isaac_bad_cards.json"
    if content is not None:
        path.write_text(content)
    assert denied_nodes(str(path), log=lambda _: None) == {}
    assert denied_nodes(None) == {}


def test_pinning_is_refused_when_it_would_leave_too_few_nodes():
    denied = {node: "bad card" for node in LIVE[:30]}
    assert allowed_nodes(LIVE, denied, log=lambda _: None) is None, "10 of 40 is under the floor of 16"
    assert allowed_nodes(LIVE, denied, min_keep=8, min_fraction=0.25) == LIVE[30:]
    assert allowed_nodes(LIVE, {"node-99": "elsewhere"}) is None, "nothing live is denied: do not pin"
