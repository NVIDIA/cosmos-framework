# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import pytest

from cosmos_framework.configs.base.defaults import interactive_distill_callbacks

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_full_distill_registrar_preserves_source_registration_order(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hasattr(interactive_distill_callbacks, "register_distill_callbacks")
    stores: list[dict[str, object]] = []
    config_store = SimpleNamespace(store=lambda **kwargs: stores.append(kwargs))
    monkeypatch.setattr(interactive_distill_callbacks.ConfigStore, "instance", lambda: config_store)

    interactive_distill_callbacks.register_distill_callbacks()

    # The three visualization groups are opt-in presets (local output unless upload_reproducible_setup is set).
    m = interactive_distill_callbacks
    expected = [
        ("basic_cosmos3_distill", m.BASIC_CALLBACKS_COSMOS3),
        ("optimization_cosmos3_distill", m.OPTIMIZATION_CALLBACKS_COSMOS3),
        ("viz_online_sampling_distilled_cosmos3", m.VIZ_ONLINE_SAMPLING_CALLBACKS_COSMOS3),
        ("job_monitor_cosmos3_distill", m.MONITORING_CALLBACKS_COSMOS3),
        ("viz_ar_sampling", m.VIZ_AR_SAMPLING_CALLBACKS),
        ("viz_ar_distilled_sampling", m.VIZ_AR_DISTILLED_SAMPLING_CALLBACKS),
    ]
    assert [entry["name"] for entry in stores] == [name for name, _ in expected]
    for entry, (_, node) in zip(stores, expected, strict=True):
        assert entry["node"] is node
