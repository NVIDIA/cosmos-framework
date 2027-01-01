# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import base64
import json
import logging

import pytest

from cosmos_framework.runtime.io.env_parsers.env_parser import EnvParser
from cosmos_framework.runtime.io.env_parsers.validator import Int, String

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _TinyParser(EnvParser):
    NAME = String(default="svc")
    PORT = Int(default=8000)


class _FakeCredentialParser(EnvParser):
    ACCESS_KEY = String(default=None)
    SECRET_KEY = String(default=None)


def test_to_json_serializes_subclass_validators(monkeypatch: pytest.MonkeyPatch) -> None:
    """to_json() serializes the parser's own validators, not the base class's (none)."""
    monkeypatch.setenv("PORT", "1234")
    data = json.loads(_TinyParser().to_json())
    assert data == {"NAME": "svc", "PORT": 1234}


def test_to_b64_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "4321")
    b64 = _TinyParser().to_b64()
    monkeypatch.delenv("PORT")
    assert _TinyParser(b64).PORT == 4321


def test_serialization_round_trip_does_not_echo_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Neither the secret nor the reversible b64 payload reaches stdout or the logs."""
    secret = "FAKE-SECRET-sentinel-123"
    monkeypatch.setenv("ACCESS_KEY", "FAKE-AK")
    monkeypatch.setenv("SECRET_KEY", secret)

    with caplog.at_level(logging.DEBUG):
        b64 = _FakeCredentialParser().to_b64()
        monkeypatch.delenv("SECRET_KEY")
        restored = _FakeCredentialParser(b64)

    assert restored.SECRET_KEY == secret
    captured = capsys.readouterr()
    output = captured.out + captured.err + caplog.text
    assert secret not in output
    assert b64 not in output
    assert base64.b64encode(secret.encode()).decode()[:16] not in output
