# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: authentication and media that the token-in endpoint cannot safely carry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.roles.teacher.remote import RemoteVLLMEngine
from cosmos_framework.posttrain.tests.helpers.teacher_server import SERVED_MODEL, TeacherServer


@pytest.mark.L0
@pytest.mark.CPU
def test_requests_the_endpoint_cannot_carry_are_refused_before_the_server() -> None:
    with TeacherServer() as server:
        engine = RemoteVLLMEngine(server.url, SERVED_MODEL, "rev-1", timeout_s=10.0)
        params = SimpleNamespace(max_tokens=1, prompt_logprobs=2)
        with pytest.raises(TeacherContractError, match="sends images only"):
            engine.generate([{"prompt_token_ids": [5, 6], "multi_modal_data": {"video": [object()]}}], params)
        with pytest.raises(TeacherContractError, match="no mm_processor_kwargs"):
            engine.generate([{"prompt_token_ids": [5, 6], "mm_processor_kwargs": {"max_pixels": 64}}], params)
        media = {"multi_modal_data": {"image": [object()]}, "multi_modal_uuids": {"image": []}}
        with pytest.raises(TeacherContractError, match="1 images but 0"):
            engine.generate([{"prompt_token_ids": [5, 6], **media}], params)
        with pytest.raises(TeacherContractError, match="only scores forced sequences"):
            engine.generate([{"prompt_token_ids": [5, 6]}], SimpleNamespace(max_tokens=8, prompt_logprobs=2))
        assert server.requests == []


@pytest.mark.L0
@pytest.mark.CPU
def test_bearer_token_is_read_from_the_credential_file(tmp_path: Path) -> None:
    credential = tmp_path / "token"
    credential.write_text("secret-token\n")
    seen: list[str] = []
    with TeacherServer() as server:
        original = server.httpd.RequestHandlerClass.do_GET

        def recording_get(handler: Any) -> None:
            seen.append(handler.headers.get("Authorization", ""))
            original(handler)

        server.httpd.RequestHandlerClass.do_GET = recording_get
        engine = RemoteVLLMEngine(server.url, SERVED_MODEL, "rev-1", credential_path=str(credential), timeout_s=10.0)
        engine.probe(top_k=1, max_model_len=8)
    assert seen == ["Bearer secret-token"]
