# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU doubles for vLLM's types; tests run the installed streaming implementation."""

import importlib
import logging
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest


@dataclass
class Retention:
    max_video_segments: int = 8
    max_session_tokens: int = 1024
    reprefill_threshold: float = 0.9


@pytest.fixture
def streaming(monkeypatch):
    exports = {
        "vllm.engine.protocol": {"EngineClient": object, "StreamingInput": SimpleNamespace},
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.entrypoints.logger": {"RequestLogger": object},
        "vllm.sampling_params": {
            "SamplingParams": SimpleNamespace,
            "StructuredOutputsParams": SimpleNamespace,
            "RequestOutputKind": SimpleNamespace(DELTA="delta"),
        },
        "vllm.renderers.params": {"ChatParams": SimpleNamespace},
        "vllm.v1.streaming.retention": {"StreamingRetentionParams": Retention},
    }
    created = set()
    for name, attributes in exports.items():
        parts = name.split(".")
        for length in range(1, len(parts) + 1):
            module_name = ".".join(parts[:length])
            if module_name not in created:
                module = ModuleType(module_name)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, module_name, module)
                created.add(module_name)
        sys.modules[name].__dict__.update(attributes)

    modules_before = set(sys.modules)
    modules = {
        name: importlib.import_module(f"cosmos3_serving.streaming.{name}")
        for name in ("session", "serving", "protocol", "rest_router", "ws_router")
    }

    async def build_chunk(renderer, frame, **kwargs):
        return frame

    monkeypatch.setattr(modules["session"], "build_chunk", build_chunk)
    yield SimpleNamespace(**modules)
    # Do not leave modules bound to fake vLLM types for unrelated tests.
    for name in set(sys.modules) - modules_before:
        if name.startswith("cosmos3_serving.streaming."):
            sys.modules.pop(name)


@pytest.fixture
def vllm_streaming():
    """The streaming package against the real patched vLLM (serving image only)."""
    pytest.importorskip("vllm.v1.streaming.retention")
    modules_before = set(sys.modules)
    yield SimpleNamespace(**{
        name: importlib.import_module(f"cosmos3_serving.streaming.{name}")
        for name in ("chunking", "session", "serving", "protocol", "rest_router", "ws_router")
    })
    # Do not leave modules bound to real vLLM types for tests using the doubles.
    for name in set(sys.modules) - modules_before:
        if name.startswith("cosmos3_serving.streaming."):
            sys.modules.pop(name)
