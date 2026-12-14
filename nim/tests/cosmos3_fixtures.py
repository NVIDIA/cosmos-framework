# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared CPU-only fixtures; runtime packages must be installed before testing."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cosmos3_serving import parse_config
from cosmos3_serving.model import hardware
from cosmos3_serving.model.profile_contract import DFLASH_DIRECTORIES

_REASONER_SHAPES = {"edge": (2048, 28), "nano": (4096, 36), "super": (5120, 64)}
_QUANTIZATION = {"fp8": "FP8", "nvfp4": "NVFP4"}
_WORKSPACES: Path
_HOST = None


@pytest.fixture(autouse=True, scope="session")
def workspaces(tmp_path_factory):
    global _WORKSPACES
    _WORKSPACES = tmp_path_factory.mktemp("workspaces")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    # Include variables written by preset/streaming setup so they cannot leak between tests.
    with monkeypatch.context() as patch:
        patch.setattr(
            os,
            "environ",
            {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(
                    ("COSMOS", "VLLM_", "DIFFUSION_", "CUDA_", "SERVING_")
                )
            },
        )
        yield


@pytest.fixture(autouse=True)
def current_host(monkeypatch):
    """Configs see `host()`, or the host passed to `use_host`, instead of this machine."""
    use_host(host())
    monkeypatch.setattr(hardware, "current_host", lambda: _HOST)


def use_host(value) -> None:
    global _HOST
    _HOST = value


def host(name="NVIDIA H100", memory=80.0, sm="sm_90", unified=False):
    gpu = SimpleNamespace(name=name, total_vram_gib=memory, unified_memory=unified)
    return SimpleNamespace(
        devices=(gpu,),
        sm_version=sm,
        capability=(int(sm[3:-1]), int(sm[-1])),
        unified=unified,
        usable_total_gib=memory * (0.70 if unified else 1.0),
    )


def reasoner_workspace(variant="nano", precision="bf16", *, draft=True) -> Path:
    """A workspace whose minimal checkpoint has the variant's shape and precision."""
    workspace = _WORKSPACES / f"{variant}-{precision}-{'draft' if draft else 'no-draft'}"
    checkpoint = workspace / "cosmos3-gen"
    if checkpoint.exists():
        return workspace
    checkpoint.mkdir(parents=True)
    hidden_size, num_hidden_layers = _REASONER_SHAPES[variant]
    text_config = {"hidden_size": hidden_size, "num_hidden_layers": num_hidden_layers}
    if precision != "bf16":
        text_config["quantization_config"] = {"quant_algo": _QUANTIZATION[precision]}
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "model_type": "qwen3_vl",
                "text_config": text_config,
            }
        )
    )
    for name in ("model.safetensors", "tokenizer.json", "preprocessor_config.json"):
        (checkpoint / name).write_text("{}")
    if draft:
        draft_path = checkpoint / DFLASH_DIRECTORIES[variant]
        draft_path.mkdir()
        (draft_path / "config.json").write_text("{}")
        (draft_path / "model.safetensors").write_text("")
    return workspace


def config(*, hardware=None, model_variant="nano", precision="bf16"):
    """Parse a Reasoner config whose core and workspace checkpoint are `model_variant` and `precision`."""
    if hardware:
        use_host(hardware)
    os.environ.setdefault("COSMOS3_MODEL_TYPE", "reasoner")
    os.environ["COSMOS3_MODEL__WORKSPACE"] = str(reasoner_workspace(model_variant, precision))
    os.environ["COSMOS3_CORE__MODEL_VARIANT"] = model_variant
    os.environ["COSMOS3_CORE__PRECISION"] = precision
    return parse_config()


class RecordingBackend:
    """A Generator runtime double that records requests and stages generated media."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.requests = []
        self.healthy = True
        self.policy = None
        self.failure = None

    def ready(self):
        return self.healthy

    def infer(self, inputs):
        request = json.loads(inputs["request_json"].item())
        self.requests.append(request)
        if self.failure:
            raise self.failure
        path = self.tmp_path / "generated-media"
        path.write_bytes(b"generated media")
        return {
            "media": np.array([str(path).encode()], dtype=np.bytes_),
            "action_json": np.array([b"null"], dtype=np.bytes_),
            "policy_json": np.array([json.dumps(self.policy).encode()], dtype=np.bytes_),
        }
