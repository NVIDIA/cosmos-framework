# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Backend command expansion and live policy identity qualification."""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import msgpack

from cosmos_framework.posttrain.roles.rollout.serving.policy_config import RobotServiceHandle, RobotServingConfig


def substitute(value: str, variables: dict[str, str]) -> str:
    for name, replacement in variables.items():
        value = value.replace("{" + name + "}", replacement)
    return value


def probe_service(config: RobotServingConfig, directory: Path, endpoint: str) -> RobotServiceHandle:
    """Probe the live service incarnation, not just a stale ready file. Never runs inference."""
    binding = json.loads((directory / "binding.json").read_text())
    credential = (directory / "token").read_text().strip()
    headers = {"Authorization": "Bearer " + credential, "User-Agent": "cosmos-harbor-controller"}
    if config.protocol == "model":
        if binding["endpoint"] != endpoint or binding["model"] != config.identity:
            raise ValueError("Model binding differs from this run")
        with urllib.request.urlopen(
            urllib.request.Request(endpoint + "/describe", headers=headers), timeout=10
        ) as response:
            description = json.load(response)
        if (
            description.get("protocol") != "model-serving-v1"
            or description.get("model") != config.identity
            or description.get("ready") is not True
            or description.get("server_instance_id") != binding["server_instance_id"]
        ):
            raise ValueError("Model server incarnation or identity changed")
    elif config.protocol == "yang":
        if binding["endpoint"] != endpoint or binding["model_fingerprint"] != config.identity:
            raise ValueError("Published policy endpoint or model fingerprint differs from this run")
        # This is the pinned Yangyang control message. No ndarray/inference codec is duplicated here.
        data = msgpack.packb(
            {"protocol_version": 1, "deadline_unix_s": time.time() + 10, "service_id": binding["service_id"]},
            use_bin_type=True,
        )
        headers["Content-Type"] = "application/x-msgpack"
        request = urllib.request.Request(endpoint + "/policy/v1/describe", data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            description = msgpack.unpackb(response.read(1048577), raw=False)
        if description["service_id"] != binding["service_id"] or not any(
            model["model_fingerprint"] == config.identity for model in description["models"]
        ):
            raise ValueError("Live policy does not describe the bound model incarnation")
        json.loads((directory / "model-contract.json").read_text())
    else:
        if binding != {"frozen_endpoint": endpoint, "checkpoint": config.identity}:
            raise ValueError("Frozen policy binding differs from this run")
        with urllib.request.urlopen(
            urllib.request.Request(endpoint + "/health", headers=headers), timeout=10
        ) as response:
            health = json.load(response)
        if health.get("loaded") is not True:
            raise ConnectionError("Frozen policy is still loading")
        if health.get("checkpoint") != config.identity:
            raise ValueError("Frozen policy loaded another checkpoint")
    return RobotServiceHandle(config.protocol, endpoint, str(directory), config.identity)
