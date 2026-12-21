# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Provision a Lepton deployment for image-capable Ray resources."""

import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

CONTROL_PYTHON = "/opt/policy-control/bin/python"


def render(config: dict, name: str) -> dict:
    required = {
        "workspace_id",
        "workspace_url",
        "image",
        "ray",
        "resource_shape",
        "node_group",
        "reservation_id",
        "mounts",
    }
    optional = {"ports", "image_pull_secrets", "advertised_endpoint", "topology"}
    if required - config.keys() or config.keys() - required - optional:
        raise ValueError("Unknown or missing deployment fields")
    if not re.fullmatch(r".+@sha256:[0-9a-f]{64}", config["image"]):
        raise ValueError("Worker image must be digest-pinned")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
        raise ValueError("Invalid deployment name")
    ray = dict(config["ray"])
    if "topology" in config:
        from cosmos_framework.posttrain.config.model import ServingTopology

        topology = ServingTopology(**config["topology"])
        ray.setdefault("num_gpus", topology.gpus)
        topology.validate_devices(ray["num_gpus"])
    if set(ray) != {"address", "num_cpus", "num_gpus", "resources"}:
        raise ValueError("Declare Ray address, CPU/GPU counts and image resources")
    if not isinstance(ray["address"], str) or not re.fullmatch(r"[^\s/:]+:[0-9]+", ray["address"]):
        raise ValueError("Deployment workers require an existing Ray head host:port")
    if not 0 < int(ray["address"].rsplit(":", 1)[1]) < 65536:
        raise ValueError("Invalid Ray head port")
    if any(type(ray[k]) is not int or ray[k] < 0 for k in ("num_cpus", "num_gpus")):
        raise ValueError("Ray resource counts must be nonnegative integers")
    if not isinstance(ray["resources"], dict) or any(
        not k.isidentifier() or k in {"CPU", "GPU", "memory", "object_store_memory"} or type(v) is not int or v <= 0
        for k, v in ray["resources"].items()
    ):
        raise ValueError("Declare positive custom Ray resources")
    ports = config.get("ports", [])
    if (
        not isinstance(ports, list)
        or any(type(port) is not int or not 0 < port < 65536 for port in ports)
        or len(set(ports)) != len(ports)
    ):
        raise ValueError("ports must list distinct TCP ports")
    if not config["workspace_url"].startswith("https://") or not config["reservation_id"]:
        raise ValueError("HTTPS workspace and explicit reservation are required")
    mounts = config["mounts"]
    if not isinstance(mounts, list):
        raise ValueError("Worker mounts must be an explicit list")
    destinations = []
    for mount in mounts:
        if (
            set(mount) - {"from", "path", "mount_path", "mount_options"}
            or not {"from", "path", "mount_path"} <= mount.keys()
        ):
            raise ValueError("Use explicit Lepton mount source/path/mount_path")
        target = Path(mount["mount_path"])
        if (
            not target.is_absolute()
            or ".." in target.parts
            or any(
                target == p or target in p.parents or p in target.parents
                for p in (Path("/opt"), Path("/workspace"), Path("/root"))
            )
        ):
            raise ValueError("Mounts must not shadow image-owned code or interpreters")
        destinations.append(target)
    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate mount destinations")
    return {
        "metadata": {"name": name, "visibility": "private"},
        "spec": {
            "container": {
                "image": config["image"],
                "command": [
                    CONTROL_PYTHON,
                    "-m",
                    "ray.scripts.scripts",
                    "start",
                    "--address=" + ray["address"],
                    "--num-cpus=" + str(ray["num_cpus"]),
                    "--num-gpus=" + str(ray["num_gpus"]),
                    "--resources=" + json.dumps(ray["resources"]),
                    "--disable-usage-stats",
                    "--block",
                ],
                "ports": [{"container_port": port, "protocol": "TCP"} for port in ports],
            },
            "mounts": mounts,
            "image_pull_secrets": config.get("image_pull_secrets", ["lepton-nvidia"]),
            "envs": [
                {"name": "RAY_USAGE_STATS_ENABLED", "value": "0"},
                {"name": "RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL", "value": "patch"},
                {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
            ],
            "resource_requirement": {
                "resource_shape": config["resource_shape"],
                "shared_memory_size": 65536,
                "affinity": {"allowed_dedicated_node_groups": [config["node_group"]]},
                "min_replicas": 1,
                "max_replicas": 1,
            },
            "reservation_config": {
                "reservation_id": config["reservation_id"],
                "allow_burst_to_other_reservations": True,
            },
            "queue_config": {"priority_class": "high-9000", "can_preempt": True, "can_be_preempted": True},
            "log": {"enable_collection": True},
            "api_tokens": [],
            "routing_policy": {"enable_header_based_replica_routing": True},
        },
    }


def execute(action: str, config: dict, receipt_path: Path) -> dict:
    """Platform allocation only; the controller owns rollout binding and service lifecycle."""
    if action not in {"render", "submit", "status", "stop"}:
        raise ValueError("Unknown deployment action")
    if action in {"render", "submit"}:
        name = "ray-" + uuid4().hex[:12]
        payload = render(config, name)
        if action == "render":
            return payload
        if receipt_path.exists():
            raise FileExistsError("Use a fresh receipt; never submit the same launch twice")
    from leptonai.api.v2.client import APIClient

    workspace = urlsplit(config["workspace_url"])
    client = APIClient(
        workspace_id=config["workspace_id"],
        url=config["workspace_url"],
        workspace_origin_url=f"{workspace.scheme}://{workspace.netloc}",
    )
    if action == "submit":
        receipt = {
            "workspace_url": config["workspace_url"],
            "name": name,
            "image": config["image"],
            "phase": "submitting",
        }
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2)
        # An ambiguous create is never replayed; the receipt retains the allocation name.
        payload["spec"]["resource_requirement"].update(min_replicas=0, max_replicas=0)
        response = client._post("/deployments", json=payload, timeout=60)
        response.raise_for_status()
        receipt.update(phase="created", id=response.json()["metadata"]["id"])
        receipt_path.write_text(json.dumps(receipt, indent=2))
        deadline = time.monotonic() + 120
        endpoint = config.get("advertised_endpoint")
        while config.get("ports") and not endpoint:
            response = client._get("/deployments/" + receipt["id"], timeout=30)
            response.raise_for_status()
            endpoint = response.json().get("status", {}).get("endpoint", {}).get("external_endpoint")
            if not endpoint:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Ingress not assigned; deployment remains stopped, inspect receipt")
                time.sleep(2)
        payload["spec"]["resource_requirement"].update(min_replicas=1, max_replicas=1)
        response = client._patch("/deployments/" + receipt["id"], json={"spec": payload["spec"]}, timeout=60)
        response.raise_for_status()
        receipt.update(phase="submitted", endpoint=endpoint)
        receipt_path.write_text(json.dumps(receipt, indent=2))
        return receipt
    receipt = json.loads(receipt_path.read_text())
    if receipt["workspace_url"] != config["workspace_url"]:
        raise ValueError("Receipt belongs to another workspace")
    identity = receipt.get("id", receipt["name"])
    response = client._get("/deployments/" + identity, timeout=30)
    response.raise_for_status()
    current = response.json()
    if current["metadata"]["name"] != receipt["name"] or current["spec"]["container"]["image"] != receipt["image"]:
        raise ValueError("Deployment identity no longer matches this launch")
    if action == "stop":
        response = client._patch(
            "/deployments/" + identity,
            json={"spec": {"resource_requirement": {"min_replicas": 0, "max_replicas": 0}}},
            timeout=30,
        )
        response.raise_for_status()
        return {"id": identity, "status": "stop_requested"}
    return {"id": identity, "status": current.get("status", {})}
