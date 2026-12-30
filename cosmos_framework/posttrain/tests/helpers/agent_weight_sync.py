# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Driver steps, actor-side probes and reference tools for agent-serving weight-sync GPU tests (test-only)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

# imaginaire's load_config imports the recipe by its repository-relative path; Ray actors share the
# driver's working directory (the repository root), as the GRPO entrypoint's actor setup relies on.
RECIPE = "cosmos_framework/posttrain/configs/sft_qwen3p8_27b_multimodal.py"
DIGEST_TIMEOUT_S = 3600.0
# One parameter per category the engine fuses or slices differently (vision, full and linear attention,
# router, routed and shared experts, the fp32 decay, embedding, output head).
PERTURBED = (
    "model.visual.blocks.0.attn.qkv.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.A_log",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.0.mlp.experts.down_proj",
    "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
)
TEXT_PROMPTS = (
    "Explain the difference between TCP and UDP in two sentences.",
    "What is 17 * 23? Answer with just the number.",
)


def sft_opts(model_path: str, data: Path) -> list[str]:
    """The SFT recipe's overrides for Qwen3.6 on a small text/image set (no validation, no checkpoints)."""
    return [
        f"model_hf.name_or_path={model_path}",
        f"rl.data.path={data / 'train.jsonl'}",
        "rl.validation.enabled=false",
        "rl.grad_accum=1",
        "rl.max_length=2048",
        "rl.save_every=0",
    ]


def bind(groups: list, ray_tmpdir: str, *, weight_sync: bool, transport: str | None) -> None:
    from cosmos_framework.posttrain.control.placement import bind_device_groups

    kwargs = {}
    if weight_sync:
        kwargs = {
            "weight_sync": True,
            "weight_sync_transport": transport,
            "weight_sync_bucket_bytes": 2 << 30,
            "weight_sync_probe_bytes": 64 << 20,
            "weight_sync_min_gbps": 0.0,
        }
    bind_device_groups(groups, backend="ray", temp_dir=ray_tmpdir, threshold=0, **kwargs)


def publish(rollout: Any, policy: Any, update: Callable[[], object], *, colocated: bool, timings: list) -> int:
    """One full update cycle in the order a training loop runs it (the shared-card hand-offs included).

    Appends to ``timings`` the seconds of every step (``update`` is the training itself), the MiB the
    trainer hand-offs moved, and the producer and consumer breakdown of the weight stream.
    """
    import time

    from cosmos_framework.posttrain.control.loop.offload import (
        offload_trainer,
        onload_trainer,
        prepare_trainer_weight_sync,
        sleep_rollout,
        wake_rollout,
        wake_rollout_weights,
    )
    from cosmos_framework.posttrain.control.loop.weight_sync import resume_generation, suspend_generation, weight_sync

    record: dict = {"seconds": {}, "moved_mib": {}}

    def step(name: str, action: Callable[[], object]) -> object:
        started = time.monotonic()
        result = action()
        record["seconds"][name] = round(time.monotonic() - started, 2)
        if isinstance(result, float):
            record["moved_mib"][name] = round(result, 1)
        return result

    step("suspend", lambda: suspend_generation(rollout))
    if colocated:
        step("sleep_rollout", lambda: sleep_rollout(rollout))
        step("onload_trainer", lambda: onload_trainer(policy))
    step("update", update)
    if colocated:
        step("prepare_trainer", lambda: prepare_trainer_weight_sync(policy))
        step("wake_weights", lambda: wake_rollout_weights(rollout))
    step("weight_sync", lambda: weight_sync(rollout, policy))
    if colocated:
        step("offload_trainer", lambda: offload_trainer(policy))
        step("wake_rollout", lambda: wake_rollout(rollout))
    version = step("resume", lambda: resume_generation(rollout))
    record["publish_s"] = round(sum(value for key, value in record["seconds"].items() if key != "update"), 2)
    record["stream"] = stream_breakdown(rollout, policy)
    timings.append(record)
    return version


def _apply_totals(host: Any) -> dict:
    """INSIDE each serving rank: this rank's consumer time of the last stream (mover fetch, then the sink)."""
    applied = host._bodies["rollout"]._weight_backend.apply_timings
    return {
        "buckets": len(applied),
        "fetch_s": sum(t.fetch_s for t in applied),
        "sink_s": sum(t.sink_s for t in applied),
    }


def stream_breakdown(rollout: Any, policy: Any) -> dict:
    """Slowest rank's producer phases (``WeightPushTiming``) and consumer totals of the last stream, in seconds."""
    import ray

    from cosmos_framework.posttrain.utils.entry import resolve_all

    records = resolve_all(policy.weight_push_timing())
    producer = {
        "plan_s": max(r["plan_s"] for r in records),
        "coverage_s": max(r["coverage_s"] for r in records),
        "materialize_s": max(sum(r["materialize_s"]) for r in records),
        "deliver_s": max(sum(r["deliver_s"]) for r in records),
        "ready_s": max(r["ready_s"] for r in records),
        "total_s": max(r["total_s"] for r in records),
        "buckets": len(records[0]["materialize_s"]),
        "bytes": sum(meta["staged_bytes"] for meta in records[0]["bucket_meta"]),
    }
    consumers = ray.get([actor.run.remote(_apply_totals) for actor in rollout._backend.actors.values()])
    consumer = {key: round(max(c[key] for c in consumers), 2) for key in ("fetch_s", "sink_s")}
    return {"producer": {key: round(value, 2) for key, value in producer.items()}, "consumer": consumer}


def gpu_memory(host: Any) -> dict:
    """INSIDE any GPU actor: its device's use by every process, and this process's torch peak since the last call."""
    import torch

    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return {
        "device_used_gib": round((total - free) / 2**30, 2),
        "torch_allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "torch_peak_gib": round(peak / 2**30, 2),
    }


def on_all(group: Any, probe: Callable[[Any], object]) -> list:
    """Run an actor-side probe on every actor of a bound group; results in cell order."""
    import ray

    cells = sorted(group._backend.actors)
    return ray.get([group._backend.actors[cell].run.remote(probe) for cell in cells])


def engine_digests(host: Any, *, role: str = "rollout") -> list[dict] | None:
    """INSIDE each serving rank: rank 0 returns its engine's exact-byte digests, one dict per TP worker.

    Rank 0 reaches its engine on loopback, so this works wherever the replica runs.
    """
    body = host._bodies[role]
    if body.rank != 0:
        return None
    from cosmos_framework.posttrain.roles.rollout.serving.auth import credential
    from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl

    token = credential(body.config["proxy"].get("backend_token_file", str(body.output / "private/backend.token")))
    engine = EngineControl(f"http://127.0.0.1:{body.runtime.engine_port + body.replica}", token=token)
    try:
        return engine.rpc("posttrain_parameter_digests", DIGEST_TIMEOUT_S)
    finally:
        engine.close()


def leader_generation(host: Any, *, role: str, token: str, model: str) -> list[dict] | None:
    """INSIDE each serving rank: rank 0 runs ``engine_generation`` against its engine on loopback."""
    body = host._bodies[role]
    return (
        engine_generation(f"http://127.0.0.1:{body.runtime.engine_port + body.replica}", token, model)
        if body.rank == 0
        else None
    )


def on_leaders(group: Any, probe: Callable[[Any], object]) -> list:
    """Run an actor-side probe on every replica's rank-0 actor; results in replica order.

    Rank 0 reaches its engine on loopback, which an engine of a one-host service is bound to.
    """
    import ray

    cells = sorted(cell for cell in group._backend.actors if cell[1] == 0)
    return ray.get([group._backend.actors[cell].run.remote(probe) for cell in cells])


def reference_engine(payload: dict, model_path: Path, output: Path, ray_tmpdir: str) -> tuple[list[dict], list[dict]]:
    """Serve ``model_path`` on one fresh engine through the same serving path; its digests and generation.

    Starts its own Ray session after the caller shut down the one under test, and shuts it down.
    """
    import functools

    import ray

    from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup
    from cosmos_framework.posttrain.roles import roles
    from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole, start_serving
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
    from cosmos_framework.posttrain.roles.rollout.serving.processes import AGENT_ACTOR_ENV

    config = json.loads(json.dumps(payload))
    config["proxy"]["output_dir"] = str(output / "reference-serving")
    config["runtime"].update(model_path=str(model_path), replicas=1, sleep_level=None)
    runtime = RuntimeConfig(**config["runtime"])
    config_path = output / "reference-service.json"
    atomic_write_json(str(config_path), config)
    reference = roles.rollout("reference", replicas=1, ranks=runtime.tensor_parallel_size)
    group = ActorGroup(
        (reference,),
        lambda: {"reference": AgentRolloutRole(str(config_path))},
        "reference_rollout",
        env_vars=AGENT_ACTOR_ENV,
        node_local_replicas=True,
    )
    try:
        bind([DeviceGroup((group,), "gpu", "reference")], ray_tmpdir, weight_sync=False, transport=None)
        start_serving(reference, runtime, config["proxy"]["model"])
        (digests,) = on_leaders(reference, functools.partial(engine_digests, role="reference"))
        token = (output / "reference-serving/private/backend.token").read_text().strip()
        probe = functools.partial(leader_generation, role="reference", token=token, model=config["proxy"]["model"])
        (generation,) = on_leaders(reference, probe)
    finally:
        if reference._backend is not None:
            reference.close().all()
        ray.shutdown()
    return digests, generation


def perturb_and_stamp(host: Any, *, iteration: int) -> list[str]:
    """INSIDE each policy rank: add seeded noise to this rank's shard of ``PERTURBED`` and stamp the clock.

    The effect of an update, not an optimizer step (the training variant runs real steps); the stamp is
    the version ``weight_sync`` publishes, as an applied step would advance it.
    """
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    body = host._bodies["policy"]
    rank = dist.get_rank() if dist.is_initialized() else 0
    touched = []
    for name, parameter in body._net().named_parameters():
        if name not in PERTURBED:
            continue
        local = parameter.data.to_local() if isinstance(parameter.data, DTensor) else parameter.data
        seed = int.from_bytes(hashlib.sha256(f"{name}:{rank}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
        generator = torch.Generator(device=local.device).manual_seed(seed)
        noise = torch.randn(local.shape, generator=generator, device=local.device, dtype=torch.float32)
        scale = 0.05 * max(float(local.float().std()), 1e-3) if local.numel() > 1 else 0.05
        with torch.no_grad():
            local.add_((noise * scale).to(local.dtype))
        touched.append(name)
    if sorted(touched) != sorted(PERTURBED):
        raise RuntimeError(f"perturbation targets missing from the policy: {sorted(set(PERTURBED) - set(touched))}")
    body._iter = iteration
    return touched


def train_steps(host: Any, *, steps: int, rl: Any) -> list[dict]:
    """INSIDE each policy rank: run SFT steps on this rank's data shard with ``entrypoints.sft.train_step``."""
    import math

    from cosmos_framework.posttrain.entrypoints.sft import train_step

    policy, data = host._bodies["policy"], host._bodies["data"]
    reports = []
    for _ in range(steps):
        metrics = train_step(data, policy, rl)
        if not math.isfinite(float(metrics["train/loss_avg"])):
            raise RuntimeError(f"non-finite SFT loss: {metrics['train/loss_avg']}")
        reports.append({key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
    return reports


def export_stream(host: Any, *, directory: str, model_path: str) -> dict | None:
    """INSIDE each policy rank: write exactly the producer's streamed buckets as a checkpoint (rank 0 writes).

    ``materialize_bucket`` is the push path's own full-tensor export, in the wire dtype, so the reference
    engine loads the bytes the stream carried. Non-weight files link to the source checkpoint.
    """
    import torch.distributed as dist
    from safetensors.torch import save_file

    body = host._bodies["policy"]
    backend = body._weight_backend
    backend.ensure_plan(body.model)
    writer = not dist.is_initialized() or dist.get_rank() == 0
    root = Path(directory)
    weight_map: dict[str, str] = {}
    for index in range(backend.bucket_count()):
        state = backend.materialize_bucket(body.model, index)
        if writer:
            shard = f"stream-{index:05d}.safetensors"
            save_file({name: tensor.detach().contiguous().cpu() for name, tensor in state.items()}, str(root / shard))
            weight_map.update(dict.fromkeys(state, shard))
        del state
    if not writer:
        return None
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for entry in Path(model_path).iterdir():
        if not entry.name.endswith(".safetensors") and entry.name != "model.safetensors.index.json":
            os.symlink(entry, root / entry.name)
    return {"buckets": backend.bucket_count(), "tensors": len(weight_map)}


def image_url() -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 40, 200, 200), fill="red")
    draw.rectangle((240, 240, 400, 400), fill="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def engine_generation(url: str, token: str, model: str) -> list[dict]:
    """Greedy tokens and logprobs straight from one engine (text prompts plus one image prompt)."""
    messages = [[{"role": "user", "content": text}] for text in TEXT_PROMPTS]
    messages.append(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url()}},
                    {"type": "text", "text": "Describe the shapes and colors in this image briefly."},
                ],
            }
        ]
    )
    outputs = []
    for message in messages:
        response = httpx.post(
            url + "/v1/chat/completions",
            headers={"Authorization": "Bearer " + token},
            json={
                "model": model,
                "messages": message,
                "max_tokens": 32,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 1,
                "return_tokens_as_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=600,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["logprobs"]["content"]
        outputs.append(
            {"tokens": [item["token"] for item in content], "logprobs": [item["logprob"] for item in content]}
        )
    return outputs


def differing_parameters(left: list[dict], right: list[dict]) -> list[str]:
    """Live parameters whose exact-byte digest differs, per TP worker (``w<rank>:<name>``)."""
    if len(left) != len(right):
        raise ValueError(f"TP worker counts differ: {len(left)} vs {len(right)}")
    return [
        f"w{worker}:{name}"
        for worker, (a, b) in enumerate(zip(left, right, strict=True))
        for name in sorted(set(a) | set(b))
        if a.get(name) != b.get(name)
    ]
