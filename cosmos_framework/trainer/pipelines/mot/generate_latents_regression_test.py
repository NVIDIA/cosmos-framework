# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""End-to-end CPU numerics of ``MoTPipelineExecutor.generate_latents`` through the public composition path.

A tiny deterministic denoiser, a stride-16 fake video tokenizer and a fake chat
tokenizer are composed with ``build_mot_inference_executor`` exactly as the HF
loading path does. The recorded reference latents guard the whole sampling closure: prompt
tokenization, sequence packing, the UniPC solver, CFG combination and the
condition-mask semantics of image-prefix conditioning.
"""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Reference latents recorded on an aarch64 login node (torch 2.10, CPU). x86 and aarch64 CPU kernels
# differ by about one float32 ulp on this path, so the comparison uses an absolute tolerance of 2e-6
# instead of a byte digest. An injected solver regression (0.5 -> 0.51 in the UniPC update) moves these
# latents by about 1.6e-5, so the tolerance still catches numerical changes. Regenerate by printing
# ``latent.flatten().tolist()`` from ``_sample`` and pasting the values.
REFERENCE_ATOL = 2e-6
REFERENCE_T2I_LATENT = [
    1.3052841424942017,
    -0.4445471465587616,
    -0.03983740136027336,
    0.2642044723033905,
    -0.70662921667099,
    -0.06479278206825256,
    -0.06719135493040085,
    -1.4903149604797363,
]
REFERENCE_T2V_LATENT = [
    1.1678370237350464,
    -0.4838629961013794,
    -0.6449267268180847,
    -2.404730796813965,
    -0.2584555745124817,
    -0.5110934972763062,
    -0.6871734857559204,
    0.004195868968963623,
    0.08992253243923187,
    -1.1164015531539917,
    -0.9708597660064697,
    -0.63776034116745,
    0.3078998327255249,
    0.20363834500312805,
    -1.311102032661438,
    -1.1601154804229736,
]

T2I_REQUEST: dict[str, Any] = dict(prompts=["a cat"], seed=[7], num_frames=1)
T2V_REQUEST: dict[str, Any] = dict(prompts=["a dog running"], seed=[11], num_frames=5)
COMMON: dict[str, Any] = dict(height=32, width=32, fps=24.0, num_steps=4, guidance=1.5)


class _TextTokenizer:
    """Minimal chat tokenizer: deterministic ids derived from the prompt text."""

    special_tokens_map: dict[str, str] = {"bos_token": "<|vision_start|>", "eos_token": "<|vision_end|>"}
    eos_token_id: int = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|vision_start|>": 3, "<|vision_end|>": 4}[token]

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return [5, *[6 + ord(character) % 16 for character in messages[-1]["content"]], 2]


class _VideoTokenizer:
    """Causal fake VAE with stride 16 spatially and 4 temporally, two latent channels."""

    latent_ch: int = 2
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    is_causal: bool = True

    def get_latent_num_frames(self, count: int) -> int:
        return 1 + (count - 1) // 4

    def get_pixel_num_frames(self, count: int) -> int:
        return (count - 1) * 4 + 1

    def encode(self, image: torch.Tensor) -> torch.Tensor:  # image: [1,3,T,H,W], returns [1,2,T,H/16,W/16]
        return image[:, :2, :, ::16, ::16].clone()  # [1,2,T,H/16,W/16]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [1,C,T,h,w], returns [1,C,T,h,w]
        return latent


class _Denoiser(torch.nn.Module):
    """Deterministic per-token denoiser that records every forward call.

    The prediction depends on the packed text ids, so the conditional and the
    unconditional (negative prompt) forwards produce different velocities and
    CFG has an observable effect.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.2))
        # (number of packed text ids, timestep of the first vision frame) per forward.
        self.calls: list[tuple[int, float]] = []

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
    ) -> dict[str, Any]:
        # MoTPipeline.denoise at T forwards correct_cp_gradients (False on this unsharded path).
        assert not correct_cp_gradients
        assert packed_seq.vision is not None
        self.calls.append((int(packed_seq.text_ids.shape[0]), float(packed_seq.vision.timesteps.flatten()[0])))
        offset = packed_seq.text_ids.sum().float() * 0.001  # []
        return {
            "preds_vision": [value.squeeze(0) * self.scale + offset for value in packed_seq.vision.tokens]
        }  # [C,T,h,w]


def _snapshot(path: Path) -> DiffusersSnapshot:
    """Direct (family-less) published metadata matching the fake tokenizer geometry."""
    return DiffusersSnapshot(
        path,
        {},
        {
            "latent_channel": 2,
            "latent_patch_size": 2,
            "video_temporal_causal": False,
            "unified_3d_mrope_reset_spatial_ids": True,
            "unified_3d_mrope_temporal_modality_margin": 15000,
            "enable_fps_modulation": True,
            "base_fps": 24,
            "max_action_dim": 64,
        },
        {"z_dim": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4},
        {},
    )


def _build_executor(path: Path) -> MoTPipelineExecutor:
    """Compose through the public factory with no explicit config, as the HF loading path does."""
    return build_mot_inference_executor(_Denoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))


def _sample(executor: MoTPipelineExecutor, request: dict[str, Any], **overrides: Any) -> torch.Tensor:
    """Run one single-prompt request and return its latent [1,C,T,h,w]."""
    options = COMMON | request | overrides
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    (latent,) = executor.generate_latents(prompts, **options)  # [1,C,T,h,w]
    return latent


def _forward_count(executor: MoTPipelineExecutor) -> int:
    return len(executor.pipeline.net.calls)


def _labelled_calls(
    executor: MoTPipelineExecutor, conditional_length: int, negative_length: int
) -> list[tuple[float, str]]:
    """(timestep, "cond" | "uncond") per recorded forward, told apart by the packed text length of each prompt."""
    labels = {conditional_length: "cond", negative_length: "uncond"}
    return [(timestep, labels[length]) for length, timestep in executor.pipeline.net.calls]


def test_public_composition_yields_the_canonical_classes(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    assert type(executor) is MoTPipelineExecutor
    assert type(executor.pipeline) is MoTPipeline
    assert executor.pipeline.config.parallelism.enable_inference_mode
    assert executor.pipeline.config.precision == "float32"
    assert executor.device.type == "cpu"


@pytest.mark.parametrize(
    "request_options,expected_shape,reference",
    [
        (T2I_REQUEST, (1, 2, 1, 2, 2), REFERENCE_T2I_LATENT),
        (T2V_REQUEST, (1, 2, 2, 2, 2), REFERENCE_T2V_LATENT),
    ],
    ids=["t2i_1_frame", "t2v_5_frames"],
)
def test_reference_requests_match_recorded_latents(
    tmp_path: Path, request_options: dict[str, Any], expected_shape: tuple[int, ...], reference: list[float]
) -> None:
    latent = _sample(_build_executor(tmp_path), request_options)  # [1,C,T,h,w]
    assert tuple(latent.shape) == expected_shape
    assert latent.dtype == torch.float32
    assert torch.isfinite(latent).all()
    expected = torch.tensor(reference, dtype=torch.float32).reshape(expected_shape)  # [1,C,T,h,w]
    torch.testing.assert_close(
        latent,
        expected,
        rtol=0.0,
        atol=REFERENCE_ATOL,
        msg=lambda detail: f"generate_latents numerics changed beyond {REFERENCE_ATOL}: {detail}",
    )


def test_same_seed_is_bit_identical_and_other_seed_differs(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    first = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    second = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    other = _sample(executor, T2V_REQUEST, seed=[12])  # [1,C,T,h,w]
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    # A fresh executor over fresh fixtures reproduces the same bytes.
    assert torch.equal(_sample(_build_executor(tmp_path / "again"), T2V_REQUEST), first)


def test_guidance_one_skips_the_unconditional_forward(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    steps = COMMON["num_steps"]
    conditional_text_length = len(_TextTokenizer().apply_chat_template([{"role": "user", "content": "a cat"}]))
    negative_text_length = len(_TextTokenizer().apply_chat_template([{"role": "user", "content": ""}]))
    assert conditional_text_length != negative_text_length

    guided = _sample(executor, T2I_REQUEST, guidance=1.5)  # [1,C,1,h,w]
    guided_calls = list(executor.pipeline.net.calls)
    assert len(guided_calls) == 2 * steps
    # Conditional then unconditional forward at every step, both at the same timestep.
    # Packing appends the same vision boundary tokens to both prompts, so the
    # packed lengths differ by exactly the chat-token difference.
    packed_conditional, packed_negative = guided_calls[0][0], guided_calls[1][0]
    assert packed_conditional - packed_negative == conditional_text_length - negative_text_length
    assert [length for length, _ in guided_calls] == [packed_conditional, packed_negative] * steps
    assert all(guided_calls[2 * i][1] == guided_calls[2 * i + 1][1] for i in range(steps))

    unguided = _sample(executor, T2I_REQUEST, guidance=1.0)  # [1,C,1,h,w]
    unguided_calls = list(executor.pipeline.net.calls)
    assert len(unguided_calls) == steps
    assert [length for length, _ in unguided_calls] == [packed_conditional] * steps
    assert not torch.equal(guided, unguided)


def test_guidance_interval_gates_cfg_per_step(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    steps = COMMON["num_steps"]
    unguided = _sample(executor, T2I_REQUEST, guidance=1.0)  # [1,C,1,h,w]
    timesteps = [timestep for _, timestep in executor.pipeline.net.calls]
    assert len(timesteps) == steps and timesteps == sorted(timesteps, reverse=True)
    assert len(set(timesteps)) == steps
    # Every unguided forward is conditional. Packing appends the same vision
    # boundary tokens to both prompts, so the unconditional forward is the one
    # whose packed text is shorter by exactly the chat-token difference between
    # the prompt and the empty negative prompt.
    conditional_length = executor.pipeline.net.calls[0][0]
    chat = _TextTokenizer()
    negative_length = conditional_length - (
        len(chat.apply_chat_template([{"role": "user", "content": T2I_REQUEST["prompts"][0]}]))
        - len(chat.apply_chat_template([{"role": "user", "content": ""}]))
    )
    assert negative_length != conditional_length
    assert _labelled_calls(executor, conditional_length, negative_length) == [(t, "cond") for t in timesteps]

    full = _sample(executor, T2I_REQUEST, guidance=1.5)  # [1,C,1,h,w]
    assert _forward_count(executor) == 2 * steps
    assert _labelled_calls(executor, conditional_length, negative_length) == [
        (t, label) for t in timesteps for label in ("cond", "uncond")
    ]

    # Open interval covering only the two earliest (largest) timesteps: the
    # unconditional forward runs right after the conditional one on exactly those
    # steps, so the result sits strictly between the two extremes.
    partial = (timesteps[2], timesteps[0] + 1.0)
    gated_steps = sum(partial[0] < timestep < partial[1] for timestep in timesteps)
    assert gated_steps == 2
    gated = _sample(executor, T2I_REQUEST, guidance=1.5, guidance_interval=partial)  # [1,C,1,h,w]
    assert _forward_count(executor) == steps + gated_steps
    assert _labelled_calls(executor, conditional_length, negative_length) == [
        (timesteps[0], "cond"),
        (timesteps[0], "uncond"),
        (timesteps[1], "cond"),
        (timesteps[1], "uncond"),
        (timesteps[2], "cond"),
        (timesteps[3], "cond"),
    ]
    assert not torch.equal(gated, full)
    assert not torch.equal(gated, unguided)

    # Mirrored interval covering only the two latest (smallest) timesteps.
    tail = (min(timesteps) - 1.0, timesteps[1])
    assert sum(tail[0] < timestep < tail[1] for timestep in timesteps) == 2
    tail_gated = _sample(executor, T2I_REQUEST, guidance=1.5, guidance_interval=tail)  # [1,C,1,h,w]
    assert _forward_count(executor) == steps + 2
    assert _labelled_calls(executor, conditional_length, negative_length) == [
        (timesteps[0], "cond"),
        (timesteps[1], "cond"),
        (timesteps[2], "cond"),
        (timesteps[2], "uncond"),
        (timesteps[3], "cond"),
        (timesteps[3], "uncond"),
    ]
    assert not torch.equal(tail_gated, full)
    assert not torch.equal(tail_gated, unguided)
    assert not torch.equal(tail_gated, gated)

    # An interval below every sampled timestep disables CFG entirely.
    never = (0.0, min(timesteps) - 1.0)
    assert torch.equal(_sample(executor, T2I_REQUEST, guidance=1.5, guidance_interval=never), unguided)
    assert _forward_count(executor) == steps
    assert _labelled_calls(executor, conditional_length, negative_length) == [(t, "cond") for t in timesteps]

    with pytest.raises(ValueError, match="increasing"):
        _sample(executor, T2I_REQUEST, guidance_interval=(500.0, 500.0))


def test_normalize_cfg_changes_only_guided_output(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    plain = _sample(executor, T2V_REQUEST, guidance=1.5)  # [1,C,T,h,w]
    normalized = _sample(executor, T2V_REQUEST, guidance=1.5, normalize_cfg=True)  # [1,C,T,h,w]
    assert not torch.equal(plain, normalized)
    assert torch.isfinite(normalized).all()
    # Without CFG there is nothing to rescale, so the flag is a no-op.
    assert torch.equal(
        _sample(executor, T2V_REQUEST, guidance=1.0),
        _sample(executor, T2V_REQUEST, guidance=1.0, normalize_cfg=True),
    )


def test_image_prefix_conditioning_keeps_the_clean_first_latent_frame(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    image = torch.linspace(-1.0, 1.0, 3 * 32 * 32).reshape(3, 32, 32)  # [3,H,W]
    clean = _VideoTokenizer().encode(image[None, :, None])  # [1,2,1,h,w]

    unconditioned = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    assert torch.equal(_sample(executor, T2V_REQUEST, conditioning_images=[None]), unconditioned)
    conditioned = _sample(executor, T2V_REQUEST, conditioning_images=[image])  # [1,C,T,h,w]
    assert _forward_count(executor) == 2 * COMMON["num_steps"]
    assert tuple(conditioned.shape) == (1, 2, 2, 2, 2)
    assert torch.isfinite(conditioned).all()

    # The condition mask zeroes the velocity on frame 0, so the solver carries
    # the encoded clean frame through every step (up to float32 rounding in the
    # UniPC update), while the same frame without conditioning is plain sampling.
    torch.testing.assert_close(conditioned[:, :, 0], clean[:, :, 0], rtol=0.0, atol=1e-6)  # [1,C,h,w]
    assert (unconditioned[:, :, 0] - clean[:, :, 0]).abs().max() > 1e-2
    assert not torch.equal(conditioned[:, :, 0], unconditioned[:, :, 0])

    with pytest.raises(ValueError, match=r"shaped \[3,H,W\]"):
        _sample(executor, T2V_REQUEST, conditioning_images=[image[:, :16]])


# ---- two-rank CPU gloo scenarios of the executor's multi-rank behaviour (RF-031-a step 2) ----
#
# One spawned two-rank session runs every scenario below (the fixed cost is the two children importing the
# stack, not the 4-step sampling); each node reads its scenario from the per-rank JSON reports. Every rank
# builds the same fake network with a 2-rank CPU mesh and a single-process reference executor with no mesh,
# so the oracle of every scenario is the single-process latent of the identical request.

_TWO_RANK_SCENARIOS: dict[str, dict[str, Any]] = {
    "t2i": {"mesh": "cfgp2", "request": T2I_REQUEST},
    "t2v": {"mesh": "cfgp2", "request": T2V_REQUEST},
    "guidance_interval": {"mesh": "cfgp2", "request": T2I_REQUEST, "inner_interval": True},
    "two_prompts": {"mesh": "cfgp2", "request": dict(prompts=["a cat", "a dog running"], seed=[7, 11], num_frames=1)},
    "guidance_one": {"mesh": "cfgp2", "request": T2I_REQUEST, "guidance": 1.0},
    "normalize_cfg": {"mesh": "cfgp2", "request": T2V_REQUEST, "normalize_cfg": True},
    "seed_cfgp2": {"mesh": "cfgp2", "request": T2I_REQUEST, "rank1_seed": [8]},
    "seed_cp2": {"mesh": "cp2", "request": T2I_REQUEST, "rank1_seed": [8]},
    "batched_cfg_cfgp2": {"mesh": "cfgp2", "request": T2I_REQUEST, "use_batched_cfg": True},
}


def _parallel_dims(mesh: str) -> ParallelDims:
    """A 2-rank inference mesh on the current gloo group: ``cp2`` (cp 2, cfgp 1) or ``cfgp2`` (cp 1, cfgp 2)."""
    cp, cfgp = (2, 1) if mesh == "cp2" else (1, 2)
    dims = ParallelDims(world_size=2, dp_shard=1, dp_replicate=2, cp=cp, cfgp=cfgp, enable_inference_mode=True)
    dims.build_meshes(device_type="cpu")
    return dims


def _two_rank_executor_worker(rank: int, directory: str) -> None:
    """Run every scenario on one of two gloo ranks; the collectives are observed by reassigning their names."""
    root = Path(directory)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    report: dict[str, Any] = {"rank": rank, "scenarios": {}}
    real_exchange, real_broadcast = torch.distributed.batch_isend_irecv, torch.distributed.broadcast
    try:
        reference = _build_executor(root / f"reference-{rank}")  # single process: the network has no mesh
        _sample(reference, T2I_REQUEST, guidance=1.0)
        timesteps = [timestep for _, timestep in reference.pipeline.net.calls]  # the UniPC schedule, descending
        for name, scenario in _TWO_RANK_SCENARIOS.items():
            item: dict[str, Any] = {}
            report["scenarios"][name] = item
            try:
                options = dict(COMMON) | dict(scenario["request"])
                if "guidance" in scenario:
                    options["guidance"] = scenario["guidance"]
                if "normalize_cfg" in scenario:
                    options["normalize_cfg"] = scenario["normalize_cfg"]
                if scenario.get("inner_interval"):
                    # Open interval holding exactly the two middle timesteps: steps 0 and 3 are unguided.
                    options["guidance_interval"] = (timesteps[3], timesteps[0])
                reference_options = dict(options)
                if rank == 1 and "rank1_seed" in scenario:
                    options["seed"] = scenario["rank1_seed"]
                if "use_batched_cfg" in scenario:
                    # The single-process reference stays sequential: the flag must be inert under cfgp 2.
                    options["use_batched_cfg"] = scenario["use_batched_cfg"]
                prompts, reference_prompts = options.pop("prompts"), reference_options.pop("prompts")
                reference.pipeline.net.calls.clear()
                expected = reference.generate_latents(reference_prompts, **reference_options)
                reference_calls = list(reference.pipeline.net.calls)
                # Branch labels by packed text length: the reference's first forward is conditional and the
                # unconditional forward of the same request packs a different number of text ids.
                labels = {reference_calls[0][0]: "cond"}
                for length, _ in reference_calls:
                    labels.setdefault(length, "uncond")
                net = _Denoiser()
                net.parallel_dims = dims = _parallel_dims(scenario["mesh"])
                executor = build_mot_inference_executor(
                    net, _VideoTokenizer(), _TextTokenizer(), _snapshot(root / f"{name}-{rank}")
                )
                exchanges: list[dict[str, Any]] = []
                broadcasts: list[dict[str, Any]] = []

                def group_label(group: Any) -> str:
                    """Which process group a collective used: the mesh's cfgp or cp group, the world group, or another."""
                    if dims.cfgp_enabled and group is dims.cfgp_mesh.get_group():
                        return "cfgp"
                    if dims.cp_enabled and group is dims.cp_mesh.get_group():
                        return "cp"
                    return "world" if group is dist.group.WORLD else "other"

                def spy_exchange(ops: list[Any]) -> list[Any]:
                    exchanges.append(
                        {
                            "ops": len(ops),
                            "kinds": [op.op.__name__ for op in ops],
                            "groups": [group_label(op.group) for op in ops],
                            "group_peers": [op.group_peer for op in ops],
                            "after_forward": len(net.calls),
                        }
                    )
                    return real_exchange(ops)

                def spy_broadcast(tensor: torch.Tensor, *values: Any, **options: Any) -> Any:
                    group = options.get("group")
                    record = {
                        "forwards_before": len(net.calls),
                        "group": group_label(group),
                        "group_size": dist.get_world_size(group),
                        "group_src": options.get("group_src"),
                        "sent": tensor.tolist(),
                    }
                    broadcasts.append(record)
                    result = real_broadcast(tensor, *values, **options)
                    record["value"] = tensor.tolist()
                    return result

                torch.distributed.batch_isend_irecv = spy_exchange
                torch.distributed.broadcast = spy_broadcast
                try:
                    latents = executor.generate_latents(prompts, **options)
                finally:
                    torch.distributed.batch_isend_irecv = real_exchange
                    torch.distributed.broadcast = real_broadcast
                item.update(
                    forwards=len(net.calls),
                    reference_forwards=len(reference_calls),
                    labels=[labels.get(length, f"unknown-{length}") for length, _ in net.calls],
                    exchanges=exchanges,
                    broadcasts=broadcasts,
                    shapes=[list(value.shape) for value in latents],
                    latents=[value.flatten().tolist() for value in latents],
                    equal=all(torch.equal(value, other) for value, other in zip(latents, expected, strict=True)),
                )
            except Exception as error:  # recorded per scenario so the owning node reports it
                item["error"] = f"{type(error).__name__}: {error}"
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def two_rank_reports(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any]]:
    """The per-rank reports of one two-rank gloo session over every scenario."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    root = tmp_path_factory.mktemp("two-rank-executor")
    context = mp.spawn(_two_rank_executor_worker, args=(str(root),), nprocs=2, join=False)
    try:
        # Two children import the stack and run eight 4-step scenarios; the deadline leaves room for a
        # 4x slower CI runner under the first requesting node's timeout(240).
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("The two-rank executor scenarios did not complete within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = [json.loads((root / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert [report["rank"] for report in reports] == [0, 1]
    return reports[0], reports[1]


def _scenario(reports: tuple[dict[str, Any], dict[str, Any]], name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    items = tuple(report["scenarios"][name] for report in reports)
    assert [item.get("error") for item in items] == [None, None], items
    return items  # type: ignore[return-value]


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "name,reference", [("t2i", REFERENCE_T2I_LATENT), ("t2v", REFERENCE_T2V_LATENT)], ids=["t2i", "t2v"]
)
def test_cfg_parallel_two_ranks_reproduce_the_single_process_latents(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]], name: str, reference: list[float]
) -> None:
    steps = COMMON["num_steps"]
    for rank, item in enumerate(_scenario(two_rank_reports, name)):
        assert item["equal"] is True  # torch.equal against the single-process latent of the same request
        torch.testing.assert_close(
            torch.tensor(item["latents"][0]), torch.tensor(reference), rtol=0.0, atol=REFERENCE_ATOL
        )
        # One forward per step on each rank instead of two: rank 0 the conditional, rank 1 the unconditional.
        assert item["forwards"] == steps and item["reference_forwards"] == 2 * steps
        assert item["labels"] == ["cond" if rank == 0 else "uncond"] * steps
        # One exchange of one isend and one irecv per guided step, right after that step's forward; every
        # operation addresses the CFG-parallel peer (group rank 1 - cfgp_rank) on the group the mesh resolves for
        # cfgp. On this 2-rank mesh that group is torch's default group (DeviceMesh reuses it for a dimension that
        # spans the world), so an exchange issued on the world group with the global peer is not distinguishable
        # here; GPU round 2 (dp2 cp2 cfgp2, cfgp groups {0,2}/{1,3}) is the oracle for that.
        assert [(e["ops"], e["kinds"], e["after_forward"]) for e in item["exchanges"]] == [
            (2, ["isend", "irecv"], step + 1) for step in range(steps)
        ]
        assert [(e["groups"], e["group_peers"]) for e in item["exchanges"]] == [
            (["cfgp", "cfgp"], [1 - rank, 1 - rank]) for _ in range(steps)
        ]
        # The seeds are broadcast once, on the cfgp group (the cp group is not enabled on this mesh).
        assert [(b["group"], b["group_size"], b["group_src"], b["forwards_before"]) for b in item["broadcasts"]] == [
            ("cfgp", 2, 0, 0)
        ]


@pytest.mark.timeout(240)
def test_cfg_parallel_guidance_interval_exchanges_only_on_guided_steps(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    rank0, rank1 = _scenario(two_rank_reports, "guidance_interval")
    for item in (rank0, rank1):
        assert item["equal"] is True
        assert item["forwards"] == steps and item["reference_forwards"] == steps + 2
        assert [e["after_forward"] for e in item["exchanges"]] == [2, 3]  # the two guided (middle) steps only
    assert rank0["labels"] == ["cond"] * steps
    assert rank1["labels"] == ["cond", "uncond", "uncond", "cond"]


@pytest.mark.timeout(240)
def test_cfg_parallel_exchanges_every_sample_of_a_prompt_batch(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    for rank, item in enumerate(_scenario(two_rank_reports, "two_prompts")):
        assert item["equal"] is True and item["shapes"] == [[1, 2, 1, 2, 2], [1, 2, 1, 2, 2]]
        assert item["forwards"] == steps and item["labels"] == ["cond" if rank == 0 else "uncond"] * steps
        assert [(e["ops"], e["kinds"]) for e in item["exchanges"]] == [(4, ["isend", "irecv"] * 2)] * steps
        assert all(e["groups"] == ["cfgp"] * 4 and e["group_peers"] == [1 - rank] * 4 for e in item["exchanges"])


@pytest.mark.timeout(240)
def test_cfg_parallel_without_guidance_issues_no_exchange(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    for item in _scenario(two_rank_reports, "guidance_one"):
        assert item["equal"] is True and item["exchanges"] == []
        assert item["forwards"] == item["reference_forwards"] == steps and item["labels"] == ["cond"] * steps


@pytest.mark.timeout(240)
def test_cfg_parallel_normalize_cfg_reproduces_the_single_process_latents(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    for rank, item in enumerate(_scenario(two_rank_reports, "normalize_cfg")):
        # The normalisation is applied per rank to the exchanged (conditional, unconditional) pair, so both ranks
        # reproduce the single-process latent of the same normalize_cfg request bit for bit.
        assert item["equal"] is True
        assert item["forwards"] == steps and item["reference_forwards"] == 2 * steps
        assert item["labels"] == ["cond" if rank == 0 else "uncond"] * steps and len(item["exchanges"]) == steps
        # The flag was in effect: the result is not the plain-CFG latent of the same request.
        assert not torch.allclose(
            torch.tensor(item["latents"][0]), torch.tensor(REFERENCE_T2V_LATENT), rtol=0.0, atol=REFERENCE_ATOL
        )


@pytest.mark.timeout(240)
@pytest.mark.parametrize("mesh", ["cp2", "cfgp2"])
def test_seed_follows_group_rank_zero(two_rank_reports: tuple[dict[str, Any], dict[str, Any]], mesh: str) -> None:
    steps = COMMON["num_steps"]
    rank0, rank1 = _scenario(two_rank_reports, f"seed_{mesh}")
    for item in (rank0, rank1):
        # Rank 1 was called with seed [8]; both ranks return the single-process latent of rank 0's seed [7]. The
        # broadcast runs on the group of the enabled mesh axis: the cp group under cp 2, the cfgp group under cfgp 2
        # (the original broadcasts over the CP group and then over the CFG-parallel group).
        assert item["equal"] is True
        torch.testing.assert_close(
            torch.tensor(item["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
        )
        assert [
            (b["group"], b["group_size"], b["group_src"], b["forwards_before"], b["value"]) for b in item["broadcasts"]
        ] == [("cp" if mesh == "cp2" else "cfgp", 2, 0, 0, [7])]
        if mesh == "cp2":  # no CFG-parallel pair: both branches run locally, nothing is exchanged
            assert item["forwards"] == 2 * steps and item["exchanges"] == []
        else:
            assert item["forwards"] == steps and len(item["exchanges"]) == steps
    assert rank0["broadcasts"][0]["sent"] == [7] and rank1["broadcasts"][0]["sent"] == [8]


@pytest.mark.timeout(240)
def test_cfg_parallel_takes_precedence_over_batched_cfg(
    two_rank_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    for rank, item in enumerate(_scenario(two_rank_reports, "batched_cfg_cfgp2")):
        # ``use_batched_cfg`` is ignored under cfgp 2: the split pair runs one single-branch forward per step
        # (a doubled forward would pack both prompts' text and carry an unknown label) and exchanges as before.
        assert item["equal"] is True
        torch.testing.assert_close(
            torch.tensor(item["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
        )
        assert item["forwards"] == steps and item["reference_forwards"] == 2 * steps
        assert item["labels"] == ["cond" if rank == 0 else "uncond"] * steps
        assert [(e["ops"], e["kinds"], e["after_forward"]) for e in item["exchanges"]] == [
            (2, ["isend", "irecv"], step + 1) for step in range(steps)
        ]


# ---- RF-031-b: per-sample geometry, batched CFG and the FSDP shard-group alignment of the executor ----


class _PerSampleDenoiser(_Denoiser):
    """``_Denoiser`` whose text offset is each sample's own, so a packed sample equals its single-sample run.

    The module-level fake sums the text ids of the whole pack, which couples the samples of a batch
    in a way the real network does not (every sample attends to its own caption only). This variant
    keeps the recorded forwards and the velocity formula and derives the offset per sample from the
    packer's per-sample caption lengths.
    """

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
        assert packed_seq.vision is not None
        self.calls.append((int(packed_seq.text_ids.shape[0]), float(packed_seq.vision.timesteps.flatten()[0])))
        lengths = [sum(caption_lengths) for caption_lengths in packed_seq.text_caption_lens]  # one per sample
        assert sum(lengths) == int(packed_seq.text_ids.shape[0]) and len(lengths) == len(packed_seq.vision.tokens)
        offsets = [ids.sum().float() * 0.001 for ids in torch.split(packed_seq.text_ids, lengths)]  # [] each
        return {
            "preds_vision": [
                value.squeeze(0) * self.scale + offset
                for value, offset in zip(packed_seq.vision.tokens, offsets, strict=True)
            ]
        }  # [C,T,h,w]


GEOMETRY_PROMPTS, GEOMETRY_SEEDS = ["a cat", "a dog running"], [7, 11]
GEOMETRY: dict[str, list[Any]] = dict(height=[32, 32], width=[32, 48], num_frames=[5, 9], fps=[24.0, 16.0])


def test_per_sample_geometry_reproduces_each_single_sample_run(tmp_path: Path) -> None:
    executor = build_mot_inference_executor(
        _PerSampleDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    options = dict(num_steps=COMMON["num_steps"], guidance=COMMON["guidance"])
    batch = executor.generate_latents(GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **GEOMETRY, **options)
    assert [tuple(latent.shape) for latent in batch] == [(1, 2, 2, 2, 2), (1, 2, 3, 2, 3)]
    assert _forward_count(executor) == 2 * COMMON["num_steps"]
    for index, latent in enumerate(batch):
        single = dict(prompts=[GEOMETRY_PROMPTS[index]], seed=[GEOMETRY_SEEDS[index]])
        geometry = {name: values[index] for name, values in GEOMETRY.items()}
        assert torch.equal(latent, _sample(executor, single, **geometry, **options))
    # The scalar form and the per-prompt list form of a homogeneous batch are the same request.
    scalar = executor.generate_latents(
        GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, height=32, width=32, num_frames=5, fps=24.0, **options
    )
    listed = executor.generate_latents(
        GEOMETRY_PROMPTS,
        seed=GEOMETRY_SEEDS,
        height=[32, 32],
        width=[32, 32],
        num_frames=[5, 5],
        fps=[24.0, 24.0],
        **options,
    )
    assert all(torch.equal(value, other) for value, other in zip(scalar, listed, strict=True))
    assert not torch.equal(scalar[1], batch[1])  # the second sample's own geometry differs from the homogeneous one


def test_geometry_lists_match_the_batch_and_images_do_not_mix_with_videos(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    scalar_geometry = dict(height=32, width=32, num_frames=5, fps=24.0)
    with pytest.raises(ValueError, match="must not mix single-frame"):
        executor.generate_latents(
            GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **(scalar_geometry | {"num_frames": [1, 5]}), num_steps=4
        )
    for name, value in scalar_geometry.items():
        for wrong in ([value], [value, value, value]):
            with pytest.raises(ValueError, match=f"{name} must be one value or one per prompt"):
                executor.generate_latents(
                    GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **(scalar_geometry | {name: wrong}), num_steps=4
                )
    # A one-prompt batch accepts the one-entry list form.
    (latent,) = executor.generate_latents(
        ["a cat"], seed=[7], height=[32], width=[32], num_frames=[1], fps=[24.0], num_steps=4
    )
    assert torch.equal(latent, _sample(executor, T2I_REQUEST))


def test_batched_cfg_runs_one_doubled_forward_per_guided_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    pipeline = executor.pipeline
    steps = COMMON["num_steps"]
    cond_tokens = [pipeline.tokenize_caption(prompt) for prompt in GEOMETRY_PROMPTS]
    uncond_tokens = [pipeline.tokenize_caption("") for _ in GEOMETRY_PROMPTS]
    assert cond_tokens != uncond_tokens
    calls: list[dict[str, Any]] = []
    real_velocity = pipeline._velocity

    def spy_velocity(
        noise: list[torch.Tensor], timestep: torch.Tensor, text: list[list[int]], plans: Any, data: Any
    ) -> Any:
        calls.append(
            {
                "items": len(noise),
                "timesteps": timestep.flatten().tolist(),
                "text": [list(ids) for ids in text],
                "plans": len(plans),
                "batch_size": data.batch_size,
                "clean_items": len(data.x0_tokens_vision),
                "fps": data.fps_vision.tolist(),
                "items_per_sample": data.num_vision_items_per_sample,
            }
        )
        return real_velocity(noise, timestep, text, plans, data)

    monkeypatch.setattr(pipeline, "_velocity", spy_velocity)
    request = dict(seed=GEOMETRY_SEEDS, height=32, width=32, num_frames=1, fps=24.0, num_steps=steps)
    pipeline.net.calls.clear()
    batched = executor.generate_latents(GEOMETRY_PROMPTS, **request, guidance=1.5, use_batched_cfg=True)
    # One denoiser forward per guided step carrying both branches: 2N streams, the conditional samples first.
    assert len(calls) == steps and _forward_count(executor) == steps
    count = len(GEOMETRY_PROMPTS)
    for call in calls:
        assert call["items"] == call["plans"] == call["batch_size"] == call["clean_items"] == 2 * count
        assert call["text"] == cond_tokens + uncond_tokens
        assert len(call["timesteps"]) == 2 * count and len(set(call["timesteps"])) == 1
        assert call["fps"] == [24.0] * (2 * count) and call["items_per_sample"] is None
    first_timesteps = [call["timesteps"][0] for call in calls]
    assert first_timesteps == sorted(first_timesteps, reverse=True) and len(set(first_timesteps)) == steps
    assert [tuple(latent.shape) for latent in batched] == [(1, 2, 1, 2, 2)] * count
    assert all(torch.isfinite(latent).all() for latent in batched)
    # Without guidance there is nothing to batch: one conditional forward of N streams per step.
    calls.clear()
    pipeline.net.calls.clear()
    unguided = executor.generate_latents(GEOMETRY_PROMPTS, **request, guidance=1.0, use_batched_cfg=True)
    assert len(calls) == steps and _forward_count(executor) == steps
    assert all(call["items"] == count and call["text"] == cond_tokens for call in calls)
    assert not torch.equal(unguided[0], batched[0])


# One more spawned two-rank gloo session: a ``dp_shard`` 2 mesh (the FSDP shard group of a replica) whose two
# ranks hold DIFFERENT requests, as two replicas of the original throughput preset do. Every scenario records
# the shard group's collectives (op, group, dtype, value sent and after, forwards so far), every ``_velocity`` call's
# stream count and the forwards, and compares each rank's latents with its own single-process run.

_SHARD_GROUP_SCENARIOS: dict[str, dict[str, dict[str, Any]]] = {
    "num_steps": {"rank0": {"num_steps": 4}, "rank1": {"num_steps": 2}},
    "guidance": {"rank0": {"guidance": 1.5}, "rank1": {"guidance": 1.0}},
    "interval_rank0": {"rank0": {"guidance_interval": "inner"}, "rank1": {"guidance": 1.0}},
    "interval_both": {"rank0": {"guidance_interval": "inner"}, "rank1": {"guidance_interval": "tail"}},
    "batched_cfg": {"rank0": {"use_batched_cfg": True}, "rank1": {"use_batched_cfg": True}},
}


def _two_rank_shard_group_worker(rank: int, directory: str) -> None:
    """Run every shard-group scenario on one of two gloo ranks of a ``dp_shard`` 2 mesh with per-rank requests."""
    root = Path(directory)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    report: dict[str, Any] = {"rank": rank, "scenarios": {}}
    real_all_reduce = torch.distributed.all_reduce
    real_all_gather = torch.distributed.all_gather
    try:
        # Single process: the network has no mesh. The per-sample fake equals the module fake for every one-sample
        # pack, and the doubled pack of the batched_cfg scenario then equals its sequential run (REFERENCE_T2I_LATENT).
        reference = build_mot_inference_executor(
            _PerSampleDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(root / f"reference-{rank}")
        )
        _sample(reference, T2I_REQUEST, guidance=1.0)
        timesteps = [timestep for _, timestep in reference.pipeline.net.calls]  # the UniPC schedule, descending
        # Open intervals holding exactly the two middle timesteps (steps 1 and 2) or the two last ones (2 and 3).
        intervals = {"inner": (timesteps[3], timesteps[0]), "tail": (min(timesteps) - 1.0, timesteps[1])}
        chat = _TextTokenizer()
        conditional_length = reference.pipeline.net.calls[0][0]
        negative_length = conditional_length - (
            len(chat.apply_chat_template([{"role": "user", "content": T2I_REQUEST["prompts"][0]}]))
            - len(chat.apply_chat_template([{"role": "user", "content": ""}]))
        )
        labels = {conditional_length: "cond", negative_length: "uncond"}
        for name, scenario in _SHARD_GROUP_SCENARIOS.items():
            item: dict[str, Any] = {}
            report["scenarios"][name] = item
            try:
                options = dict(COMMON) | dict(T2I_REQUEST) | dict(scenario[f"rank{rank}"])
                if isinstance(options.get("guidance_interval"), str):
                    options["guidance_interval"] = intervals[options["guidance_interval"]]
                prompts = options.pop("prompts")
                reference.pipeline.net.calls.clear()
                expected = reference.generate_latents(prompts, **options)  # this rank's request, single process
                reference_calls = list(reference.pipeline.net.calls)
                net = _PerSampleDenoiser()
                net.parallel_dims = dims = ParallelDims(
                    world_size=2, dp_shard=2, dp_replicate=1, cp=1, cfgp=1, enable_inference_mode=True
                )
                dims.build_meshes(device_type="cpu")
                executor = build_mot_inference_executor(
                    net, _VideoTokenizer(), _TextTokenizer(), _snapshot(root / f"{name}-{rank}")
                )
                reductions: list[dict[str, Any]] = []
                velocity_items: list[int] = []

                def group_label(group: Any) -> str:
                    if dims.dp_shard_enabled and group is dims.dp_shard_mesh.get_group():
                        return "dp_shard"
                    return "world" if group is dist.group.WORLD else "other"

                def spy_all_reduce(
                    tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None, async_op: bool = False
                ) -> Any:
                    record = {
                        "op": {dist.ReduceOp.MAX: "MAX", dist.ReduceOp.MIN: "MIN"}.get(op, str(op)),
                        "group": group_label(group),
                        "group_size": dist.get_world_size(group),
                        "dtype": str(tensor.dtype),
                        "sent": tensor.tolist(),
                        "forwards_before": len(net.calls),
                    }
                    result = real_all_reduce(tensor, op=op, group=group, async_op=async_op)
                    record["value"] = tensor.tolist()
                    reductions.append(record)
                    return result

                def spy_all_gather(
                    tensors: list[torch.Tensor], tensor: torch.Tensor, group: Any = None, async_op: bool = False
                ) -> Any:
                    record = {
                        "op": "GATHER",
                        "group": group_label(group),
                        "group_size": dist.get_world_size(group),
                        "dtype": str(tensor.dtype),
                        "sent": tensor.tolist(),
                        "forwards_before": len(net.calls),
                    }
                    result = real_all_gather(tensors, tensor, group=group, async_op=async_op)
                    record["value"] = [value.tolist() for value in tensors]
                    reductions.append(record)
                    return result

                real_velocity = executor.pipeline._velocity

                def spy_velocity(noise: list[torch.Tensor], *arguments: Any) -> Any:
                    velocity_items.append(len(noise))
                    return real_velocity(noise, *arguments)

                executor.pipeline._velocity = spy_velocity
                torch.distributed.all_reduce = spy_all_reduce
                torch.distributed.all_gather = spy_all_gather
                try:
                    latents = executor.generate_latents(prompts, **options)
                finally:
                    torch.distributed.all_reduce = real_all_reduce
                    torch.distributed.all_gather = real_all_gather
                item.update(
                    forwards=len(net.calls),
                    reference_forwards=len(reference_calls),
                    labels=[labels.get(length, f"unknown-{length}") for length, _ in net.calls],
                    timesteps=[timestep for _, timestep in net.calls],
                    reference_timesteps=[timestep for _, timestep in reference_calls],
                    reductions=reductions,
                    velocity_items=velocity_items,
                    shapes=[list(value.shape) for value in latents],
                    latents=[value.flatten().tolist() for value in latents],
                    equal=all(torch.equal(value, other) for value, other in zip(latents, expected, strict=True)),
                )
            except Exception as error:  # recorded per scenario so the owning node reports it
                item["error"] = f"{type(error).__name__}: {error}"
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def shard_group_reports(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any]]:
    """The per-rank reports of one two-rank gloo session over every shard-group scenario."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    root = tmp_path_factory.mktemp("two-rank-shard-group")
    context = mp.spawn(_two_rank_shard_group_worker, args=(str(root),), nprocs=2, join=False)
    try:
        # The fixed cost is the two children importing the stack; the five scenarios sample 4 steps each.
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("The two-rank shard-group scenarios did not complete within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = [json.loads((root / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert [report["rank"] for report in reports] == [0, 1]
    return reports[0], reports[1]


def _gathers(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The per-call ``SamplingAlignment.step`` gathers, the final all-done one included."""
    return [record for record in item["reductions"] if record["op"] == "GATHER"]


def _step_pattern(item: dict[str, Any]) -> list[int]:
    """Forwards per ``velocity_fn`` call (real steps, then padding calls) from the per-call gathers.

    The last gather is the one in which every rank reports its solver done: that call runs no forward.
    """
    starts = [record["forwards_before"] for record in _gathers(item)]
    pattern = [after - before for before, after in zip(starts, [*starts[1:], item["forwards"]], strict=True)]
    assert pattern[-1] == 0
    return pattern[:-1]


def _sent_guided(item: dict[str, Any]) -> list[int]:
    """This rank's own guidance need per velocity call (the final all-done gather excluded)."""
    return [record["sent"][0] for record in _gathers(item)[:-1]]


def _agreed_guided(item: dict[str, Any]) -> list[int]:
    """Whether any shard rank needed guidance per velocity call (the final all-done gather excluded)."""
    return [int(any(row[0] for row in record["value"])) for record in _gathers(item)[:-1]]


def _local_pattern(timesteps: list[float]) -> list[int]:
    """Forwards per solver step of a single-process run: consecutive forwards at one timestep belong to one step."""
    pattern: list[int] = []
    previous = None
    for timestep in timesteps:
        if timestep == previous:
            pattern[-1] += 1
        else:
            pattern.append(1)
            previous = timestep
    return pattern


@pytest.mark.timeout(240)
def test_shard_group_pads_the_shorter_solver_run_with_discarded_calls(
    shard_group_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    rank0, rank1 = _scenario(shard_group_reports, "num_steps")
    for item in (rank0, rank1):
        # Both ranks issue the same forwards: 4 guided steps on rank 0, 2 guided steps + 2 padding calls on rank 1,
        # whose latents are nevertheless its own 2-step single-process result (the padding output is discarded).
        assert item["equal"] is True
        assert item["forwards"] == 2 * steps and _step_pattern(item) == [2] * steps
        assert item["labels"] == ["cond", "uncond"] * steps
        # One int32 request MIN (schedule, batched CFG, CFG parallelism, sampling calls) on the dp_shard group before
        # any forward, then one int32 gather per
        # velocity_fn call (padding calls included) and the final gather in which both ranks report done.
        assert [
            (r["op"], r["group"], r["group_size"], r["dtype"], r["forwards_before"]) for r in item["reductions"]
        ] == [
            ("MIN", "dp_shard", 2, "torch.int32", 0),
            *[("GATHER", "dp_shard", 2, "torch.int32", 2 * step) for step in range(steps + 1)],
        ]
        assert _agreed_guided(item) == [1] * steps
    # [guided, postprocess forwards, padding, refused]: rank 1 pads from its third call on, reporting the guidance of
    # the guided call it repeats.
    assert [r["sent"] for r in _gathers(rank0)] == [[1, 0, 0, 0]] * steps + [[1, 0, 1, 0]]
    assert [r["sent"] for r in _gathers(rank1)] == [[1, 0, 0, 0]] * 2 + [[1, 0, 1, 0]] * 3
    assert rank0["reference_forwards"] == 2 * steps and rank1["reference_forwards"] == 4
    torch.testing.assert_close(
        torch.tensor(rank0["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
    )
    # Rank 1: its two real steps at the descending 2-step schedule, then the padding calls repeating its last call.
    real, padding = rank1["timesteps"][:4], rank1["timesteps"][4:]
    assert real == rank1["reference_timesteps"] and real[0] > real[2]
    assert real == [real[0], real[0], real[2], real[2]] and padding == [real[2]] * 4
    assert not torch.allclose(
        torch.tensor(rank1["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
    )


@pytest.mark.timeout(240)
def test_shard_group_forces_the_guided_pair_on_an_unguided_rank(
    shard_group_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    rank0, rank1 = _scenario(shard_group_reports, "guidance")
    for item in (rank0, rank1):
        assert item["equal"] is True
        assert item["forwards"] == 2 * steps and _step_pattern(item) == [2] * steps
        assert item["labels"] == ["cond", "uncond"] * steps
        assert _agreed_guided(item) == [1] * steps
    assert _sent_guided(rank0) == [1] * steps
    assert _sent_guided(rank1) == [0] * steps
    # Rank 1 (guidance 1.0) ran the unconditional forward for its peer but returned its conditional velocities:
    # its latents are its own unguided single-process result, not the guided one.
    assert rank1["reference_forwards"] == steps
    torch.testing.assert_close(
        torch.tensor(rank0["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
    )
    assert not torch.allclose(
        torch.tensor(rank1["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
    )


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "name,local1,expected",
    [("interval_rank0", [1, 1, 1, 1], [1, 2, 2, 1]), ("interval_both", [1, 1, 2, 2], [1, 2, 2, 2])],
    ids=["rank0-interval-rank1-unguided", "rank0-inner-rank1-tail"],
)
def test_shard_group_step_pattern_is_the_max_of_both_ranks(
    shard_group_reports: tuple[dict[str, Any], dict[str, Any]], name: str, local1: list[int], expected: list[int]
) -> None:
    rank0, rank1 = _scenario(shard_group_reports, name)
    assert _local_pattern(rank0["reference_timesteps"]) == [1, 2, 2, 1]
    assert _local_pattern(rank1["reference_timesteps"]) == local1
    for item, local in ((rank0, [1, 2, 2, 1]), (rank1, local1)):
        assert item["equal"] is True
        assert _step_pattern(item) == expected
        assert _sent_guided(item) == [int(n == 2) for n in local]
        assert _agreed_guided(item) == [int(n == 2) for n in expected]
    assert rank1["labels"] == [label for n in expected for label in (["cond", "uncond"] if n == 2 else ["cond"])]


@pytest.mark.timeout(240)
def test_shard_group_batched_cfg_issues_one_doubled_forward_per_guided_step(
    shard_group_reports: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    steps = COMMON["num_steps"]
    rank0, rank1 = _scenario(shard_group_reports, "batched_cfg")
    for item in (rank0, rank1):
        # One forward of 2N streams per guided step on every shard rank; the latents equal the rank's own
        # single-process batched run.
        assert item["equal"] is True
        assert item["forwards"] == item["reference_forwards"] == steps
        assert item["velocity_items"] == [2] * steps and _step_pattern(item) == [1] * steps
        # Schedule allowed, batched, no split, one sampling call ([calls, -calls]).
        assert item["reductions"][0]["op"] == "MIN" and item["reductions"][0]["value"] == [1, 1, 0, 1, -1]
        assert _agreed_guided(item) == [1] * steps
    assert rank0["forwards"] == rank1["forwards"] and rank0["velocity_items"] == rank1["velocity_items"]
    assert torch.equal(torch.tensor(rank0["latents"][0]), torch.tensor(rank1["latents"][0]))
    # The batched latent is the sequential CFG latent: rank 0 runs the recorded T2I request.
    torch.testing.assert_close(
        torch.tensor(rank0["latents"][0]), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
    )
