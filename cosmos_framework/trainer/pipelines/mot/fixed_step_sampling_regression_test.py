# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU numerics of distilled fixed-step sampling through ``MoTPipelineExecutor.generate_latents``.

The same tiny deterministic denoiser, stride-16 fake video tokenizer and fake chat
tokenizer as the shared executor's UniPC path are composed through
``build_mot_inference_executor``; only the owned pipeline config differs
(``fixed_step_sampler_config`` set to the published Super 4Step schedule). The
reference latents and call traces guard the fixed-step policy that the original
inference entry point applied: one velocity forward per schedule step, text CFG
disabled (guidance forced to 1.0), the request's ``num_steps``/``shift`` ignored
and the clean conditioning entries re-imposed after every step.
"""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.config import FixedStepSamplerConfig, MoTPipelineConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Published Super 4Step distilled schedule (the solver appends the terminal 0.0).
SUPER_4STEP_T_LIST = [1.0, 0.9375, 0.8333333333333334, 0.625]

# Reference latents for the requests below, produced by this file's own fixtures on
# CPU (initial noise from ``np.random.RandomState(seed)``; fresh per-step noise from
# ``torch.manual_seed``). They are compared with ``torch.testing.assert_close`` at
# float32 tolerances instead of by byte digest, so the different BLAS/FMA paths of
# x86 CI runners and aarch64 login nodes agree while any real numerical change
# (beyond float32 rounding) still fails. To regenerate after an intended change,
# print ``latent.double().flatten().tolist()`` for each request and replace.
REFERENCE_FIXED_STEP_T2I = [
    0.036191411316394806,
    0.7334657907485962,
    -0.026986993849277496,
    0.1983993798494339,
    0.5842112302780151,
    -0.02759728580713272,
    0.1169407069683075,
    0.13008791208267212,
]
REFERENCE_FIXED_STEP_T2V = [
    0.02278442680835724,
    0.03724712133407593,
    0.7585102915763855,
    -0.3604460060596466,
    -0.29791903495788574,
    -1.0426387786865234,
    -0.8601937294006348,
    -0.2034129947423935,
    -0.45416897535324097,
    0.23584908246994019,
    0.6616156101226807,
    -0.43515631556510925,
    -0.2902178168296814,
    -0.1522943079471588,
    -0.41752350330352783,
    1.0296692848205566,
]
# The UniPC path must stay numerically unchanged by the fixed-step dispatch; these
# are the same fixtures without a fixed-step config.
REFERENCE_UNIPC_T2I = [
    1.3052841424942017,
    -0.4445471465587616,
    -0.03983740136027336,
    0.2642044723033905,
    -0.70662921667099,
    -0.06479278206825256,
    -0.06719135493040085,
    -1.4903149604797363,
]
REFERENCE_UNIPC_T2V = [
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
REFERENCE_RTOL, REFERENCE_ATOL = 1e-5, 2e-6  # same as the UniPC regression test; x86 CI agrees at this level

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
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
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


def _config(snapshot: DiffusersSnapshot, *, fixed_step: bool) -> MoTPipelineConfig:
    """The HF adapter's resolved config, plus the distilled schedule when requested."""
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae, None, precision="float32")
    if fixed_step:
        config.fixed_step_sampler_config = FixedStepSamplerConfig(t_list=list(SUPER_4STEP_T_LIST), sample_type="sde")
    return config


def _build_executor(path: Path, *, fixed_step: bool = True) -> MoTPipelineExecutor:
    """Compose through the public factory with an explicit owned config."""
    snapshot = _snapshot(path)
    return build_mot_inference_executor(
        _Denoiser(), _VideoTokenizer(), _TextTokenizer(), snapshot, config=_config(snapshot, fixed_step=fixed_step)
    )


def _sample(executor: MoTPipelineExecutor, request: dict[str, Any], **overrides: Any) -> torch.Tensor:
    """Run one single-prompt request and return its latent [1,C,T,h,w]."""
    options = COMMON | request | overrides
    options.update(distilled_sampling_options(executor))
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    (latent,) = executor.generate_latents(prompts, **options)  # [1,C,T,h,w]
    return latent


def _assert_matches_reference(latent: torch.Tensor, reference: list[float], label: str) -> None:
    expected = torch.tensor(reference, dtype=torch.float32).reshape(latent.shape)  # [1,C,T,h,w]
    torch.testing.assert_close(
        latent,
        expected,
        rtol=REFERENCE_RTOL,
        atol=REFERENCE_ATOL,
        msg=lambda detail: f"{label} generate_latents numerics changed beyond float32 rounding: {detail}",
    )


def _calls(executor: MoTPipelineExecutor) -> list[tuple[int, float]]:
    return list(executor.pipeline.net.calls)


def _conditional_text_length(prompt: str) -> int:
    return len(_TextTokenizer().apply_chat_template([{"role": "user", "content": prompt}]))


def test_public_composition_selects_the_fixed_step_solver_from_the_owned_config(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    assert type(executor) is MoTPipelineExecutor
    assert executor.pipeline.config.fixed_step_sampler_config.t_list == SUPER_4STEP_T_LIST
    assert type(executor.sampler) is UniPCSampler
    assert type(executor.fixed_step_sampler) is FixedStepSampler
    assert executor.fixed_step_sampler.t_list == SUPER_4STEP_T_LIST + [0.0]
    assert executor.fixed_step_sampler.num_train_timesteps == 1000.0
    assert type(_build_executor(tmp_path / "unipc", fixed_step=False).sampler) is UniPCSampler


def test_training_lifecycle_uses_its_default_unless_fixed_sampling_is_explicit(tmp_path: Path) -> None:
    """The inference request chooses fixed-step; a training owner retains its ordinary
    default and its own guidance unless its caller explicitly supplies the fixed solver."""
    assert type(_build_executor(tmp_path).fixed_step_sampler) is FixedStepSampler
    training = _build_executor(tmp_path / "training")
    training.config = SimpleNamespace(**{**vars(training.config), "enable_inference_mode": False})
    assert type(training.sampler) is UniPCSampler
    _sample(training, T2V_REQUEST)
    assert len(_calls(training)) == 2 * COMMON["num_steps"]
    _sample(training, T2V_REQUEST, sampler=training.fixed_step_sampler, guidance=1.0)
    assert len(_calls(training)) == len(SUPER_4STEP_T_LIST)
    unipc = _build_executor(tmp_path / "unipc", fixed_step=False)
    unipc.config = SimpleNamespace(**{**vars(unipc.config), "enable_inference_mode": False})
    assert type(unipc.sampler) is UniPCSampler


def test_fixed_step_runs_one_forward_per_schedule_step_and_never_runs_cfg(tmp_path: Path) -> None:
    assert _conditional_text_length("a cat") != _conditional_text_length("")
    # The UniPC path with CFG alternates conditional and negative-prompt forwards;
    # it tells the two packed text lengths apart for the same request.
    unipc = _build_executor(tmp_path / "unipc", fixed_step=False)
    _sample(unipc, T2I_REQUEST, guidance=1.5)
    packed_conditional, packed_negative = _calls(unipc)[0][0], _calls(unipc)[1][0]
    assert packed_conditional != packed_negative

    executor = _build_executor(tmp_path)
    latent = _sample(executor, T2I_REQUEST, guidance=1.5)  # [1,C,1,h,w]
    calls = _calls(executor)
    # Exactly len(t_list) velocity forwards (4 for the published Super 4Step schedule),
    # all conditional: guidance is forced to 1.0 so the negative prompt is never run.
    assert len(calls) == len(SUPER_4STEP_T_LIST) == 4
    assert [length for length, _ in calls] == [packed_conditional] * 4
    # The denoiser sees sigma * num_train_timesteps for each configured sigma, in order,
    # as the float32 tensor the solver builds (torch.tensor(sigma * num_train_timesteps)).
    expected_timesteps = [torch.tensor(sigma * 1000.0).item() for sigma in SUPER_4STEP_T_LIST]
    assert [timestep for _, timestep in calls] == expected_timesteps
    # guidance=1.0 and guidance_interval/normalize_cfg make no difference once CFG is disabled.
    assert torch.equal(_sample(executor, T2I_REQUEST, guidance=1.0), latent)
    assert torch.equal(_sample(executor, T2I_REQUEST, guidance=3.0, normalize_cfg=True), latent)
    assert torch.equal(_sample(executor, T2I_REQUEST, guidance=1.5, guidance_interval=(0.0, 2000.0)), latent)
    assert len(_calls(executor)) == 4


def test_cfg_forward_counts_per_sampler(tmp_path: Path) -> None:
    steps = COMMON["num_steps"]
    unipc = _build_executor(tmp_path / "unipc", fixed_step=False)
    _sample(unipc, T2I_REQUEST, guidance=1.5)
    assert len(_calls(unipc)) == 2 * steps
    _sample(unipc, T2I_REQUEST, guidance=1.0)
    assert len(_calls(unipc)) == steps

    fixed = _build_executor(tmp_path / "fixed")
    for guidance in (1.0, 1.5):
        _sample(fixed, T2I_REQUEST, guidance=guidance)
        assert len(_calls(fixed)) == len(SUPER_4STEP_T_LIST)


def test_fixed_step_ignores_the_requested_num_steps_and_shift(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    reference = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    assert torch.equal(_sample(executor, T2V_REQUEST, num_steps=9, shift=3.0), reference)
    assert len(_calls(executor)) == len(SUPER_4STEP_T_LIST)
    assert torch.equal(_sample(executor, T2V_REQUEST, num_steps=1, shift=50.0), reference)
    # Request validation is unchanged: the caller's values must still be positive.
    with pytest.raises(ValueError, match="positive"):
        _sample(executor, T2V_REQUEST, num_steps=0)
    with pytest.raises(ValueError, match="positive"):
        _sample(executor, T2V_REQUEST, shift=0.0)


@pytest.mark.parametrize(
    "request_options,expected_shape,reference",
    [
        (T2I_REQUEST, (1, 2, 1, 2, 2), REFERENCE_FIXED_STEP_T2I),
        (T2V_REQUEST, (1, 2, 2, 2, 2), REFERENCE_FIXED_STEP_T2V),
    ],
    ids=["t2i_1_frame", "t2v_5_frames"],
)
def test_fixed_step_reference_requests_match_reference_latents(
    tmp_path: Path, request_options: dict[str, Any], expected_shape: tuple[int, ...], reference: list[float]
) -> None:
    latent = _sample(_build_executor(tmp_path), request_options)  # [1,C,T,h,w]
    assert tuple(latent.shape) == expected_shape
    assert latent.dtype == torch.float32
    assert torch.isfinite(latent).all()
    _assert_matches_reference(latent, reference, "fixed-step")


@pytest.mark.parametrize(
    "request_options,reference",
    [(T2I_REQUEST, REFERENCE_UNIPC_T2I), (T2V_REQUEST, REFERENCE_UNIPC_T2V)],
    ids=["t2i_1_frame", "t2v_5_frames"],
)
def test_unipc_reference_requests_are_unchanged(
    tmp_path: Path, request_options: dict[str, Any], reference: list[float]
) -> None:
    latent = _sample(_build_executor(tmp_path, fixed_step=False), request_options)  # [1,C,T,h,w]
    _assert_matches_reference(latent, reference, "UniPC")


def test_fixed_step_same_seed_is_bit_identical_and_other_seed_differs(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    first = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    second = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    other = _sample(executor, T2V_REQUEST, seed=[12])  # [1,C,T,h,w]
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    # A fresh executor over fresh fixtures reproduces the same bytes.
    assert torch.equal(_sample(_build_executor(tmp_path / "again"), T2V_REQUEST), first)


def test_fixed_step_image_prefix_conditioning_keeps_the_clean_first_latent_frame_exactly(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    image = torch.linspace(-1.0, 1.0, 3 * 32 * 32).reshape(3, 32, 32)  # [3,H,W]
    clean = _VideoTokenizer().encode(image[None, :, None])  # [1,2,1,h,w]

    unconditioned = _sample(executor, T2V_REQUEST)  # [1,C,T,h,w]
    assert torch.equal(_sample(executor, T2V_REQUEST, conditioning_images=[None]), unconditioned)
    conditioned = _sample(executor, T2V_REQUEST, conditioning_images=[image])  # [1,C,T,h,w]
    assert len(_calls(executor)) == len(SUPER_4STEP_T_LIST)
    assert tuple(conditioned.shape) == (1, 2, 2, 2, 2)
    assert torch.isfinite(conditioned).all()
    # The fixed-step solver re-imposes condition_reference where condition_mask is 1
    # after every step, so the conditioned frame is the encoded clean frame exactly,
    # not merely up to solver rounding; the generated frame is still sampled.
    assert torch.equal(conditioned[:, :, 0], clean[:, :, 0])  # [1,C,h,w]
    assert (unconditioned[:, :, 0] - clean[:, :, 0]).abs().max() > 1e-2
    assert not torch.equal(conditioned[:, :, 0], unconditioned[:, :, 0])
    # The fake denoiser is per-token, so the generated frame cannot depend on the
    # conditioned one; it is still sampled (not clamped) in both runs.
    assert torch.equal(conditioned[:, :, 1], unconditioned[:, :, 1])
    assert (conditioned[:, :, 1] - clean[:, :, 0]).abs().max() > 1e-2


def test_fixed_step_sampling_leaves_the_torch_rng_as_the_solver_left_it(tmp_path: Path) -> None:
    """The solver reseeds the global torch generator per step (``torch.manual_seed(seed + step_idx)`` then ``randn_like``,
    legacy ``diffusion/samplers/fixed_step.py:136-137`` at T, relocated verbatim) and the original inference path restores
    nothing afterwards; the inference route does the same since RF-032-7 S5 (the sampling scope forks the generators for a
    training owner only, VTC-033 / VTC-035). The python and numpy generators are untouched: the solver seeds torch only."""
    executor = _build_executor(tmp_path)
    torch.manual_seed(1234)
    random.seed(5)
    np.random.seed(6)
    torch_before = torch.get_rng_state().clone()
    python_before, numpy_before = random.getstate(), np.random.get_state()
    latent = _sample(executor, T2V_REQUEST)
    assert not torch.equal(torch.get_rng_state(), torch_before)
    # The last reseed is the last step with sigma_next > 0 (the schedule ends in 0.0): seed + 2 for the four-step list,
    # followed by that step's fresh-noise draw over the sample's flat stream.
    after = torch.get_rng_state().clone()
    torch.manual_seed(T2V_REQUEST["seed"][0] + (len(executor.fixed_step_sampler.t_list) - 3))
    torch.randn(latent.numel())
    assert torch.equal(after, torch.get_rng_state())
    assert random.getstate() == python_before
    assert all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(np.random.get_state(), numpy_before, strict=True)
    )


def test_generate_decodes_each_fixed_step_latent(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    options = COMMON | T2V_REQUEST
    options.update(distilled_sampling_options(executor))
    prompts = options.pop("prompts")
    (decoded,) = executor.generate(prompts, **options)
    assert tuple(decoded.shape) == (1, 2, 2, 2, 2)
    assert torch.equal(decoded, _sample(executor, T2V_REQUEST))
