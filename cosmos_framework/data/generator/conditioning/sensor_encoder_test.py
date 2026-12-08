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

"""Unit tests for :class:`SensorEncoder`: unit splitting, balancing, and regrouping.

These need no GPU and no process group: :func:`offload_encode` is monkeypatched so the tests
assert on exactly what the encoder hands the balancer and what it does with the latents that
come back. ``models/mot/vae_load_balance_test.py`` covers the balancer itself -- including a
real 4-GPU run of this whole path against the actual Wan2.2 VAE.
"""

from __future__ import annotations

import os
import tempfile
import traceback
import types
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.data.generator.conditioning import sensor_encoder as sensor_encoder_module
from cosmos_framework.data.generator.conditioning.replica_partition import ReplicaPartitioner
from cosmos_framework.data.generator.conditioning.sensor_encoder import (
    SensorEncoder,
    VisionEncodeUnit,
    normalize_uint8_item,
    regroup_vision_latents,
)


def _encoder(
    *,
    lb_enabled: bool = True,
    benchmarked: bool = True,
    supports_prediction: bool = True,
    encode_fn=None,
) -> SensorEncoder:
    """A real ``SensorEncoder`` over fake collaborators.

    The whole point of the class is that this is all it takes: no model, no config, no
    process group. ``encode_fn`` defaults to the identity so a latent stays traceable back
    to the exact tensor it came from.

    ``supports_prediction=False`` models a tokenizer that never had encode-time prediction
    (flux, uniae, wan2pt1): it carries NEITHER attribute. ``benchmarked=False`` models
    Wan2pt2VAEInterface before compile_encode installed its table.
    """
    if supports_prediction:
        tokenizer = types.SimpleNamespace(encode_seconds_benchmarked=benchmarked)
        # Cost proportional to frames, so a plan depends on real per-unit shape.
        tokenizer.predicted_encode_seconds = lambda t, _h, _w: float(t)
    else:
        tokenizer = types.SimpleNamespace()

    return SensorEncoder(
        tokenizer=tokenizer,
        parallel_dims=types.SimpleNamespace(
            lb_enabled=lb_enabled,
            lb_rank=0,
            lb_size=2,
            lb_mesh=types.SimpleNamespace(get_group=lambda: "lb_group"),
        ),
        encode_fn=encode_fn if encode_fn is not None else (lambda state: state),
        fp32_kwargs={"device": torch.device("cpu"), "dtype": torch.float32},
    )


def _plain_items(count: int = 2, frames: int = 5) -> list[torch.Tensor]:
    """Already-normalized fp32 items, the shape ``get_data_and_condition`` hands over."""
    return [torch.full((1, 3, frames, 8, 8), float(i)) for i in range(count)]


def _multiview_item(num_views: int, frames_per_view: int = 4) -> torch.Tensor:
    """One camera-major uint8 item packing ``num_views`` clips along T."""
    return torch.full((1, 3, num_views * frames_per_view, 8, 8), 255, dtype=torch.uint8)


@pytest.mark.L0
@pytest.mark.CPU
class TestEncodeItems:
    def test_plain_items_are_one_unit_each_and_keep_their_order(self, monkeypatch) -> None:
        """The units handed to the balancer are this rank's items, unchanged and in order.

        Order is the assertion that matters: latents are paired with items positionally, so
        a correct set in the wrong order would pass any count- or shape-based check while
        corrupting every sample.
        """
        captured = {}
        monkeypatch.setattr(
            sensor_encoder_module,
            "offload_encode",
            lambda **kw: captured.update(kw) or [t * 10 for t in kw["local_tensors"]],
        )
        items = _plain_items(3, frames=5)

        latents = _encoder().encode_balanced(items, [1, 1, 1])

        # Value equality rather than identity: a single-view item reaches the balancer as a
        # full-extent narrow of itself, which is a view over the same storage rather than the
        # original object. Nothing downstream distinguishes the two (offload_encode makes every
        # unit contiguous before sending it), so order and content are the contract.
        assert [torch.equal(t, item) for t, item in zip(captured["local_tensors"], items)] == [True] * 3
        assert [t.shape for t in captured["local_tensors"]] == [item.shape for item in items]
        assert captured["local_predicted_seconds"] == [5.0, 5.0, 5.0]
        assert captured["group"] == "lb_group"
        assert captured["group_rank"] == 0
        assert captured["group_size"] == 2
        assert [float(latent.flatten()[0]) for latent in latents] == [0.0, 10.0, 20.0]

    def test_multi_item_samples_need_no_special_case(self, monkeypatch) -> None:
        """Image-editing batches arrive already flattened, so they are ordinary units.

        This is the case the previous encode-interception design had to refuse: it planned
        over unflattened sample entries while the encode calls happened per flattened item.
        Hooking in after the flattening removes the mismatch rather than detecting it.
        """
        captured = {}
        monkeypatch.setattr(
            sensor_encoder_module,
            "offload_encode",
            lambda **kw: captured.update(kw) or [kw["encode_fn"](t) for t in kw["local_tensors"]],
        )
        # Two samples of two vision items each, as get_data_and_condition flattens them.
        latents = _encoder().encode_balanced(_plain_items(4), [1] * 4)

        assert len(captured["local_tensors"]) == 4
        assert len(latents) == 4

    def test_multiview_items_split_per_view_and_regroup(self, monkeypatch) -> None:
        """A multiview item costs one encode per camera, so it must plan as that many units.

        Raw uint8 views are shipped without normalized copies. Their latents are concatenated
        back camera-major, so the caller still sees exactly one latent per item.

        The view counts themselves are trusted: that each is positive and divides its item's
        frame count is established once by ``OmniMoTModel._validate_and_get_num_views``, which
        every caller derives them from and which fails before any item reaches the encoder
        (``omni_mot_model_test``'s
        ``test_rejects_declared_per_view_length_that_disagrees_with_the_pixels``). This layer
        does not restate that contract.
        """
        captured = {}
        monkeypatch.setattr(
            sensor_encoder_module,
            "offload_encode",
            lambda **kw: captured.update(kw) or [kw["encode_fn"](t) for t in kw["local_tensors"]],
        )
        items = [_multiview_item(num_views=3, frames_per_view=4), _multiview_item(num_views=2, frames_per_view=4)]

        latents = _encoder().encode_balanced(items, [3, 2])

        # Five views total, each one clip long -- not two whole-item units.
        units = captured["local_tensors"]
        assert len(units) == 5
        assert all(unit.shape[2] == 4 for unit in units), [tuple(u.shape) for u in units]
        assert captured["local_predicted_seconds"] == [4.0] * 5
        # The transport retains uint8 views; only the VAE sees normalized FP32 pixels.
        for unit in units:
            assert unit.dtype == torch.uint8
            assert torch.all(unit == 255)
            assert any(unit.untyped_storage().data_ptr() == item.untyped_storage().data_ptr() for item in items)
        for latent in latents:
            assert latent.dtype == torch.float32
            torch.testing.assert_close(latent, torch.ones_like(latent))  # [B,C,T,H,W]
        # Regrouped: one latent per item, views concatenated back along T.
        assert len(latents) == 2
        assert latents[0].shape[2] == 12
        assert latents[1].shape[2] == 8

    def test_joins_the_group_even_with_no_vision_items(self, monkeypatch) -> None:
        """A rank with an empty batch must still enter the collectives, not skip them.

        Ranks can draw different modalities on the same step (RandomJointDataLoader samples
        independently per rank), so "I have nothing to encode" is a LOCAL fact. Skipping on
        it would leave this rank outside an all_gather_object its peers are blocked in --
        a hang rather than an error. The decision to balance therefore reads only
        rank-uniform state, never the batch.
        """
        called = []
        monkeypatch.setattr(sensor_encoder_module, "offload_encode", lambda **kw: called.append(kw) or [])

        latents = _encoder().encode_balanced([], [])

        assert len(called) == 1, "an empty batch must not opt this rank out of the group"
        assert called[0]["local_tensors"] == []
        assert called[0]["local_predicted_seconds"] == []
        assert latents == []

    def test_balancing_availability_ignores_the_batch(self) -> None:
        """Guard the invariant directly: the decision depends on no per-batch state."""
        assert _encoder().balancing_available() is True
        assert _encoder(lb_enabled=False).balancing_available() is False
        assert _encoder(benchmarked=False).balancing_available() is False
        assert _encoder(supports_prediction=False).balancing_available() is False

    def test_encode_fn_stays_late_bound(self, monkeypatch) -> None:
        """Swapping the caller's encode after construction must take effect.

        ``IterSpeed`` installs a ``MethodTimer`` over the model's ``encode`` attribute partway
        through the run. If the encoder captured a bound method up front, the timer would
        never be called and the VAE timing metric would silently read zero.
        """
        monkeypatch.setattr(
            sensor_encoder_module,
            "offload_encode",
            lambda **kw: [kw["encode_fn"](t) for t in kw["local_tensors"]],
        )
        model = types.SimpleNamespace(encode=lambda state: state)
        encoder = _encoder(encode_fn=lambda state: model.encode(state))

        timed = []
        original = model.encode
        model.encode = lambda state: timed.append(state) or original(state)

        encoder.encode_balanced(_plain_items(2), [1, 1])

        assert len(timed) == 2, "the replacement encode must be picked up after construction"


@pytest.mark.L0
@pytest.mark.CPU
def test_regroup_vision_latents_restores_item_order() -> None:
    """Units carry the item they belong to, so regrouping is order-independent bookkeeping."""
    items = [torch.zeros(1, 3, 8, 4, 4), torch.zeros(1, 3, 4, 4, 4)]
    units = [
        VisionEncodeUnit(item_index=0, tensor=items[0]),
        VisionEncodeUnit(item_index=1, tensor=items[1]),
        VisionEncodeUnit(item_index=0, tensor=items[0]),
    ]
    latents = [torch.full((1, 3, 2, 4, 4), 1.0), torch.full((1, 3, 2, 4, 4), 2.0), torch.full((1, 3, 2, 4, 4), 3.0)]

    regrouped = regroup_vision_latents(units, latents, items)

    assert len(regrouped) == 2
    # Item 0's two views concatenate in unit order, not latent order.
    assert regrouped[0].shape[2] == 4
    assert [float(v) for v in regrouped[0][0, 0, :, 0, 0]] == [1.0, 1.0, 3.0, 3.0]
    # A single-unit item is passed through untouched rather than concatenated.
    assert regrouped[1] is latents[1]


# ---------------------------------------------------------------------------
# encode_replicated over a real 4-rank gloo replica.
# ---------------------------------------------------------------------------

_REPLICA_SIZE = 4


def _replica_items() -> tuple[list[torch.Tensor], list[int], list[torch.Tensor]]:
    """Every rank builds the same batch: a 3-view uint8 control, a 3-view uint8 target, two LiDAR clips."""
    control = (torch.arange(12 * 2 * 2) * 5 % 251).to(torch.uint8).reshape(1, 1, 12, 2, 2)  # [B,C,V*T,H,W]
    target = (control + 7).to(torch.uint8)  # [B,C,V*T,H,W]
    lidar = [torch.full((1, 2, 5, 2, 2), 0.5 + i) for i in range(2)]  # [1,C,T,H,W]
    return [control, target], [3, 3], lidar


def _fake_vision_encode(state: torch.Tensor) -> torch.Tensor:
    return state[:, :, ::2] * 2.0  # [B,C,T/2,H,W]


def _fake_lidar_encode(state: torch.Tensor) -> torch.Tensor:
    return state[:, :1] - 1.0  # [B,1,T,H,W]


def _replica_encode_worker(rank: int, init_file: str, result_queue) -> None:
    try:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=_REPLICA_SIZE)
        encoded_here: list[str] = []

        def vision_encode(state: torch.Tensor) -> torch.Tensor:
            encoded_here.append("vision")
            return _fake_vision_encode(state)

        def lidar_encode(state: torch.Tensor) -> torch.Tensor:
            encoded_here.append("lidar")
            return _fake_lidar_encode(state)

        encoder = SensorEncoder(
            tokenizer=None,
            parallel_dims=None,
            encode_fn=vision_encode,
            fp32_kwargs={"device": torch.device("cpu"), "dtype": torch.float32},
            lidar_encode_fn=lidar_encode,
            partitioner=ReplicaPartitioner(
                group=dist.group.WORLD, group_rank=rank, group_size=_REPLICA_SIZE, device="cpu"
            ),
        )
        vision_items, num_views, lidar_items = _replica_items()
        vision_latents, lidar_latents = encoder.encode_replicated(vision_items, num_views, lidar_items)
        assert lidar_latents is not None
        result_queue.put(
            (rank, "ok", ([t.tolist() for t in vision_latents], [t.tolist() for t in lidar_latents], encoded_here))
        )
    except Exception:
        result_queue.put((rank, "error", traceback.format_exc()))
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.serial
@pytest.mark.no_xdist
def test_encode_replicated_matches_local_encode_with_each_unit_encoded_once() -> None:
    """Every rank gets the local path's latents, but the 6 views and 2 LiDAR clips are encoded once in total."""
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        procs = [
            ctx.Process(target=_replica_encode_worker, args=(rank, init_file, result_queue))
            for rank in range(_REPLICA_SIZE)
        ]
        for proc in procs:
            proc.start()
        # Drain every rank's report before asserting: an unread report can block its sender's exit.
        reports = [result_queue.get(timeout=120) for _ in range(_REPLICA_SIZE)]
        for proc in procs:
            proc.join(timeout=30)
    for rank, status, payload in reports:
        assert status == "ok", f"rank {rank} failed:\n{payload}"
    results = {rank: payload for rank, _, payload in reports}

    # The local path: per view, normalize uint8 to [-1,1], encode, concatenate camera-major.
    vision_items, num_views, lidar_items = _replica_items()
    fp32_kwargs = {"device": torch.device("cpu"), "dtype": torch.float32}
    expected_vision = []
    for item, views in zip(vision_items, num_views, strict=True):
        frames = item.shape[2] // views
        expected_vision.append(
            torch.cat(
                [
                    _fake_vision_encode(normalize_uint8_item(item.narrow(2, v * frames, frames), fp32_kwargs))
                    for v in range(views)
                ],
                dim=2,
            ).tolist()
        )
    expected_lidar = [_fake_lidar_encode(item).tolist() for item in lidar_items]

    for vision_latents, lidar_latents, _ in results.values():
        assert vision_latents == expected_vision
        assert lidar_latents == expected_lidar
    all_encodes = [kind for *_, encoded_here in results.values() for kind in encoded_here]
    assert sorted(all_encodes) == ["lidar"] * 2 + ["vision"] * 6
    assert results[0][2] == results[1][2] == ["vision", "vision"]
    assert results[2][2] == results[3][2] == ["vision", "lidar"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("num_views", [1, 3])
def test_normalized_encode_inputs_are_released_between_units(num_views: int) -> None:
    references: list[weakref.ReferenceType[torch.Tensor]] = []

    def encode(state: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W] -> [B,C,T,H,W]
        assert all(reference() is None for reference in references)
        assert state.dtype == torch.float32
        references.append(weakref.ref(state))
        return state.clone()  # [B,C,T,H,W]

    encoder = _encoder(encode_fn=encode)
    raw = _multiview_item(num_views)  # [B,C,V*T,H,W]
    units = encoder._build_units([raw], [num_views])
    latents = [encoder._encode_prepared(unit.tensor) for unit in units]  # list[[B,C,T,H,W]]
    assert len(references) == num_views
    assert all(reference() is None for reference in references)
    assert raw.dtype == torch.uint8
    assert all(torch.all(latent == 1) for latent in latents)
