# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.

"""CPU pins of the causal multiview decode/save module (RF-032-4 T4c-A4) against a fake decoder and a stubbed video writer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.inference.postprocessing import ar_multiview_outputs as mod
from cosmos_framework.inference.postprocessing.ar_multiview_outputs import (
    ARMultiviewDecoder,
    _assemble_decoded_ar_vision_chunks,
    _prepare_ar_vision_chunk_for_decode,
    rolling_prompt_receipt,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

C, V, TCF, H, W = 4, 2, 4, 2, 2


def _fake_decode(latent: torch.Tensor) -> torch.Tensor:  # [B,C,T,h,w] -> [B,3,T*TCF,h,w] in [-1, 1]
    """Each latent frame decodes to TCF pixel frames whose value is the latent's channel-0 value (clipped)."""
    value = latent[:, :1]  # [B,1,T,h,w]
    return value.repeat_interleave(TCF, dim=2).expand(-1, 3, -1, -1, -1).clamp(-1, 1)


def _logical_frames(n: int) -> list[dict[str, torch.Tensor]]:
    """n yields of ``[1,C,V,H,W]``: view v at logical frame t carries the value (t + 10 v) / 100 (camera-major)."""
    frames = []
    for t in range(n):
        values = torch.tensor([(t + 10 * v) / 100 for v in range(V)]).reshape(1, 1, V, 1, 1)
        frames.append({"vision": values.expand(1, C, V, H, W).clone()})
    return frames


def test_decoder_decodes_each_logical_frame_as_a_view_batch_and_restores_the_camera_major_clip() -> None:
    decoder = ARMultiviewDecoder(decode=_fake_decode, num_views=V)
    video = decoder.consume(_logical_frames(3))

    assert video.shape == (1, 3, V * 3 * TCF, H, W) and video.device.type == "cpu"
    # camera-major: view 0's frames first, then view 1's; each latent frame spans TCF pixel frames; [-1,1] -> [0,1]
    view0 = video[0, 0, : 3 * TCF, 0, 0]
    view1 = video[0, 0, 3 * TCF :, 0, 0]
    expected0 = torch.tensor([(1 + t / 100) / 2 for t in range(3) for _ in range(TCF)])
    expected1 = torch.tensor([(1 + (t + 10) / 100) / 2 for t in range(3) for _ in range(TCF)])
    torch.testing.assert_close(view0, expected0)
    torch.testing.assert_close(view1, expected1)


class _InProcessPartitioner:
    """Stands in for a replica group: runs every rank's unit here and delivers each result in unit order."""

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size

    def run(self, units: list[Any], *, collect_on: int | None, on_collected: Any, label: str) -> None:
        for owner, unit in enumerate(units):
            on_collected(owner, unit.run())


@pytest.mark.parametrize("group_size", [1, 2])
def test_decode_rgb_chunk_leaves_frames_on_the_latents_device_without_to_host(group_size: int) -> None:
    # Meta tensors stand in for a GPU: they compute shapes, and copying one to the host would raise.
    latent = torch.zeros(1, C, V * 3, H, W, device="meta")  # camera-major [1,C,V*T,h,w]
    partitioner = _InProcessPartitioner(group_size) if group_size > 1 else None
    video = mod.decode_rgb_chunk(
        _fake_decode, latent, num_views=V, output_range="[-1,1]", partitioner=partitioner, to_host=False
    )
    assert video.device.type == "meta" and video.shape == (V, 3, 3 * TCF, H, W)
    latent = torch.zeros(1, C, V * 3, H, W)
    host = mod.decode_rgb_chunk(_fake_decode, latent, num_views=V, output_range="[-1,1]", partitioner=partitioner)
    assert host.device.type == "cpu" and torch.all(host == 0.5)


def test_decoder_in_unit_range_skips_the_normalisation_and_refuses_other_ranges() -> None:
    video = ARMultiviewDecoder(decode=_fake_decode, num_views=V, output_range="[0,1]").consume(_logical_frames(1))
    torch.testing.assert_close(video[0, 0, 0, 0, 0], torch.tensor(0.0))
    with pytest.raises(ValueError, match="Unsupported decoder output range"):
        ARMultiviewDecoder(decode=_fake_decode, num_views=V, output_range="[0,255]").consume(_logical_frames(1))


def test_prepare_and_assemble_keep_the_original_refusals() -> None:
    latent = torch.zeros(1, C, V * 3, H, W)
    assert _prepare_ar_vision_chunk_for_decode(latent, sample_n_views=None) is latent
    assert _prepare_ar_vision_chunk_for_decode(latent, sample_n_views=V).shape == (V, C, 3, H, W)
    with pytest.raises(ValueError, match="sample_n_views must be positive"):
        _prepare_ar_vision_chunk_for_decode(latent, sample_n_views=0)
    with pytest.raises(ValueError, match="requires batch_size=1"):
        _prepare_ar_vision_chunk_for_decode(torch.zeros(2, C, V, H, W), sample_n_views=V)
    with pytest.raises(ValueError, match="not divisible by 2 views"):
        _prepare_ar_vision_chunk_for_decode(torch.zeros(1, C, 3, H, W), sample_n_views=V)
    with pytest.raises(RuntimeError, match="produced no decoded vision chunks"):
        _assemble_decoded_ar_vision_chunks([], sample_n_views=V)
    with pytest.raises(ValueError, match="Expected one decoded stream per view"):
        _assemble_decoded_ar_vision_chunks([torch.zeros(3, 3, 4, H, W)], sample_n_views=V)
    plain = _assemble_decoded_ar_vision_chunks(
        [torch.zeros(1, 3, 4, H, W), torch.zeros(1, 3, 4, H, W)], sample_n_views=None
    )
    assert plain.shape == (1, 3, 8, H, W)


def test_rolling_prompt_receipt_matches_the_original_fields() -> None:
    schedule = SimpleNamespace(sink_tokens=4, context_before=0, context_after=0, fixed_text_extent=520)
    chunks = [{"frame_range": [0, 48], "source_frame_range": [0, 299], "prompt": ["a", "b"], "seed": 0}]
    receipt = rolling_prompt_receipt(schedule, num_frames=49, fps=30, caption_chunks=chunks)
    assert receipt == {
        "policy": "segmented", "num_frames": 49, "fps": 30, "source_frame_range": [0, 48], "prompt_repeat": False,
        "control_repeat": False, "sink_tokens": 4, "context_before": 0, "context_after": 0, "media_text_extent": 520,
    }  # fmt: skip
    # a shorter last caption span clips the consumed window (:472)
    short = [{"frame_range": [0, 19], "source_frame_range": [0, 19], "prompt": ["a", "b"], "seed": 0}]
    assert rolling_prompt_receipt(schedule, num_frames=49, fps=30, caption_chunks=short)["source_frame_range"] == [
        0,
        19,
    ]
    with pytest.raises(ValueError, match="caption-chunk metadata"):
        rolling_prompt_receipt(schedule, num_frames=49, fps=30, caption_chunks=[])


class _Sample:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.multiview = SimpleNamespace(
            views=[object(), object()], camera_keys=["camera_front_wide_120fov", "camera rear"], output_fps=None
        )
        self.fps = 30
        self.vision_extension = ".mp4"
        self.save_latents = False

    def model_dump_json(self, indent: int = 2) -> str:
        return json.dumps({"name": "sim"}, indent=indent)

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return {"name": "sim"}


def test_run_decodes_on_every_rank_and_saves_the_legacy_file_set_on_the_writer(monkeypatch, tmp_path: Path) -> None:
    saved: list[tuple[Path, float, tuple[int, ...]]] = []

    def fake_save_vision(
        view: torch.Tensor, output_file: Path, *, fps: float, sample_args: Any, encoder_threads=None
    ) -> list[Path]:
        saved.append((output_file, fps, tuple(view.shape)))
        output_file.write_bytes(b"")
        return [output_file]

    monkeypatch.setattr(mod, "_save_vision", fake_save_vision)
    sample = _Sample(tmp_path)
    request = SimpleNamespace(sample=sample, total_frames=3 * TCF)
    chunks = [{"frame_range": [0, 11], "source_frame_range": [0, 299], "prompt": ["cap 0", "cap 1"], "seed": 7}]
    schedule = SimpleNamespace(sink_tokens=4, context_before=0, context_after=0, fixed_text_extent=12)
    guarded: list[tuple[str, str]] = []

    assert mod.run(request, frames=_logical_frames(3), decode=_fake_decode, writer=False, caption_chunks=chunks) == []
    assert not saved

    content: dict[str, Any] = {}
    files = mod.run(
        request, frames=_logical_frames(3), decode=_fake_decode, writer=True, caption_chunks=chunks,
        rolling_prompt_schedule=schedule, content=content, run_text_guardrail=lambda d, p: guarded.append((d, p)),
    )  # fmt: skip
    # one clip per camera, legacy names (view index + sanitised camera key), per-view [3,F,H,W] at the sample fps
    assert [p.name for p, _, _ in saved] == [
        "vision_view00_camera_front_wide_120fov.mp4",
        "vision_view01_camera_rear.mp4",
    ]
    assert all(fps == 30 and shape == (3, 3 * TCF, H, W) for _, fps, shape in saved)
    names = sorted(p.name for p in files)
    assert names == sorted(
        [
            "vision_view00_camera_front_wide_120fov.mp4",
            "vision_view01_camera_rear.mp4",
            "sample_args.json",
            "caption_chunks.json",
            "rolling_prompt.json",
        ]
    )
    assert json.loads((tmp_path / "caption_chunks.json").read_text()) == chunks
    assert json.loads((tmp_path / "rolling_prompt.json").read_text())["source_frame_range"] == [0, 3 * TCF - 1]
    assert json.loads((tmp_path / "sample_args.json").read_text()) == {"name": "sim"}
    assert content["multiview_cameras"] == sample.multiview.camera_keys
    assert list(content["vision_files_by_camera"]) == sample.multiview.camera_keys
    assert content["caption_chunks"] == chunks and content["rolling_prompt"]["sink_tokens"] == 4
    assert guarded == [(str(tmp_path), "cap 0"), (str(tmp_path), "cap 1")]  # every consumed camera caption, in order


def test_run_writes_the_consumed_latents_of_a_save_latents_sample_before_the_receipts(
    monkeypatch, tmp_path: Path
) -> None:
    """inference_simulation.py:266-270, :545, :743-750: one ``{"vision_latent"}`` entry, the yielded view batches restored to the
    camera-major ``[1,C,V*T,h,w]`` clip on the host, written by the writing rank only and listed before the json receipts."""

    def fake_save_vision(view, f, *, fps, sample_args, encoder_threads=None):
        return [f]

    monkeypatch.setattr(mod, "_save_vision", fake_save_vision)
    sample = _Sample(tmp_path)
    sample.save_latents = True
    request = SimpleNamespace(sample=sample, total_frames=3 * TCF)
    chunks = [{"frame_range": [0, 11], "source_frame_range": [0, 299], "prompt": ["cap 0", "cap 1"], "seed": 7}]
    schedule = SimpleNamespace(sink_tokens=4, context_before=0, context_after=0, fixed_text_extent=12)

    assert mod.run(request, frames=_logical_frames(3), decode=_fake_decode, writer=False, caption_chunks=chunks) == []
    assert not (tmp_path / "latents.pt").exists()  # non-writers decode only

    files = mod.run(
        request, frames=_logical_frames(3), decode=_fake_decode, writer=True, caption_chunks=chunks,
        rolling_prompt_schedule=schedule,
    )  # fmt: skip
    assert [p.name for p in files] == [
        "vision_view00_camera_front_wide_120fov.mp4",
        "vision_view01_camera_rear.mp4",
        "latents.pt",
        "sample_args.json",
        "caption_chunks.json",
        "rolling_prompt.json",
    ]
    latents = torch.load(tmp_path / "latents.pt")
    assert isinstance(latents, list) and len(latents) == 1 and list(latents[0]) == ["vision_latent"]
    vision_latent = latents[0]["vision_latent"]
    assert vision_latent.shape == (1, C, V * 3, H, W) and vision_latent.device.type == "cpu"
    # camera-major: view 0's three logical frames first, then view 1's -- the yielded values, undecoded
    expected = torch.tensor([(t + 10 * v) / 100 for v in range(V) for t in range(3)])
    torch.testing.assert_close(vision_latent[0, 0, :, 0, 0], expected)
    assert torch.equal(vision_latent, vision_latent[:, :1].expand_as(vision_latent))

    decoder = ARMultiviewDecoder(decode=_fake_decode, num_views=V)  # an unflagged decoder keeps no latents
    decoder.consume(_logical_frames(1))
    with pytest.raises(RuntimeError, match="no decoded vision chunks"):
        _ = decoder.vision_latent


def test_run_without_a_schedule_writes_no_rolling_receipt_and_checks_the_camera_count(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mod, "_save_vision", lambda view, f, *, fps, sample_args, encoder_threads=None: [f])
    sample = _Sample(tmp_path)
    request = SimpleNamespace(sample=sample, total_frames=TCF)
    content: dict[str, Any] = {}
    files = mod.run(
        request,
        frames=_logical_frames(1),
        decode=_fake_decode,
        writer=True,
        caption_chunks=[{"prompt": "p", "source_frame_range": [0, 0]}],
        content=content,
    )
    assert "rolling_prompt" not in content and not (tmp_path / "rolling_prompt.json").exists() and len(files) == 4
    sample.multiview.camera_keys = ["only_one"]
    with pytest.raises(ValueError, match="one generated clip per camera"):
        mod.run(request, frames=_logical_frames(1), decode=_fake_decode, writer=True, caption_chunks=[])


def test_run_peels_the_entrys_leading_metadata_payload(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(mod, "_save_vision", lambda view, f, *, fps, sample_args, encoder_threads=None: [f])
    sample = _Sample(tmp_path)
    request = SimpleNamespace(sample=sample, total_frames=TCF)
    chunks = [{"frame_range": [0, 3], "source_frame_range": [0, 3], "prompt": ["a", "b"], "seed": 1}]
    schedule = SimpleNamespace(sink_tokens=2, context_before=0, context_after=0, fixed_text_extent=5)
    stream = [
        {mod.AR_MULTIVIEW_META_KEY: {"caption_chunks": chunks, "rolling_prompt_schedule": schedule}},
        *_logical_frames(1),
    ]
    content: dict[str, Any] = {}
    files = mod.run(request, frames=stream, decode=_fake_decode, writer=True, content=content)
    assert content["caption_chunks"] == chunks and content["rolling_prompt"]["sink_tokens"] == 2 and len(files) == 5
    with pytest.raises(ValueError, match="consumed caption-chunk metadata"):
        mod.run(request, frames=_logical_frames(1), decode=_fake_decode, writer=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_savers_pass_the_originals_encoder_thread_budget_from_the_camera_count(monkeypatch, tmp_path: Path) -> None:
    """F15 (Sim-Auto RGB row, 2026-10-30): legacy's save jobs encode with `-threads N`, N = _multiview_save_thread_budget(num_cameras)
    (inference.py:3261 -> :553; inference_simulation.py:699-708 for the causal arm) -- the lossless x264 bitstream's bytes depend on it.
    The route saver derives the budget from the camera count through multiview_outputs.save_thread_budget (72 CPUs, 7 cameras ->
    4 threads; 6 CPUs, 2 cameras -> 3 threads), not x264's host-dependent auto count."""
    from cosmos_framework.inference.postprocessing import multiview_outputs as mv_mod

    seen: list[tuple[str, int | None]] = []

    def fake_save_vision(view, f, *, fps, sample_args, encoder_threads=None):
        seen.append((f.name, encoder_threads))
        return [f]

    monkeypatch.setattr(mod, "_save_vision", fake_save_vision)
    monkeypatch.setattr(mv_mod, "_available_cpu_count", lambda: 72)
    cameras = [f"cam{i}" for i in range(7)]
    sample = SimpleNamespace(
        multiview=SimpleNamespace(
            camera_keys=cameras, output_fps=None, views=[SimpleNamespace(camera_key=c) for c in cameras]
        ),
        output_dir=tmp_path,
        fps=30,
        vision_extension=".mp4",
        model_dump_json=lambda indent=2: "{}",
        model_dump=lambda mode="json": {"name": "s"},
    )
    mod.save_causal_multiview_outputs(
        sample, videos=[torch.zeros(3, 1, 2, 2)] * 7, caption_chunks=[{"prompt": "p"}], rolling_prompt=None
    )
    assert [threads for _, threads in seen] == [4] * 7 == [mv_mod.save_thread_budget(7, cpu_count=72)[1]] * 7
    seen.clear()
    monkeypatch.setattr(mv_mod, "_available_cpu_count", lambda: 6)
    sample.multiview.camera_keys, sample.multiview.views = cameras[:2], sample.multiview.views[:2]
    mod.save_causal_multiview_outputs(
        sample, videos=[torch.zeros(3, 1, 2, 2)] * 2, caption_chunks=[{"prompt": "p"}], rolling_prompt=None
    )
    assert [threads for _, threads in seen] == [3, 3] == [mv_mod.save_thread_budget(2, cpu_count=6)[1]] * 2
