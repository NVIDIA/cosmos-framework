# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The original run options on the standalone route (RF-030-outputs): logging sinks, --benchmark,
--profile and the warmup / measured pass schedule of the original ``Inference.generate``."""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.inference import runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    _RANK0_T2I_TREE,
    RecordingPipeline,
    _receipt,
    _request,
    _snapshot,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The recorded legacy key set (rf030_outputs/legacy_layout.md) minus OmniMoTModel.decode, which the shared
# executor fuses into generate_samples_from_batch (declared).
VISION_KEYS = {
    "OmniInference.generate_batch",
    "OmniInference.prepare_inputs",
    "OmniInference.resolve_upsample_tasks",
    "OmniMoTModel.generate_samples_from_batch",
    "OmniInference.save_outputs",
}


def test_library_runs_write_no_log_files(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert not names & {"console.log", "debug.log", "benchmark.json"}
    assert not (tmp_path / "out" / "sample" / "profile.json.gz").exists()


def test_cli_rerun_preserves_previous_logs(tmp_path: Path) -> None:
    from cosmos_framework.runtime.logging import log

    (tmp_path / "setup_args.json").write_text("{}")
    paths = [tmp_path / name for name in ("console.log", "debug.log")]
    for path in paths:
        path.write_text("previous run\n")
    try:
        runner.init_cli_logging(tmp_path)
        log.info("rerun marker")
        log.logger.complete()
        for path in paths:
            text = path.read_text()
            assert text.startswith("previous run\n")
            assert "rerun marker" in text
    finally:
        log.logger.remove()
        log.logger.add(sys.stderr)


def test_cli_logging_attaches_the_original_sinks(tmp_path: Path) -> None:
    from cosmos_framework.runtime.logging import log

    out = tmp_path / "out"
    try:
        runner.init_cli_logging(out)
        log.info("console marker")
        log.debug("debug marker")
        log.logger.complete()
        console = (out / "console.log").read_text().splitlines()
        debug = (out / "debug.log").read_text()
    finally:
        log.logger.remove()
        log.logger.add(sys.stderr)
    # The original format: [MM-DD HH:mm:ss|job=|LEVEL|relative/path.py:line:function] message.
    assert console and all(
        re.match(r"^\[\d\d-\d\d \d\d:\d\d:\d\d\|job=\|[A-Z]+\|.+:\d+:\w+\] ", line) for line in console
    )
    assert any(line.endswith("console marker") for line in console)
    assert "debug marker" in debug and "Flags(" in debug  # init_output_dir logs FLAGS at DEBUG
    assert not any("debug marker" in line for line in console)


def test_benchmark_writes_the_original_timer_document(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    results = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, benchmark=True)
    assert results[0].status == "success" and len(pipeline.calls) == 1
    raw = (tmp_path / "out" / "benchmark.json").read_bytes()
    document = json.loads(raw)
    # json.dumps(indent=2, sort_keys=True) without a trailing newline, as scripts/inference.py:118 wrote it.
    assert raw == json.dumps(document, indent=2, sort_keys=True).encode()
    assert set(document) == {"all", "average"}
    assert set(document["all"]) == VISION_KEYS and set(document["average"]) == VISION_KEYS
    assert all(len(values) == 1 and values[0] >= 0 for values in document["all"].values())
    assert all(document["average"][key] == document["all"][key][0] for key in VISION_KEYS)


def test_warmup_and_iterations_follow_the_original_pass_schedule(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    results = runner.run_inference(
        [_request(tmp_path)], tmp_path / "out", pipeline=pipeline, benchmark=True, warmup=2, num_iterations=3
    )
    assert [result.status for result in results] == ["success"]
    # Five generation passes, one saved artifact set (the first warmup pass saves).
    assert len(pipeline.calls) == 5
    sample_dir = tmp_path / "out" / "sample"
    assert sorted(path.name for path in sample_dir.iterdir()) == [
        "sample_args.json",
        "sample_outputs.json",
        "vision.jpg",
    ]
    document = json.loads((tmp_path / "out" / "benchmark.json").read_text())
    lengths = {key: len(values) for key, values in document["all"].items()}
    assert lengths == {
        "[warmup] OmniInference.generate_batch": 2,
        "[warmup] OmniInference.prepare_inputs": 2,
        "[warmup] OmniInference.resolve_upsample_tasks": 2,
        "[warmup] OmniMoTModel.generate_samples_from_batch": 2,
        "[warmup] OmniInference.save_outputs": 1,
        "OmniInference.generate_batch": 3,
        "OmniInference.prepare_inputs": 3,
        "OmniInference.resolve_upsample_tasks": 3,
        "OmniMoTModel.generate_samples_from_batch": 3,
    }
    # With warmup the measured average keeps every value.
    values = document["all"]["OmniInference.generate_batch"]
    assert document["average"]["OmniInference.generate_batch"] == pytest.approx(sum(values) / 3)


def test_without_warmup_the_first_measured_pass_saves_and_is_dropped_from_the_average(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, benchmark=True, num_iterations=3)
    assert len(pipeline.calls) == 3
    document = json.loads((tmp_path / "out" / "benchmark.json").read_text())
    assert len(document["all"]["OmniInference.save_outputs"]) == 1
    values = document["all"]["OmniInference.generate_batch"]
    assert len(values) == 3
    assert document["average"]["OmniInference.generate_batch"] == pytest.approx(sum(values[1:]) / 2)
    # The single save pass has nothing to drop.
    assert document["average"]["OmniInference.save_outputs"] == document["all"]["OmniInference.save_outputs"][0]


def test_pass_count_options_are_validated_like_the_original_setup(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    with pytest.raises(ValueError, match="num_iterations > 1 requires benchmark=True"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, num_iterations=2)
    with pytest.raises(ValueError, match="warmup must be non-negative"):
        runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, warmup=-1)
    with pytest.raises(ValueError, match="num_iterations must be positive"):
        runner.run_inference(
            [_request(tmp_path)], tmp_path / "out", pipeline=pipeline, benchmark=True, num_iterations=0
        )
    assert pipeline.calls == []


def test_profile_exports_one_chrome_trace_per_sample(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    results = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, profile=True)
    assert results[0].status == "success"
    trace_path = tmp_path / "out" / "sample" / "profile.json.gz"
    trace = json.load(gzip.open(trace_path))
    assert isinstance(trace.get("traceEvents"), list)
    # Profiling alone does not benchmark.
    assert not (tmp_path / "out" / "benchmark.json").exists()


def test_reasoner_benchmark_uses_the_original_reasoner_key(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe.")
    results = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, benchmark=True)
    assert results[0].status == "success"
    document = json.loads((tmp_path / "out" / "benchmark.json").read_text())
    # The original reasoner batch recorded only the outer interval and the AR decode (inference.py:3470).
    assert set(document["all"]) == {"OmniInference.generate_batch", "OmniMoTModel.generate_reasoner_text"}


def test_cli_parses_the_original_run_options(tmp_path: Path) -> None:
    import tyro

    options = tyro.cli(
        runner.InferenceArgs,
        args=[
            "-i",
            str(_request(tmp_path)),
            "-o",
            str(tmp_path / "out"),
            "--benchmark",
            "--warmup",
            "1",
            "--num-iterations",
            "2",
            "--debug",
            "--profile",
        ],
    )
    assert (options.debug, options.profile, options.benchmark, options.warmup, options.num_iterations) == (
        True,
        True,
        True,
        1,
        2,
    )
    defaults = tyro.cli(runner.InferenceArgs, args=["-i", str(_request(tmp_path)), "-o", str(tmp_path / "out")])
    assert (defaults.debug, defaults.profile, defaults.benchmark, defaults.warmup, defaults.num_iterations) == (
        False,
        False,
        False,
        0,
        1,
    )


def test_native_upsampling_adds_the_original_resolve_key(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    pipeline.parallel_dims = None
    pipeline.net.reply = '```json\n{"subjects": ["a red cube"]}\n```'
    request = _request(tmp_path, prompt_upsampling=True)
    assert runner.run_inference([request], tmp_path / "out", pipeline=pipeline, benchmark=True)[0].status == "success"
    document = json.loads((tmp_path / "out" / "benchmark.json").read_text())
    # The resolver interval is recorded for every vision request (inference.py:2402); the upsampling itself
    # runs inside it only with the opt-in, so the key set is the same as without.
    assert set(document["all"]) == VISION_KEYS and len(pipeline.net.calls) == 1


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (["--num-iterations", "2"], "requires benchmark=True"),
        (["--warmup", "-1"], "warmup must be non-negative"),
        (["--sampler", "edm"], "EDM sampler is deferred"),
    ],
)
def test_cli_rejects_invalid_options_before_creating_any_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], match: str
) -> None:
    # REVIEW-15168 F1: the original script validated its setup before init_output_dir created the output
    # directory and the log files (scripts/inference.py:66-68); an invalid CLI invocation writes nothing.
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cosmos_framework.inference", "-i", str(_request(tmp_path)), "-o", str(out), *argv],
    )
    with pytest.raises(ValueError, match=match):
        runner.main()
    assert not out.exists()


@pytest.mark.parametrize("benchmark", [False, True])
def test_reruns_regenerate_by_default_even_with_a_legacy_receipt(
    tmp_path: Path, pipeline: RecordingPipeline, benchmark: bool
) -> None:
    out = tmp_path / "out"

    def generate(seed: int):
        return runner.run_inference([_request(tmp_path, seed=seed)], out, pipeline=pipeline, benchmark=benchmark)[0]

    first = generate(9)
    assert generate(9) == first
    assert len(pipeline.calls) == 2
    receipt = out / "sample/sample_outputs.json"
    legacy = json.loads(receipt.read_text())
    del legacy["resume_key"]
    receipt.write_text(json.dumps(legacy))
    assert generate(9) == first
    changed = generate(10)
    assert changed.args["seed"] == 10
    assert changed.resume_key and json.loads(receipt.read_text())["args"]["seed"] == 10
    assert [call["seed"] for call in pipeline.calls] == [[9], [9], [9], [10]]


@pytest.mark.parametrize(("original", "retry"), [(1, 2), (2, 1), (3, 2)])
def test_default_rerun_can_change_output_count_without_replacing_inputs(
    tmp_path: Path, pipeline: RecordingPipeline, original: int, retry: int
) -> None:
    out = tmp_path / "out"
    first = _request(tmp_path, seed=9, num_outputs=original)
    assert len(runner.run_inference([first], out, pipeline=pipeline)) == original
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    changed = _request(tmp_path, seed=9, num_outputs=retry)
    with pytest.raises(ValueError, match="successful"):
        runner.run_inference([changed], out, pipeline=pipeline, resume=True)
    assert len(pipeline.calls) == original
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before

    results = runner.run_inference([changed], out, pipeline=pipeline)
    assert len(results) == retry
    assert len(pipeline.calls) == original + retry
    for index, result in enumerate(results):
        directory = out / "sample" if retry == 1 else out / "sample" / str(index)
        assert result.status == "success" and result.args["seed"] == 9 + index
        assert result.outputs[0].files == [directory / "vision.jpg"]
        assert (directory / "vision.jpg").stat().st_size
        assert json.loads((directory / "sample_outputs.json").read_text())["resume_key"] == result.resume_key


def test_resume_ignores_checkpoint_metadata_only_changes(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference import inferencer

    shard = pipeline.snapshot.path / "model.safetensors"
    shard.write_bytes(b"first")
    out = tmp_path / "out"
    request = _request(tmp_path, seed=9)
    first = runner.run_inference([request], out, pipeline=pipeline)
    original = inferencer._checkpoint_files

    def after_read(snapshot: Any, checkpoint: str | Path):
        for *metadata, ctime in original(snapshot, checkpoint):
            yield (*metadata, ctime + 1)

    # Some shared filesystems update ctime on the first read with no change to mtime or content.
    monkeypatch.setattr(inferencer, "_checkpoint_files", after_read)
    assert runner.run_inference([request], out, pipeline=pipeline, resume=True) == first
    stamp = shard.stat().st_mtime_ns
    shard.write_bytes(b"other")
    os.utime(shard, ns=(stamp, stamp + 2_000_000_000))
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference([request], out, pipeline=pipeline, resume=True)
    assert len(pipeline.calls) == 1


def test_resume_keeps_resolved_hub_revision_after_loading(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from cosmos_framework.inference import inferencer
    from cosmos_framework.inference.loading import pipeline as loading_pipeline

    resolved = replace(pipeline.snapshot, revision="a" * 40)
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: resolved)

    def load(source: Path, **options: Any) -> RecordingPipeline:
        # Loading an already resolved local snapshot can only retain a revision the owner forwards.
        assert source == resolved.path
        pipeline.snapshot = replace(resolved, revision=options.get("revision"))
        return pipeline

    monkeypatch.setattr(loading_pipeline, "load_mot_inference", load)
    owner = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True)
    request, out = _request(tmp_path), tmp_path / "out"
    first = owner.run([request], out)
    assert owner.run([request], out, resume=True) == first
    assert len(pipeline.calls) == 1


def test_cli_resume_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    options = []
    monkeypatch.setattr(runner, "init_cli_logging", lambda directory: None)
    monkeypatch.setattr(runner, "run_inference", lambda *args, **kwargs: options.append(kwargs["resume"]) or [])
    argv = ["inference", "-i", str(_request(tmp_path)), "-o", str(tmp_path / "out")]
    for flags in ([], ["--resume"], ["--no-resume"]):
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        runner.main()
    assert options == [False, True, False]


def test_benchmark_validates_prior_receipt_but_never_skips_measured_passes(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    request, out = _request(tmp_path), tmp_path / "out"
    plain = runner.run_inference([request], out, pipeline=pipeline)[0]
    assert plain.resume_key and len(pipeline.calls) == 1
    measured = runner.run_inference(
        [request], out, pipeline=pipeline, resume=True, benchmark=True, warmup=1, num_iterations=2
    )[0]
    assert measured.resume_key == plain.resume_key and len(pipeline.calls) == 4
    assert runner.run_inference([request], out, pipeline=pipeline, resume=True)[0] == plain
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="different request"):
        runner.run_inference(
            [request], out, pipeline=pipeline, resume=True, benchmark=True, quantization_fp8_granularity="per_tensor"
        )
    assert len(pipeline.calls) == 4
    assert before == {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}


def test_benchmark_passes_write_the_same_bytes_as_a_plain_run(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    # REVIEW-15168 F8: the warmup / measured pass schedule changes when the outputs are written, never what.
    plain = runner.run_inference([_request(tmp_path)], tmp_path / "plain", pipeline=pipeline)[0]
    bench = runner.run_inference(
        [_request(tmp_path)], tmp_path / "bench", pipeline=pipeline, benchmark=True, warmup=1, num_iterations=2
    )[0]
    assert plain.status == bench.status == "success"
    plain_dir, bench_dir = tmp_path / "plain" / "sample", tmp_path / "bench" / "sample"
    assert (plain_dir / "vision.jpg").read_bytes() == (bench_dir / "vision.jpg").read_bytes()
    normalize = lambda path, root: (path / "sample_outputs.json").read_text().replace(str(root), "<out>")  # noqa: E731
    assert normalize(plain_dir, tmp_path / "plain") == normalize(bench_dir, tmp_path / "bench")
    assert (plain_dir / "sample_args.json").read_text().replace(str(tmp_path / "plain"), "<out>") == (
        bench_dir / "sample_args.json"
    ).read_text().replace(str(tmp_path / "bench"), "<out>")


_PEER_FAILED = "A different GPU rank failed."
_EXPORT_FAILED = "Error generating sample 'sample': scripted disk full"


def _two_rank_profile_worker(rank: int, directory: str, scenario: dict[str, Any]) -> None:
    """``runner_test._two_rank_runner_worker`` for the ``--profile`` nodes, on one of two gloo ranks.

    A self-contained mirror like ``runner_upsampling_test``'s: it keeps the plain recording ``generate`` (the
    base worker wraps it in a collective that every rank is assumed to reach), so the only votes a sample
    takes are the runner's own. The chrome-trace export of ``torch.profiler.profile`` is wrapped on every
    rank: each call is recorded, and on the scripted rank it raises ``OSError`` as a full disk would, before
    a byte of the trace is written.
    """
    root = Path(directory)
    # The runner reads the torchrun environment at call time; it is set here, inside the child.
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    # 60 s: under the CI pod's 4 xdist workers each spawning two children, torch import can exceed the 15 s the
    # single-session workers use; the assertions below never depend on this timeout (REVIEW tracked change CI note).
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    report: dict[str, Any] = {"rank": rank, "exports": []}
    try:
        fake = RecordingPipeline(_snapshot(root))
        out_dir = root / f"out-{rank}"
        export_chrome_trace = torch.profiler.profile.export_chrome_trace

        def export_or_fail(profiler: Any, path: str) -> None:
            report["exports"].append(path)
            if rank == scenario.get("export_fails_on_rank"):
                raise OSError("scripted disk full")
            export_chrome_trace(profiler, path)

        # The class attribute: the Inferencer calls export_chrome_trace on its torch.profiler.profile instance.
        torch.profiler.profile.export_chrome_trace = export_or_fail  # type: ignore[method-assign]
        try:
            results = runner.run_inference(
                [root / scenario["request"]],
                out_dir,
                pipeline=fake,
                device="cpu",
                local_files_only=True,
                profile=True,
                keep_going=scenario.get("keep_going", False),
            )
            report["results"] = [[result.name, result.status, result.message] for result in results]
        except Exception as error:
            report["error"] = {"type": type(error).__name__, "message": str(error)}
        report["calls"] = len(fake.calls)
        report["files"] = (
            sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*") if path.is_file())
            if out_dir.exists()
            else []
        )
        report["initialized"] = dist.is_initialized()
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


def _run_two_profile_ranks(tmp_path: Path, scenario: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``runner_test._run_two_ranks`` with the worker above: the same deadline, cleanup and report contract."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.spawn(_two_rank_profile_worker, args=(str(tmp_path), scenario), nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("The two-rank profile run did not complete within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert [report["rank"] for report in reports] == [0, 1]
    return reports[0], reports[1]


# Two spawned children re-import the inference stack; budgeted like the runner_test two-rank nodes.
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    ("export_fails", "keep_going"),
    [(True, True), (True, False), (False, False)],
    ids=["keep-going", "abort", "control"],
)
def test_two_rank_failing_profile_export_on_rank_zero_is_voted_and_both_ranks_leave_the_sample(
    tmp_path: Path, export_fails: bool, keep_going: bool
) -> None:
    """Global rank 0's trace export fails: the failure is voted, so every rank leaves the sample the same way.

    The export runs on rank 0 only, after the generation vote. Outside a vote (as before REVIEW tracked change, Liang
    P1) rank 1 had finished the sample and returned while rank 0 alone entered the error-receipt vote with no
    peer: rank 1 reported a clean run, rank 0 a transport error (or hung until the deadline). Inside the vote
    rank 0 leaves with its ``OSError``, rank 1 with the original cross-rank message, both through the error
    receipt; ``keep_going`` then decides for every rank alike. The control is the same run with a working
    export: the trace is written by the writer only.
    """
    _request(tmp_path, seed=4)
    scenario: dict[str, Any] = {"request": "sample.json", "keep_going": keep_going}
    if export_fails:
        scenario["export_fails_on_rank"] = 0
    rank0, rank1 = _run_two_profile_ranks(tmp_path, scenario)
    first = tmp_path / "out-0" / "sample"
    # Both ranks generated once; only global rank 0 reached the export, once, at the sample's trace path.
    assert rank0["calls"] == rank1["calls"] == 1
    assert rank0["exports"] == [str(first / "profile.json.gz")] and rank1["exports"] == []
    assert rank1["files"] == []
    if not export_fails:
        assert "error" not in rank0 and "error" not in rank1
        assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
        assert rank0["files"] == sorted([*_RANK0_T2I_TREE, "sample/profile.json.gz"])
        assert isinstance(json.load(gzip.open(first / "profile.json.gz")).get("traceEvents"), list)
        assert _receipt(first)["status"] == "success"
    else:
        # The export failed before writing a byte: the writer's tree is the plain one, with the error receipt
        # recording rank 0's own error.
        assert rank0["files"] == _RANK0_T2I_TREE
        receipt = _receipt(first)
        assert receipt["status"] == "error" and receipt["message"] == _EXPORT_FAILED
        assert "OSError: scripted disk full" in receipt["stack_trace"]
        if keep_going:
            # Every rank completes the run: the writer returns the error outputs, rank 1 (not a writer) none.
            assert "error" not in rank0 and "error" not in rank1
            assert rank0["results"] == [["sample", "error", _EXPORT_FAILED]] and rank1["results"] == []
        else:
            # Every rank aborts after the receipt: rank 0 with its own error, rank 1 with the peer's.
            assert "results" not in rank0 and "results" not in rank1
            # The original's abort form: a ValueError naming the sample, chained from the rank's own OSError (rank 0)
            # or from the vote's peer error (rank 1).
            assert rank0["error"] == {"type": "ValueError", "message": _EXPORT_FAILED}
            assert rank1["error"] == {
                "type": "ValueError",
                "message": f"Error generating sample 'sample': {_PEER_FAILED}",
            }
    assert rank0["initialized"] and rank1["initialized"]
