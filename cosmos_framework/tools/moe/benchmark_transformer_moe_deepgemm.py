# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Compare Cosmos native experts with DeepGEMM BF16 Mega on one allocated GPU.

Run from the i4 root with PYTHONPATH=. in an environment containing DeepGEMM,
PyTorch, Transformers, and Triton. The default scope times routed experts.
--scope block adds the production RMSNorm, optional shared expert, and residual.
Router and attention costs remain excluded; --num-layers gives an extrapolation,
not measured full-model latency.

Example (B200/GB200, from the repository root):
    PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_deepgemm \
        --tokens 128 512 2048 8192 --warmup 20 --iters 100 --repeats 3

Use --backends native_compile mega_complete mega_compile to compare the direct
Mega path with a single fullgraph=True/dynamic=False compiled block containing a
registered custom operator. mega_compile includes input copies and fresh output
allocation; the direct path reuses its output. Workspace/weights are prepared
outside compilation. This inference adapter is single-GPU only.

Add --cuda-graph for a separate graph-replay comparison. Results default to
build/fused_moe/results/bf16.json. BF16 Mega requires a compatible DeepGEMM
build on an SM10x GPU; weights and routing are synthetic.

Cosmos 3.5 Super generation-shaped block (33 frames, 256/480/720 presets):
    PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_deepgemm \
        --scope block --tokens 540 3510 8280 --hidden 2048 --intermediate 768 \
        --shared-intermediate 768 --experts 128 --topk 8 --num-layers 48

For Cosmos 3.5 Ultra, use --hidden 4096 --intermediate 1536
--shared-intermediate 1536 --num-layers 94 --atol 0.03125. The larger absolute
tolerance accounts for native BF16 variation at this shape; the relative-L2
limit remains 0.02. Tolerances are recorded in the output metadata.

Dense BF16 baseline:
    PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_deepgemm \
        --workload dense --scope block --tokens 3200 --hidden 4096 \
        --intermediate 12288 --num-layers 36 --patterns uniform

Nsight: use --capture-range=cudaProfilerApi --capture-range-end=stop and
--profile-backend native_compile (or mega_complete), with one token count and
one routing pattern. Only warmed-up calls are captured, separately from timing.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import deep_gemm
import torch
import torch.distributed as dist
import torch.nn.functional as F

from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    Qwen3VLMoeTextRMSNorm,
    SharedExpert,
)
from cosmos_framework.tools.moe.deepgemm_bf16 import bf16_mega_moe as adapted_bf16_mega_moe

Operation = Callable[[], torch.Tensor]
ROOT = Path(__file__).resolve().parents[3]


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def timing(
    operation: Operation,
    args: argparse.Namespace,
    reference: torch.Tensor,  # [T,D]
    label: str,
) -> dict[str, float | bool]:
    for _ in range(args.warmup):
        operation()  # [T,D]
    torch.cuda.synchronize()
    graph: torch.cuda.CUDAGraph | None = None
    replay_checks: dict[str, float | bool] = {}
    if args.cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_output = operation()  # [T,D]
        graph.replay()
        torch.cuda.synchronize()
        # Validate the output written by replay, outside the measured CUDA-event region.
        replay_checks = validate_output(captured_output, reference, args, f"{label} CUDA graph replay")
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.iters)]
    for start, end in events:
        start.record()
        if graph is None:
            operation()  # [T,D]
        else:
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    samples = sorted(start.elapsed_time(end) for start, end in events)
    return {
        **{f"replay_{key}": value for key, value in replay_checks.items()},
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p90_ms": samples[min(len(samples) - 1, int(0.9 * len(samples)))],
        "min_ms": samples[0],
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:  # [T,D], [T,D]
    actual_float = actual.float()  # [T,D]
    expected_float = expected.float()  # [T,D]
    delta = actual_float - expected_float  # [T,D]
    return {
        "finite": bool(torch.isfinite(actual_float).all().item()),  # scalar
        "max_abs_error": delta.abs().max().item(),  # scalar
        "relative_l2_error": (delta.norm() / expected_float.norm().clamp_min(1e-12)).item(),  # scalar
    }


def validate_output(
    actual: torch.Tensor,  # [T,D]
    reference: torch.Tensor,  # [T,D]
    args: argparse.Namespace,
    label: str,
) -> dict[str, float | bool]:
    metrics = error_metrics(actual, reference)
    if not metrics["finite"] or metrics["relative_l2_error"] > 0.02:
        raise RuntimeError(f"{label} failed BF16 consistency: {metrics}")
    if args.scope == "experts":
        if metrics["max_abs_error"] > args.atol:
            raise RuntimeError(f"{label} failed routed BF16 absolute tolerance: {metrics}")
    else:
        # Block outputs include the residual: use elementwise relative + absolute tolerance.
        torch.testing.assert_close(
            actual, reference, rtol=args.rtol, atol=args.atol, msg=lambda message: f"{label}: {message}"
        )
    return metrics


def profile_operation(operation: Operation, warmup: int, iters: int, label: str) -> None:
    for _ in range(warmup):
        operation()  # [T,D]
    torch.cuda.synchronize()
    print(f"Starting warmed-up Nsight capture: {label}, iterations={iters}", flush=True)
    torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push(label)
    try:
        for _ in range(iters):
            operation()  # [T,D]
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()


def measure_operations(
    args: argparse.Namespace,
    operations: dict[str, Operation],
    reference: torch.Tensor,  # [T,D]
    details: dict[str, object],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    checks: dict[str, dict[str, float | bool]] = {}
    for name in args.backends:
        actual = operations[name]()  # [T,D]
        torch.cuda.synchronize()
        checks[name] = validate_output(actual, reference, args, name)
    if args.profile_backend is not None:
        label = f"{args.workload}/{args.scope}/{args.profile_backend}/{details['pattern']}"
        profile_operation(operations[args.profile_backend], args.warmup, args.profile_iters, label)
        return records
    generator = random.Random(args.seed)
    for repeat in range(args.repeats):
        order = list(args.backends)
        generator.shuffle(order)
        for name in order:
            measured = timing(operations[name], args, reference, name)
            record: dict[str, object] = {
                **details,
                "backend": name,
                "repeat": repeat,
                "cuda_graph": args.cuda_graph,
                "fast_math": args.fast_math,
                "scope": "prepared_experts" if name == "mega_prepared" else args.scope,
                "num_layers": args.num_layers,
                "estimated_all_layers_mean_ms": measured["mean_ms"] * args.num_layers,
                "estimated_all_layers_median_ms": measured["median_ms"] * args.num_layers,
                **checks[name],
                **measured,
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    return records


def run_dense_case(args: argparse.Namespace, tokens: int) -> list[dict[str, object]]:
    torch.manual_seed(args.seed)
    torch.compiler.reset()
    norm = Qwen3VLMoeTextRMSNorm(args.hidden).to(device="cuda", dtype=torch.bfloat16).eval()
    gate = torch.nn.Linear(args.hidden, args.intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
    up = torch.nn.Linear(args.hidden, args.intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
    down = torch.nn.Linear(args.intermediate, args.hidden, bias=False, device="cuda", dtype=torch.bfloat16)
    inputs = torch.randn(tokens, args.hidden, device="cuda", dtype=torch.bfloat16)  # [T,D]

    def dense_block() -> torch.Tensor:  # returns [T,D]
        normalized = norm(inputs)  # [T,D]
        activated = F.silu(gate(normalized)) * up(normalized)  # [T,I]
        return inputs + down(activated)  # [T,D]

    reference = dense_block()  # [T,D]
    operations = {
        "native_eager": dense_block,
        "native_compile": torch.compile(dense_block, fullgraph=True, dynamic=False),
    }
    return measure_operations(
        args,
        operations,
        reference,
        {
            "tokens": tokens,
            "pattern": "none",
            "workload": "dense",
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "experts": 0,
            "topk": 0,
            "shared_intermediate": 0,
            "mega_workspace_bytes": 0,
        },
    )


def run_case(args: argparse.Namespace, tokens: int, pattern: str) -> list[dict[str, object]]:
    torch.manual_seed(args.seed)
    torch.compiler.reset()
    config = Qwen3VLMoeTextConfig(
        hidden_size=args.hidden,
        moe_intermediate_size=args.intermediate,
        num_experts=args.experts,
        num_experts_per_tok=args.topk,
        hidden_act="silu",
    )
    native = Qwen3VLMoeTextExpertsGroupedMm(config).to(device="cuda", dtype=torch.bfloat16).eval()
    native.gate_up_proj.normal_(std=0.02)  # [E,2I,D]
    native.down_proj.normal_(std=0.02)  # [E,D,I]
    inputs = torch.randn(tokens, args.hidden, device="cuda", dtype=torch.bfloat16)  # [T,D]
    route_logits = torch.randn(tokens, args.experts, device="cuda")  # [T,E]
    if pattern == "skewed":
        route_logits[:, : args.topk].add_(3.0)  # [T,K]
    ids = route_logits.topk(args.topk, dim=-1).indices  # [T,K]
    scores = torch.rand(tokens, args.topk, device="cuda")  # [T,K]
    scores = (scores / scores.sum(dim=-1, keepdim=True)).bfloat16()  # [T,K]
    ones = torch.ones(tokens * args.topk, device="cuda", dtype=torch.int32)  # [T*K]
    norm = Qwen3VLMoeTextRMSNorm(args.hidden).to(device="cuda", dtype=torch.bfloat16).eval()
    shared = None
    if args.shared_intermediate:
        shared = (
            SharedExpert(args.hidden, args.shared_intermediate, "silu").to(device="cuda", dtype=torch.bfloat16).eval()
        )
    expert_inputs = norm(inputs) if args.scope == "block" else inputs  # [T,D]

    def native_block() -> torch.Tensor:  # returns [T,D]
        normalized = norm(inputs)  # [T,D]
        counts = torch.zeros(args.experts, device="cuda", dtype=torch.int32)  # [E]
        counts.scatter_add_(0, ids.flatten(), ones)  # [E]
        routed = native(normalized, scores, ids, counts, token_mask=None)  # [T,D]
        if shared is not None:
            routed = routed + shared(normalized)  # [T,D]
        return inputs + routed  # [T,D]

    def finish_block(normalized: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:  # [T,D], [T,D] -> [T,D]
        if shared is not None:
            routed = routed + shared(normalized)  # [T,D]
        return inputs + routed  # [T,D]

    compiled_norm = torch.compile(norm, fullgraph=True, dynamic=False)
    compiled_finish = torch.compile(finish_block, fullgraph=True, dynamic=False)

    def native_complete() -> torch.Tensor:  # returns [T,D]
        counts = torch.zeros(args.experts, device="cuda", dtype=torch.int32)  # [E]
        counts.scatter_add_(0, ids.flatten(), ones)  # [E]
        return native(expert_inputs, scores, ids, counts, token_mask=None)  # [T,D]

    reference = native_complete()  # [T,D]
    group = dist.group.WORLD
    assert group is not None
    buffer = deep_gemm.SymmBuffer(
        group,
        args.experts,
        tokens,
        args.topk,
        args.hidden,
        args.intermediate,
        num_shared_experts=0,
        mma_type="bf16xbf16",
    )
    w1 = native.gate_up_proj  # [E,2I,D], native experts store output-first
    w2 = native.down_proj  # [E,D,I]
    w1, w2 = deep_gemm.transform_weights_for_mega_moe(w1, w2)  # [E,2I,D], [E,D,I]
    output = torch.empty_like(inputs)  # [T,D]

    def copy_inputs() -> None:
        buffer.x[:tokens].copy_(expert_inputs)  # [T,D]
        buffer.topk_idx[:tokens].copy_(ids)  # [T,K]
        buffer.topk_weights[:tokens].copy_(scores)  # [T,K]

    def mega_prepared() -> torch.Tensor:  # returns [T,D]
        deep_gemm.bf16_mega_moe(
            output,
            w1,
            w2,
            buffer,
            activation_clamp=None,
            fast_math=args.fast_math,
        )  # output: [T,D]
        return output  # [T,D]

    def mega_complete() -> torch.Tensor:  # returns [T,D]
        copy_inputs()
        return mega_prepared()  # [T,D]

    def mega_block() -> torch.Tensor:  # returns [T,D]
        normalized = compiled_norm(inputs)  # [T,D]
        buffer.x[:tokens].copy_(normalized)  # [T,D]
        buffer.topk_idx[:tokens].copy_(ids)  # [T,K]
        buffer.topk_weights[:tokens].copy_(scores)  # [T,K]
        routed = mega_prepared()  # [T,D]
        return compiled_finish(normalized, routed)  # [T,D]

    def adapted_experts(value: torch.Tensor) -> torch.Tensor:  # [T,D] -> [T,D]
        return adapted_bf16_mega_moe(
            value, ids, scores, w1, w2, buffer.buffer, buffer.num_max_tokens_per_rank, args.fast_math
        )  # [T,D]

    def adapted_block() -> torch.Tensor:  # returns [T,D]
        normalized = norm(inputs)  # [T,D]
        routed = adapted_experts(normalized)  # [T,D]
        return finish_block(normalized, routed)  # [T,D]

    compiled_adapted_experts = torch.compile(adapted_experts, fullgraph=True, dynamic=False)
    compiled_routed_check: dict[str, float | bool] = {}
    if "mega_compile" in args.backends and args.scope == "block":
        adapted_routed = compiled_adapted_experts(expert_inputs)  # [T,D]
        compiled_routed_check = validate_output(adapted_routed, reference, args, "mega_compile routed output")

    copy_inputs()
    routed_check: dict[str, float | bool] = {}
    if args.scope == "block":
        # Check routed outputs independently so the residual cannot hide expert errors.
        routed_output = mega_prepared()  # [T,D]
        routed_check = error_metrics(routed_output, reference)  # routed outputs: [T,D]
        if not routed_check["finite"] or routed_check["relative_l2_error"] > 0.02:
            raise RuntimeError(f"Routed-expert check failed: {routed_check}")
        # BF16 absolute differences grow with output magnitude; check each element before adding the residual.
        torch.testing.assert_close(routed_output, reference, rtol=args.rtol, atol=args.atol)
    operations: dict[str, Operation] = {
        "native_eager": native_complete,
        "native_compile": torch.compile(native_complete, fullgraph=True, dynamic=False),
        "mega_prepared": mega_prepared,
        "mega_complete": mega_complete,
        "mega_compile": lambda: compiled_adapted_experts(expert_inputs),
    }
    if args.scope == "block":
        operations = {
            "native_eager": native_block,
            "native_compile": torch.compile(native_block, fullgraph=True, dynamic=False),
            "mega_complete": mega_block,
            "mega_compile": torch.compile(adapted_block, fullgraph=True, dynamic=False),
        }
        reference = native_block()  # [T,D]
    try:
        return measure_operations(
            args,
            operations,
            reference,
            {
                "tokens": tokens,
                "pattern": pattern,
                "workload": "moe",
                "hidden": args.hidden,
                "intermediate": args.intermediate,
                "experts": args.experts,
                "topk": args.topk,
                "shared_intermediate": args.shared_intermediate,
                **{f"mega_routed_{key}": value for key, value in routed_check.items()},
                **{f"mega_compile_routed_{key}": value for key, value in compiled_routed_check.items()},
                "mega_workspace_bytes": buffer.buffer.numel() * buffer.buffer.element_size(),
            },
        )
    finally:
        buffer.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atol", type=float, default=0.01, help="BF16 absolute comparison tolerance")
    parser.add_argument("--rtol", type=float, default=0.02, help="BF16 elementwise relative tolerance for block scope")
    parser.add_argument("--scope", choices=["experts", "block"], default="experts")
    parser.add_argument("--workload", choices=["moe", "dense"], default="moe")
    parser.add_argument("--shared-intermediate", type=int, default=0)
    parser.add_argument("--num-layers", type=int, default=1, help="Layer count for labeled extrapolations only")
    parser.add_argument(
        "--profile-backend",
        choices=["native_eager", "native_compile", "mega_prepared", "mega_complete", "mega_compile"],
    )
    parser.add_argument("--profile-iters", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 512, 2048, 8192])
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=768)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--patterns", nargs="+", choices=["uniform", "skewed"], default=["uniform", "skewed"])
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["native_eager", "native_compile", "mega_prepared", "mega_complete", "mega_compile"],
        default=None,
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fast-math", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=ROOT / "build/fused_moe/results/bf16.json")
    args = parser.parse_args()
    if (
        min(
            *args.tokens, args.hidden, args.intermediate, args.experts, args.topk, args.warmup, args.iters, args.repeats
        )
        <= 0
    ):
        parser.error("Dimensions and iteration counts must be positive")
    if not (0 <= args.atol < float("inf") and 0 <= args.rtol < float("inf")):
        parser.error("Numerical tolerances must be finite and nonnegative")
    if args.num_layers <= 0 or args.profile_iters <= 0 or args.shared_intermediate < 0:
        parser.error("Layer/profile counts must be positive and shared intermediate nonnegative")
    if args.workload == "dense" and (args.scope != "block" or args.shared_intermediate != 0):
        parser.error("Dense mode requires --scope block and no shared expert")
    if args.scope == "experts" and args.shared_intermediate:
        parser.error("Shared experts require --scope block")
    allowed = ["native_eager", "native_compile"]
    if args.workload == "moe":
        allowed += ["mega_complete"] if args.scope == "block" else ["mega_prepared", "mega_complete"]
    if args.workload == "moe":
        allowed.append("mega_compile")
    if args.backends is None:
        args.backends = [name for name in allowed if name != "mega_compile"]
    if not set(args.backends).issubset(allowed):
        parser.error(f"Allowed backends for this workload/scope: {allowed}")
    if args.workload == "dense":
        args.patterns = ["uniform"]
    if args.profile_backend is not None:
        if args.cuda_graph or len(args.tokens) != 1 or len(args.patterns) != 1:
            parser.error("Profile one token count and routing pattern without --cuda-graph")
        if args.profile_backend not in allowed:
            parser.error("Profile backend is not supported for this workload/scope")
        args.backends = [args.profile_backend]
    if args.topk > args.experts:
        parser.error("topk must not exceed experts")
    return args


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("DeepGEMM BF16 Mega requires an SM10x GPU")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "cc": torch.cuda.get_device_capability(),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "i4_commit": revision(ROOT),
        "deepgemm_version": version("deep_gemm"),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "notes": "Scope=block includes RMSNorm, optional shared expert, and residual. Router, attention, token masks, and FSDP are excluded. Layer totals are extrapolations. Dense mode is a native BF16 baseline. mega_complete uses compiled norm/shared/residual around the direct kernel; mega_compile compiles the full block with an opaque custom operator and explicit mutable workspace. Outputs are validated before capture and after one untimed CUDA graph replay per capture; replay error metrics are recorded separately.",
    }
    print(json.dumps({"metadata": metadata}), flush=True)
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(dir=args.output.parent) as rendezvous:
        dist.init_process_group("gloo", init_method=f"file://{rendezvous}/store", rank=0, world_size=1)
        try:
            with torch.inference_mode():
                for tokens in args.tokens:
                    for pattern in args.patterns:
                        results.extend(
                            run_dense_case(args, tokens)
                            if args.workload == "dense"
                            else run_case(args, tokens, pattern)
                        )
                        args.output.write_text(json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n")
            if args.csv is not None and results:
                args.csv.parent.mkdir(parents=True, exist_ok=True)
                with args.csv.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(results[0]))
                    writer.writeheader()
                    writer.writerows(results)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
