# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Speed of one expert-parallel MoE layer per EP communication backend (Qwen3-235B-A22B shapes).

One MoE experts module (hidden 4096, moe_intermediate 1536, 128 experts, top-8, SwiGLU, bf16) is
sharded over every rank (EP = world size). Each rank routes ``--tokens-per-rank`` tokens with
perfectly even expert loads: a token's top-k experts come from a fixed random permutation of the
experts, cycled so every expert receives exactly ``world * T * K / E`` rows and each token still
spreads over as many ranks as random routing would.

Per iteration it times, with CUDA events on the compute stream:

* ``dispatch``, ``experts`` (grouped GEMMs + SwiGLU) and ``combine`` of the forward, for the
  backends built as dispatch -> grouped_mm -> combine (``all_to_all``, ``hybrid_ep``), split as
  training splits them: where the transport hands the experts the rows' routing scores (HybridEP),
  the experts apply them before ``down_proj``; otherwise ``combine`` applies them;
* the forward total and the forward + backward total (backward includes expert weight gradients
  and, as in training, the router-score gradients; the run fails if a backend produces none).

``--backend native`` (one rank only) runs the experts with no EP transport at all: the local
gather -> grouped_mm -> scatter-add path the model uses when expert parallelism is off. It is the
baseline for the EP=1 numbers; it reports totals only.

Modes: ``--host-synced`` sizes each call from host-read counts instead of the static capacity;
``--compile`` wraps each phase (or, for ``native``, the whole experts module) in
``torch.compile(dynamic=True)``; ``--cuda-graph`` captures one forward +
backward and times replays (forward + backward total only; sync-free dispatch only).

It reports each rank's median over the timed iterations, then the mean and maximum over ranks
(the maximum is what a synchronous training step waits for). One backend runs per process.

Single node (4 GPUs):
    torchrun --standalone --nproc_per_node=4 -m cosmos_framework.tools.moe.benchmark_ep_backends \\
        --backend hybrid_ep --tokens-per-rank 8192

Multiple nodes: launch one task per GPU with ``srun`` (``MASTER_ADDR``/``MASTER_PORT`` set to the first node); the
script reads ``SLURM_PROCID``/``SLURM_NTASKS``/``SLURM_LOCALID`` when ``RANK`` is unset.
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts
from cosmos_framework.parallelism.strategies.ep_backends import (
    EP_BACKENDS,
    ExpertParallelBackendConfig,
    _routes,
    close_ep_backends,
)
from cosmos_framework.parallelism.strategies.expert_parallel import (
    ExpertParallel,
    ExpertParallelExperts,
    ExpertParallelTransport,
    _reorder_tokens,
)

PHASES = ("dispatch", "experts", "combine", "fwd", "fwd_bwd")
# The local experts path without any EP transport (what the model runs when EP is off).
NATIVE = "native"


def _init_distributed() -> tuple[int, int, int]:
    """Use torchrun's env vars, or derive them from Slurm for ``srun`` launches."""
    if "RANK" not in os.environ and "SLURM_PROCID" in os.environ:
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
        os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
        os.environ.setdefault("MASTER_PORT", "29511")
        if "MASTER_ADDR" not in os.environ:
            raise RuntimeError("Set MASTER_ADDR to the first node's hostname for srun launches")
    rank, world, local_rank = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    return rank, world, local_rank


def _even_routing(
    rank: int, world: int, num_tokens: int, num_experts: int, top_k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:  # [T,K] int64, [T,K] fp32
    """Every expert gets exactly world*T*K/E routes; a token's K experts are distinct."""
    if (world * num_tokens * top_k) % num_experts:
        raise ValueError("world * tokens_per_rank * top_k must be divisible by num_experts for even loads")
    generator = torch.Generator().manual_seed(1234)
    permutation = torch.randperm(num_experts, generator=generator).to(device)  # [E]
    global_token = rank * num_tokens + torch.arange(num_tokens, device=device)  # [T]
    slot = (global_token[:, None] * top_k + torch.arange(top_k, device=device)[None, :]) % num_experts  # [T,K]
    expert_indices = permutation[slot]  # [T,K], distinct per row because K <= E
    scores = torch.rand(num_tokens, top_k, generator=torch.Generator().manual_seed(rank)).to(device)
    return expert_indices, scores / scores.sum(-1, keepdim=True)


def _count_tokens(expert_indices: torch.Tensor, num_experts: int) -> torch.Tensor:  # [E]
    return torch.bincount(expert_indices.flatten(), minlength=num_experts)


class _Timer:
    """CUDA-event timestamps on the current stream, read after one synchronize per iteration."""

    def __init__(self) -> None:
        self.events: dict[str, torch.cuda.Event] = {}

    def mark(self, name: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[name] = event

    def elapsed(self, start: str, end: str) -> float:
        return self.events[start].elapsed_time(self.events[end])


def _phases(experts: NativeMoEExperts, transport: object) -> tuple[Callable[..., Any], ...]:
    """The forward as three callables -- dispatch, local experts (grouped_mm), combine.

    Each backend is split at the same boundaries as its own training forward, so every phase times
    the work training does in it. The host-synced ``all_to_all`` backend (``ExpertParallelTransport``):
    the route sort/gather and its all-to-all count as dispatch; the score weighting and scatter-add
    count as combine. The split transports (``ep_backends``) follow ``_SplitTransport.forward``: the
    experts take the dispatched rows' scores when the transport hands them over (``row_scores``,
    HybridEP) and apply them before ``down_proj``, and combine then leaves them out.

    ``dispatch`` returns the routed rows, their per-expert counts, the combine state and the row
    scores for the experts (``None`` when combine applies the scores); ``run_experts`` takes the rows,
    counts and those scores; ``combine`` takes the experts' output, the state and the same scores.
    """
    if isinstance(transport, ExpertParallelTransport):

        def dispatch(x: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor, counts: torch.Tensor) -> Any:
            scores_sorted, token_order = _reorder_tokens(experts.top_k, scores, indices)  # 2x[T*K]
            routed_input, local_counts, context = transport.dispatch(x.index_select(0, token_order), counts)
            # The experts run unweighted, as in ExpertParallelTransport.forward: combine applies the scores.
            return routed_input, local_counts, (context, scores_sorted, token_order, x.shape[0]), None

        def run_experts(
            routed_input: torch.Tensor, local_counts: torch.Tensor, row_scores: torch.Tensor | None
        ) -> torch.Tensor:
            gate_up_proj, down_proj = (
                experts.gate_up_proj.to_local(),
                experts.down_proj.to_local(),
            )  # [E_local,2I,D], [E_local,D,I]
            return experts._run_experts(
                gate_up_proj,
                down_proj,
                routed_input,
                local_counts,
                row_scores,  # None: combine applies the scores
                act_fn=experts.act_fn,
            )

        def combine(routed_output: torch.Tensor, state: Any, row_scores: torch.Tensor | None) -> torch.Tensor:
            context, scores_sorted, token_order, num_tokens = state
            # As ExpertParallelTransport.forward: fp32 weighting, each token's rows summed in fp32, rounded once.
            weighted = transport.combine(routed_output, context) * scores_sorted.unsqueeze(-1)  # [R,D] fp32
            output = routed_output.new_zeros(num_tokens, routed_output.shape[-1], dtype=torch.float32)  # [T,D]
            return output.index_add(0, token_order, weighted).to(routed_output.dtype)  # [T,D]

        return dispatch, run_experts, combine

    def dispatch(x: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor, counts: torch.Tensor) -> Any:
        x, scores, indices = _routes(x, scores, indices, None)
        routed_input, local_counts, state = transport.dispatch(experts, x, scores, indices)
        return routed_input, local_counts, state, transport.row_scores(state)  # row scores: [P] fp32, or None

    def run_experts(
        routed_input: torch.Tensor, local_counts: torch.Tensor, row_scores: torch.Tensor | None
    ) -> torch.Tensor:
        return transport.run_experts(experts, routed_input, local_counts, row_scores)

    def combine(routed_output: torch.Tensor, state: Any, row_scores: torch.Tensor | None) -> torch.Tensor:
        return transport.combine(experts, routed_output, state, scored=row_scores is not None)

    return dispatch, run_experts, combine


def _profile_iteration(step: Callable[[], None], trace_path: str, rank: int) -> None:
    """Profile one iteration on every rank; rank 0 writes the trace and prints its GPU activity.

    Lists every kernel, memset and memcpy in start order (offset from the first, duration, name),
    then: activity count, summed durations, span (first start to last end), the union of busy
    intervals, and idle = span - busy, which is time the GPU waited (mostly on the CPU to launch).
    """
    dist.barrier()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        step()
        torch.cuda.synchronize()
    dist.barrier()
    if rank != 0:
        return
    prof.export_chrome_trace(trace_path)
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    gpu = sorted(
        (e for e in events if e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy") and "dur" in e),
        key=lambda e: e["ts"],
    )
    if not gpu:
        print("PROFILE no GPU activity recorded")
        return
    start = gpu[0]["ts"]
    print(f"PROFILE {len(gpu)} GPU activities, in start order (offset us, duration us, stream, name):")
    for e in gpu:
        name = e["name"].replace("\n", " ")
        print(f"PROFILE  {e['ts'] - start:9.1f} {e['dur']:9.1f}  s{e['args'].get('stream', '?')}  {name[:140]}")
    busy, cursor = 0.0, start
    for e in gpu:
        begin, end = max(e["ts"], cursor), e["ts"] + e["dur"]
        if end > begin:
            busy += end - begin
            cursor = end
    span = max(e["ts"] + e["dur"] for e in gpu) - start
    total = sum(e["dur"] for e in gpu)
    print(
        f"PROFILE summary: {len(gpu)} activities, summed {total / 1e3:.3f} ms, span {span / 1e3:.3f} ms, "
        f"busy {busy / 1e3:.3f} ms, idle {(span - busy) / 1e3:.3f} ms ({100 * (span - busy) / span:.0f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--backend",
        choices=(*EP_BACKENDS, NATIVE),
        required=True,
        help=f"EP backend, or {NATIVE!r} for the local experts path without EP (one rank only)",
    )
    parser.add_argument("--tokens-per-rank", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--moe-intermediate-size", type=int, default=1536)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--num-sms", type=int, default=None, help="SM budget for the hybrid_ep kernels")
    parser.add_argument(
        "--compile",
        action="store_true",
        help=(
            "torch.compile each phase (dynamic shapes, as production's per-block compile); library calls stay opaque"
        ),
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture forward + backward in one CUDA graph and time replays (needs sync-free dispatch)",
    )
    parser.add_argument(
        "--host-synced",
        action="store_true",
        help="Size each call from host-read token counts instead of the static, sync-free capacity",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json-out", default=None, help="Append one JSON result line to this file (rank 0)")
    parser.add_argument(
        "--profile",
        default=None,
        metavar="TRACE_JSON",
        help="After timing, profile one warm iteration (one graph replay with --cuda-graph) on every rank, "
        "write rank 0's Chrome trace here, and print its GPU activity in launch order with busy/idle totals",
    )
    args = parser.parse_args()

    rank, world, _ = _init_distributed()
    device = torch.device("cuda", torch.cuda.current_device())
    if args.num_experts % world:
        raise ValueError(f"num_experts={args.num_experts} must divide across EP size {world}")
    native = args.backend == NATIVE
    if native and world != 1:
        raise ValueError(f"--backend {NATIVE} runs without expert parallelism; launch one rank, not {world}")
    mesh = init_device_mesh("cuda", [world], mesh_dim_names=["ep"])

    torch.manual_seed(0)
    experts = NativeMoEExperts(args.hidden_size, args.moe_intermediate_size, args.num_experts, args.top_k)
    experts.init_weights()
    experts = experts.to(device=device, dtype=torch.bfloat16)
    if native:
        if args.host_synced:
            raise SystemExit(f"--backend {NATIVE} never reads token counts back to the host; drop --host-synced")
        transport: object | None = None
        sync_free = True
    else:
        config = ExpertParallelBackendConfig(
            backend=args.backend,
            max_tokens_per_rank=args.tokens_per_rank,
            num_sms=args.num_sms,
            sync_free=not args.host_synced,
        )
        parallelize_module(module=experts, device_mesh=mesh, parallelize_plan=ExpertParallel(ep_backend_config=config))
        assert isinstance(experts, ExpertParallelExperts)
        transport = experts.transport  # the installed transport object
        sync_free = config.fixed_capacity
    split = args.backend != NATIVE

    indices, routing_scores = _even_routing(rank, world, args.tokens_per_rank, args.num_experts, args.top_k, device)
    counts = _count_tokens(indices, args.num_experts)  # [E]
    hidden = torch.randn(args.tokens_per_rank, args.hidden_size, device=device, dtype=torch.bfloat16)
    grad_seed = torch.randn_like(hidden)

    dispatch, run_experts, combine = _phases(experts, transport) if split else (None, None, None)
    fused: Callable[..., torch.Tensor] = experts
    if args.compile:
        # Library dispatch/combine calls stay opaque (torch.compiler.disable); everything around
        # them compiles. dynamic=True matches the production block compile.
        if split:
            dispatch, run_experts, combine = (torch.compile(f, dynamic=True) for f in (dispatch, run_experts, combine))
        else:
            fused = torch.compile(experts, dynamic=True)

    def forward(x: torch.Tensor, scores: torch.Tensor, timer: _Timer | None = None) -> torch.Tensor:
        mark = timer.mark if timer is not None else (lambda _name: None)
        mark("start")
        if split:
            routed_input, local_counts, state, row_scores = dispatch(x, scores, indices, counts)
            mark("dispatched")
            routed_output = run_experts(routed_input, local_counts, row_scores)
            mark("computed")
            output = combine(routed_output, state, row_scores)
        else:
            output = fused(x, scores, indices, counts)
        mark("combined")
        return output

    def clear_grads(*tensors: torch.Tensor) -> None:
        for tensor in (*experts.parameters(), *tensors):
            tensor.grad = None

    def leaves() -> tuple[torch.Tensor, torch.Tensor]:  # [T,D] bf16, [T,K] fp32
        # The router's scores are trainable, so backward also reduces their gradients: all-to-all
        # locally after combine, HybridEP by combining them back from the expert ranks.
        return hidden.detach().clone().requires_grad_(True), routing_scores.detach().clone().requires_grad_(True)

    def check_grads(x: torch.Tensor, x_scores: torch.Tensor) -> None:
        # Outside the timed region: every backend must time the same backward.
        for name, tensor in (("hidden", x), ("router score", x_scores)):
            if tensor.grad is None or not bool(tensor.grad.isfinite().all()):
                raise RuntimeError(f"{args.backend}: backward produced no finite {name} gradient")

    samples: dict[str, list[float]] = {phase: [] for phase in PHASES}
    if args.cuda_graph:
        if not sync_free:
            raise SystemExit("--cuda-graph needs sync-free dispatch (static capacity); drop --host-synced")
        # Warm up (allocations, library buffers, compilation) on a side stream, then capture one
        # forward + backward. Inputs, gradient seed and parameters are static across replays.
        static_x, static_scores = leaves()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(args.warmup):
                clear_grads(static_x, static_scores)
                forward(static_x, static_scores).backward(grad_seed)
        torch.cuda.current_stream().wait_stream(side)
        clear_grads(static_x, static_scores)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward(static_x, static_scores).backward(grad_seed)
        torch.cuda.synchronize()
        for _ in range(args.iters):
            dist.barrier()
            timer = _Timer()
            timer.mark("start")
            graph.replay()
            timer.mark("backward")
            torch.cuda.synchronize()
            samples["fwd_bwd"].append(timer.elapsed("start", "backward"))
        check_grads(static_x, static_scores)  # the replays wrote the graph's gradients
    else:
        for step in range(args.warmup + args.iters):
            x, x_scores = leaves()
            clear_grads()
            dist.barrier()
            timer = _Timer()
            forward(x, x_scores, timer).backward(grad_seed)
            timer.mark("backward")
            torch.cuda.synchronize()
            if step == 0:
                check_grads(x, x_scores)
            if step < args.warmup:
                continue
            if split:
                samples["dispatch"].append(timer.elapsed("start", "dispatched"))
                samples["experts"].append(timer.elapsed("dispatched", "computed"))
                samples["combine"].append(timer.elapsed("computed", "combined"))
            samples["fwd"].append(timer.elapsed("start", "combined"))
            samples["fwd_bwd"].append(timer.elapsed("start", "backward"))

    if args.profile:

        def one_iteration() -> None:
            if args.cuda_graph:
                graph.replay()
            else:
                x, x_scores = leaves()
                clear_grads()
                forward(x, x_scores).backward(grad_seed)

        _profile_iteration(one_iteration, args.profile, rank)
    if args.cuda_graph:
        # Release the graph (and the library buffers its memory pool pins) before the library's
        # own teardown.
        del graph
        torch.cuda.synchronize()

    local = torch.tensor(
        [statistics.median(samples[p]) if samples[p] else float("nan") for p in PHASES], device=device
    )  # [P]
    gathered = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(gathered, local)
    per_rank = torch.stack(gathered)  # [world,P]
    peak_gb = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device=device)
    dist.all_reduce(peak_gb, op=dist.ReduceOp.MAX)

    if rank == 0:
        mean = per_rank.nanmean(0).tolist()
        worst = per_rank.max(0).values.tolist()
        # Dispatch moves every (token, expert) row's activations: T * K * D bf16 per rank.
        dispatch_bytes = args.tokens_per_rank * args.top_k * args.hidden_size * 2
        result = {
            "backend": args.backend,
            "ep": world,
            "tokens_per_rank": args.tokens_per_rank,
            "sync_free": sync_free,
            "compiled": args.compile,
            "cuda_graph": args.cuda_graph,
            "shape": [args.hidden_size, args.moe_intermediate_size, args.num_experts, args.top_k],
            # Phases this mode can't time separately are NaN; JSON has no NaN, so write null.
            **{f"{p}_ms_mean": round(m, 3) if m == m else None for p, m in zip(PHASES, mean, strict=True)},
            **{f"{p}_ms_max": round(w, 3) if w == w else None for p, w in zip(PHASES, worst, strict=True)},
            "dispatch_GBps_per_rank": round(dispatch_bytes / (mean[0] * 1e-3) / 1e9, 1) if mean[0] == mean[0] else None,
            "peak_mem_GB": round(peak_gb.item(), 2),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        line = " | ".join(f"{p} {m:7.3f}/{w:7.3f}" for p, m, w in zip(PHASES, mean, worst, strict=True) if m == m)
        mode = (
            ("sync-free" if sync_free else "host-synced")
            + ("+compile" if args.compile else "")
            + ("+graph" if args.cuda_graph else "")
        )
        print(
            f"RESULT {args.backend:10s} {mode:25s} EP{world} T={args.tokens_per_rank} ms mean/max: {line} | peak {peak_gb.item():.1f} GB"
        )
        print("JSON " + json.dumps(result), flush=True)
        if args.json_out:
            with open(args.json_out, "a") as f:
                f.write(json.dumps(result) + "\n")
    dist.barrier()
    close_ep_backends()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
