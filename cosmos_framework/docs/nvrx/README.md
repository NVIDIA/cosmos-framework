# NVRX integration for the Cosmos framework

## Purpose

[NVIDIA Resiliency Extension (NVRX)](https://github.com/NVIDIA/nvidia-resiliency-ext)
provides the launcher used for in-job restarts. See the upstream repository for
NVRX documentation and integration examples.

Provide shared training recovery infrastructure across current and future model
generations. Model architecture, size, data, and parallelism remain recipe-owned.
The current integration recovers from trainer process exits within a fixed Slurm
allocation, using the existing Cosmos training entry and checkpoint loader.

## Current scope

Current end-to-end qualification covers **Cosmos framework generator training
only**. Tests use the existing Lance-backed 2B recipe,
standard DCP object-store checkpoints, and one or four GB200 nodes.

The shared launch infrastructure does not establish NVRX support for Reasoner,
tokenizer training, standalone inference/evaluation, SILA, or other pipelines.
Those workloads require separate integration and qualification.

| Capability                                          | Status                                                              |
| --------------------------------------------------- | ------------------------------------------------------------------- |
| In-job worker-group restart after a trainer exits   | Available; validated on one and four GB200 nodes (four and 16 GPUs) |
| Restore through the existing Cosmos checkpointer    | Validated with standard DCP object-store checkpoints                |
| Configurable restart budget and rendezvous settings | Available                                                           |
| Native job-wide per-cycle logs and cycle metadata   | Available                                                           |
| Larger-allocation / large-model recovery            | Qualification pending                                               |
| Application hang detection                          | Integration pending                                                 |
| Hot-spare promotion and unhealthy-node exclusion    | Integration pending                                                 |
| APS and outer failure autoresubmission with NVRX    | Currently disabled; coexistence integration pending                 |
| Checkpoint-progress reporting to NVRX               | Integration pending                                                 |
| Attribution service integration                     | Integration pending                                                 |

## Launch and recovery flow

```text
Framework submission CLI or generator helper
  -> Slurm: one supervisor task per allocated node
  -> NVRX launcher: one worker per allocated GPU
  -> existing Cosmos trainer

Trainer exits -> NVRX replaces the worker group -> Cosmos restores a checkpoint
```

The submission CLI's `--gpus-per-node` selects the GPU allocation and NVRX worker
count per node, defaulting to four. Every allocated node is
active; adding nodes increases the training world size rather than creating spares.
An unrecoverable supervisor or node failure can still end the Slurm step.

NVRX assigns worker ranks and owns startup, cleanup, and restarts. The Cosmos
runtime preserves those ranks, executes the original trainer, and gives each
local worker a separate Triton cache that can be reused across restart attempts.

## Requirements

Use the checkout's `packages/launcher` with `tasks_per_node` support and a training
container with Python >=3.11 and NVRX >=0.7.1. The optional framework `resiliency`
extra pins NVRX 0.7.1; `--nvrx` does not install dependencies.

Supply your own training image with `--docker-image /path/to/image.sqsh`.
The supervisor checks for NVRX >=0.7.1 at startup.

Before starting NVRX, each node supervisor detects GPU-to-CPU-NUMA affinity using
`nvidia-smi`, matching GPU UUIDs to the actual CUDA-visible device order. A
short-lived CUDA probe honors `CUDA_VISIBLE_DEVICES` without initializing CUDA
in the supervisor. Equal consecutive GPU groups on NUMA nodes 0, 1, ... set
`NVRX_GPUS_PER_NUMA` automatically: for example, `[0, 0, 1, 1]` sets `2`, while
`[0, 0, 0, 0, 1, 1, 1, 1]` sets `4`. This uses the reported topology rather than
the cluster name or GPU model, including future hardware with a supported layout.

NVRX starts each trainer through `numactl` with CPU and memory binding before
Python imports, on initial launch and every restart. Unsupported layouts,
unavailable topology information, or missing `numactl` produce a `WARNING` with
a link to the [NVRX NUMA configuration documentation](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.1/docs/source/fault_tolerance/deployment.rst#numa-binding);
training proceeds without automatic NVRX binding. Interleaved, uneven, or
non-zero-based NUMA groups cannot be represented by NVRX's
`numa_node = local_rank // gpus_per_numa` mapping. Configure device ordering and
binding for that hardware explicitly. An explicit
`--env NVRX_GPUS_PER_NUMA=<value>` or programmatic environment setting bypasses
detection and is preserved; it requires `numactl` and a compatible GPU ordering.

## Enable NVRX for a recipe

### Public runtime checks

The public package contains the runtime and command builder. Scheduler
submission requires a separate launcher and an allocation. Check command
construction from the repository root before integrating a scheduler.

```bash
python -m pytest cosmos_framework/runtime/launch/nvrx_test.py
```

The settings below describe the launcher contract. A unit test cannot
establish recovery after a worker failure.

| Option                      | Default when NVRX is enabled | Purpose                                                    |
| --------------------------- | ---------------------------- | ---------------------------------------------------------- |
| `--nvrx-max-restarts`       | `3`                          | In-job restarts after the initial launch; must be positive |
| `--nvrx-rendezvous-port`    | `29400`                      | Common rendezvous port on the allocation's first host      |
| `--nvrx-rendezvous-timeout` | `1200` seconds               | Rendezvous join timeout, not a training-step hang timeout  |

The defaults are owned by [`NvrxConfig`](../../runtime/launch/nvrx.py).
`--max-retries` controls outer retries and does not set NVRX's restart budget.

Current NVRX mode disables APS (Automated Productivity Service / Heimdall), outer
failure autoresubmission, and automatic profiling. Explicit profiling is rejected.
Without NVRX, the existing APS defaults remain. OneLogger onboarding remains
required on GCP GB200.

The CLI's `--segment-size` sets Slurm scheduling placement and NVRX rank grouping
from the same value. Sizes greater than one are forwarded as `--ft-segment`, in
nodes, so NVRX assigns contiguous node ranks within NVLink domains. The node count
must be divisible by the segment size. Size one leaves `--ft-segment` unset and
does not require a ClusterUUID query. Programmatic submissions use the executor's
Slurm `segment` directive, including the generator helper's clamped value.
Hot-spare replacement remains outside the current scope. Qualify rank locality
and rendezvous startup at the intended scale.

`--preflight` is explicit in the CLI; the programmatic helper
separately auto-enables it at 32+ nodes when its argument is left as `None`.

### Qualify a recipe

Use the same model, data, image and allocation with and without supervision.
Save a checkpoint before testing recovery, then confirm the resumed step
and final exit status.

## Recovery verification

In a dedicated, authorized fault-injection test:

1. Confirm the expected supervisors, worker ranks/world size, and Slurm job ID.
2. Wait for the final Cosmos `Saved checkpoint to ...` confirmation. A requested
   async save or completed model-shard upload is not a completed checkpoint.
3. Identify one trainer from its native rank/PID log and verify its job identity
   and process-group leadership before killing it. Keep the supervisor alive.
4. Confirm a higher worker restart count, replacement of the full worker group,
   checkpoint restore, resumed optimizer updates, and a newer completed checkpoint.
5. Confirm the same Slurm job and intended W&B run ID continue through recovery.

Use native timestamps to measure kill-to-first-resumed-update latency. W&B can
omit replayed steps at or below its previous recorded step. Keep evidence on
shared storage; node-local caches may use `/tmp`. NVRX uses this log structure:

```text
$SLURM_LOG_DIR/
├── log_<SLURM_PROCID>.txt
└── nvrx/
    ├── application_cycle0.log
    ├── application_cycle1.log
    ├── nvrx.log
    ├── nvrx_grpc_root.log
    └── cycles/
```

| Path                            | Granularity                    | Contents                                                                                                                                                                                                                               |
| ------------------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nvrx/application_cycle<N>.log` | Entire job, one file per cycle | Combined trainer stdout and stderr from all nodes/GPUs, with NVRX-added global-rank prefixes. Includes training, checkpoint, and application error messages. Cycle 0 is the initial launch; subsequent files separate recovery cycles. |
| `nvrx/nvrx.log`                 | Entire job, across cycles      | NVRX launcher and rendezvous output from all supervisors, including worker failures, cleanup, and restart events.                                                                                                                      |
| `nvrx/nvrx_grpc_root.log`       | Job-wide logging server        | Automatically generated gRPC server diagnostics, including log flush and shutdown status.                                                                                                                                              |
| `nvrx/cycles/`                  | Structured cycle metadata      | NVRX-generated records describing cycles and attempts; these are metadata files, not trainer stdout/stderr.                                                                                                                            |
| `log_<SLURM_PROCID>.txt`        | Per node when NVRX is enabled  | Executor startup/preflight and supervisor-console output before NVRX redirects its streams; trainer output is in the application cycle logs.                                                                                           |

All supervisors use the same absolute application prefix and launcher-log path.
NVRX automatically enables gRPC log collection on the rendezvous host, which is
the single writer to shared storage. No log is grouped by Slurm segment.
Per-worker stdout/stderr files and console teeing are replaced by the cycle logs.
Without NVRX, the existing per-GPU `log_<SLURM_PROCID>.txt` behavior is unchanged.
These native NVRX files remain on shared storage; they are not automatically
uploaded to W&B.

Worker restart count and the cycle file's attempt index are different fields;
inspect cycle number as well. Generated batch scripts and staged credentials
remain private and must not be committed. Detailed experiment results and
operational artifacts are maintained separately from this configuration guide.

## Pending work

- **Hang detection:** add rank-monitor client hooks around setup, steps, and
  checkpoint operations; configure timeouts and qualify injected hangs.
  Megatron's `--enable-ft-package` is its own integration flag, not a Cosmos option.
- **Hot spares:** implement active/spare topology, unhealthy-node exclusion,
  promotion, and rank placement while preserving the active world size. Qualify
  node/segment failure domains; a trainer exit on a healthy node need not use a spare.
- **APS coexistence:** integrate NVRX-aware outer recovery and verify terminal
  no-restart verdicts. Replace the forced disablement across the CLI and shared
  helper, update regression tests, and qualify the executor/service behavior.
- **Checkpoint progress:** report fully completed checkpoints in NVRX's expected
  format before enabling no-progress termination. Do not use Cosmos's checkpoint-name
  marker as an integer iteration file or publish an unfinished async save.
- **Attribution:** connect the deferred service integration as needed.
- **Qualification:** larger-allocation/large-model recovery, repeated failures, restart
  budget exhaustion, supervisor/rendezvous-host failure boundaries, independent
  orphan cleanup, and checkpoint/data replay correctness.

Agents should inspect the selected recipe and environment, map requirements to
this scope, and identify unsupported capabilities before promising a configuration.
Additional hot-spare flags, hang hooks, or APS behavior require implementation;
raw `ft_launcher` options are not Cosmos recipe overrides.

## Code map

| Responsibility                    | Source                                                                   |
| --------------------------------- | ------------------------------------------------------------------------ |
| Settings and command construction | [`runtime/launch/nvrx.py`](../../runtime/launch/nvrx.py)                 |
| Supervisor and worker runtime     | [`runtime/launch/nvrx_runtime.py`](../../runtime/launch/nvrx_runtime.py) |

See the [NVRX usage guide](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/v0.7.1/docs/source/fault_tolerance/usage_guide.rst)
for library behavior. Update this guide's scope and configuration when the
integration changes; keep per-run reports and private session notes separate.
