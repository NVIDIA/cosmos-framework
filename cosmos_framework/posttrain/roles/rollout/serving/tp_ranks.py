# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Tensor-parallel ranks of a vLLM 0.30.0 engine take what a step decides from rank 0.

Under tensor parallelism vLLM's V2 model runner runs the sampler, the rejection sampler and a drafter on every
rank, each from that rank's own copy of the hidden states, and relies on the ranks arriving at the same tokens.
The copies can differ in their last digits (measured on a 461B mixture-of-experts target at TP 4 by the drafter
package's serving release, whose `cosmos_specdec_vllm/ranks.py` this follows): a compiled reduction can keep
the form each rank timed fastest, and two forms can add in different orders. With a replicated head this
can affect local logits. With an all-gathered vocabulary the target logits are shared, so hidden-state
differences alone do not imply different samples. Draft proposals are a separate decision. A rank that drafts
another block feeds its share of the model another sequence from then on. vLLM 0.30.0 exchanges tokens only
for pipeline parallelism and for batch-sharded sampling, which needs a head split by rank.

So every rank other than 0 overwrites, with rank 0's:

    sampled   the sampler's output of a step: the tokens the target sampled and, with a drafter, how many of the
              drafted tokens it kept and rejected (``GPUModelRunner.sample``)
    drafted   the block the speculator drafted for the next step (``speculator.propose``)

Rank 0's own results are not touched and only they reach the engine, so the engine's output is what rank 0
computes. What the exchange does not cover: each rank still routes its share of a MoE layer from its own copy of
the router's input, so ranks whose copies differ can pick different experts for a token they agree on.

Each message goes out after the step's captured graphs, through the tensor-parallel group's NCCL communicator.
Every rank has to take part in the same collectives in the same order, so none of them depends on anything a rank
computes:

- A message is the exchange's whole buffer, of a length fixed when the engine starts (``max_num_seqs`` rows of a
  part's width for each part). The rows a step fills are its number of requests, ``input_batch.num_reqs``, which
  the scheduler's output hands to every rank; no caller passes a row count taken from a tensor a rank computed.
- Its first word carries the shapes rank 0 holds. A rank whose own shapes differ keeps its own results for that
  step (it never takes a block cut to another shape) and counts the step, on the device, without waiting for it.
- Every `CHECK_EVERY` steps all ranks sum those counts over the group (one all-reduce, one wait for the device) and,
  if any rank counted a step, every rank stops with the same error in the same step. One rank stopping alone would
  not stop the engine: vLLM's executor reads a step's reply from rank 0 only, and the others would wait for it in
  their next collective.

``ENVIRONMENT`` selects what an engine's workers do (``runtime.engine_environment``; the service sets the resolved mode
in every engine's environment, `resolved_mode`):

    on        take rank 0's results
    check     as ``on``, and count the steps in which a rank's own results differed from rank 0's before they were
              overwritten: how often the ranks would have parted. Of the sampler's tokens only those it counts as
              sampled are compared: behind them a row holds what earlier steps left, which differs by rank
              (measured: in half of the steps) and reaches nothing
    observe   compare and count, keep each rank's own results: the engine as it runs without the exchange
    off       nothing. The service default unless a caller supplies a different default for its draft

`report` returns a worker's counts (``PosttrainWeightExtension.posttrain_rank_agreement``).
"""

from __future__ import annotations

import importlib.metadata
import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

ENVIRONMENT = "POSTTRAIN_TP_RANK_EXCHANGE"
MODES = ("off", "on", "check", "observe")
VLLM_VERSION = "0.30.0"
# Steps between two looks of the ranks at whether every rank's results had the shapes of rank 0's.
CHECK_EVERY = 512
_INSTALLED = "_posttrain_takes_rank_0"
# This process's exchanges by name (`report`).
_EXCHANGES: dict[str, Exchange] = {}


def resolved_mode(environment: Mapping[str, str], default: str = "off") -> str:
    """The mode ``ENVIRONMENT`` names in ``environment``, or ``default``; refuses any other value.

    The service resolves it once from the shared ``runtime.engine_environment`` and sets it in every engine's
    environment on every node (``processes.run_node``), so the ranks of a replica that spans nodes run one mode
    whatever each node inherited: a rank in another mode would leave the others waiting in their broadcasts.
    """
    mode = environment.get(ENVIRONMENT) or default
    if mode not in MODES:
        raise ValueError(f"{ENVIRONMENT} must be one of {MODES}, got {mode!r}")
    return mode


def resolve_rank_exchange(
    environment: Mapping[str, str],
    *,
    tensor_parallel_size: int,
    weight_updates: bool,
    draft_installs_exchange: bool = False,
) -> dict[str, str]:
    """Validate the shared settings before allocation and resolve the same overrides at launch."""
    mode = resolved_mode(environment, default="on" if draft_installs_exchange else "off")
    if mode == "off" or tensor_parallel_size == 1:
        return {ENVIRONMENT: "off"}
    # DSpark Conv installs the hooks when the worker builds the draft. Other engines
    # need the weight extension. A V1 worker would skip its peers' V2 broadcasts.
    if not weight_updates and not draft_installs_exchange:
        raise ValueError(f"{ENVIRONMENT} requires runtime.weight_updates or a DSpark Conv draft")
    if environment.get("VLLM_USE_V2_MODEL_RUNNER", "1") != "1":
        raise ValueError(f"{ENVIRONMENT} requires VLLM_USE_V2_MODEL_RUNNER=1")
    return {ENVIRONMENT: mode, "VLLM_USE_V2_MODEL_RUNNER": "1"}


def configured_mode(default: str) -> str:
    """Resolve the worker mode and check the release before importing any vLLM internals."""
    mode = resolved_mode(os.environ, default)
    if mode != "off":
        version = importlib.metadata.version("vllm")
        if version != VLLM_VERSION:
            raise RuntimeError(
                f"the tensor-parallel rank exchange is written for vllm=={VLLM_VERSION}, found {version}"
            )
    return mode


class Exchange:
    """One kind of message from rank 0 to the other ranks: a few integer tensors with a row a request.

    The message is the whole buffer, ``[shape word, part 0, part 1, ...]``: part ``i`` lies at a fixed place and
    holds ``max_rows`` rows of ``widths[i]`` integers, of which a step fills the first ``rows`` rows and, of a part
    narrower than its width, the first columns. The message's length is therefore the same in every step and on
    every rank. A part that is None takes no part in the overwrite.

    ``rows`` is the step's number of requests as the scheduler handed it to every rank
    (``input_batch.num_reqs``), never the row count of a tensor a rank computed: a rank whose tensor has another
    row count, another width or another None than rank 0's is a rank whose shapes differ, see the module docstring.
    """

    def __init__(
        self,
        name: str,
        *,
        rank: int,
        mode: str,
        max_rows: int,
        widths: tuple[int, ...],
        device: torch.device | str,
        broadcast: Callable[[torch.Tensor], None],
        total: Callable[[torch.Tensor], torch.Tensor],
        valid_by: int | None = None,
    ) -> None:
        import torch

        self.name, self.rank, self.mode = name, rank, mode
        self.max_rows, self.widths = max_rows, widths
        # The part whose value says how many columns of a row of part 0 hold a result (the sampler's count of
        # sampled tokens: what lies behind them in a row is left over from earlier steps). Only those are compared.
        self.valid_by = valid_by
        # ``broadcast(message)``: rank 0's message into every rank's. ``total(counts)``: the counts summed over
        # the ranks. Both are collectives: every rank calls them in the same steps.
        self.broadcast, self.total = broadcast, total
        self.buffer = torch.zeros(1 + max_rows * sum(widths), dtype=torch.int64, device=device)
        self.regions: list[torch.Tensor] = []  # part i: [max_rows, widths[i]], a view of the buffer
        offset = 1
        for width in widths:
            self.regions.append(self.buffer[offset : offset + max_rows * width].view(max_rows, width))
            offset += max_rows * width
        # Counted on the device, without waiting for it: steps in which this rank's shapes were not rank 0's
        # (on rank 0: steps whose parts did not fit the message), and steps in which this rank's own results
        # differed from rank 0's.
        self.shape_mismatches = torch.zeros(1, dtype=torch.int64, device=device)
        self.parted = torch.zeros((), dtype=torch.int64, device=device)
        self.steps = 0

    def shape_word(self, parts: tuple[torch.Tensor | None, ...], rows: int) -> int:
        """The step's rows and each part's columns (or its absence) as one integer; negative, and different on
        every rank, when a part of this rank does not fit ``rows`` rows of its width."""
        base = max(self.widths) + 2
        word = rows
        for part, width in zip(parts, self.widths, strict=True):
            if part is None:
                word = word * base
                continue
            columns = part.shape[1] if part.ndim == 2 else 1
            if part.ndim not in (1, 2) or part.shape[0] != rows or columns > width:
                return -1 - self.rank
            word = word * base + columns + 1
        return word

    def __call__(self, parts: tuple[torch.Tensor | None, ...], rows: int) -> None:
        """Overwrite a step's ``parts`` (each ``[rows]`` or ``[rows, columns]``) with rank 0's.

        ``rows`` has to be the scheduler's number of requests of the step (``input_batch.num_reqs``).
        """
        # Both are the same on every rank (the scheduler's count, the call site's parts), so every rank raises
        # here in the same step, before any of them enters a collective.
        if rows > self.max_rows or len(parts) != len(self.widths):
            raise RuntimeError(
                f"tensor-parallel exchange {self.name!r}: a step of {rows} requests with {len(parts)} parts does not "
                f"fit the message of {self.max_rows} requests and {len(self.widths)} parts"
            )
        word = self.shape_word(parts, rows)
        fits = word >= 0
        if self.rank == 0:
            # Filled by a kernel: an element set from the host is copied there, which waits for the device.
            self.buffer[:1].fill_(word)
            if fits:
                for region, part in zip(self.regions, parts, strict=True):
                    if part is not None:
                        own = part if part.ndim == 2 else part.unsqueeze(1)
                        region[:rows, : own.shape[1]].copy_(own)
            else:
                self.shape_mismatches += 1
        self.broadcast(self.buffer)
        self.steps += 1
        if self.rank != 0:
            # On the device, not waited for: whether rank 0 held this rank's shapes in this step.
            same = self.buffer[0] == word
            self.shape_mismatches += self.buffer[:1] != word
            if fits:
                self._take(parts, rows, same)
        if self.steps % CHECK_EVERY == 0:
            self.stop_together()

    def _take(self, parts: tuple[torch.Tensor | None, ...], rows: int, same: torch.Tensor) -> None:
        """Compare this rank's parts with rank 0's and take rank 0's, both only where ``same`` (a boolean on the
        device) says the message holds this rank's shapes; otherwise the rank keeps its own."""
        import torch

        differs = torch.zeros((), dtype=torch.bool, device=self.buffer.device)
        valid = None
        if self.valid_by is not None and parts[self.valid_by] is not None:
            counts = self.regions[self.valid_by][:rows, :1]  # [rows, 1] rank 0's count of results in each row
            valid = torch.arange(self.widths[0], device=self.buffer.device).unsqueeze(0) < counts  # [rows, width]
        for index, (region, part) in enumerate(zip(self.regions, parts, strict=True)):
            if part is None:
                continue
            own = part if part.ndim == 2 else part.unsqueeze(1)
            view = region[:rows, : own.shape[1]]
            if self.mode in ("check", "observe"):
                unequal = own != view
                if index == 0 and valid is not None:
                    unequal &= valid[:, : own.shape[1]]
                differs |= unequal.any()
            if self.mode != "observe":
                own.copy_(torch.where(same, view.to(own.dtype), own))
        self.parted += differs & same

    def stop_together(self) -> None:
        """Every rank's look, in the same step: stop if any rank counted a step whose shapes were not rank 0's."""
        counted = int(self.total(self.shape_mismatches))
        if counted:
            raise RuntimeError(
                f"tensor-parallel rank {self.rank}, exchange {self.name!r}: up to step {self.steps} the ranks counted "
                f"{counted} steps in which a rank's results did not have the shapes of rank 0's (this rank: "
                f"{int(self.shape_mismatches)}). Such a rank kept its own results for the step, so the ranks may "
                "hold different sequences; every rank stops here."
            )

    def report(self) -> dict[str, Any]:
        """This rank's counts; reading them waits for the device."""
        return {
            "rank": self.rank,
            "mode": self.mode,
            "steps": self.steps,
            "parted_steps": int(self.parted),
            "shape_mismatches": int(self.shape_mismatches),
        }


def report() -> dict[str, dict[str, Any]]:
    """The counts of this process's exchanges by name; empty where none is installed."""
    return {name: exchange.report() for name, exchange in _EXCHANGES.items()}


def sample_as_rank_0(
    sample: Callable[..., Any],
    exchange_of: Callable[..., Exchange],
    take_drafts: Callable[[Any], None],
) -> Callable[..., Any]:
    """``GPUModelRunner.sample`` whose sampler output is rank 0's.

    The step's rows are ``input_batch.num_reqs``, the scheduler's number of requests, which every rank holds.
    """

    def sample_and_take(self: Any, hidden_states: Any, input_batch: Any, grammar_output: Any) -> Any:
        take_drafts(self)
        output = sample(self, hidden_states, input_batch, grammar_output)
        sampler_output = output[0]
        width = 1 + int(self.num_speculative_steps)
        exchange_of(self, "sampled", (width, 1, 1), valid_by=1)(
            (sampler_output.sampled_token_ids, sampler_output.num_sampled, sampler_output.num_rejected),
            int(input_batch.num_reqs),
        )
        return output

    return sample_and_take


def propose_as_rank_0(
    propose: Callable[..., torch.Tensor],
    exchange_of: Callable[..., Exchange],
    runner: Any,
    steps: int,
) -> Callable[..., torch.Tensor]:
    """A speculator's ``propose`` whose drafted block is rank 0's.

    The step's rows are ``input_batch.num_reqs`` (``propose``'s first argument), not the row count of the block
    this rank drafted: a rank that drafted another number of rows is one whose shapes differ.
    """

    def propose_and_take(*args: Any, **kwargs: Any) -> torch.Tensor:
        drafts = propose(*args, **kwargs)  # [num_reqs, steps]
        input_batch = kwargs["input_batch"] if "input_batch" in kwargs else args[0]
        exchange_of(runner, "drafted", (steps,))((drafts,), int(input_batch.num_reqs))
        return drafts

    return propose_and_take


def install(default: str = "off") -> str:
    """Have this worker's model runner take rank 0's results, as ``ENVIRONMENT`` or ``default`` says; the mode.

    Called in a worker once its tensor-parallel group exists. The worker extension handles engines
    with and without a draft. A draft integration can also call this with its own default.
    Idempotent. Does nothing at tensor parallel 1.
    """
    mode = configured_mode(default)
    if mode == "off":
        return mode
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    group = get_tp_group()
    if group.world_size == 1 or getattr(GPUModelRunner, _INSTALLED, False):
        return mode
    comm = getattr(group.device_communicator, "pynccl_comm", None)
    if comm is None or comm.disabled:
        raise RuntimeError("the tensor-parallel ranks take a step's results from rank 0 through NCCL, which is off")
    rank = group.rank_in_group

    def broadcast(message: torch.Tensor) -> None:
        comm.broadcast(message, src=0)

    def total(counts: torch.Tensor) -> torch.Tensor:
        return comm.all_reduce(counts)

    def exchange_of(runner: Any, name: str, widths: tuple[int, ...], valid_by: int | None = None) -> Exchange:
        exchange = _EXCHANGES.get(name)
        if exchange is None:
            # The same on every rank: the engine's configuration.
            max_rows = int(runner.vllm_config.scheduler_config.max_num_seqs)
            exchange = _EXCHANGES[name] = Exchange(
                name,
                rank=rank,
                mode=mode,
                max_rows=max_rows,
                widths=widths,
                device=runner.device,
                broadcast=broadcast,
                total=total,
                valid_by=valid_by,
            )
        return exchange

    def take_drafts(runner: Any) -> None:
        """Wrap this runner's speculator once: the block it returns is rank 0's. A subclass's own ``propose``
        (the suffix-first speculator's) runs first, so what crosses is the block the engine will verify."""
        speculator = getattr(runner, "speculator", None)
        if speculator is None or getattr(speculator, _INSTALLED, False):
            return
        steps = int(runner.num_speculative_steps)
        speculator.propose = propose_as_rank_0(speculator.propose, exchange_of, runner, steps)
        setattr(speculator, _INSTALLED, True)

    GPUModelRunner.sample = sample_as_rank_0(GPUModelRunner.sample, exchange_of, take_drafts)
    setattr(GPUModelRunner, _INSTALLED, True)
    init_logger("vllm.posttrain.tp_ranks").info(
        "tensor-parallel rank %d of %d: sampler and draft exchange with rank 0 (%s=%s)",
        rank,
        group.world_size,
        ENVIRONMENT,
        mode,
    )
    return mode


def install_when_built() -> None:
    """Call `install` once this process's model runner is built (its tensor-parallel
    group does not exist when vLLM imports the worker extension). Only where ``ENVIRONMENT`` asks for it."""
    if configured_mode("off") == "off":
        return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    build = GPUModelRunner.__init__
    if getattr(build, _INSTALLED, False):
        return

    def build_and_install(self: Any, *args: Any, **kwargs: Any) -> None:
        build(self, *args, **kwargs)
        install()

    setattr(build_and_install, _INSTALLED, True)
    GPUModelRunner.__init__ = build_and_install
