# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Adam directions with relative steps and a complete-matrix sphere constraint."""

from collections.abc import Callable, Iterable
from fractions import Fraction
from itertools import groupby
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Placement, Replicate, Shard


def _resolve_norm(norm: torch.Tensor) -> torch.Tensor:  # [] or [N]
    if isinstance(norm, DTensor):
        # Resolve the partial norm across shards without gathering the matrix.
        # Already-replicated mesh dimensions do not contribute another copy.
        norm = norm.redistribute(placements=[Replicate()] * norm.device_mesh.ndim).to_local()  # [], [N] on each rank
    return norm


def _local(tensor: torch.Tensor) -> torch.Tensor:  # [R,C] -> [local_R,C]
    """This rank's part of a matrix: the local shard of a DTensor, or the tensor itself."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _matrix_norms(matrices: list[torch.Tensor], layout: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Global Frobenius norms of matrices given as this rank's parts, all laid out like ``layout``."""
    if not isinstance(layout, DTensor):
        return tuple(torch.linalg.vector_norm(matrix, dtype=torch.float64).float() for matrix in matrices)  # N scalars

    mesh = layout.device_mesh
    # Sum squared local norms only across shard axes. HSDP replicas already hold the same contribution.
    placements = tuple(Partial("sum") if isinstance(p, Shard) else p for p in layout.placements)
    squares = [torch.linalg.vector_norm(matrix, dtype=torch.float64).square() for matrix in matrices]  # N scalars
    # Several norms share one collective, including a lone matrix's weight and direction norms.
    pack = len(squares) > 1
    partials = [torch.stack(squares)] if pack else squares  # one [N] or one scalar
    norms = tuple(_resolve_norm(DTensor.from_local(s, mesh, placements)).sqrt().float() for s in partials)  # [N] or []
    return norms[0].unbind() if pack else norms  # N global scalars


def _reduce_shards(values: torch.Tensor, weight: torch.Tensor, op: str) -> torch.Tensor:
    if not isinstance(weight, DTensor):
        return values
    placements = tuple(Partial(op) if isinstance(p, Shard) else p for p in weight.placements)
    return _resolve_norm(DTensor.from_local(values, weight.device_mesh, placements))  # [] or [N]


def _clamped_step_complement(weight: torch.Tensor, local_direction: torch.Tensor, lr: float, eps: float) -> float:
    """Compute 1 - lr * min(1, ||D|| / eps) when rounding the norm can reverse a projected step."""
    # frexp represents every finite FP32 value as an integer significand times 2**(exponent-24).
    # Its exponent ranges from -148 to 128. Split the 48-bit square into 16-bit limbs so their
    # global sums fit in int64. Each bin is worth four times the preceding bin (squared exponents).
    min_exponent, max_exponent = -148, 128
    bins = local_direction.new_zeros(max_exponent - min_exponent + 17, dtype=torch.int64)  # [293]
    for chunk in local_direction.reshape(-1).split(1 << 20):
        fraction, exponent = torch.frexp(chunk)  # [K] each
        significand_sq = (fraction * (1 << 24)).long().square()  # [K]
        index = exponent.long() - min_exponent  # [K]
        for shift in (0, 16, 32):
            bins.index_add_(0, index + shift // 2, (significand_sq >> shift) & 0xFFFF)  # [293]
    counts = _reduce_shards(bins, weight, "sum").tolist()
    integer = sum(count << (2 * i) for i, count in enumerate(counts))
    norm_sq = Fraction(integer, 1 << (2 * (24 - min_exponent)))
    length_sq = Fraction(float(lr)) ** 2 * min(Fraction(1), norm_sq / Fraction(float(eps)) ** 2)
    # Rationalize 1 - sqrt(length_sq) before conversion to floating point.
    return float(1 - length_sq) / (1.0 + float(length_sq) ** 0.5)


def _project_near_cancellation(
    weight: torch.Tensor, direction: torch.Tensor, lr: float, hyperball_eps: float
) -> torch.Tensor:
    """Re-evaluate a nearly cancelled step before projecting it onto the weight sphere."""
    w = weight.to_local() if isinstance(weight, DTensor) else weight  # [local_R,C]
    d = direction.to_local() if isinstance(direction, DTensor) else direction  # [local_R,C]

    maxima = torch.stack((w.abs().amax(), d.abs().amax())) if w.numel() else w.new_zeros(2)  # [2]
    w_max, d_max = _reduce_shards(maxima, weight, "max").double().unbind()  # two global scalars
    if w_max == 0 or d_max == 0:
        return weight
    local_direction = d  # [local_R,C], exact FP32 input to the clamp
    w, d = w.double(), d.double()  # [local_R,C]
    # The scaled trial is a - step_length * (||a|| / ||b||) * b. These FP32 cross-products
    # are exact in FP64, so delta vanishes for proportional inputs even at ratios such as 7:3.
    a, b = w * d_max, d * w_max  # [local_R,C]
    delta = a - b  # [local_R,C]
    local_sums = torch.stack((w.square().sum(), d.square().sum(), (delta * (a + b)).sum()))  # [3]
    w_sq, d_sq, squared_norm_diff = _reduce_shards(local_sums, weight, "sum").unbind()  # three global scalars
    radius, d_norm = w_sq.sqrt(), d_sq.sqrt()  # []
    a_norm, b_norm = radius * d_max, d_norm * w_max  # []
    # (||a|| / ||b|| - 1) from the squared-norm difference, without subtracting nearly equal norms.
    relative_norm_diff = squared_norm_diff / (b_norm * (a_norm + b_norm))  # []
    # Near the clamp even the FP64 norm can lose the sign of 1 - step_length.
    complement = (
        _clamped_step_complement(weight, local_direction, lr, hyperball_eps)
        if d_norm <= 2.0 * hyperball_eps
        else 1.0 - lr
    )
    trial = delta + (complement - (1.0 - complement) * relative_norm_diff) * b  # [local_R,C]
    trial_norm = _reduce_shards(trial.square().sum(), weight, "sum").sqrt()  # []
    zero = trial_norm == 0  # []
    projected = torch.where(zero, w, trial * (radius / torch.where(zero, 1.0, trial_norm))).float()  # [local_R,C]
    if isinstance(weight, DTensor):
        return DTensor.from_local(
            projected, weight.device_mesh, weight.placements, shape=weight.shape, stride=weight.stride()
        )
    return projected


# Budget in scalar weight elements for matrices updated together, counted using their full (unsharded) shapes.
# For sharded matrices with the same mesh, placements and shape, capacity is max(1, budget // elements_per_matrix).
# This gives all ranks the same capacity even when a local shard is short or empty.
_MAX_BATCH_NUMEL = 64 * 1024**2


def _overlapping_shards(parameters: list[DTensor], mesh: DeviceMesh) -> list[bool]:
    """Mark both writers when their local byte ranges can overlap on any rank."""
    overlaps = [False] * len(parameters)
    ranges: list[tuple[int, int, int]] = []
    for i, parameter in enumerate(parameters):
        shard = parameter.to_local()  # [local_R,C]
        if shard.numel():
            start = shard.data_ptr()
            # Strided views may have holes. Their bounding range is conservative.
            span = 1 + sum((size - 1) * stride for size, stride in zip(shard.shape, shard.stride(), strict=True))
            ranges.append((start, start + span * shard.element_size(), i))
    furthest_end, furthest_writer = 0, 0
    for start, end, i in sorted(ranges):
        if start < furthest_end:
            overlaps[i] = overlaps[furthest_writer] = True
        if end > furthest_end:
            furthest_end, furthest_writer = end, i

    # A rank with an empty or independent shard must follow the same collective order as its peers.
    flags = torch.tensor(overlaps, dtype=torch.bool, device=parameters[0].device)  # [N]
    for group in mesh.get_all_groups():
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    return flags.tolist()


def _matrix_buckets(parameters: tuple[torch.Tensor, ...]) -> list[list[torch.Tensor]]:
    buckets: list[list[torch.Tensor]] = []
    # Finish each mesh's writes before crossing to another mesh or to an ordinary tensor.
    for mesh, run in groupby(parameters, key=lambda p: p.device_mesh if isinstance(p, DTensor) else None):
        matrices = list(run)
        if mesh is None or len(matrices) == 1:
            buckets.extend([p] for p in matrices)
            continue
        shards = cast(list[DTensor], matrices)
        by_layout: dict[int | tuple[tuple[Placement, ...], torch.Size], list[torch.Tensor]] = {}
        for i, (p, overlaps) in enumerate(zip(shards, _overlapping_shards(shards, mesh), strict=True)):
            # Each overlapping visit gets a singleton in its original position relative to the other writers.
            key = i if overlaps else (p.placements, p.shape)
            by_layout.setdefault(key, []).append(p)
        buckets.extend(by_layout.values())
    return buckets


class AdamH(torch.optim.Optimizer):
    """Update complete or row-sharded FP32 matrices with spherical Adam steps.

    Each parameter is one logical matrix. Its current Frobenius norm scales the
    step and sets the projection radius; the radius is not cached in state.
    Parameters must have finite, nonzero global norms at their first update.
    This is checked there and not at construction, because the trainer builds
    the optimizer before a checkpoint restores the weights. DTensors support
    (Shard(0),) or HSDP (Replicate(), Shard(0)); all ranks must visit parameters
    in the same order and agree on which gradients are None. Gradients must use
    their parameter's mesh and placements. Overlapping weights update in visit order.
    Storage sharing must stay fixed between optimizer loads. Callers must keep replicated parameters
    consistent and synchronize gradients before stepping. Weight decay is
    unsupported. Parameter roles and distributed assembly belong to callers.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],  # parameter tensors: [R,C]
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        hyperball_eps: float = 1e-8,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, hyperball_eps=hyperball_eps)
        super().__init__(params, defaults)
        self._buckets: dict[tuple[torch.Tensor, ...], list[list[torch.Tensor]]] = {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # Reinspect restored local storage on the next active step.
        self._buckets = {}

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        # PyTorch appends the normalized group. Keep it only if AdamH accepts it.
        group = self.param_groups.pop()
        if not 0.0 <= group["lr"]:
            raise ValueError("AdamH requires a nonnegative learning rate")
        if len(group["betas"]) != 2 or any(not 0.0 <= beta < 1.0 for beta in group["betas"]):
            raise ValueError("AdamH requires two betas in [0, 1)")
        if not group["eps"] > 0.0 or not group["hyperball_eps"] > 0.0:
            raise ValueError("AdamH requires positive eps and hyperball_eps")
        if group["weight_decay"] != 0.0:
            raise ValueError("AdamH only supports weight_decay=0")
        for parameter in group["params"]:
            if isinstance(parameter, DTensor) and parameter.placements not in (
                (Shard(0),),
                (Replicate(), Shard(0)),
            ):
                raise ValueError("AdamH DTensors require placements (Shard(0),) or (Replicate(), Shard(0))")
            if parameter.ndim != 2 or parameter.dtype != torch.float32 or parameter.layout != torch.strided:
                raise ValueError("AdamH requires dense two-dimensional FP32 parameters")
        self.param_groups.append(group)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:  # returns [] or None
        """Update parameters with gradients, keeping moments and counts per parameter."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()  # []

        # Reject sparse gradients before modifying any parameter or its history.
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and parameter.grad.layout != torch.strided:
                    raise RuntimeError("AdamH requires dense gradients")

        for group in self.param_groups:
            parameters = tuple(group["params"])
            buckets = self._buckets.get(parameters)
            if buckets is None:
                if not any(p.grad is not None for p in parameters):
                    continue
                buckets = self._buckets[parameters] = _matrix_buckets(parameters)
            for bucket in buckets:
                active = [p for p in bucket if p.grad is not None]
                if active:
                    batch_size = max(1, _MAX_BATCH_NUMEL // max(1, active[0].numel()))
                    for start in range(0, len(active), batch_size):
                        self._step_matrices(active[start : start + batch_size], group)

        return loss  # [] or None

    @staticmethod
    def _initialize_state(parameter: torch.Tensor, state: dict[str, Any]) -> None:
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(parameter)  # [R,C], FP32
            state["exp_avg_sq"] = torch.zeros_like(parameter)  # [R,C], FP32

    def _adam_direction(
        self, parameter: torch.Tensor, group: dict[str, Any], state: dict[str, Any]
    ) -> torch.Tensor:  # [R,C] -> [local_R,C]
        """Advance one parameter's moments and return this rank's part of its Adam direction."""
        assert parameter.grad is not None
        # The moments are elementwise, so a sharded matrix is updated through its local shards. This runs the
        # same operations on the same values as on the DTensors, without a DTensor dispatch for each one.
        gradient = _local(parameter.grad)  # [local_R,C]
        beta1, beta2 = group["betas"]
        self._initialize_state(parameter, state)
        state["step"] += 1
        step = state["step"]
        exp_avg = _local(state["exp_avg"])  # [local_R,C], shares the state's storage
        exp_avg_sq = _local(state["exp_avg_sq"])  # [local_R,C], shares the state's storage
        exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)  # [local_R,C]
        exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)  # [local_R,C]
        mean = exp_avg / (1 - beta1**step)  # [local_R,C]
        variance = exp_avg_sq / (1 - beta2**step)  # [local_R,C]
        return mean / (variance.sqrt() + group["eps"])  # [local_R,C]

    def _step_matrices(self, parameters: list[torch.Tensor], group: dict[str, Any]) -> None:
        first_updates = [i for i, p in enumerate(parameters) if self.state[p].get("step", 0) == 0]
        states = self.state
        if first_updates:
            # Stage the whole batch: an invalid new matrix must not advance a neighbor's moments without its weight.
            states = {
                p: {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in self.state[p].items()
                }
                for p in parameters
            }
        layout = parameters[0]  # every matrix of a batch shares its mesh and placements
        weights = [_local(p) for p in parameters]  # N x [local_R,C], sharing the parameters' storage
        updates = [self._adam_direction(p, group, states[p]) for p in parameters]  # N x [local_R,C]
        norms = _matrix_norms(weights + updates, layout)  # 2N scalars: weights, then directions
        n = len(parameters)
        radii, direction_norms = norms[:n], norms[n:]
        if first_updates:
            # A zero matrix would stay at zero forever, and a non-finite one would stay non-finite.
            initial_radii = torch.stack([radii[i] for i in first_updates])  # [number of first updates]
            if not (torch.isfinite(initial_radii) & (initial_radii != 0)).all().item():
                for i in first_updates:
                    self._initialize_state(parameters[i], self.state[parameters[i]])
                raise ValueError("AdamH requires finite, nonzero parameter norms at the first update")
            for p, state in states.items():
                self.state[p].update(state)
        # Below lr=0.5 the trial is at least half the weight radius, even with a clamped direction norm.
        directions_to_check = updates.copy() if group["lr"] >= 0.5 else []
        for i, (w, radius, direction_norm) in enumerate(zip(weights, radii, direction_norms, strict=True)):
            denominator = direction_norm.clamp_min(group["hyperball_eps"])  # []
            updates[i] = w - group["lr"] * radius * (updates[i] / denominator)  # [local_R,C]; reuse direction's slot

        trial_norms = _matrix_norms(updates, layout)  # N scalars
        for i, (p, w, trial, radius, trial_norm) in enumerate(
            zip(parameters, weights, updates, radii, trial_norms, strict=True)
        ):
            # A small trial triggers a more accurate projection. Only a true cancellation retains the weight.
            if directions_to_check and trial_norm <= (16 * torch.finfo(torch.float32).eps) * radius:
                p.copy_(_project_near_cancellation(p, directions_to_check[i], group["lr"], group["hyperball_eps"]))
                continue
            # A zero trial has no direction; keep the old point on the sphere.
            zero_trial = trial_norm == 0  # []
            denominator = torch.where(zero_trial, 1.0, trial_norm)  # []
            w.copy_(torch.where(zero_trial, w, trial * (radius / denominator)))  # [local_R,C]
            if w is not p:
                # The write went to the shard, which leaves the sharded parameter's own version counter alone.
                # Advance it, so that a graph kept across the step fails autograd's in-place check as it does
                # for a plain tensor instead of differentiating through the updated weight.
                torch.autograd.graph.increment_version(p)

    @torch.no_grad()
    def initialize_state_for_checkpoint(self) -> None:
        """Materialize missing state so DCP does not initialize it by taking a step."""
        for group in self.param_groups:
            for parameter in group["params"]:
                self._initialize_state(parameter, self.state[parameter])
