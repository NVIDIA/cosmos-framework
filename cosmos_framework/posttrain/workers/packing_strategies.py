# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pure token packing strategies. Inputs are positive lengths in descending order, outputs are row indices."""

import heapq
from collections.abc import Callable
from functools import partial

# [microstep][data lane][sample index] for one optimizer update.
PackIndices = list[list[list[int]]]
# Budgeted lengths include alignment gaps. Attention work uses the original lengths.
Strategy = Callable[[list[int], int, int, list[int]], PackIndices]


def _long_short(
    lengths: list[int], dp_world: int, token_budget: int, _raw_lengths: list[int] | None = None
) -> PackIndices:
    """Alternate longest/shortest rounds. The two directions reverse independently."""
    left, right = 0, len(lengths) - 1
    steps: list[list[list[int]]] = []
    longest_forward, shortest_forward = True, False
    while left <= right:
        packs: list[list[int]] = [[] for _ in range(dp_world)]
        occupancy = [0] * dp_world
        active = list(range(dp_world))
        force_shortest = False
        while active and left <= right:
            fullest = max(occupancy[r] for r in active)
            longest = not force_shortest and (fullest == 0 or lengths[left] <= token_budget - fullest)
            forward = longest_forward if longest else shortest_forward
            if longest:
                longest_forward = not longest_forward
            else:
                shortest_forward = not shortest_forward
            closed: set[int] = set()
            for rank in active if forward else reversed(active):
                if left > right:
                    break
                index = left if longest else right
                if packs[rank] and occupancy[rank] + lengths[index] > token_budget:
                    closed.add(rank)  # The shortest cannot fit; this pack is finished.
                    continue
                packs[rank].append(index)
                occupancy[rank] += lengths[index]
                if lengths[index] > token_budget:
                    closed.add(rank)  # Oversized samples run alone.
                if longest:
                    left += 1
                else:
                    right -= 1
            active = [rank for rank in active if rank not in closed]
            force_shortest = longest
        steps.append(packs)
    return steps


def _align(packs: list[list[int]], lengths: list[int], lanes: int) -> None:
    """Split the heaviest splittable pack by two-way LPT, then pad with empty probes."""
    target = (len(packs) + lanes - 1) // lanes * lanes
    while len(packs) < target:
        candidates = ((sum(lengths[i] for i in pack), j) for j, pack in enumerate(packs) if len(pack) > 1)
        _, index = max(candidates, default=(0, -1))
        if index < 0:
            packs.extend([] for _ in range(target - len(packs)))
            return
        # FFD visits rows in descending order. Splits retain this order, including equal lengths.
        halves: tuple[list[int], list[int]] = ([], [])
        loads = [0, 0]
        for i in packs[index]:
            side = int(loads[0] > loads[1])
            halves[side].append(i)
            loads[side] += lengths[i]
        packs[index] = halves[0]
        packs.append(halves[1])


def _balanced_lanes(weights: list[int], lanes: int) -> list[list[int]]:
    """Equal-cardinality multiway Karmarkar-Karp on pack token totals.

    A state contains one equally sized group per lane. Combine the two states with the
    largest spreads by pairing their heaviest and lightest groups. Pack indices break
    ties deterministically. Once assigned, visit each lane in original pack order.
    """
    # The negative spread turns heapq into a max-heap. All states have distinct pack ids.
    queue: list[tuple[int, int, int, list[tuple[int, list[int]]]]] = []

    def push(groups: list[tuple[int, list[int]]]) -> None:
        groups.sort(reverse=True)
        peak, ids = groups[0]
        heapq.heappush(queue, (groups[-1][0] - peak, -peak, -ids[0], groups))

    ordered = sorted(range(len(weights)), key=weights.__getitem__)
    for i in range(0, len(ordered), lanes):
        push([(weights[j], [j]) for j in ordered[i : i + lanes]])
    while len(queue) > 1:
        a = heapq.heappop(queue)[-1]
        b = heapq.heappop(queue)[-1]
        push([(x + y, left + right) for (x, left), (y, right) in zip(a, reversed(b), strict=True)])
    return [sorted(ids) for _, ids in queue[0][-1]]


def _ffd_packs(lengths: list[int], dp_world: int, token_budget: int) -> list[list[int]]:
    """First fit decreasing, including deterministic splits and empty probes for DP alignment."""
    packs: list[list[int]] = []
    free: list[int] = []
    for index, length in enumerate(lengths):
        for k, remaining in enumerate(free):
            if length <= remaining:
                packs[k].append(index)
                free[k] -= length
                break
        else:
            packs.append([index])
            # A negative remaining capacity makes an oversized row a permanent singleton.
            free.append(token_budget - length)
    _align(packs, lengths, dp_world)
    return packs


def _ffd(lengths: list[int], dp_world: int, token_budget: int, _raw_lengths: list[int] | None = None) -> PackIndices:
    packs = _ffd_packs(lengths, dp_world, token_budget)
    weights = [sum(lengths[i] for i in pack) for pack in packs]
    lanes = _balanced_lanes(weights, dp_world)
    return [[packs[index] for index in step] for step in zip(*lanes, strict=True)]


# Preserve the original schedule only for legacy callers without a model config.
_DEFAULT_WEIGHT = 191345


def decoder_work_weight(text_config: object) -> int:
    """Derive the balance weight from the export, including any explicit layer schedule."""
    from cosmos_framework.posttrain.model.decoder_layout import DecoderLayout

    if not hasattr(text_config, "num_hidden_layers"):
        return _DEFAULT_WEIGHT
    layout = DecoderLayout.from_config(text_config)
    return layout.work_weight(text_config) if layout.full_layers else _DEFAULT_WEIGHT


def _ffd_flops(
    lengths: list[int],
    dp_world: int,
    token_budget: int,
    raw_lengths: list[int],
    *,
    linear_weight: int = _DEFAULT_WEIGHT,
) -> PackIndices:
    """Group similar full-attention costs per step, then balance cumulative transformer work."""
    packs = _ffd_packs(lengths, dp_world, token_budget)
    attention = [sum(raw_lengths[i] ** 2 for i in pack) for pack in packs]
    work = [attention[j] + linear_weight * sum(raw_lengths[i] for i in pack) for j, pack in enumerate(packs)]
    order = sorted(range(len(packs)), key=attention.__getitem__, reverse=True)
    loads = [0] * dp_world
    steps: PackIndices = []
    for start in range(0, len(order), dp_world):
        group = sorted(order[start : start + dp_world], key=work.__getitem__, reverse=True)
        lanes = sorted(range(dp_world), key=loads.__getitem__)
        step: list[list[int]] = [[] for _ in lanes]
        for rank, j in zip(lanes, group, strict=True):
            step[rank] = packs[j]
            loads[rank] += work[j]
        steps.append(step)
    return steps


STRATEGIES: dict[str, Strategy] = {"long_short": _long_short, "ffd": _ffd, "ffd_flops": _ffd_flops}


def packing_strategy(name: str, *, linear_weight: int | None = None) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"Unknown token_pack_strategy={name!r}, expected one of {tuple(STRATEGIES)}")
    if name == "ffd_flops" and linear_weight is not None:
        return partial(_ffd_flops, linear_weight=linear_weight)
    return STRATEGIES[name]
