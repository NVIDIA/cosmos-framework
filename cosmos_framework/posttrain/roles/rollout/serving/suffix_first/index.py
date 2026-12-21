# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GPU-resident incremental n-gram suffix index for width-1 suffix-first drafting.

State stays on the GPU and nothing is read back to the host per step:

* One open-addressing table per engine worker. Key = hash(group, n, last n tokens) for n in ``NGRAMS``,
  value = ``((end + 1) << SLOT_BITS) | slot`` combined with atomic max, so the latest occurrence wins.
  ``group`` hashes the request's prompt tokens, so the rollouts of one prompt (a GRPO group) share
  their n-grams.
* Each step inserts only the n-grams that end at the request's new positions; a request's first step
  inserts its prompt in parallel. Work is O(new tokens) per step, with no scan of the history.
* Lookup tries the longest n first and verifies the candidate token by token against the source
  request's history, so hash collisions, stale entries and reused slots can cost a match but never
  produce a draft that disagrees with that history. A match in the request's own history is copied
  with LZ77-style overlap; a match in a sibling must have all k continuation tokens.
* Every tensor-parallel worker keeps its own table and must propose the same drafts: vLLM's V2 runner feeds
  each worker's drafts into that worker's next target forward and verifies them there. So the table's
  contents depend only on the set of inserted keys, never on the order in which concurrent inserts claim
  slots. Probing is unbounded (an insert never gives up, a lookup stops only at its key or an empty slot),
  and without deletions linear probing then stores every key exactly once, wherever it lands.
* Unbounded probing needs a table that never fills. Before inserting, each step plans on the GPU from
  inputs that are identical on every worker (lengths, insert positions, prompt groups): an upper bound
  on the keys it adds. If the table's key count plus that bound would exceed ``LOAD_LIMIT`` of its
  slots, the table is cleared first. If the step alone exceeds the limit, each row inserts a
  proportional share of its new n-grams, the most recent ones. Rollouts of one prompt that arrive in
  the same step insert the shared prompt once, through the lowest slot, so the bound counts it once.

The drafts are a deterministic function of the engine's token histories, so their draft distribution is
a point mass; verification against it reproduces the target's distribution exactly (``speculator``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Lookups require n >= MIN_MATCH, so only those n-gram lengths are inserted.
NGRAMS = (8, 6, 5, 4)
MIN_MATCH = 4
NMAX = 8
SLOT_BITS = 12  # request slots must be < 2**SLOT_BITS
LOAD_LIMIT = 0.5
C_N = tl.constexpr(0x2545F4914F6CDD1D)
C_M1 = tl.constexpr(0x3F58476D1CE4E5B9)
C_M2 = tl.constexpr(0x14D049BB133111EB)
C_POS = tl.constexpr(0x9E3779B97F4A7C15)

# Counters in ``SuffixIndex.stats`` (int64, cumulative).
STAT_ROWS = 0  # decode rows proposed for
STAT_MATCHED = 1  # decode rows that received suffix drafts
STAT_LENGTH = 2  # 2 + n: matched rows by match length n (n <= 8)
STAT_VERIFIED = 11  # 11 + 2*src: rows verified, 12 + 2*src: drafts accepted; src 0 = suffix, 1 = DSpark
STAT_INSERT_FAIL = 15  # keys an insert could not place; 0 unless the table filled (a bug)
STAT_CLEARS = 16
STAT_TRUNCATED = 17  # new n-gram end positions skipped because one step exceeded the load limit
NUM_STATS = 18


def _ngram_mask(ngrams: tuple[int, ...]) -> int:
    mask = 0
    for n in ngrams:
        mask |= 1 << (n - 1)
    return mask


@triton.jit
def _mix(h):
    h = h ^ (h >> 30)
    h = h * tl.full((), C_M1, tl.uint64)
    h = h ^ (h >> 27)
    h = h * tl.full((), C_M2, tl.uint64)
    h = h ^ (h >> 31)
    return h


@triton.jit
def _key(h, n: tl.constexpr):
    """Table key of an n-gram hash state: int64, never 0 (0 marks an empty slot)."""
    return (_mix(h ^ (tl.full((), n, tl.uint64) * tl.full((), C_N, tl.uint64))) | 1).to(tl.int64)


@triton.jit
def _table_insert(keys_ptr, vals_ptr, key, val, valid, TABLE_MASK, DUMMY, MAXP):
    """Vectorised insert-or-max probing up to ``MAXP`` (the table size); returns (keys not inserted, keys created)."""
    base = (key ^ (key >> 29)) & TABLE_MASK
    done = valid == 0
    created = tl.zeros((), tl.int32)
    p = tl.zeros((), tl.int32)
    pending = tl.sum((done == 0).to(tl.int32), axis=0)
    while (pending > 0) & (p < MAXP):
        idx = (base + p) & TABLE_MASK
        ptr = tl.where(done, DUMMY, idx)
        old = tl.atomic_cas(keys_ptr + ptr, tl.zeros_like(key), tl.where(done, tl.zeros_like(key), key))
        ok = (done == 0) & ((old == 0) | (old == key))
        tl.atomic_max(vals_ptr + idx, val, mask=ok)
        created += tl.sum((ok & (old == 0)).to(tl.int32), axis=0)
        done = done | ok
        p += 1
        pending = tl.sum((done == 0).to(tl.int32), axis=0)
    return pending, created


@triton.jit
def _group_kernel(tok_ptr, tok_stride, plen_ptr, slots_ptr, group_ptr, BLOCK: tl.constexpr):
    """group[slot] = order-sensitive hash of the slot's prompt tokens (same prompt, same group)."""
    slot = tl.load(slots_ptr + tl.program_id(0)).to(tl.int64)
    P = tl.load(plen_ptr + slot).to(tl.int64)
    row = tok_ptr + slot * tok_stride
    acc = tl.zeros((), tl.int64)
    for start in range(0, P, BLOCK):
        pos = start + tl.arange(0, BLOCK)
        m = pos < P
        t = tl.load(row + pos, mask=m, other=0).to(tl.int64).to(tl.uint64)
        h = _mix((t + 1) ^ (pos.to(tl.uint64) * tl.full((), C_POS, tl.uint64)))
        acc += tl.sum(tl.where(m, h.to(tl.int64, bitcast=True), 0), axis=0)
    g = _mix(acc.to(tl.uint64, bitcast=True) ^ (P.to(tl.uint64) * tl.full((), C_N, tl.uint64)))
    tl.store(group_ptr + slot, (g >> 2).to(tl.int64))


@triton.jit
def _plan_rows_kernel(
    total_len_ptr, idx_ptr, group_ptr, upto_ptr, plen_ptr, lo_ptr, want_ptr, num_reqs, BLOCK: tl.constexpr
):
    """Per row: the first n-gram end to insert (``lo``) and how many ends follow (``want``), up to T - 1.

    A row new this step (``upto == 0``) skips its prompt-only n-grams when another new row with the same
    prompt group has a lower slot: that row inserts the identical keys. Depends on the set of rows only.
    """
    r = tl.program_id(0)
    slot = tl.load(idx_ptr + r).to(tl.int64)
    lo = tl.zeros((), tl.int64)
    want = tl.zeros((), tl.int64)
    if slot >= 0:
        hi = tl.maximum(tl.load(total_len_ptr + slot).to(tl.int64) - 1, 0)
        lo = tl.load(upto_ptr + slot).to(tl.int64)
        if lo == 0:
            g = tl.load(group_ptr + slot)
            lower = tl.zeros((), tl.int32)
            for start in range(0, num_reqs, BLOCK):
                rr = start + tl.arange(0, BLOCK)
                other = tl.load(idx_ptr + rr, mask=rr < num_reqs, other=-1).to(tl.int64)
                ok = (other >= 0) & (other < slot)
                same = ok & (tl.load(upto_ptr + other, mask=ok, other=1) == 0)
                same = same & (tl.load(group_ptr + other, mask=ok, other=0) == g)
                lower += tl.sum(same.to(tl.int32), axis=0)
            if lower > 0:
                lo = tl.load(plen_ptr + slot).to(tl.int64)
        lo = tl.minimum(lo, hi)
        want = hi - lo
    tl.store(lo_ptr + r, lo)
    tl.store(want_ptr + r, want)


@triton.jit
def _plan_step_kernel(
    want_ptr, count_ptr, flag_ptr, plan_ptr, stats_ptr, num_reqs, LIMIT, NG: tl.constexpr, BLOCK: tl.constexpr
):
    """Clear before a step whose key bound would pass LIMIT; plan = (ends wanted, ends allowed) for the step."""
    total = tl.zeros((), tl.int64)
    for start in range(0, num_reqs, BLOCK):
        rr = start + tl.arange(0, BLOCK)
        total += tl.sum(tl.load(want_ptr + rr, mask=rr < num_reqs, other=0), axis=0)
    count = tl.load(count_ptr)
    clear = count + total * NG > LIMIT
    tl.store(flag_ptr, clear.to(tl.int32))
    allowed = total
    if clear:
        tl.store(count_ptr, 0)
        tl.atomic_add(stats_ptr + 16, 1)
        allowed = tl.minimum(total, LIMIT // NG)
    tl.store(plan_ptr, total)
    tl.store(plan_ptr + 1, allowed)


@triton.jit
def _clear_kernel(keys_ptr, vals_ptr, flag_ptr, SIZE, BLOCK: tl.constexpr):
    if tl.load(flag_ptr) != 0:
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < SIZE
        tl.store(keys_ptr + offs, tl.zeros([BLOCK], tl.int64), mask=m)
        tl.store(vals_ptr + offs, tl.zeros([BLOCK], tl.int64), mask=m)


@triton.jit
def _insert_kernel(
    tok_ptr,
    tok_stride,
    total_len_ptr,
    idx_ptr,
    group_ptr,
    lo_ptr,
    want_ptr,
    plan_ptr,
    keys_ptr,
    vals_ptr,
    count_ptr,
    stats_ptr,
    TABLE_MASK,
    DUMMY,
    MAXP,
    NPROG: tl.constexpr,
    BLOCK: tl.constexpr,
    NG_MASK: tl.constexpr,
    NMAX_: tl.constexpr,
    SLOT_BITS_: tl.constexpr,
):
    r = tl.program_id(0)
    pid = tl.program_id(1)
    slot = tl.load(idx_ptr + r).to(tl.int64)
    if slot >= 0:
        want = tl.load(want_ptr + r)
        hi = tl.load(lo_ptr + r) + want  # n-grams ending at e in [lo, hi), hi = T - 1
        total = tl.load(plan_ptr)
        allowed = tl.where(total > 0, want * tl.load(plan_ptr + 1) // tl.maximum(total, 1), 0)
        lo = hi - allowed  # a truncated row keeps its most recent n-grams
        if (pid == 0) & (allowed < want):
            tl.atomic_add(stats_ptr + 17, want - allowed)
        g = tl.load(group_ptr + slot).to(tl.uint64)
        row = tok_ptr + slot * tok_stride
        nfail = tl.zeros((), tl.int32)
        ncreated = tl.zeros((), tl.int32)
        for start in range(lo + pid * BLOCK, hi, NPROG * BLOCK):
            e = start + tl.arange(0, BLOCK)
            m = e < hi
            h = _mix(g + tl.zeros([BLOCK], dtype=tl.uint64))
            val = ((e + 1) << SLOT_BITS_) | slot
            for j in tl.static_range(NMAX_):
                pos = e - j
                valid = m & (pos >= 0)
                t = tl.load(row + pos, mask=valid, other=0).to(tl.int64).to(tl.uint64)
                h = _mix(h ^ (t + 1))
                if (NG_MASK >> j) & 1:
                    key = _key(h, j + 1)
                    fail, created = _table_insert(
                        keys_ptr, vals_ptr, key, val, valid.to(tl.int32), TABLE_MASK, DUMMY, MAXP
                    )
                    nfail += fail
                    ncreated += created
        if ncreated > 0:
            tl.atomic_add(count_ptr, ncreated.to(tl.int64))
        if nfail > 0:
            tl.atomic_add(stats_ptr + 15, nfail.to(tl.int64))


@triton.jit
def _lookup_kernel(
    tok_ptr,
    tok_stride,
    total_len_ptr,
    idx_ptr,
    group_ptr,
    upto_ptr,
    plen_ptr,
    prev_ptr,
    num_sampled_ptr,
    keys_ptr,
    vals_ptr,
    out_ptr,
    out_stride,
    matched_ptr,
    stats_ptr,
    TABLE_MASK,
    MAXP,
    N_MIN: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    NG_MASK: tl.constexpr,
    NMAX_: tl.constexpr,
    SLOT_BITS_: tl.constexpr,
):
    r = tl.program_id(0)
    slot = tl.load(idx_ptr + r).to(tl.int64)
    if slot >= 0:
        T = tl.load(total_len_ptr + slot).to(tl.int64)
        P0 = tl.load(plen_ptr + slot).to(tl.int64)
        g = tl.load(group_ptr + slot).to(tl.uint64)
        row = tok_ptr + slot * tok_stride
        # Account the verdict on this request's previous proposal (num_sampled - 1 drafts accepted).
        prev = tl.load(prev_ptr + slot)
        ns = tl.load(num_sampled_ptr + r).to(tl.int64)
        if (prev > 0) & (ns >= 1):
            tl.atomic_add(stats_ptr + 11 + 2 * (prev - 1), 1)
            tl.atomic_add(stats_ptr + 12 + 2 * (prev - 1), ns - 1)
        jj = tl.arange(0, NMAX_)
        sfx = tl.load(row + (T - 1 - jj), mask=(T - 1 - jj) >= 0, other=-1).to(tl.int64)  # sfx[j] = x[T-1-j]
        keys = tl.zeros([NMAX_], dtype=tl.int64)
        h = _mix(g)
        for j in tl.static_range(NMAX_):
            t = tl.sum(tl.where(jj == j, sfx, 0), axis=0)
            h = _mix(h ^ (t.to(tl.uint64) + 1))
            keys = tl.where(jj == j, _key(h, j + 1), keys)
        best_e = tl.full((), -1, tl.int64)
        best_src = tl.full((), -1, tl.int64)
        best_n = tl.zeros((), tl.int32)
        for jr in tl.static_range(NMAX_):
            j = NMAX_ - 1 - jr  # longest first
            if (NG_MASK >> j) & 1:
                n = j + 1
                if (best_n == 0) & (T - n >= 0) & (n >= N_MIN):
                    key = tl.sum(tl.where(jj == j, keys, 0), axis=0)
                    base = (key ^ (key >> 29)) & TABLE_MASK
                    p = tl.zeros((), tl.int32)
                    val = tl.full((), -1, tl.int64)
                    searching = tl.full((), 1, tl.int1)
                    while searching & (p < MAXP):
                        idx = (base + p) & TABLE_MASK
                        kk = tl.load(keys_ptr + idx)
                        hit = kk == key
                        val = tl.where(hit, tl.load(vals_ptr + idx), val)
                        searching = (hit == 0) & (kk != 0)
                        p += 1
                    if val > 0:
                        e = (val >> SLOT_BITS_) - 1
                        src = val & ((1 << SLOT_BITS_) - 1)
                        src_T = tl.load(total_len_ptr + src).to(tl.int64)
                        src_g = tl.load(group_ptr + src).to(tl.uint64)
                        in_prompt = (e + K) < P0  # continuation inside the shared prompt: read the own copy
                        same = (src == slot) | in_prompt
                        rd_src = tl.where(same, slot, src)
                        rd_T = tl.where(same, T, src_T)
                        ok = (e >= n - 1) & (e + 1 < rd_T)
                        ok = ok & ((src == slot) | in_prompt | ((src_g == g) & (e + K < src_T)))
                        srow = tok_ptr + rd_src * tok_stride
                        cand = tl.load(srow + (e - jj), mask=(jj < n) & ((e - jj) >= 0) & ok, other=-2).to(tl.int64)
                        mism = tl.sum(((jj < n) & (cand != sfx)).to(tl.int32), axis=0)
                        if ok & (mism == 0):
                            best_e = e
                            best_src = rd_src
                            best_n = tl.full((), n, tl.int32)
        kk_ = tl.arange(0, KP)
        kmask = kk_ < K
        is_decode = T > P0
        if best_n > 0:
            srow = tok_ptr + best_src * tok_stride
            if best_src == slot:
                period = T - 1 - best_e
                src_pos = best_e + 1 + (kk_ % period)
            else:
                src_pos = best_e + 1 + kk_
            d = tl.load(srow + src_pos, mask=kmask, other=0).to(tl.int64)
            tl.store(out_ptr + r * out_stride + kk_, d, mask=kmask)
            tl.store(matched_ptr + r, 1)
            if is_decode:
                tl.atomic_add(stats_ptr + 1, 1)
                tl.atomic_add(stats_ptr + 2 + best_n, 1)
                tl.store(prev_ptr + slot, 1)
            else:
                tl.store(prev_ptr + slot, 0)
        else:
            tl.store(matched_ptr + r, 0)
            tl.store(prev_ptr + slot, tl.where(is_decode, 2, 0).to(tl.int32))
        if is_decode:
            tl.atomic_add(stats_ptr + 0, 1)
        tl.store(upto_ptr + slot, tl.maximum(T - 1, 0).to(tl.int32))


@triton.jit
def _onehot_kernel(
    logits_ptr, s0, s1, idx_ptr, out_ptr, out_stride, matched_ptr, V, NEG, K: tl.constexpr, BLOCKV: tl.constexpr
):
    rt = tl.program_id(0)
    vb = tl.program_id(1)
    r = rt // K
    t = rt % K
    if tl.load(matched_ptr + r) != 0:
        slot = tl.load(idx_ptr + r).to(tl.int64)
        tok = tl.load(out_ptr + r * out_stride + t)
        cols = vb * BLOCKV + tl.arange(0, BLOCKV)
        v = tl.where(cols == tok, 0.0, NEG)
        tl.store(logits_ptr + slot * s0 + t * s1 + cols, v.to(logits_ptr.dtype.element_ty), mask=cols < V)


def table_log2_for(max_num_reqs: int, max_model_len: int) -> int:
    """Table size covering every request slot at full length, one n-gram set per 8 rollouts of a prompt.

    Clamped to [2**22, 2**27] slots (64 MiB to 2 GiB); beyond capacity the table clears itself or a step
    inserts part of its n-grams (lost matches, never wrong drafts).
    """
    entries = len(NGRAMS) * max_num_reqs * max_model_len / 8 / LOAD_LIMIT
    return min(27, max(22, (max(int(entries), 1) - 1).bit_length()))


class SuffixIndex:
    """Suffix index over the requests of one model runner (one per tensor-parallel worker)."""

    def __init__(
        self,
        max_num_reqs: int,
        k: int,
        device: torch.device,
        *,
        table_log2: int,
        load_limit: float = LOAD_LIMIT,
        insert_programs: int = 64,
        insert_block: int = 256,
    ):
        """``load_limit`` < 1 bounds the table's fill; ``insert_programs`` x ``insert_block`` n-gram ends are
        inserted concurrently per row. Neither changes what the index proposes."""
        if not 0 < load_limit < 1:
            raise ValueError(f"load_limit must be in (0, 1), got {load_limit}")
        if max_num_reqs >= 1 << SLOT_BITS:
            raise ValueError(f"suffix-first speculation supports fewer than {1 << SLOT_BITS} sequences per engine")
        self.k = k
        self.kp = triton.next_power_of_2(max(k, 2))
        self.ng_mask = _ngram_mask(NGRAMS)
        size = 1 << table_log2
        self.table_mask = size - 1
        self.limit = int(size * load_limit)
        self.insert_programs, self.insert_block = insert_programs, insert_block
        self.keys = torch.zeros(size + 1, dtype=torch.int64, device=device)  # last entry: target of masked CAS
        self.vals = torch.zeros(size + 1, dtype=torch.int64, device=device)
        self.count = torch.zeros(1, dtype=torch.int64, device=device)
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.group = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.upto = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.plen = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.prev = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.matched = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.lo = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)  # per batch row
        self.want = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.plan = torch.zeros(2, dtype=torch.int64, device=device)
        self.stats = torch.zeros(NUM_STATS, dtype=torch.int64, device=device)
        self._slot_request: dict[int, str] = {}
        self.device = device

    def sync_requests(self, req_ids: list[str], slots: list[int], prompt_len: list[int], tokens: torch.Tensor) -> None:
        """Reset the state of slots that hold a new request and hash their prompts (host work only on changes)."""
        new_slots, new_plens = [], []
        for request, slot, length in zip(req_ids, slots, prompt_len, strict=True):
            if slot < 0 or self._slot_request.get(slot) == request:
                continue
            self._slot_request[slot] = request
            new_slots.append(slot)
            new_plens.append(length)
        if not new_slots:
            return
        index = torch.tensor(new_slots, dtype=torch.int64).to(self.device, non_blocking=True)
        self.plen[index] = torch.tensor(new_plens, dtype=torch.int32).to(self.device, non_blocking=True)
        self.upto[index] = 0
        self.prev[index] = 0
        _group_kernel[(len(new_slots),)](tokens, tokens.stride(0), self.plen, index, self.group, BLOCK=1024)

    def propose(
        self,
        tokens: torch.Tensor,
        total_len: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Insert the new n-grams, then write k suffix drafts into ``out`` [num_reqs, >= k] where a match exists.

        ``tokens`` [max_num_reqs, max_model_len] holds every slot's history and ``total_len`` its length.
        Returns ``matched`` [num_reqs] int32, 1 for rows that now hold suffix drafts.
        """
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return self.matched[:0]
        size = self.table_mask + 1
        _plan_rows_kernel[(num_reqs,)](
            total_len, idx_mapping, self.group, self.upto, self.plen, self.lo, self.want, num_reqs, BLOCK=256
        )
        _plan_step_kernel[(1,)](
            self.want, self.count, self.flag, self.plan, self.stats, num_reqs, self.limit, NG=len(NGRAMS), BLOCK=1024
        )
        block = 4096
        _clear_kernel[(triton.cdiv(self.table_mask + 1, block),)](
            self.keys, self.vals, self.flag, self.table_mask + 1, BLOCK=block
        )
        _insert_kernel[(num_reqs, self.insert_programs)](
            tokens,
            tokens.stride(0),
            total_len,
            idx_mapping,
            self.group,
            self.lo,
            self.want,
            self.plan,
            self.keys,
            self.vals,
            self.count,
            self.stats,
            self.table_mask,
            size,
            size,
            NPROG=self.insert_programs,
            BLOCK=self.insert_block,
            NG_MASK=self.ng_mask,
            NMAX_=NMAX,
            SLOT_BITS_=SLOT_BITS,
            num_warps=4,
        )
        _lookup_kernel[(num_reqs,)](
            tokens,
            tokens.stride(0),
            total_len,
            idx_mapping,
            self.group,
            self.upto,
            self.plen,
            self.prev,
            num_sampled,
            self.keys,
            self.vals,
            out,
            out.stride(0),
            self.matched,
            self.stats,
            self.table_mask,
            size,
            N_MIN=MIN_MATCH,
            K=self.k,
            KP=self.kp,
            NG_MASK=self.ng_mask,
            NMAX_=NMAX,
            SLOT_BITS_=SLOT_BITS,
            num_warps=1,
        )
        return self.matched[:num_reqs]

    def write_onehot(
        self, draft_logits: torch.Tensor, idx_mapping: torch.Tensor, out: torch.Tensor, neg: float = -1.0e4
    ) -> None:
        """Point-mass draft distribution for matched rows: logit 0 at the drafted token, ``neg`` elsewhere.

        ``draft_logits`` [max_num_reqs, k, vocab] is the speculator's cached draft distribution, indexed by slot.
        """
        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return
        vocab = draft_logits.shape[-1]
        blockv = 4096
        _onehot_kernel[(num_reqs * self.k, triton.cdiv(vocab, blockv))](
            draft_logits,
            draft_logits.stride(0),
            draft_logits.stride(1),
            idx_mapping,
            out,
            out.stride(0),
            self.matched,
            vocab,
            neg,
            K=self.k,
            BLOCKV=blockv,
            num_warps=4,
        )
