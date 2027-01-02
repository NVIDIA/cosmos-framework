# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline-KD teacher rows of a pack plan: the ``dpl.teacher_cache/2.2`` rows its blocks address.

Port of Megatron-LM's ``megatron/training/datasets/pack_plan_dataset.py``
(``TC22Root.rows``, ``build_teacher``, ``check_unit_meta``, ``corpus_eods``, the start-up teacher checks of
``_check_run``, the read retries and stuck-read watchdog) and ``teacher_row_checks.py``, with the production
settings (top-64, extras, token check on, ``--pack-plan-max-token-mismatch 0``). It wraps the CE pack-plan dataset
and loader unchanged:

* Block ``b`` owns rows ``[tc_row, tc_row + len - (flags & 1))`` of unit ``units[tc_unit]``; row ``tc_row + j``
  supervises block position ``j`` (a document's EOD position has no row).
* Rows are renormalised in FP32 so ``sum_k p_k + p_tail == 1``; draw log-probs shift by the same constant.
  Megatron's start-up check that the teacher vocabulary fits the student's is in the loss, which knows the
  student's vocabulary (``offline_kd.fused_offline_kd_loss``).
* A row whose recorded next token is not the label at a loss position is dropped (``next = DROPPED_NEXT``);
  any such row, a row failing the content rules where it trains, or a unit whose ``meta.json`` does not fit
  the run stops the run.
* Each read is ``open -> pread -> close``, retried on transient errors; no descriptor is shared between threads.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, TypeVar

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from cosmos_framework.contracts.offline_kd import CACHE_DRAWS as M22
from cosmos_framework.contracts.offline_kd import CACHE_TOP_K as K22
from cosmos_framework.contracts.offline_kd import (
    DROPPED_NEXT,
    TEACHER_FLOAT_KEYS,
    TEACHER_FORWARD_KEYS,
)
from cosmos_framework.datasets.reasoner.pack_plan import PackPlanDataset, _corpus_path, _shard_layout
from cosmos_framework.datasets.reasoner.pack_plan_dataloader import (
    _pack_batch,
    _PackPlanDataLoader,
    build_pack_plan_dataloader,
)

T = TypeVar("T")

TC22_FORMAT = "dpl.teacher_cache/2.2"
FLAG_LAST = 1  # Block flag: the block ends its document.
NO_TEACHER = 0xFFFFFFFF  # tc_unit of a block without teacher rows.
RANK_OUTSIDE = 255  # Recorded rank of a next token outside the top 64.
MASS_TOL = 0.01  # Default: |sum_k p_k + p_tail - 1| a row may have before renormalisation.
EOD_PROBE_ROWS = 64  # Default: plan rows whose document ends name the corpus EOD (Megatron corpus_eods).
IO_THREADS = 16  # Default: Megatron --pack-plan-io-threads.
KIND_BYTES = {"u24": 3, "f16": 2, "u32": 4}  # Bytes per element of a meta.json row_files kind.
#: Row file -> bytes per row (Megatron ``ROW_FILES``; ``off64_tail_stats.bin`` is not read).
ROW_FILES = {
    "top64_id.bin": 3 * K22,
    "top64_logp.bin": 2 * K22,
    "off64_tail_logp.bin": 2,
    "next_token_id_and_rank.bin": 4,
    "next_token_logp.bin": 2,
    "off64_sample_id.bin": 3 * M22,
    "off64_sample_logp.bin": 2 * M22,
}
_RETRY_ERRNOS = {
    getattr(errno, name)
    for name in ("EIO", "ETIMEDOUT", "ESTALE", "EAGAIN", "EINTR", "ENOTCONN", "ECONNRESET", "EREMOTEIO")
    if hasattr(errno, name)
}
_RETRY_SLEEPS = (1, 2, 4, 8, 15, 30, 60, 60, 60, 60, 60, 60, 60, 60, 60)  # 600 s in total, as Megatron
# A read that blocks without an error is silent: a watchdog thread per process names a read still open after
# SLOW_READ_S and ends the process after READ_ABORT_S, so the job fails with the file named instead of at a
# collective timeout (Megatron-LM measured 100-450 s Lustre stalls).
SLOW_READ_S = float(os.environ.get("PACK_PLAN_SLOW_READ_S", "60"))
READ_ABORT_S = float(os.environ.get("PACK_PLAN_READ_ABORT_S", "900"))
_INFLIGHT: dict[int, list[Any]] = {}  # thread id -> [what, start time, reported]
_WATCHDOG = {"pid": -1}


def _watch_reads() -> None:
    while True:
        time.sleep(min(15.0, SLOW_READ_S))
        now = time.time()
        for record in list(_INFLIGHT.values()):
            what, start, said = record
            age, where = now - start, f"{socket.gethostname()} pid {os.getpid()}"
            if age >= READ_ABORT_S:
                print(f"[pack-plan] a read has not returned for {age:.0f}s on {where}: {what}; ending this process "
                      f"(PACK_PLAN_READ_ABORT_S={READ_ABORT_S:.0f})", file=sys.stderr, flush=True)  # fmt: skip
                os._exit(3)
            if age >= SLOW_READ_S and not said:
                record[2] = True
                print(
                    f"[pack-plan] a read has not returned for {age:.0f}s on {where}: {what}",
                    file=sys.stderr,
                    flush=True,
                )


def _retrying(what: str, read: Callable[[], T]) -> T:
    """``read()`` retried on transient errors and watched for stalls (Megatron ``_retrying``)."""
    if _WATCHDOG["pid"] != os.getpid():  # Threads do not survive a fork.
        _WATCHDOG["pid"] = os.getpid()
        _INFLIGHT.clear()
        threading.Thread(target=_watch_reads, name="pack-plan-read-watch", daemon=True).start()
    tid = threading.get_ident()
    for attempt, pause in enumerate((*_RETRY_SLEEPS, None)):
        start = time.time()
        _INFLIGHT[tid] = [what, start, False]
        try:
            out = read()
        except OSError as error:
            if error.errno not in _RETRY_ERRNOS or pause is None:
                raise
            print(f"[pack-plan] {what}: {error!r}; retry {attempt + 1}/{len(_RETRY_SLEEPS)} in {pause}s",
                  file=sys.stderr, flush=True)  # fmt: skip
            time.sleep(pause)
            continue
        finally:
            _INFLIGHT.pop(tid, None)
            if time.time() - start >= SLOW_READ_S:
                print(f"[pack-plan] slow read ({time.time() - start:.0f}s): {what}", file=sys.stderr, flush=True)
        if attempt:
            print(f"[pack-plan] {what}: read OK after {attempt} retries", file=sys.stderr, flush=True)
        return out
    raise AssertionError("unreachable")


def _pread_once(path: str, nbytes: int, offset: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = os.pread(fd, nbytes, offset)
        while len(buf) < nbytes:
            more = os.pread(fd, nbytes - len(buf), offset + len(buf))
            if not more:
                raise RuntimeError(f"{path}: short read ({len(buf)} of {nbytes} bytes at {offset})")
            buf += more
        return buf
    finally:
        os.close(fd)


def _pread(path: str, nbytes: int, offset: int) -> bytes:
    return _retrying(f"{path} at {offset} (+{nbytes} B)", lambda: _pread_once(path, nbytes, offset))


def _read_all(path: str) -> bytes:
    return _retrying(path, lambda: _pread_once(path, os.stat(path).st_size, 0))


def _u24(raw: bytes, rows: int, cols: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols, 3)
    return b[..., 0].astype(np.int32) | (b[..., 1].astype(np.int32) << 8) | (b[..., 2].astype(np.int32) << 16)


def _lse(x: np.ndarray) -> np.ndarray:
    peak = x.max(axis=1)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return peak + np.log(np.exp(x - peak[:, None]).sum(axis=1))


def failing_rows(x: dict[str, np.ndarray], vocab_limit: int, mass_tol: float = MASS_TOL) -> dict[str, np.ndarray]:
    """``{rule: bool [n]}``, True where a row breaks a content rule (Megatron ``teacher_row_checks.failing_rows``).

    Every rule is "not (what a good row satisfies)", so NaN fails it.
    """
    ids, lp, tail, nxt, nlp, sid, slp = (x[k] for k in ("ids", "lp", "tail", "next", "next_lp", "sid", "slp"))
    row = np.arange(len(nxt))
    nid = (nxt >> 8).astype(np.int64)
    rank = (nxt & 0xFF).astype(np.int64)
    inside = rank < ids.shape[1]
    at = np.where(inside, rank, 0)
    last = lp[:, -1]
    out: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        out["id_range"] = (ids >= vocab_limit).any(axis=1) | (nid >= vocab_limit) | (sid >= vocab_limit).any(axis=1)
        s = np.sort(ids, axis=1)
        out["id_repeat"] = (s[:, 1:] == s[:, :-1]).any(axis=1)
        out["rank"] = np.where(inside, ids[row, at] != nid, (rank != RANK_OUTSIDE) | (ids == nid[:, None]).any(axis=1))
        out["logp_order"] = ~((lp[:, 0] <= 0) & (lp[:, 1:] <= lp[:, :-1]).all(axis=1) & np.isfinite(last))
        mass = np.exp(lp.astype(np.float64)).sum(axis=1) + np.exp(tail.astype(np.float64))
        out["mass"] = ~((np.abs(mass - 1.0) <= mass_tol) & (tail <= 0))
        out["next_logp"] = ~(np.where(inside, nlp == lp[row, at], nlp <= last) & np.isfinite(nlp))
        bad = (sid[:, :, None] == ids[:, None, :]).any(axis=(1, 2))
        bad |= ~((slp <= last[:, None]) & (slp <= tail[:, None]) & np.isfinite(slp)).all(axis=1)
        for i in range(sid.shape[1]):
            for j in range(i + 1, sid.shape[1]):
                bad |= (sid[:, i] == sid[:, j]) & ~(slp[:, i] == slp[:, j])
        out["draws"] = bad | ((sid == nid[:, None]) & ~(slp == nlp[:, None])).any(axis=1)
    return out


def check_unit_meta(meta: dict[str, Any], *, window: int, eod_id: int, temperature: float, where: str) -> list[str]:
    """Problems of one 2.2 unit's ``meta.json`` for this run (Megatron ``check_unit_meta``, at this run's temperature;
    the vocabulary check is the loss's)."""
    out = []
    if meta.get("format") != TC22_FORMAT:
        out.append(f"{where}: format {meta.get('format')!r} != {TC22_FORMAT!r}")
    if int(meta.get("k", -1)) != K22 or int(meta.get("m", -1)) != M22:
        out.append(f"{where}: k {meta.get('k')} / m {meta.get('m')} != {K22} / {M22}")
    if abs(float(meta.get("temperature", -1.0)) - temperature) > 1e-6:
        out.append(
            f"{where}: temperature {meta.get('temperature')} != {temperature} (a truncated distribution cannot be re-tempered)"
        )
    if int(meta.get("window", -1)) != window + 1 or int(meta.get("window_context", -1)) != 0:
        out.append(f"{where}: window {meta.get('window')} / context {meta.get('window_context')} != {window + 1} / 0")
    if int(meta.get("eod_id", -1)) != int(eod_id):
        out.append(f"{where}: eod_id {meta.get('eod_id')} != the corpus EOD {eod_id}")
    if meta.get("alignment", "identity") != "identity":
        out.append(f"{where}: alignment {meta.get('alignment')!r} != 'identity'")
    if "vocab_limit" not in meta:
        out.append(f"{where}: no vocab_limit (the content rules check ids against it)")
    for name, size in ROW_FILES.items():  # The row layout read must be the unit's.
        entry = meta.get("row_files", {}).get(name, {})
        if KIND_BYTES.get(entry.get("kind"), 0) * int(entry.get("width", 0)) != size:
            out.append(f"{where}: row_files {name} {entry} is not {size} bytes per row")
    return out


def build_teacher(
    blocks: np.ndarray,
    rows: list[dict[str, Any] | None],
    window: int,
    labels: np.ndarray,
    mask: np.ndarray,
    *,
    top_k: int = K22,
    verify_tokens: bool = True,
) -> dict[str, Any]:
    """Teacher fields of one plan row in the ``[W]`` layout (Megatron ``build_teacher``, k 64, extras, token check).

    Positions without a row carry ids -1, log-probs -inf, tail 0, ``has`` False and ``next`` -1 (``DROPPED_NEXT``
    where the token check dropped the row). Columns past ``top_k`` join the tail.
    """
    ids = np.full((window, top_k), -1, np.int32)
    lp = np.full((window, top_k), -np.inf, np.float32)
    tail = np.zeros(window, np.float32)
    has = np.zeros(window, bool)
    nxt = np.full(window, -1, np.int64)
    off_ids = np.full((window, M22), -1, np.int32)
    off_lp = np.full((window, M22), -np.inf, np.float32)
    next_lp = np.full(window, -np.inf, np.float32)
    n_mismatch, mismatch_blocks, bad_blocks = 0, [], []
    pos = 0
    for block, x in enumerate(rows):
        if x is not None:
            p = np.arange(pos, pos + len(x["next"]))
            recorded = (x["next"] >> 8).astype(np.int64)
            # verify_tokens off keeps such a row; the loss's on-label check then stops the run, as in Megatron.
            wrong = (recorded != labels[p]) & mask[p] & verify_tokens
            if wrong.any():
                n_mismatch += int(wrong.sum())
                mismatch_blocks.append(block)
                nxt[p[wrong]] = DROPPED_NEXT
            keep = ~wrong
            if "bad" in x and (x["bad"]["mask"] & keep & mask[p]).any():
                bad_blocks.append(block)
            t = np.logaddexp(x["tail"], _lse(x["lp"][:, top_k:])) if top_k < K22 else x["tail"]  # surplus -> tail
            z = np.logaddexp(_lse(x["lp"][:, :top_k]), t)  # Renormalise the fp16 rows: sum_k p_k + p_tail == 1 in fp32.
            q = p[keep]
            ids[q] = x["ids"][:, :top_k][keep]
            lp[q] = (x["lp"][:, :top_k] - z[:, None])[keep]
            tail[q] = (t - z)[keep]
            has[q] = True
            nxt[q] = recorded[keep]
            off_ids[q] = x["sid"][keep]
            off_lp[q] = (x["slp"] - z[:, None])[keep]
            next_lp[q] = (x["next_lp"] - z)[keep]
        pos += int(blocks[block]["len"])
    fields = (ids, lp, tail, off_ids, off_lp, next_lp, nxt, has)
    out: dict[str, Any] = {key: torch.from_numpy(v) for key, v in zip(TEACHER_FORWARD_KEYS, fields, strict=True)}
    return out | {"n_mismatch": n_mismatch, "mismatch_blocks": mismatch_blocks, "bad_blocks": bad_blocks}


def teacher_units(plan_dir: str, teacher_root: str | None = None) -> tuple[str, list[str]]:
    """The teacher root a run reads (``teacher_root``, or the plan's only declared root) and the plan's unit list.
    Megatron ``_check_run``: the root must be one the plan was built on."""
    listed = json.loads(_read_all(os.path.join(plan_dir, "teacher_units.json")))
    roots = [str(r) for r in listed.get("roots", [])]
    units = [str(u) for u in listed.get("units", [])]
    if teacher_root is None:
        manifest = json.loads(_read_all(os.path.join(plan_dir, "manifest.json")))
        declared = (manifest.get("teacher") or {}).get("roots", [])
        if len(declared) != 1:
            raise ValueError(f"{plan_dir}: name teacher_root; the manifest declares roots {declared}")
        teacher_root = str(declared[0])
    if os.path.realpath(teacher_root) not in {os.path.realpath(r) for r in roots}:
        raise ValueError(f"teacher root {teacher_root} is not a root the plan was built on: {roots}")
    if not units:
        raise ValueError(f"{plan_dir}: no teacher units")
    return teacher_root, units


def teacher_identity(plan_dir: str, teacher_root: str | None = None) -> str | None:
    """A content identifier of the teacher a run reads: the SHA-256 of the row-file SHA-256s that the first unit's
    ``meta.json`` records (None when it records none). A relocated copy keeps it; another teacher of the same plan
    changes it. Only the first unit is read, so this is a start-up check, not a full verification."""
    root, units = teacher_units(plan_dir, teacher_root)
    files = json.loads(_read_all(f"{root}/{units[0]}/meta.json")).get("files") or {}
    digests = {name: (files.get(name) or {}).get("sha256") for name in ROW_FILES}
    if not all(digests.values()):
        return None
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


class PackPlanTeacherDataset(Dataset[dict[str, torch.Tensor]]):
    """A CE ``PackPlanDataset`` row plus the teacher rows of its blocks (Megatron ``PackPlanDataset`` with a teacher).
    ``max_token_mismatch`` -1 = no limit."""

    def __init__(
        self,
        base: PackPlanDataset,
        *,
        teacher_root: str | None = None,
        top_k: int = K22,
        temperature: float = 1.0,
        verify_tokens: bool = True,
        max_token_mismatch: int = 0,
        io_threads: int = IO_THREADS,
        eod_probe_rows: int = EOD_PROBE_ROWS,
        mass_tol: float = MASS_TOL,
    ) -> None:
        self.base, self.io_threads = base, int(io_threads)
        self.top_k, self.temperature, self.verify_tokens = int(top_k), float(temperature), bool(verify_tokens)
        self.max_token_mismatch = int(max_token_mismatch)
        self.eod_probe_rows = int(eod_probe_rows)
        self.mass_tol = mass_tol
        self.root, self.units = teacher_units(str(base.plan_dir), teacher_root)
        # Megatron _check_run: the corpus EOD is unique, the first unit fits.
        eods = self._corpus_eods()
        if len(eods) != 1:
            raise ValueError(
                f"{base.plan_dir}: the documents of the first rows end with {sorted(eods)} (one EOD expected)"
            )
        self.eod_id = eods.pop()
        self._limits: dict[int, int] = {}
        self._vocab_limit(0)
        self._pool: ThreadPoolExecutor | None = None
        self._pool_pid = -1

    def __len__(self) -> int:
        return len(self.base)

    def __getstate__(self) -> dict[str, Any]:
        return self.__dict__ | {"_pool": None, "_pool_pid": -1}  # Threads do not survive a fork or a pickle.

    def _blocks(self, row: int) -> np.ndarray:
        """Plan row ``row``'s block records, read as ``PackPlanDataset.__getitem__`` reads them."""
        base = self.base
        shard, local_row = divmod(row, base.rows_per_shard)
        prefix = base.plan_dir / base.shards[shard]
        offsets, header_size, dtype = _shard_layout(prefix)
        lo, hi = map(int, offsets[local_row : local_row + 2])
        raw = _pread(f"{prefix}.blocks.npy", (hi - lo) * dtype.itemsize, header_size + lo * dtype.itemsize)
        return np.frombuffer(raw, dtype=dtype)

    def _corpus_eods(self) -> set[int]:
        """The last token of every document-ending block in the plan's first rows (Megatron ``corpus_eods``)."""
        out: set[int] = set()
        for row in range(min(self.eod_probe_rows, len(self.base))):
            for block in self._blocks(row):
                if int(block["flags"]) & FLAG_LAST:
                    path = _corpus_path(self.base.prefixes[int(block["prefix"])])
                    last = int(block["tok"]) + int(block["len"]) - 1
                    out.add(int(np.frombuffer(_pread(str(path), 4, 4 * last), dtype="<i4")[0]))
        return out

    def _vocab_limit(self, unit: int) -> int:
        """The unit's ``vocab_limit``; its ``meta.json`` is checked once per process, at its first read."""
        if unit not in self._limits:
            where = f"{self.root}/{self.units[unit]}"
            meta = json.loads(_read_all(f"{where}/meta.json"))
            problems = check_unit_meta(
                meta, window=self.base.seq_length, eod_id=self.eod_id, temperature=self.temperature, where=where
            )
            if problems:
                raise RuntimeError("[pack-plan] teacher unit cannot feed this run: " + "; ".join(problems))
            self._limits[unit] = int(meta["vocab_limit"])
        return self._limits[unit]

    def _rows(self, block: np.void) -> dict[str, Any] | None:
        """Megatron ``TC22Root.rows`` of one block (fp16 on disk -> fp32); ``"bad"`` marks rows failing the content rules."""
        count = int(block["len"]) - (int(block["flags"]) & FLAG_LAST)
        unit = int(block["tc_unit"])
        if count <= 0 or unit == NO_TEACHER:
            return None
        first, where = int(block["tc_row"]), f"{self.root}/{self.units[unit]}"
        limit = self._vocab_limit(unit)

        def read(name: str) -> bytes:
            return _pread(f"{where}/{name}", count * ROW_FILES[name], first * ROW_FILES[name])

        out: dict[str, Any] = {
            "ids": _u24(read("top64_id.bin"), count, K22),
            "lp": np.frombuffer(read("top64_logp.bin"), "<f2").reshape(count, K22).astype(np.float32),
            "tail": np.frombuffer(read("off64_tail_logp.bin"), "<f2").astype(np.float32),
            "next": np.frombuffer(read("next_token_id_and_rank.bin"), "<u4"),
            "next_lp": np.frombuffer(read("next_token_logp.bin"), "<f2").astype(np.float32),
            "sid": _u24(read("off64_sample_id.bin"), count, M22),
            "slp": np.frombuffer(read("off64_sample_logp.bin"), "<f2").reshape(count, M22).astype(np.float32),
        }
        failing = failing_rows(out, limit, self.mass_tol)
        problems = [(rule, int(bad.sum()), int(np.argmax(bad))) for rule, bad in failing.items() if bad.any()]
        if problems:
            mask = np.logical_or.reduce(list(failing.values()))
            out["bad"] = {"where": where, "row": first, "mask": mask, "problems": problems}
        return out

    def _teacher(self, row: int, labels: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        blocks = self._blocks(row)
        if self.io_threads > 1 and len(blocks) > 1:
            if self._pool is None or self._pool_pid != os.getpid():
                self._pool, self._pool_pid = ThreadPoolExecutor(self.io_threads), os.getpid()
            rows = list(self._pool.map(self._rows, blocks))
        else:
            rows = [self._rows(block) for block in blocks]
        teacher = build_teacher(
            blocks, rows, self.base.seq_length, labels, mask, top_k=self.top_k, verify_tokens=self.verify_tokens
        )
        if teacher["bad_blocks"]:
            what = "; ".join(f"block {i}: {rows[i]['bad']['where']} rows from {rows[i]['bad']['row']}: "
                             f"{rows[i]['bad']['problems']}" for i in teacher["bad_blocks"])  # fmt: skip
            message = f"[pack-plan] plan row {row}: teacher rows fail the content check where they train: {what}"
            # Read ahead: say it now, the error reaches the trainer at this row's turn.
            if get_worker_info() is not None:
                print(message, file=sys.stderr, flush=True)
            raise RuntimeError(message)
        if 0 <= self.max_token_mismatch < teacher["n_mismatch"]:  # --pack-plan-max-token-mismatch
            block = blocks[teacher["mismatch_blocks"][0]]
            raise RuntimeError(
                f"[pack-plan] plan row {row}: {teacher['n_mismatch']} teacher rows whose recorded next token is not the "
                f"label: the plan, the corpus and the teacher cache disagree; first in block {teacher['mismatch_blocks'][0]} "
                f"({self.root}/{self.units[int(block['tc_unit'])]} rows from {int(block['tc_row'])})"
            )
        return teacher

    def __getitem__(self, row: int) -> dict[str, torch.Tensor]:
        sample = self.base[row]
        try:
            teacher = self._teacher(row, sample["next_token_labels"].numpy(), sample["loss_mask"].numpy())
        except Exception as error:
            note = f"[pack-plan] while reading the teacher rows of plan row {row} ({socket.gethostname()} pid {os.getpid()})"
            if hasattr(error, "add_note"):  # Python >= 3.11
                error.add_note(note)
            else:  # Python 3.10: the original error stays on top; the context goes to the log
                print(note, file=sys.stderr, flush=True)
            raise
        return sample | {key: teacher[key] for key in TEACHER_FORWARD_KEYS}


def _pack_teacher_batch(samples: list[dict[str, torch.Tensor]], *, context_parallel_size: int = 1) -> dict[str, Any]:
    (row,) = samples
    teacher = {key: row[key].unsqueeze(0) for key in TEACHER_FORWARD_KEYS}  # [1,T,...]
    # FP32 log-probs travel as int32 bit views: an FSDP root with a bf16 MixedPrecisionPolicy casts floating inputs.
    batch = _pack_batch(samples, context_parallel_size=context_parallel_size)
    return batch | teacher | {key: teacher[key].view(torch.int32) for key in TEACHER_FLOAT_KEYS}


def build_pack_plan_kd_dataloader(
    plan_dir: str,
    *,
    pad_id: int,
    offline_kd: bool,
    start_row: int = 0,
    num_workers: int = 0,
    context_parallel_size: int = 1,
    teacher_root: str | None = None,
    top_k: int = K22,
    temperature: float = 1.0,
    verify_tokens: bool = True,
    max_token_mismatch: int = 0,
    io_threads: int = IO_THREADS,
    eod_probe_rows: int = EOD_PROBE_ROWS,
    mass_tol: float = MASS_TOL,
) -> _PackPlanDataLoader:
    """``build_pack_plan_dataloader`` (same rows, order and resume) whose batches also carry the teacher rows. Under CP
    every peer reads the full teacher rows of its row, as Megatron's per-rank dataset; the KD forward slices them."""
    if not offline_kd:  # Megatron kd_recipe.check_without_kd: a teacher without KD would be ignored.
        raise ValueError("The pack-plan KD loader needs model.config.policy.offline_kd=True")
    base = build_pack_plan_dataloader(
        plan_dir,
        pad_id=pad_id,
        start_row=start_row,
        num_workers=num_workers,
        context_parallel_size=context_parallel_size,
    )
    dataset = PackPlanTeacherDataset(
        base.dataset,
        teacher_root=teacher_root,
        top_k=top_k,
        temperature=temperature,
        verify_tokens=verify_tokens,
        max_token_mismatch=max_token_mismatch,
        io_threads=io_threads,
        eod_probe_rows=eod_probe_rows,
        mass_tol=mass_tol,
    )
    collate = partial(_pack_teacher_batch, context_parallel_size=context_parallel_size)
    return _PackPlanDataLoader(
        dataset,
        batch_size=1,
        sampler=base.sampler,
        num_workers=num_workers,
        generator=base.generator,
        collate_fn=collate,
    )
