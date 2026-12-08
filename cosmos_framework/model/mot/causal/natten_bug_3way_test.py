# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Run with:

COSMOS_ATTN_BACKENDS=natten COSMOS_ATTN_BACKENDS_MERGE=natten \
    pytest --all projects/cosmos3/cosmos3/models/mot/natten_bug_3way.py -v -s

Distilled reproducer of the NATTEN compiled-path bug originally
observed in ``three_way_attention_test.py`` for these variants:

  test_three_way_attention_gradients_match_concat_reference[
      compile-bf16-standard-with_cache-with_text]
  test_three_way_attention_gradients_match_concat_reference[
      compile-bf16-teacher_forcing-no_cache-with_text]

Symptom: under ``torch.compile(fullgraph=True)`` with bf16 on H100,
``three_way_attention_with_memory``'s backward writes NaN into a
SUBSET of attention heads on the K-side and V-side gradients
(typically 2 of 4 heads).  Forward is finite.  The NaN appears only
when an upstream computation has perturbed the CUDA caching allocator
into a particular state.

Trigger (precisely identified)
------------------------------
The bug fires iff the upstream reference path **constructs and
materializes the composite attention mask** — i.e. calls
``_make_composite_mask_mod`` to build the closure AND then evaluates
it on the meshgrid to produce a dense ``[S_q, S_kv]`` bool tensor.
**The mask does not need to be applied** to the scores; the
``masked_fill`` line in ``_pytorch_attention`` is commented out below
and the bug still fires.

The mask body performs ~20 small tensor allocations of shape
``[S_q, S_kv]`` in rapid succession — boolean comparisons, integer
``//`` divisions, ``&``/``|`` compositions, and nested ``torch.where``.
That allocation pattern "primes" the caching allocator into a region
of footprint-space where NATTEN's later compiled allocations land on
cache blocks it mis-handles.  ``empty_cache()`` between the mask
construction and the compiled call clears the priming and resolves
the bug.

The test
--------
Parametrized over ``mode × has_cache × use_compile × create_mask``:

  - ``mode`` × ``has_cache``: the two failing combinations from the
    original test.
  - ``use_compile``: eager (always passes) vs compile (the only path
    where the bug can fire).
  - ``create_mask``: the A/B toggle that proves the mask construction
    is the trigger.  ``create_mask=False`` skips both the closure
    construction AND the materialization; everything else runs
    identically (the rest of ``_pytorch_attention``, the cat, the
    softmax, the second einsum, the transpose+squeeze).

Expected results
----------------
  ``create_mask=False`` × any use_compile / mode → PASS  (no priming).
  ``create_mask=True`` × use_compile=False        → PASS  (no compile,
                                                          no NATTEN
                                                          compiled-path
                                                          allocations).
  ``create_mask=True`` × use_compile=True         → FAIL  (priming +
                                                          NATTEN
                                                          compiled-path).
"""

import math
from collections.abc import Callable

import pytest
import torch

from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.causal.attention import (
    three_way_attention_with_memory,
)
from cosmos_framework.model.mot.causal.kv_cache import (
    KVTrainMemoryValue,
    TFNoisyMemoryValue,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    get_causal_seq,
    get_gen_seq,
)

# Shape / config constants.
_T = 8
_H_P, _W_P = 4, 4
_TCF = 0  # no action tokens
_S_SUPER = _TCF + _H_P * _W_P  # 16
_TOKENS_PER_SEG = _T * _S_SUPER  # 128

_NUM_HEADS = 4
_NUM_KV_HEADS = 4  # no GQA
_HEAD_DIM = 64

_S_TEXT_REAL = 7
_PADDED_TEXT_LEN = 128

_CACHE_SIZE = 3
_MAX_VIDEO_CACHE_TOKENS = (_CACHE_SIZE - 1) * _TOKENS_PER_SEG  # 256
_S_CACHE_REAL = _TOKENS_PER_SEG


# ---------------------------------------------------------------------------
# Input construction
# ---------------------------------------------------------------------------


def _build_raw_inputs(
    *,
    has_text: bool,
    has_cache: bool,
    mode: str,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
    requires_grad: bool,
) -> dict[str, torch.Tensor | None]:
    """Generate the un-padded per-variant input tensors."""
    g = torch.Generator(device=device).manual_seed(seed)
    s_text = _S_TEXT_REAL if has_text else 0
    s_cache = _S_CACHE_REAL if has_cache else 0

    def randn(*shape: int, grad: bool = False) -> torch.Tensor:
        t = torch.randn(*shape, device=device, dtype=dtype, generator=g)
        if grad and requires_grad:
            t.requires_grad_(True)
        return t

    text_q = randn(s_text, _NUM_HEADS, _HEAD_DIM, grad=True)
    text_k = randn(s_text, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
    text_v = randn(s_text, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
    cache_k = randn(s_cache, _NUM_KV_HEADS, _HEAD_DIM)
    cache_v = randn(s_cache, _NUM_KV_HEADS, _HEAD_DIM)
    video_q = randn(_TOKENS_PER_SEG, _NUM_HEADS, _HEAD_DIM, grad=True)
    video_k = randn(_TOKENS_PER_SEG, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
    video_v = randn(_TOKENS_PER_SEG, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
    if mode == "teacher_forcing":
        clean_q = randn(_TOKENS_PER_SEG, _NUM_HEADS, _HEAD_DIM, grad=True)
        clean_k = randn(_TOKENS_PER_SEG, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
        clean_v = randn(_TOKENS_PER_SEG, _NUM_KV_HEADS, _HEAD_DIM, grad=True)
    else:
        clean_q = None
        clean_k = None
        clean_v = None

    return {
        "text_q": text_q,
        "text_k": text_k,
        "text_v": text_v,
        "cache_k": cache_k,
        "cache_v": cache_v,
        "video_q": video_q,
        "video_k": video_k,
        "video_v": video_v,
        "clean_q": clean_q,
        "clean_k": clean_k,
        "clean_v": clean_v,
    }


# ---------------------------------------------------------------------------
# Reference path: pytorch SDPA over the concatenated leaves, plus
# (conditionally) the composite-mask construction that triggers the bug.
# We don't compare the reference output to anything; we don't even apply
# the mask to the scores.  We just need the mask construction's allocator
# footprint to be in flight so NATTEN's compiled backward lands on a
# polluted cache block.
# ---------------------------------------------------------------------------


def _make_composite_mask_mod(
    *,
    s_text: int,
    s_cache: int,
    num_frames: int,
    s_super: int,
    is_tf: bool,
):
    """Build a ``mask_mod(b, h, q_idx, kv_idx) -> bool`` for the long-concat
    layout:

    Q axis:  [ text(s_text) | clean(opt) | noisy(num_frames * s_super) ]
    KV axis: [ text(s_text) | cache(s_cache) | clean(opt) | noisy ]

    The clean span has length ``num_frames * s_super`` when ``is_tf=True``
    and length 0 in standard (non-TF) mode.
    """
    tokens_per_seg = num_frames * s_super

    # Q axis boundaries.
    clean_q_start = s_text
    clean_q_end = clean_q_start + (tokens_per_seg if is_tf else 0)
    noisy_q_start = clean_q_end

    # KV axis boundaries.
    text_k_end = s_text
    cache_k_start = text_k_end
    cache_k_end = cache_k_start + s_cache
    clean_k_start = cache_k_end
    clean_k_end = clean_k_start + (tokens_per_seg if is_tf else 0)
    noisy_k_start = clean_k_end

    def mask_mod(b, h, q_idx, kv_idx):
        is_text_q = q_idx < clean_q_start
        is_clean_q = (q_idx >= clean_q_start) & (q_idx < clean_q_end)

        clean_q_frame = (q_idx - clean_q_start) // s_super
        noisy_q_frame = (q_idx - noisy_q_start) // s_super

        is_text_k = kv_idx < text_k_end
        is_cache_k = (kv_idx >= cache_k_start) & (kv_idx < cache_k_end)
        is_clean_k = (kv_idx >= clean_k_start) & (kv_idx < clean_k_end)
        is_noisy_k = kv_idx >= noisy_k_start

        clean_kv_frame = (kv_idx - clean_k_start) // s_super
        noisy_kv_frame = (kv_idx - noisy_k_start) // s_super

        # Text Q: top-left causal within text block.
        text_allowed = is_text_k & (kv_idx <= q_idx)

        # Clean Q (TF only): full text + full cache + temporal-causal clean.
        clean_text = is_text_k
        clean_cache = is_cache_k
        clean_clean = is_clean_k & (clean_kv_frame <= clean_q_frame)
        clean_allowed = clean_text | clean_cache | clean_clean

        # Noisy Q.
        noisy_text = is_text_k
        noisy_cache = is_cache_k
        if is_tf:
            noisy_clean = is_clean_k & (clean_kv_frame < noisy_q_frame)
            noisy_noisy = is_noisy_k & (noisy_kv_frame == noisy_q_frame)
        else:
            noisy_clean = is_clean_k & False
            noisy_noisy = is_noisy_k & (noisy_kv_frame <= noisy_q_frame)
        noisy_allowed = noisy_text | noisy_cache | noisy_clean | noisy_noisy

        return torch.where(
            is_text_q,
            text_allowed,
            torch.where(is_clean_q, clean_allowed, noisy_allowed),
        )

    return mask_mod


def _pytorch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Pure-pytorch scaled-dot-product attention with a dense bool mask
    (``True`` → attends, ``False`` → masked out via -inf before softmax)."""
    head_dim = q.shape[-1]
    s_q = q.shape[1]
    s_kv = k.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)
    scores = torch.einsum("bhsd,bhkd->bhsk", q_bhsd, k_bhsd) * scale

    # NATTEN_BUG: the masked_fill is deliberately disabled.  The bug
    # fires whether or not the mask is applied to the scores — what
    # matters is only that the mask was constructed earlier in
    # _reference_forward.  Leaving the masked_fill commented out keeps
    # the reference output mathematically wrong, but the test only
    # checks for NaN in the TESTED-path gradients, not for reference
    # correctness, so this is fine.
    # scores = scores.masked_fill(~attn_mask.view(1, 1, s_q, s_kv), float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    out_bhsd = torch.einsum("bhsk,bhkd->bhsd", weights, v_bhsd)
    return out_bhsd.transpose(1, 2).squeeze(0)


def _reference_forward(inputs: dict[str, torch.Tensor | None], *, mode: str, create_mask: bool) -> torch.Tensor:
    """Concat the leaves, OPTIONALLY build the composite mask, run
    pytorch SDPA, return the raw output.

    The ``create_mask`` parameter is the A/B toggle for the bug:
    ``True`` → closure construction + materialization → primes the
    allocator → tested compiled backward NaNs.  ``False`` → no
    closure, no materialization → tested compiled backward is clean.

    The caller stores the returned tensor in a local so the autograd
    graph stays alive across the tested-path backward.  The mask is
    never applied to the scores (the ``masked_fill`` in
    ``_pytorch_attention`` is commented out) — its only role is the
    allocator-side-effect of its construction.
    """
    text_q = inputs["text_q"]
    text_k = inputs["text_k"]
    text_v = inputs["text_v"]
    cache_k = inputs["cache_k"]
    cache_v = inputs["cache_v"]
    video_q = inputs["video_q"]
    video_k = inputs["video_k"]
    video_v = inputs["video_v"]
    assert all(t is not None for t in [text_q, text_k, text_v, cache_k, cache_v, video_q, video_k, video_v])
    is_tf = mode == "teacher_forcing"

    s_text = text_q.shape[0]
    s_cache = cache_k.shape[0]

    q_parts = [text_q]
    k_parts = [text_k, cache_k]
    v_parts = [text_v, cache_v]
    if is_tf:
        clean_q = inputs["clean_q"]
        clean_k = inputs["clean_k"]
        clean_v = inputs["clean_v"]
        assert clean_q is not None and clean_k is not None and clean_v is not None
        q_parts.append(clean_q)
        k_parts.append(clean_k)
        v_parts.append(clean_v)
    q_parts.append(video_q)
    k_parts.append(video_k)
    v_parts.append(video_v)

    q_long = torch.cat(q_parts, dim=0).unsqueeze(0)
    k_long = torch.cat(k_parts, dim=0).unsqueeze(0)
    v_long = torch.cat(v_parts, dim=0).unsqueeze(0)

    S_q_total = q_long.shape[1]
    S_kv_total = k_long.shape[1]

    # NATTEN_BUG (1/2): closure construction.
    # _make_composite_mask_mod itself does no CUDA work — it returns
    # a Python closure.  Empirically, its POSITION in the Python
    # execution still affects the bug:  with closure construction
    # BEFORE the meshgrid block below, both parametrize variants
    # (standard / teacher_forcing) fail under compile.  Moving it to
    # AFTER the meshgrid block makes the standard variant pass but
    # leaves the TF variant failing.  Likely mechanism: the closure
    # construction's CPython heap activity changes the timing of
    # subsequent CUDA-driver work just enough to displace the
    # standard variant's allocator off the (thin) bug boundary —
    # not enough for the TF variant (which is parked deeper in the
    # bug zone because TF runs the tested path twice and has more
    # downstream allocations).
    if create_mask:
        mask_mod = _make_composite_mask_mod(
            s_text=s_text,
            s_cache=s_cache,
            num_frames=_T,
            s_super=_S_SUPER,
            is_tf=is_tf,
        )
    else:
        mask_mod = None

    # Materialize mask_mod into a dense [S_q_total, S_kv_total] bool.
    # These ~5 small CUDA allocations always run (regardless of
    # create_mask) and are not by themselves the trigger.
    device = q_long.device
    q_idx = torch.arange(S_q_total, device=device)
    kv_idx = torch.arange(S_kv_total, device=device)
    q_grid, kv_grid = torch.meshgrid(q_idx, kv_idx, indexing="ij")
    b0 = torch.tensor(0, device=device)
    h0 = torch.tensor(0, device=device)

    # NATTEN_BUG (2/2): mask materialization.
    # Calling mask_mod here runs ~20 small [S_q, S_kv] bool/int64
    # allocations (comparisons, // divisions, & / |, nested
    # torch.where).  This is the actual allocator priming that causes
    # NATTEN's later compiled-path allocations to land on polluted
    # cache blocks.  attn_mask is built but never used downstream.
    if create_mask:
        attn_mask = mask_mod(b0, h0, q_grid, kv_grid)
    else:
        attn_mask = None

    return _pytorch_attention(q_long, k_long, v_long, attn_mask)


# ---------------------------------------------------------------------------
# Tested path: three_way_attention_with_memory via SequencePack
# ---------------------------------------------------------------------------


def _build_packed_state(
    *,
    text_seq: torch.Tensor,
    video_seq: torch.Tensor,
    device: torch.device,
) -> SequencePack:
    """Build a SequencePack with text padded to ``_PADDED_TEXT_LEN``."""
    s_text_real = text_seq.shape[0]
    pad_rows = _PADDED_TEXT_LEN - s_text_real
    assert pad_rows >= 0
    pad = torch.zeros(pad_rows, *text_seq.shape[1:], dtype=text_seq.dtype, device=device)
    causal_seq = torch.cat([text_seq, pad], dim=0) if s_text_real > 0 else pad
    S_v = video_seq.shape[0]
    return {
        "causal_seq": causal_seq,
        "full_only_seq": video_seq,
        "is_sharded": False,
        "sample_offsets": torch.tensor([0, _PADDED_TEXT_LEN + S_v], device=device, dtype=torch.int32),
        "max_sample_len": _PADDED_TEXT_LEN + S_v,
        "max_causal_len": s_text_real,
        "max_full_len": S_v,
        "_causal_indices": torch.arange(_PADDED_TEXT_LEN, device=device),
        "_full_indices": torch.arange(_PADDED_TEXT_LEN, _PADDED_TEXT_LEN + S_v, device=device),
        "_causal_seq_offsets": torch.tensor([0, s_text_real], device=device, dtype=torch.int32),
        "_full_only_seq_offsets": torch.tensor([0, S_v], device=device, dtype=torch.int32),
        "_num_causal_tokens": s_text_real,
        "_num_full_tokens": S_v,
    }


def _build_memory_value(
    inputs: dict[str, torch.Tensor | None],
    *,
    has_text: bool,
    has_cache: bool,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
) -> KVTrainMemoryValue | TFNoisyMemoryValue:
    """Hand-build the memory value carrying cache K/V, offsets, and flags."""
    s_text_real = _S_TEXT_REAL if has_text else 0
    s_cache_real = _S_CACHE_REAL if has_cache else 0

    clamp_empty_varlen_kv = True
    clamp_min = 1 if clamp_empty_varlen_kv else 0

    cache_k = inputs["cache_k"]
    cache_v = inputs["cache_v"]
    assert cache_k is not None and cache_v is not None

    cached_text_k = torch.zeros(1, _PADDED_TEXT_LEN, _NUM_KV_HEADS, _HEAD_DIM, dtype=dtype, device=device)
    cached_text_v = torch.zeros(1, _PADDED_TEXT_LEN, _NUM_KV_HEADS, _HEAD_DIM, dtype=dtype, device=device)

    if has_cache:
        cached_video_body_k = cache_k.unsqueeze(0)
        cached_video_body_v = cache_v.unsqueeze(0)
    else:
        cached_video_body_k = torch.zeros(1, 0, _NUM_KV_HEADS, _HEAD_DIM, dtype=dtype, device=device)
        cached_video_body_v = torch.zeros(1, 0, _NUM_KV_HEADS, _HEAD_DIM, dtype=dtype, device=device)
    pad_tokens = _MAX_VIDEO_CACHE_TOKENS - s_cache_real
    pad_shape = (1, pad_tokens, _NUM_KV_HEADS, _HEAD_DIM)
    cached_video_k = torch.cat([cached_video_body_k, torch.zeros(pad_shape, dtype=dtype, device=device)], dim=1)
    cached_video_v = torch.cat([cached_video_body_v, torch.zeros(pad_shape, dtype=dtype, device=device)], dim=1)

    kwargs: dict = dict(
        vision_token_shapes=[(_T, _H_P, _W_P)],
        num_action_tokens_per_supertoken=_TCF,
        has_new_caption=torch.tensor(has_text, device=device),
        has_caption=torch.tensor(has_text, device=device),
        has_cached_gen=torch.tensor(has_cache, device=device),
        und_kv_offsets=torch.tensor([0, max(s_text_real, clamp_min)], device=device, dtype=torch.int32),
        gen_q_offsets=torch.tensor([0, _TOKENS_PER_SEG], device=device, dtype=torch.int32),
        gen_ca_cached_kv_offsets=torch.tensor(
            [0, max(s_cache_real, clamp_min)],
            device=device,
            dtype=torch.int32,
        ),
        cached_und_k=cached_text_k,
        cached_und_v=cached_text_v,
        cached_gen_k=cached_video_k,
        cached_gen_v=cached_video_v,
        max_gen_cache_tokens=_MAX_VIDEO_CACHE_TOKENS,
        clamp_empty_varlen_kv=clamp_empty_varlen_kv,
    )

    if mode == "teacher_forcing":
        clean_k = inputs["clean_k"]
        clean_v = inputs["clean_v"]
        assert clean_k is not None and clean_v is not None
        return TFNoisyMemoryValue(
            **kwargs,
            cached_clean_gen_k=clean_k.unsqueeze(0),
            cached_clean_gen_v=clean_v.unsqueeze(0),
        )
    return KVTrainMemoryValue(**kwargs)


def _run_three_way(
    *,
    text_q: torch.Tensor,
    text_k: torch.Tensor,
    text_v: torch.Tensor,
    video_q: torch.Tensor,
    video_k: torch.Tensor,
    video_v: torch.Tensor,
    memory_value: KVTrainMemoryValue | TFNoisyMemoryValue,
    has_text: bool,
    device: torch.device,
    attention_fn: Callable | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Single ``three_way_attention_with_memory`` invocation."""
    if attention_fn is None:
        attention_fn = three_way_attention_with_memory
    q_pack = _build_packed_state(text_seq=text_q, video_seq=video_q, device=device)
    k_pack = _build_packed_state(text_seq=text_k, video_seq=video_k, device=device)
    v_pack = _build_packed_state(text_seq=text_v, video_seq=video_v, device=device)
    mask = SplitInfo(
        split_lens=[_PADDED_TEXT_LEN, _TOKENS_PER_SEG],
        attn_modes=["causal", "full"],
        sample_lens=[_PADDED_TEXT_LEN + _TOKENS_PER_SEG],
        actual_len=_PADDED_TEXT_LEN + _TOKENS_PER_SEG,
    )
    out_pack = attention_fn(
        q_pack,
        k_pack,
        v_pack,
        memory_value=memory_value,
        attention_meta=mask,
    )
    video_out = get_gen_seq(out_pack).unflatten(-1, (_NUM_HEADS, _HEAD_DIM))
    text_out_padded, _ = get_causal_seq(out_pack)
    text_out_padded_4d = text_out_padded.unflatten(-1, (_NUM_HEADS, _HEAD_DIM))
    s_text_real = _S_TEXT_REAL if has_text else 0
    text_out = text_out_padded_4d[:s_text_real] if s_text_real > 0 else None
    return text_out, video_out


def _tested_forward(
    inputs: dict[str, torch.Tensor | None],
    *,
    has_text: bool,
    has_cache: bool,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    use_compile: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Run the tested decomposition.

    Standard mode: a single ``three_way_attention_with_memory`` call.
    Teacher-forcing mode: two passes, mirroring production.
    """
    text_q = inputs["text_q"]
    text_k = inputs["text_k"]
    text_v = inputs["text_v"]
    video_q = inputs["video_q"]
    video_k = inputs["video_k"]
    video_v = inputs["video_v"]
    assert text_q is not None and text_k is not None and text_v is not None
    assert video_q is not None and video_k is not None and video_v is not None

    if use_compile:
        torch._dynamo.reset()
        attention_fn: Callable = torch.compile(three_way_attention_with_memory, fullgraph=True)
    else:
        attention_fn = three_way_attention_with_memory

    if mode == "teacher_forcing":
        clean_q = inputs["clean_q"]
        clean_k = inputs["clean_k"]
        clean_v = inputs["clean_v"]
        assert clean_q is not None and clean_k is not None and clean_v is not None

        # Pass 1: clean tokens through the standard (non-TF) three_way.
        mv_pass1 = _build_memory_value(
            inputs,
            has_text=has_text,
            has_cache=has_cache,
            mode="standard",
            device=device,
            dtype=dtype,
        )
        _text_out_p1, clean_out = _run_three_way(
            text_q=text_q,
            text_k=text_k,
            text_v=text_v,
            video_q=clean_q,
            video_k=clean_k,
            video_v=clean_v,
            memory_value=mv_pass1,
            has_text=has_text,
            device=device,
            attention_fn=attention_fn,
        )

        # Pass 2: noisy-video tokens with the captured clean K/V wired in.
        mv_pass2 = _build_memory_value(
            inputs,
            has_text=has_text,
            has_cache=has_cache,
            mode="teacher_forcing",
            device=device,
            dtype=dtype,
        )
        text_out, video_out = _run_three_way(
            text_q=text_q,
            text_k=text_k,
            text_v=text_v,
            video_q=video_q,
            video_k=video_k,
            video_v=video_v,
            memory_value=mv_pass2,
            has_text=has_text,
            device=device,
            attention_fn=attention_fn,
        )
        return text_out, clean_out, video_out

    # Standard mode: single pass, no clean output.
    mv = _build_memory_value(
        inputs,
        has_text=has_text,
        has_cache=has_cache,
        mode=mode,
        device=device,
        dtype=dtype,
    )
    text_out, video_out = _run_three_way(
        text_q=text_q,
        text_k=text_k,
        text_v=text_v,
        video_q=video_q,
        video_k=video_k,
        video_v=video_v,
        memory_value=mv,
        has_text=has_text,
        device=device,
        attention_fn=attention_fn,
    )
    return text_out, None, video_out


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def _seed(has_text: bool, has_cache: bool, mode: str) -> int:
    """Stable per-variant seed."""
    return 1000 + int(has_text) * 100 + int(has_cache) * 10 + (0 if mode == "standard" else 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "mode, has_cache",
    [
        ("standard", True),
        ("teacher_forcing", False),
    ],
    ids=["standard-with_cache-with_text", "teacher_forcing-no_cache-with_text"],
)
@pytest.mark.parametrize("use_compile", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("create_mask", [False, True], ids=["no_mask", "mask"])
def test_three_way_attention_gradients_no_nan(
    request: pytest.FixtureRequest,
    mode: str,
    has_cache: bool,
    use_compile: bool,
    create_mask: bool,
):
    """Check that ``three_way_attention_with_memory``'s backward
    produces finite gradients on every differentiable input leaf.

    Parametrization
    ---------------
    ``mode`` × ``has_cache``:   the two failing variants from the
                                original test.
    ``use_compile``:            eager (always passes) vs compile (the
                                only path where the bug can fire).
    ``create_mask``:            whether _reference_forward constructs +
                                materializes the composite mask (the
                                A/B toggle that proves the mask is the
                                trigger).

    Expected (under the current bug)
    --------------------------------
    PASS: any combination with create_mask=False.
    PASS: any combination with use_compile=False (eager).
    FAIL: create_mask=True AND use_compile=True — for both mode×has_cache
          variants, the compiled tested path's backward writes NaN at a
          subset of K/V heads.
    """
    # The two failing test IDs are
    #   [mask-compile-standard-with_cache-with_text]
    #   [mask-compile-teacher_forcing-no_cache-with_text]
    # i.e. exactly the combinations with create_mask=True AND use_compile=True.
    if create_mask and use_compile:
        request.applymarker(
            pytest.mark.xfail(
                reason="Known to fail on H100 (sm90) with NATTEN + torch.compile + bf16.",
                strict=False,
            )
        )

    has_text = True
    dtype = torch.bfloat16

    device = torch.device("cuda")
    seed = _seed(has_text, has_cache, mode)

    inputs = _build_raw_inputs(
        has_text=has_text,
        has_cache=has_cache,
        mode=mode,
        dtype=dtype,
        device=device,
        seed=seed,
        requires_grad=True,
    )

    # Reference forward — pytorch SDPA over the concatenated leaves.
    # The mask is constructed iff create_mask=True (the trigger toggle).
    # Held alive in ``_ref`` for the duration of the test so its
    # autograd graph (and saved-for-backward tensors) — and, critically,
    # the allocator state it left behind — remain in place across the
    # tested path's backward.
    _ref = _reference_forward(inputs, mode=mode, create_mask=create_mask)

    _text_out, _clean_out, video_out = _tested_forward(
        inputs,
        has_text=has_text,
        has_cache=has_cache,
        mode=mode,
        device=device,
        dtype=dtype,
        use_compile=use_compile,
    )

    grad_video_generator = torch.Generator(device=device).manual_seed(seed + 1)
    grad_video = torch.randn(
        video_out.shape,
        device=device,
        dtype=video_out.dtype,
        generator=grad_video_generator,
    )

    grad_keys = ["text_q", "text_k", "text_v", "video_q", "video_k", "video_v"]
    if mode == "teacher_forcing":
        grad_keys += ["clean_q", "clean_k", "clean_v"]
    leaves: list[torch.Tensor] = [inputs[k] for k in grad_keys]  # type: ignore[misc]

    grads_tested = torch.autograd.grad(
        outputs=video_out,
        inputs=leaves,
        grad_outputs=grad_video,
        materialize_grads=True,
    )

    nan_leaves = [key for key, g in zip(grad_keys, grads_tested) if torch.isnan(g).any().item()]
    assert not nan_leaves, (
        f"NaN found in gradients of: {nan_leaves} (use_compile={use_compile}, mode={mode}, has_cache={has_cache})"
    )

    del _ref
