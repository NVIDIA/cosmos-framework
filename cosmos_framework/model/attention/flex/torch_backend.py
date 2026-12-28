# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Flex backend selection and PyTorch attention execution for packed queries.

Callers build their own masks: the MoT multiview metadata, visibility predicates and
both mask representations live in ``model/mot/attention/multiview_mask.py``, and the
shared block-mask utilities in ``block_mask.py``. This module selects backend geometry
and runs PyTorch FlexAttention with Triton or FlashAttention-4. The cuDNN execution
adapter lives in ``cudnn.py``.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import flex_attention as torch_flex_attention

from cosmos_framework.configs.base.defaults.multiview_attention import FLEX_GEOMETRY_PREFERENCES
from cosmos_framework.model.attention.flex.block_mask import _check_block_aligned
from cosmos_framework.model.attention.flex.cudnn import flex_cudnn_unavailable_reason

# ``dynamic=True`` lets one compiled kernel handle varying (block-aligned) shapes
# across steps instead of specialising and recompiling per shape. Only the BlockMask
# *data* changes per step, which does not trigger recompilation either way. torch's
# entry point is imported under an alias because this module's own,
# :func:`flex_attention`, takes that name.
# Training and inference disable duck shaping so mask lengths do not alias token
# lengths. The public wrapper handles head specialization and checkpoint tracing.
_COMPILED_FLEX_ATTENTION = torch.compile(torch_flex_attention, dynamic=True, fullgraph=True)


def _to_flex_layout(x: torch.Tensor) -> torch.Tensor:
    """Convert ``[1, S, H, D]`` to the FlexAttention layout ``[1, H, S, D]``.

    ``S`` must already be a multiple of the mask's block size (the caller pre-pads).
    """
    return x.transpose(1, 2).contiguous()  # [1,H,S,D]


def _from_flex_layout(x: torch.Tensor) -> torch.Tensor:
    """Convert a FlexAttention output back to the heads-last layout.

    Inverse of :func:`_to_flex_layout`: swaps the heads and sequence axes, so
    ``[1, H, S, D] -> [1, S, H, D]`` (attention output) and ``[1, H, S] ->
    [1, S, H]`` (LSE) both work.
    """
    return x.transpose(1, 2).contiguous()  # [1,S,H,...]


def triton_backend_block_size() -> tuple[int, int]:
    """``(Q, KV)`` block size the Triton FlexAttention backend iterates on.

    FlexAttention's own default, and the finest granularity anything here is built at:
    every PyTorch mask built in ``model/mot/attention/multiview_mask.py`` is tiled at this or at a multiple of it, and so is
    every padded stream length. Unlike :func:`flash_backend_block_size` the answer does
    not depend on the device -- the Triton kernels step 128x128 wherever torch runs them.
    """
    return (128, 128)


def flash_backend_block_size(device: torch.device) -> tuple[int, int]:
    """``(Q, KV)`` block size the FlashAttention-4 backend iterates on ``device``.

    FA4 drives its tile scheduler from the block mask, so a mask handed to
    ``BACKEND="FLASH"`` has to be built at the block size the kernel steps in. On
    Blackwell each CTA processes two M-tiles to keep the async pipeline full
    (``q_stage=2``), which makes 256 rows the smallest unit the scheduler can skip;
    Hopper stays at the 128x128 the Triton backend also uses. A finer mask is not
    expressible on the FA4 path, which is why the GEN stream needs padding to this
    Q block size (a multiple of :func:`triton_backend_block_size`'s in both cases)
    when the backend is in play.

    Raises:
        ValueError: on pre-Hopper hardware, on SM12.x where the pinned FA4 does not
            support block-sparse attention, or for a non-CUDA device.
    """
    if device.type != "cuda":
        raise ValueError(f"The FlashAttention-4 backend needs a CUDA device, got {device}.")
    major, minor = torch.cuda.get_device_capability(device)
    # The pinned FA4 rejects block sparsity in both SM12 forward and backward.
    # Its dense kernels are independent of this sparse FlexAttention backend.
    if major == 12:
        raise ValueError(
            f"flash-attn-4==4.0.0b24 does not support block-sparse forward/backward on sm{major}{minor}; "
            "use the Triton backend there."
        )
    if major >= 10:
        return (256, 128)
    if major == 9:
        return (128, 128)
    raise ValueError(
        f"The FlashAttention-4 backend supports Hopper (sm90) and Blackwell (sm100+) only, "
        f"got sm{major}{minor} ({torch.cuda.get_device_name(device)}); use the Triton backend there."
    )


@dataclass(frozen=True)
class FlexBackend:
    """A choice of FlexAttention backend, and the mask geometry that choice forces.

    Picking the kernels is not a decision anyone gets to make on its own. FA4 drives its
    tile scheduler from the block mask, so the mask has to be built at the block size the
    kernel steps in, and the streams have to be padded far enough for that (coarser) mask to
    tile them. Mismatches are not reliably caught -- an over-fine mask handed to FA4 attends
    to the wrong tokens rather than raising -- so callers take the whole set from one object
    that :func:`resolve_flex_backend` returns instead of assembling it by hand.

    Attributes:
        name: ``"triton"``, ``"flash"``, or ``"flex_cudnn"``, for dispatch and logs.
        block_size: ``(Q, KV)`` block size to build a torch mask at. cuDNN uses
            token intervals and sets ``(1, 1)``: no additional padding is required.
        kernel_options: which kernels :func:`flex_attention` requests of torch, ``None``
            leaving the choice to FlexAttention's own heuristics.
    """

    name: str
    block_size: tuple[int, int]
    kernel_options: dict[str, int | bool | str] | None

    @property
    def full_seq_alignment(self) -> int:
        """``build_packed_sequence``'s GEN padding multiple for this backend.

        The GEN stream supplies the mask's rows, so it pads to the query block -- 256 on
        Blackwell FA4, coarser than the granularity the metadata itself is built at. That
        block is always a multiple of :func:`triton_backend_block_size`'s, so padding to it
        satisfies both.
        """
        return self.block_size[0]

    @property
    def causal_seq_alignment(self) -> int:
        """``build_packed_sequence``'s UND padding multiple for this backend.

        The UND stream is keys only, so it answers to the key block, 128 on both backends --
        FA4 buys its coarser tiles in the query dimension alone. Padding it to the query block
        would also be correct, just more padding for nothing: all the boundary between the two
        streams has to land on is a key-block boundary.
        """
        return self.block_size[1]


def _get_triton_flex_backend() -> FlexBackend:
    """FlexAttention's own default, and the fallback whenever FlashAttention-4 is unavailable."""
    return FlexBackend(name="triton", block_size=triton_backend_block_size(), kernel_options=None)


def _get_flash_flex_backend(device: torch.device) -> FlexBackend:
    """FlashAttention-4 on ``device``, at the block size its tile scheduler steps in.

    Only ask for this once :func:`flash_backend_unavailable_reason` has returned ``None`` for
    ``device``: the block size is the one the kernels dictate, so requesting it on hardware
    they have no tiles for raises rather than returning a geometry that could be used.
    """
    # ``BACKEND="FLASH"`` is what selects the FlashAttention-4 kernels (CuTeDSL) over
    # FlexAttention's default Triton ones, and requires the ``flash-attn-4`` package; see
    # flex_attention_bench for the install and the current limitations. Paired here with the
    # block size the mask then has to be built at, which is the whole reason the two travel
    # together rather than being picked separately.
    kernel_options: dict[str, int | bool | str] = {"BACKEND": "FLASH"}
    return FlexBackend(name="flash", block_size=flash_backend_block_size(device), kernel_options=kernel_options)


@lru_cache(maxsize=1)
def _flash_sparse_backward_unavailable_reason() -> str | None:
    """Probe torch's support for masked FA4 backward without executing a GPU kernel.

    Importability alone is insufficient: torch 2.10 can find FA4 while rejecting
    every nontrivial mask in backward. Ask its own capability check using an
    identity score graph and a nontrivial mask, rather than guessing from a version.
    """
    try:
        from torch._inductor.ir import Subgraph
        from torch._inductor.kernel.flex.flex_flash_attention import _can_use_flex_flash_attention_backward
    except ImportError as e:
        return f"this torch build has no FlashAttention-4 sparse backward capability check ({e})"

    score_graph = torch.fx.Graph()
    score_inputs = [score_graph.placeholder(name) for name in ("score", "b", "h", "q", "k")]
    score_graph.output(score_inputs[0])
    mask_graph = torch.fx.Graph()
    mask_inputs = [mask_graph.placeholder(name) for name in ("b", "h", "q", "k")]
    mask_graph.output(mask_graph.call_function(operator.ge, (mask_inputs[2], mask_inputs[3])))
    supported, reason = _can_use_flex_flash_attention_backward(
        Subgraph(name="score", graph_module=torch.fx.GraphModule({}, score_graph)),
        Subgraph(name="mask", graph_module=torch.fx.GraphModule({}, mask_graph)),
    )
    if not supported:
        return f"this torch build cannot run FlashAttention-4 with a nontrivial mask in backward ({reason})"
    return None


def flash_backend_unavailable_reason(device: torch.device) -> str | None:
    """Why FlexAttention cannot lower onto FlashAttention-4 here, or ``None`` if it can.

    Four independent things have to hold, and each fails in its own place: the kernels
    (``flash_attn.cute``, from the ``flash-attn-4`` package) have to be installed, this
    torch has to carry the Inductor lowering that emits CuTeDSL for them, and the GPU has
    to be one the kernels exist for, and that lowering must support nontrivial masks
    in backward. Torch's own ``ensure_flash_available`` covers the first, its
    importability the second, :func:`flash_backend_block_size` the third, and
    :func:`_flash_sparse_backward_unavailable_reason` the fourth.

    Torch never selects this backend on its own -- ``BACKEND="FLASH"`` is opt-in and
    *raises* when it cannot be honoured -- so choosing it automatically means answering
    this question before the call, not recovering after it.

    This does not attempt to predict the checks Inductor makes on the traced graph itself
    (dtypes, head widths, scalars captured by the ``mask_mod``). The multiview mask and
    bf16 q/k/v satisfy them; if a future caller does not, the lowering raises with torch's
    own explanation of what to do, and ``multiview_attention_backend="flex_triton"`` pins the run
    back to Triton in the meantime.
    """
    try:
        flash_backend_block_size(device)
    except ValueError as e:
        return str(e)
    try:
        from torch._inductor.kernel.flex.flex_flash_attention import ensure_flash_available
    except ImportError as e:
        return (
            f"this torch build carries no FlexAttention FlashAttention-4 lowering to reach the kernels with ({e}); "
            "it needs one new enough to have the Inductor CuTeDSL codegen"
        )
    # lru_cached in torch, and its own docstring asks for ensure_flash_available.cache_clear()
    # if the package is installed into a running interpreter.
    if not ensure_flash_available():
        return (
            'the flash_attn.cute kernels are not installed; `pip install --pre "flash-attn-4[cu13]"` '
            "adds them (drop the extra on CUDA 12.x), as flex_attention_bench documents"
        )
    return _flash_sparse_backward_unavailable_reason()


def resolve_flex_backend(device: torch.device, preference: str = "auto") -> FlexBackend:
    """The mask geometry alone, for callers that build a mask and never a decomposition.

    ``"auto"`` here means "FA4 where the host has it", which is the *flex* half of
    :func:`resolve_multiview_backend`'s ``"auto"`` and not that function's full preference order.
    ``"maskless"`` is not a geometry and is rejected: ask ``resolve_multiview_backend`` for the
    pair instead.

    Raises:
        ValueError: for a preference that is not a flex backend, or for ``"flex_flash"`` when
            FA4 is unavailable -- with the reason from :func:`flash_backend_unavailable_reason`.
    """
    if preference not in FLEX_GEOMETRY_PREFERENCES:
        raise ValueError(
            f"Unknown flex backend {preference!r}; expected one of {FLEX_GEOMETRY_PREFERENCES}. "
            "'maskless' is an attention pattern rather than a mask geometry -- use resolve_multiview_backend."
        )
    if preference == "flex_triton":
        return _get_triton_flex_backend()
    if preference == "flex_cudnn":
        reason = flex_cudnn_unavailable_reason(device)
        if reason is not None:
            raise ValueError(f"backend='flex_cudnn' is unavailable: {reason}")
        return FlexBackend(name="flex_cudnn", block_size=(1, 1), kernel_options=None)
    reason = flash_backend_unavailable_reason(device)
    if reason is None:
        return _get_flash_flex_backend(device)
    if preference == "flex_flash":
        raise ValueError(
            f"backend='flex_flash' requires FlexAttention's FlashAttention-4 backend, but {reason}. "
            "Use 'auto' to fall back to Triton where it is unavailable."
        )
    return _get_triton_flex_backend()


def flex_attention(
    full_q: torch.Tensor,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    block_mask: BlockMask,
    backend: FlexBackend,
) -> torch.Tensor:
    """The generator's attention over its own sample, via a single FlexAttention call.

    Drop-in replacement for the dense full branch of ``two_way_attention``: GEN tokens
    query the fused ``[UND | GEN]`` key stream under the multiview mask, so the
    gen->und and gen->gen quadrants come out of one kernel with one softmax. The
    key length may therefore exceed the query length; passing a square GEN-only mask
    and GEN-only k/v gives plain self-attention instead.

    Both stream lengths must be multiples of ``block_mask``'s own block size, arranged at
    packing time (``full_seq_alignment`` and ``causal_seq_alignment`` in
    ``build_packed_sequence``), so this function never has to re-pad q/k/v and the
    metadata in every layer.

    Args:
        full_q: GEN queries, ``[1, N_full, heads, head_dim]`` (may include
            trailing pack padding beyond the last real token).
        full_k: fused keys, ``[1, N_und + N_full, kv_heads, head_dim]``, the padded UND
            stream followed by the padded GEN stream -- the order the mask was built for.
        full_v: fused values, ``[1, N_und + N_full, kv_heads, head_dim]``.
        block_mask: the GEN-tower mask, precomputed outside the decoder layers via
            :func:`build_block_mask` (or :func:`build_multiview_block_mask`); it must
            have been built for the same two lengths.
        backend: the :class:`FlexBackend` from the :func:`resolve_flex_backend` call that
            decided ``block_mask``'s block size; its ``kernel_options`` select the kernels.
            The whole object rather than those options alone, because the two only mean
            anything together -- FlashAttention-4's options are correct for a mask built at
            that backend's block size and silently wrong for any other -- so passing it lets
            the check below compare the two. Dynamo guards on the ``kernel_options`` dict, so
            each distinct value compiles its own kernel.

    Returns:
        The attention output, ``[1, N_full, heads, head_dim]`` -- the heads-last layout
        ``from_mode_splits`` expects, with the sequence length matching ``full_q`` (pack
        padding preserved).

    Raises:
        ValueError: if either length is not a multiple of the corresponding block size of
            the mask, if k and v disagree on length, if ``block_mask`` was built for
            different lengths, or if it was built at a block size other than ``backend``'s.
    """
    if backend.name == "flex_cudnn":
        raise ValueError("flex_cudnn requires a FlexCudnnPlan, not a PyTorch BlockMask")
    q_seq_len = full_q.shape[1]
    kv_seq_len = full_k.shape[1]
    num_q_heads = full_q.shape[2]
    num_kv_heads = full_k.shape[2]

    if full_v.shape[1] != kv_seq_len:
        raise ValueError(f"Keys cover {kv_seq_len} tokens but values cover {full_v.shape[1]}.")
    if kv_seq_len < q_seq_len:
        raise ValueError(
            f"The fused key stream holds {kv_seq_len} tokens, fewer than the {q_seq_len} GEN tokens it "
            "has to contain alongside the UND prefix."
        )
    # BlockMask.shape is (*batch_dims, Q_LEN, KV_LEN), holding the lengths the mask was
    # built for. A mask carried over from a differently-shaped pack would mask the wrong
    # tokens rather than fail, so the lengths are compared before the kernel sees either.
    mask_q_len, mask_kv_len = block_mask.shape[-2:]
    if (mask_q_len, mask_kv_len) != (q_seq_len, kv_seq_len):
        raise ValueError(
            f"block_mask covers Q_LEN={mask_q_len}, KV_LEN={mask_kv_len}, but the GEN sequence is "
            f"{q_seq_len} tokens against {kv_seq_len} keys; the mask must be built from the same pack "
            "that produced q/k/v."
        )
    # The mask was built at the block size the kernel steps in -- 256 query rows on Blackwell
    # FA4 against 128 on Triton -- so it carries the geometry the streams are measured against.
    mask_q_block, mask_kv_block = block_mask.BLOCK_SIZE
    # Checked eagerly only. Under the decoder-layer compile (dynamic=True) the backend's block size is a symbol of
    # its own; comparing it with the mask's lets the solver rewrite the mask's block size in terms of the backend's,
    # which no tensor in the graph carries, and Inductor then returns that unbound symbol for the backward pass
    # (``NameError: name 's..' is not defined``). Compiled callers build the mask and take the backend together,
    # outside the layers (``build_block_mask``/``build_replay_flex_plan``), so the pair agrees there by construction.
    if not torch.compiler.is_compiling() and (mask_q_block, mask_kv_block) != backend.block_size:
        # The kernels below step backend.block_size whatever the mask says, and an over-fine
        # mask handed to FA4 attends to the wrong tokens rather than raising, so this is the
        # one mismatch in this function that nothing downstream would report.
        raise ValueError(
            f"block_mask was built at {(mask_q_block, mask_kv_block)} blocks, but the {backend.name} backend "
            f"steps {backend.block_size}; build the mask from the same FlexBackend that runs it."
        )
    # One check per stream, each against the block that tiles it, as build_block_mask makes
    # them: a partial trailing block would silently drop the rows the mask has no entry for.
    _check_block_aligned(q_seq_len, "GEN", mask_q_block)
    _check_block_aligned(kv_seq_len - q_seq_len, "UND", mask_kv_block)

    q = _to_flex_layout(full_q)  # [1,num_q_heads,N_full,head_dim]
    k = _to_flex_layout(full_k)  # [1,num_kv_heads,N_und+N_full,head_dim]
    v = _to_flex_layout(full_v)  # [1,num_kv_heads,N_und+N_full,head_dim]

    attn_out = _COMPILED_FLEX_ATTENTION(
        q,
        k,
        v,
        block_mask=block_mask,
        enable_gqa=num_q_heads != num_kv_heads,
        kernel_options=backend.kernel_options,
    )  # attn_out: [1,num_q_heads,N_full,head_dim]
    # Convert to the heads-last layout ([1,S,H,D]) that from_mode_splits expects.
    return _from_flex_layout(attn_out)  # [1,N_full,heads,head_dim]
