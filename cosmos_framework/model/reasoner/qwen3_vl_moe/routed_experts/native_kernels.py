# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any, Literal

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import guard_or_false
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice

# Set the token group alignment size for experts in MoE. This is implemented by
# padding each expert size to the next multiple of TOKEN_GROUP_ALIGN_SIZE_M.

# Valid values are: 8, 16, or 32.
# Different values are needed for different cases:

# * For bf16, 8 is enough (16 byte alignment / 2 bytes per elem = 8 elements).
# * For fp8, 16 byte alignment / 1 byte per elem = 16 elements.
# * For mxfp8, we need 32 (or block_size) because scaling block size is (1 x 32),
#   so when doing per-token-group quantization on each logically distinct subtensor,
#   we need to ensure the contracting dim is divisible by block_size.
#   In the backward pass, grad_weight = (grad_output_t @ input).t() has gemm dims
#   of (N, M) @ (M, K) so M is the contracting dim, and group offsets are along M,
#   so we need 32 element alignment.
# It is also used as the default alignment for the token-group permutation
# helper (``_permute``) defined below.
# Native retains 16-token alignment; EP uses the 8-token BF16 alignment.
TOKEN_GROUP_ALIGN_SIZE_M = 16
EP_TOKEN_GROUP_ALIGN_SIZE_M = 8
ValidTokenGroupAlignmentSize = Literal[8, 16, 32]


# Parallelized kernel that builds the expert-grouped permutation index vector.
#
# Counts are laid out as ``ep_size`` contiguous blocks of ``num_experts`` local
# experts (the layout produced by the EP all-to-all). For each local expert we
# gather the tokens contributed by every rank into a single alignment-padded
# region. With ``ep_size == 1``, this is the native single-rank permutation.
@triton.jit
def _fill_indices_kernel(
    num_tokens_per_expert_ptr: tl.tensor,  # [ep_size*E]
    start_index_values_ptr: tl.tensor,  # [ep_size*E]
    write_offsets_ptr: tl.tensor,  # [E]
    output_ptr: tl.tensor,  # [max_len]
    num_experts: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # Number of threads per block
    ep_size: tl.constexpr = 1,
) -> None:
    pid = tl.program_id(axis=0)  # [scalar]
    num_programs = tl.num_programs(axis=0)  # [scalar]

    # map programs (blocks) to the experts and loop (grid stride) if needed
    for expert_id in range(pid, num_experts, num_programs):
        # read this experts write offset
        write_offset = tl.load(write_offsets_ptr + expert_id)  # [scalar]

        for rank in range(ep_size):
            # index into the rank-major array of expert counts
            i = rank * num_experts + expert_id  # [scalar]

            # load start index and number of tokens for this expert-rank pair
            start_index = tl.load(start_index_values_ptr + i)  # [scalar]
            length = tl.load(num_tokens_per_expert_ptr + i)  # [scalar]

            # each thread in block processes tokens in parallel
            offsets = tl.arange(0, BLOCK_SIZE)  # [BLOCK_SIZE]

            # tokens are processed in chunks of BLOCK_SIZE
            for chunk_start in range(0, length, BLOCK_SIZE):
                chunk_offsets = chunk_start + offsets  # [BLOCK_SIZE]

                # mask valid indices
                mask = chunk_offsets < length  # [BLOCK_SIZE]

                values = start_index + chunk_offsets  # [BLOCK_SIZE]

                # destination
                dest_indices = write_offset + chunk_offsets  # [BLOCK_SIZE]

                # store
                tl.store(output_ptr + dest_indices, values, mask=mask)

            # update write offset for next rank
            write_offset += length  # [scalar]


def _fill_indices_wrapper(
    num_tokens_per_expert: torch.Tensor,  # [ep_size*E]
    start_index_values: torch.Tensor,  # [ep_size*E]
    write_offsets: torch.Tensor,  # [E]
    num_experts: int,
    max_len: int,
    block_size: int = 128,
    max_blocks: int = 1024,  # cap on total number of blocks to launch
    *,
    ep_size: int = 1,
) -> torch.Tensor:  # [max_len]
    # preallocate output
    permuted_indices = torch.full((max_len,), -1, dtype=torch.int32, device=num_tokens_per_expert.device)  # [max_len]

    # write offsets is per local expert...
    num_blocks = min(num_experts, max_blocks)
    # grid = one block per expert unless capped and then we loop...
    grid = (num_blocks,)

    # launch kernel
    _fill_indices_kernel[grid](
        num_tokens_per_expert,
        start_index_values,
        write_offsets,
        permuted_indices,
        num_experts,
        BLOCK_SIZE=block_size,
        ep_size=ep_size,
    )
    return permuted_indices


def _generate_permute_indices(
    num_tokens_per_expert: torch.Tensor,  # [ep_size*E]
    num_experts: int,
    max_len: int,
    alignment: int,
    *,
    ep_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:  # [max_len], [E]
    """
    Prepare permutation indices and the number of tokens for each local expert.

    Args:
        num_tokens_per_expert: number of tokens for each expert from all ranks,
            laid out as ``ep_size`` contiguous blocks of ``num_experts`` counts.
            With ``ep_size == 1`` this is simply the per-expert histogram.
        num_experts: number of local experts.
        max_len: maximum length of the output index vector.
        alignment: alignment for each returned element in `m_sizes` and padding min for zero token experts.
        ep_size: number of source ranks (1 when EP is disabled).

    Returns:
        permuted_indices: Tensor of indices that map original token order to the expert-grouped order.
        m_sizes: aligned number of tokens for each expert (padded to alignment boundary).

    Explanatory details:
        `num_tokens_per_expert` is of shape (ep_size * num_experts,), for example:
        From: |       rank 0      |       rank 1      |
        To:   | E0 | E1 | E2 | E3 | E0 | E1 | E2 | E3 |
              |  4 |  2 |  1 |  3 |  1 |  2 |  3 |  4 |
    """
    # prefix sum to get start index of each (expert, rank) pair (parallel scan kernel in future?)
    start_index_values = torch.cumsum(num_tokens_per_expert, dim=0) - num_tokens_per_expert  # [ep_size*E]

    # total tokens for each local expert (sum over ranks)
    total_tokens_per_expert = num_tokens_per_expert  # [ep_size*E]
    if ep_size > 1:
        total_tokens_per_expert = num_tokens_per_expert.view(ep_size, num_experts).sum(0)  # [E]

    # pad out empty experts to alignment requirement
    m_sizes = torch.clamp_min(total_tokens_per_expert, alignment)  # [E]

    # align the chunk sizes (cdiv)
    m_sizes = (m_sizes.to(torch.int32) + alignment - 1) // alignment * alignment  # [E]

    # additional prefix sum to get write offset of each expert in permuted_indices
    # write offsets is per local expert, not global
    write_offsets = torch.cumsum(m_sizes, dim=0) - m_sizes  # [E]

    # Build the permutation with the shared Triton index kernel.
    permuted_indices = _fill_indices_wrapper(
        num_tokens_per_expert=num_tokens_per_expert,
        start_index_values=start_index_values,
        write_offsets=write_offsets,
        num_experts=num_experts,
        max_len=max_len,
        ep_size=ep_size,
    )  # [max_len]

    return permuted_indices, m_sizes


def _padded_token_count(num_tokens: int, num_experts: int, alignment: int) -> int:
    """Reserve per-expert padding and round the total up to the next alignment multiple."""
    padded_token_count = num_tokens + num_experts * alignment
    return ((padded_token_count + alignment - 1) // alignment) * alignment


def _permute(
    x: torch.Tensor,  # [T,D]
    num_tokens_per_expert: torch.Tensor,  # [ep_size*E]
    num_experts: int,
    alignment: int = TOKEN_GROUP_ALIGN_SIZE_M,
    *,
    ep_size: int = 1,
) -> tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor]:  # shape, [P,D], [P], [E]
    """
    Permute the experts input to the correct format for grouped_mm.

    Args:
        x (torch.Tensor): The experts input to permute.
        num_tokens_per_expert (torch.Tensor): The number of tokens per expert from each source rank.
        num_experts (int): The number of local experts.
        alignment (int): The alignment for each returned element in `m_sizes` and padding min for zero token experts.
        ep_size (int): The expert parallel size (number of source ranks).

    Returns:
        tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor]: The input shape including the sentinel,
            the permuted experts input, the permuted indices, and the padded number of tokens per expert.
    """
    padded_max_len = _padded_token_count(x.shape[0], num_experts, alignment)
    with torch.no_grad():
        permuted_indices, padded_num_tokens_per_expert = _generate_permute_indices(
            num_tokens_per_expert, num_experts, padded_max_len, alignment, ep_size=ep_size
        )  # [P], [E]

    x = torch.vstack((x, x.new_zeros(x.shape[-1])))  # [T+1,D]
    input_shape = x.shape
    x = x[permuted_indices, :]  # [P,D]

    return input_shape, x, permuted_indices, padded_num_tokens_per_expert


def _unpermute(
    out: torch.Tensor,  # [P,D]
    input_shape: torch.Size,
    permuted_indices: torch.Tensor,  # [P]
) -> torch.Tensor:  # [T,D]
    out_unpermuted = out.new_empty(input_shape)  # [T+1,D]
    out_unpermuted[permuted_indices, :] = out  # [P,D]
    return out_unpermuted[:-1]  # [T,D]


# ---------------------------------------------------------------------------------------------------------------------
# Deterministic dispatch and combine for ``native.grouped_mm`` (fp32 weighting): a row gather and a fixed-order sum of
# each token's K rows replace the atomic ``scatter_add_``, so the result is bitwise reproducible.
# ---------------------------------------------------------------------------------------------------------------------


@triton.jit
def _gather_rows_kernel(
    src_ptr,  # [R,D]
    index_ptr,  # [P] int32 source row; out of [0, R) writes a zero row
    out_ptr,  # [P,D]
    num_rows,
    num_src_rows,
    D: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)  # [BP]
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)  # [BD]
    row_mask = rows < num_rows  # [BP]
    source = tl.load(index_ptr + rows, mask=row_mask, other=-1)  # [BP]
    valid = (source >= 0) & (source < num_src_rows)  # [BP]
    col_mask = cols[None, :] < D  # [1,BD]
    values = tl.load(
        src_ptr + source.to(tl.int64)[:, None] * D + cols[None, :], mask=valid[:, None] & col_mask, other=0
    )
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * D + cols[None, :], values, mask=row_mask[:, None] & col_mask)


@triton_op("cosmos3_moe::gather_rows", mutates_args=())
def gather_rows(
    src: torch.Tensor,  # [R,D]
    index: torch.Tensor,  # [P] int32; entries outside [0, R) select a zero row
) -> torch.Tensor:  # [P,D]
    num_src_rows, dim = src.shape
    src = src.contiguous()  # [R,D]
    out = torch.empty((index.shape[0], dim), dtype=src.dtype, device=src.device)  # [P,D]
    if index.shape[0] == 0:
        return out
    block_p, block_d = 8, min(1024, triton.next_power_of_2(dim))
    grid = (triton.cdiv(index.shape[0], block_p), triton.cdiv(dim, block_d))
    wrap_triton(_gather_rows_kernel)[grid](
        src, index, out, index.shape[0], num_src_rows, D=dim, BLOCK_P=block_p, BLOCK_D=block_d, num_warps=4
    )
    return out


@triton.jit
def _gather_sum_kernel(
    src_ptr,  # [P,D]
    position_ptr,  # [T,K] int32 row of each slot, -1 for none
    out_ptr,  # [T,D] fp32
    num_tokens,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)  # [BT]
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)  # [BD]
    token_mask = tokens < num_tokens  # [BT]
    col_mask = cols[None, :] < D  # [1,BD]
    total = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
    for k in tl.static_range(K):  # a fixed order: the sum is bitwise reproducible
        row = tl.load(position_ptr + tokens.to(tl.int64) * K + k, mask=token_mask, other=-1)  # [BT]
        values = tl.load(
            src_ptr + row.to(tl.int64)[:, None] * D + cols[None, :], mask=(row >= 0)[:, None] & col_mask, other=0.0
        )
        total += values.to(tl.float32)
    tl.store(out_ptr + tokens.to(tl.int64)[:, None] * D + cols[None, :], total, mask=token_mask[:, None] & col_mask)


@triton_op("cosmos3_moe::gather_sum", mutates_args=())
def gather_sum(
    src: torch.Tensor,  # [P,D]
    position: torch.Tensor,  # [T,K] int32 rows of src to add for each output row; -1 adds nothing
) -> torch.Tensor:  # [T,D] fp32: the K rows summed in fp32 in slot order
    """Fixed-order fp32 row sums, left unrounded: a following cast fuses into its consumer, as for an fp32 scatter."""
    num_tokens, top_k = position.shape
    dim = src.shape[1]
    src = src.contiguous()  # [P,D]
    out = torch.empty((num_tokens, dim), dtype=torch.float32, device=src.device)  # [T,D]
    if num_tokens == 0:
        return out
    block_t, block_d = 4, min(1024, triton.next_power_of_2(dim))
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(dim, block_d))
    wrap_triton(_gather_sum_kernel)[grid](
        src, position, out, num_tokens, K=top_k, D=dim, BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4
    )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Backward of ``native._WeightedSwiGLU``: both gradients from one read of its inputs.
# ---------------------------------------------------------------------------------------------------------------------


@triton.jit
def _weighted_swiglu_backward_kernel(
    gate_up_ptr,  # [M,2I] gate | up
    weights_ptr,  # [M] fp32
    grad_ptr,  # [M,I]
    gate_up_grad_ptr,  # [M,2I]
    weights_grad_ptr,  # [M] fp32
    num_rows,
    I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)  # [BM]
    row_mask = rows < num_rows  # [BM]
    weights = tl.load(weights_ptr + rows, mask=row_mask, other=0.0)  # [BM]
    row_sum = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    for start in tl.static_range(0, I, BLOCK_I):
        cols = start + tl.arange(0, BLOCK_I)  # [BI]
        mask = row_mask[:, None] & (cols[None, :] < I)  # [BM,BI]
        gate_up = gate_up_ptr + rows.to(tl.int64)[:, None] * (2 * I) + cols[None, :]
        gate = tl.load(gate_up, mask=mask, other=0.0).to(tl.float32)  # [BM,BI]
        up = tl.load(gate_up + I, mask=mask, other=0.0).to(tl.float32)  # [BM,BI]
        grad = tl.load(grad_ptr + rows.to(tl.int64)[:, None] * I + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        # The operation order of the eager formula as Inductor compiles it, so gate_up_grad is unchanged bitwise.
        weighted_grad = grad * weights[:, None]
        sigmoid = tl.sigmoid(gate)
        gate_grad = ((weighted_grad * sigmoid) * ((gate * (1.0 - sigmoid)) + 1.0)) * up
        silu = gate / (libdevice.exp(-gate) + 1.0)
        up_grad = weighted_grad * silu
        out = gate_up_grad_ptr + rows.to(tl.int64)[:, None] * (2 * I) + cols[None, :]
        tl.store(out, gate_grad.to(gate_up_grad_ptr.dtype.element_ty), mask=mask)
        tl.store(out + I, up_grad.to(gate_up_grad_ptr.dtype.element_ty), mask=mask)
        row_sum += tl.where(mask, (silu * up) * grad, 0.0)
    tl.store(weights_grad_ptr + rows, tl.sum(row_sum, axis=1), mask=row_mask)


@triton_op("cosmos3_moe::weighted_swiglu_backward", mutates_args=())
def weighted_swiglu_backward(
    gate_up: torch.Tensor,  # [M,2I]
    weights: torch.Tensor,  # [M] fp32
    grad: torch.Tensor,  # [M,I]
) -> tuple[torch.Tensor, torch.Tensor]:  # [M,2I] in gate_up's dtype, [M] fp32
    """Gradients of ``silu(gate) * up * weights`` (fp32, rounded once) for its input and its weights."""
    num_rows, width = gate_up.shape
    intermediate = width // 2
    gate_up, weights, grad = gate_up.contiguous(), weights.contiguous(), grad.contiguous()
    gate_up_grad = torch.empty_like(gate_up)  # [M,2I]
    weights_grad = torch.empty((num_rows,), dtype=torch.float32, device=gate_up.device)  # [M]
    # An unbacked row count (expert parallelism marks its received rows so, and never runs on zero rows) cannot be
    # guarded on; guard_or_false then keeps the launch, while a concrete zero still skips the empty grid.
    if guard_or_false(num_rows == 0):
        return gate_up_grad, weights_grad
    block_m, block_i = 4, min(256, triton.next_power_of_2(intermediate))
    wrap_triton(_weighted_swiglu_backward_kernel)[(triton.cdiv(num_rows, block_m),)](
        gate_up,
        weights,
        grad,
        gate_up_grad,
        weights_grad,
        num_rows,
        I=intermediate,
        BLOCK_M=block_m,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return gate_up_grad, weights_grad


class _WeightedSwiGLU(torch.autograd.Function):
    """``silu(gate) * up * weight`` in fp32, rounded once, with Megatron's ``weighted_swiglu_back``.

    CUDA only, with fp32 routing weights; the gradients of the activation input and of the weights
    follow ``megatron.core.fusions.fused_bias_swiglu.weighted_swiglu_back``.
    """

    @staticmethod
    def forward(ctx: Any, gate_up: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:  # [M,2I], [M] -> [M,I]
        if not gate_up.is_cuda or weights.dtype != torch.float32:
            raise ValueError("The weighted SwiGLU runs on CUDA with fp32 routing weights")
        ctx.save_for_backward(gate_up, weights)
        gate, up = gate_up.to(torch.float32).chunk(2, dim=-1)  # [M,I] each
        return (F.silu(gate) * up * weights.unsqueeze(-1)).to(gate_up.dtype)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # [M,I]
        gate_up, weights = ctx.saved_tensors
        # One Triton pass computes both gradients from a single read of gate_up and grad (compiled as
        # tensor operations they took two passes): gate_up_grad rounded once from fp32, weights_grad fp32.
        return weighted_swiglu_backward(gate_up, weights, grad)  # [M,2I], [M]


class _DispatchRows(torch.autograd.Function):
    """Token rows in padded expert-grouped order; backward sums each token's K row gradients in fp32, rounded once.

    ``token_rows`` [P] names each padded row's token (out of range on padding rows, which are zero);
    ``positions`` [T,K] is its inverse, each routing slot's padded row (-1 for a padding token's slots).
    """

    @staticmethod
    def forward(
        ctx: Any, hidden_states: torch.Tensor, token_rows: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:  # [T,D], [P], [T,K] -> [P,D]
        ctx.save_for_backward(positions)
        ctx.input_dtype = hidden_states.dtype
        return gather_rows(hidden_states, token_rows)  # [P,D]

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # [P,D]
        (positions,) = ctx.saved_tensors
        return gather_sum(grad, positions).to(ctx.input_dtype), None, None  # [T,D]


class _CombineRows(torch.autograd.Function):
    """Each token's K expert output rows summed in fp32 in slot order (an fp32 result); backward gathers rows.

    The caller casts the sum to the activation dtype, so that, as with the fp32 ``scatter_add_`` it
    replaces, Inductor can fuse the cast into the consumer.
    """

    @staticmethod
    def forward(
        ctx: Any, routed_output: torch.Tensor, positions: torch.Tensor, token_rows: torch.Tensor
    ) -> torch.Tensor:  # [P,D], [T,K], [P] -> [T,D]
        ctx.save_for_backward(token_rows)
        ctx.routed_dtype = routed_output.dtype
        return gather_sum(routed_output, positions)  # [T,D] fp32

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # [T,D]
        (token_rows,) = ctx.saved_tensors
        # Casting before the gather equals casting after it, on far fewer rows.
        return gather_rows(grad.to(ctx.routed_dtype), token_rows), None, None  # [P,D]
