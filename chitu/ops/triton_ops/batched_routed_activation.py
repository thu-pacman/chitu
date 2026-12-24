# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import triton
import triton.language as tl

from chitu.utils import ceil_div
from chitu.scale_format import ActScaleFormat, classify_act_scale


def _conservative_n_tokens_padded_upper_bound(
    token_to_expert_indices: torch.Tensor, *, num_experts: int, block_size: int
) -> int:
    """
    Host-side upper bound on `sum(n_tokens_per_expert_padded)` for the indexed ->
    expert-block-permuted layout.

    Derivation: at most `num_experts` tokens can land in their own block (one token
    each), and the remaining tokens pack `block_size` per block. This bound is
    exact in the worst case and never requires a device->host sync.
    """
    numel = token_to_expert_indices.numel()
    n_blocks = min(num_experts, numel) + max(numel - num_experts, 0) // block_size
    return n_blocks * block_size


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: 2025 SGLang Team
# SPDX-SnippetCopyrightText: 2025 vLLM Team
# SPDX-SnippetCopyrightText: 2025 Qingcheng.AI
# SDPX—SnippetName: The Triton implementation of fused MoE kernel
#
# The Triton implementation of fused MoE kernel is originally from vLLM
# (https://github.com/vllm-project/vllm/blob/ed6e9075d31e32c8548b480a47d1ffb77da1f54c/vllm/model_executor/layers/fused_moe/fused_moe.py),
# licensed under Apache 2.0, which is further based on SGLang
# (https://github.com/sgl-project/sglang/commit/ba5112ff691d791a9e38c6c71f59324a5fcb49d0),
# licensed under Apache 2.0. Qingcheng.AI added soft fp4/fp8 support to this implementation.


@triton.jit
def batched_routed_activation_indexed_to_expert_block_indexed_stage1(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            idx = tl.load(topk_ids_ptr + start_idx + i)
            # Skip sentinel markers (e.g. -1 for invalid tokens from DeepEP,
            # or num_experts for tokens routed outside the local EP window).
            # Without this guard, negative values turn the loads/stores below
            # into a read/write one int32 before `tokens_cnts`'s base, which
            # on strict-VM-fault devices (Hygon HCU / ROCm) hits an unmapped
            # page and triggers an HSA VMFault.
            if 0 <= idx and idx < num_experts:
                token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
                tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


@triton.jit
def batched_routed_activation_indexed_to_expert_block_indexed_stage2(
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
):
    pid = tl.program_id(0)

    last_cnt = 0
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + i * num_experts + pid)
        last_cnt = last_cnt + token_cnt
        tl.store(tokens_cnts_ptr + i * num_experts + pid, last_cnt)


@triton.jit
def batched_routed_activation_indexed_to_expert_block_indexed_stage3(
    total_blocks_post_pad_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
):
    last_n_blocks_cumsum = 0
    off_cnt = num_experts * num_experts
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + off_cnt + i - 1)
        last_n_blocks_cumsum += tl.cdiv(token_cnt, block_size)
        tl.store(cumsum_ptr + i, last_n_blocks_cumsum * block_size)
    tl.store(total_blocks_post_pad_ptr, last_n_blocks_cumsum)


@triton.jit
def batched_routed_activation_indexed_to_expert_block_indexed_stage4(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        # Same guard as stage1: skip sentinel markers. Without it,
        # `tl.load(cumsum_ptr + expert_id)` with `expert_id == -1` reads one
        # int32 before the base of `cumsum_buffer`, which the ROCm caching
        # allocator frequently places on a 4KB page boundary -- the previous
        # page is unmapped, so the HCU raises an HSA VMFault at the address
        # ending in `...000`.
        if 0 <= expert_id and expert_id < num_experts:
            token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
            rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
            tl.store(sorted_token_ids_ptr + rank_post_pad, i)
            tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)


def batched_routed_activation_indexed_to_expert_block_indexed_triton_detail(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_block_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
) -> None:
    numel = topk_ids.numel()
    grid = (num_experts,)
    tokens_cnts = torch.zeros(
        (num_experts + 1, num_experts), dtype=torch.int32, device=topk_ids.device
    )
    tokens_per_thread = ceil_div(numel, num_experts)

    batched_routed_activation_indexed_to_expert_block_indexed_stage1[grid](
        topk_ids,
        tokens_cnts,
        num_experts,
        numel,
        tokens_per_thread,
    )
    batched_routed_activation_indexed_to_expert_block_indexed_stage2[grid](
        tokens_cnts,
        num_experts,
    )
    batched_routed_activation_indexed_to_expert_block_indexed_stage3[(1,)](
        num_block_post_pad,
        tokens_cnts,
        cumsum_buffer,
        num_experts,
        block_size,
    )
    batched_routed_activation_indexed_to_expert_block_indexed_stage4[grid](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        tokens_cnts,
        cumsum_buffer,
        num_experts,
        block_size,
        numel,
        tokens_per_thread,
    )


def batched_routed_activation_indexed_to_expert_block_indexed_triton(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The case of max_num_m_blocks: Suppose the first `num_experts` tokens each
    # routed to a different expert, each occupying one block. For the reset
    # `topk_ids.numel() - num_experts` tokens, every `block_size` tokens contributes
    # to one block
    max_num_m_blocks = (
        min(num_experts, topk_ids.numel())
        + max(topk_ids.numel() - num_experts, 0) // block_size
    )
    sorted_ids = torch.empty(
        (max_num_m_blocks * block_size,), dtype=torch.int32, device=topk_ids.device
    )
    sorted_ids.fill_(topk_ids.numel())
    # Expert ids must be zeroed out to prevent index out of bounds error while
    # mapping global expert ids to local expert ids in expert parallelism.
    expert_ids = torch.zeros(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_block_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)
    cumsum_buffer = torch.zeros(
        (num_experts + 1,), dtype=torch.int32, device=topk_ids.device
    )
    batched_routed_activation_indexed_to_expert_block_indexed_triton_detail(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_block_post_pad,
        cumsum_buffer,
    )
    return sorted_ids.view(max_num_m_blocks, block_size), expert_ids, num_block_post_pad


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: 2025 ModelTC
# SDPX—SnippetName: lightllm deepep_scatter_gather
#
# Parts of this file are adapted from lightllm (https://github.com/ModelTC/lightllm/blob/main/lightllm/common/fused_moe/deepep_scatter_gather.py)
# Modified and adjusted to fit the requirements of this project
@triton.jit
def _fwd_kernel_ep_scatter_1(
    num_recv_tokens_per_expert,
    expert_start_loc,
    m_indices,
    num_experts: tl.constexpr,
    n_indices,  # varying according to gate decision
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
):
    cur_expert = tl.program_id(0)

    expert_offset = tl.arange(0, BLOCK_EXPERT_NUM)

    if cur_expert == 0:
        # Only the first threadblock computes `expert_start_loc`
        tokens_per_expert = tl.load(
            num_recv_tokens_per_expert + expert_offset,
            mask=expert_offset < num_experts,
            other=0,
        )
        cumsum = tl.cumsum(tokens_per_expert) - tokens_per_expert
        tl.store(
            expert_start_loc + expert_offset, cumsum, mask=expert_offset < num_experts
        )

    tokens_per_expert_before_cur = tl.load(
        num_recv_tokens_per_expert + expert_offset,
        mask=expert_offset < cur_expert,
        other=0,
    )
    cur_expert_start = tl.sum(tokens_per_expert_before_cur)
    if cur_expert < num_experts:
        cur_expert_token_num = tl.load(num_recv_tokens_per_expert + cur_expert)
        expert_id_to_write = cur_expert
    else:
        cur_expert_token_num = n_indices - cur_expert_start
        expert_id_to_write = -1

    m_indices_start_ptr = m_indices + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E)

    for start_m in tl.range(0, cur_expert_token_num, BLOCK_E, num_stages=4):
        tl.store(m_indices_start_ptr + start_m + off_expert, expert_id_to_write)


@triton.jit
def _fwd_kernel_ep_scatter_2(
    total_token_num,
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_stride1,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    recv_topk,
    recv_topk_stride0,
    recv_topk_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_tensor_scale_stride1,
    output_index,
    output_index_stride0,
    output_index_stride1,
    topk_num: tl.constexpr,
    num_experts: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_SIZE_PAD: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr,
    SCALE_HIDDEN_SIZE_PAD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    USE_I64_OFFSET: tl.constexpr,
):
    start_token_id = tl.program_id(0)
    grid_num = tl.num_programs(0)

    offset_in = tl.arange(0, HIDDEN_SIZE_PAD)
    mask = offset_in < HIDDEN_SIZE

    if HAS_SCALE:
        offset_in_s = tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
        mask_s = offset_in_s < SCALE_HIDDEN_SIZE

    for token_id in range(start_token_id, total_token_num, grid_num):
        to_copy = tl.load(recv_x + token_id * recv_x_stride0 + offset_in, mask=mask)
        if HAS_SCALE:
            to_copy_s = tl.load(
                recv_x_scale
                + token_id * recv_x_scale_stride0
                + offset_in_s * recv_x_scale_stride1,
                mask=mask_s,
            )

        for topk_index in tl.range(0, topk_num, 1, num_stages=4):
            expert_id = tl.load(recv_topk + token_id * recv_topk_stride0 + topk_index)
            if expert_id >= 0 and expert_id < num_experts:
                dest_token_index = tl.atomic_add(expert_start_loc + expert_id, 1)
                tl.store(
                    output_index + token_id * output_index_stride0 + topk_index,
                    dest_token_index,
                )
                if USE_I64_OFFSET:
                    dest_token_offset = dest_token_index.to(tl.int64)
                else:
                    dest_token_offset = dest_token_index
                output_tensor_ptr = (
                    output_tensor + dest_token_offset * output_tensor_stride0
                )
                tl.store(output_tensor_ptr + offset_in, to_copy, mask=mask)
                if HAS_SCALE:
                    output_tensor_scale_ptr = (
                        output_tensor_scale
                        + dest_token_offset * output_tensor_scale_stride0
                    )
                    tl.store(
                        output_tensor_scale_ptr
                        + offset_in_s * output_tensor_scale_stride1,
                        to_copy_s,
                        mask=mask_s,
                    )
            else:
                tl.store(
                    output_index + token_id * output_index_stride0 + topk_index, -1
                )


@torch.no_grad()
def ep_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: Optional[torch.Tensor],
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: Optional[torch.Tensor],
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
):
    BLOCK_E = 128  # token num of per expert is aligned to 128
    num_warps = 8
    num_experts = num_recv_tokens_per_expert.shape[0]
    hidden_size = recv_x.shape[1]
    assert m_indices.shape[0] % BLOCK_E == 0

    if recv_x_scale is not None:
        assert output_tensor_scale is not None
        assert recv_x_scale.dim() == 2
        has_scale = True
        scale_hidden_size = recv_x_scale.shape[1]
    else:
        has_scale = False
        scale_hidden_size = 1

    # One threadblock for each expert to fill their own parts of `m_indices`.
    # An additional threadblock to fill -1 to invalid blocks.
    grid = num_experts + 1
    _fwd_kernel_ep_scatter_1[(grid,)](
        num_recv_tokens_per_expert,
        expert_start_loc,
        m_indices,
        num_experts=num_experts,
        num_warps=num_warps,
        n_indices=m_indices.shape[0],
        BLOCK_E=BLOCK_E,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
    )

    grid = min(recv_topk.shape[0], 1024 * 8)
    use_i64 = output_tensor.shape[0] * output_tensor.stride(0) > 2**31 - 1
    _fwd_kernel_ep_scatter_2[(grid,)](
        recv_topk.shape[0],
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        recv_x_scale.stride(0) if recv_x_scale is not None else 0,
        recv_x_scale.stride(1) if recv_x_scale is not None else 0,
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale,
        output_tensor_scale.stride(0) if output_tensor_scale is not None else 0,
        output_tensor_scale.stride(1) if output_tensor_scale is not None else 0,
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        topk_num=recv_topk.shape[1],
        num_experts=num_experts,
        num_warps=num_warps,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size),
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        SCALE_HIDDEN_SIZE_PAD=triton.next_power_of_2(scale_hidden_size),
        HAS_SCALE=has_scale,
        USE_I64_OFFSET=use_i64,
    )


# SPDX-SnippetEnd


def batched_routed_activation_indexed_to_expert_block_permuted_with_scale_triton(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    token_to_expert_indices: torch.Tensor,
    *,
    block_size: int,
    num_experts: int,
    n_tokens_per_expert_padded: torch.Tensor,
    n_tokens_padded: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Callers that already know the exact padded row count host-side (DeepEP
    # dispatcher) pass it in so `ep_scatter` allocates the exact buffer. Otherwise
    # fall back to a purely host-side conservative upper bound, to avoid paying a
    # device->host sync just to tighten the allocation.
    if n_tokens_padded is None:
        n_tokens_padded = _conservative_n_tokens_padded_upper_bound(
            token_to_expert_indices, num_experts=num_experts, block_size=block_size
        )
    assert n_tokens_padded % block_size == 0
    n_blocks = n_tokens_padded // block_size

    if n_blocks == 0:
        return (
            torch.empty(
                n_blocks,
                block_size,
                *activation.shape[1:],
                device=activation.device,
                dtype=activation.dtype,
            ),
            torch.empty(
                n_blocks,
                block_size,
                *activation_scale.shape[1:],
                device=activation_scale.device,
                dtype=activation_scale.dtype,
            ),
            torch.empty(n_tokens_padded, device=activation.device, dtype=torch.int32),
            torch.empty(
                n_blocks, block_size, device=activation.device, dtype=torch.int32
            ),
        )

    expert_start_loc = torch.empty_like(n_tokens_per_expert_padded)
    blocked_activation = torch.empty(
        n_tokens_padded,
        *activation.shape[1:],
        dtype=activation.dtype,
        device=activation.device,
    )
    if classify_act_scale(activation_scale) is ActScaleFormat.PACKED_UE8M0:
        # DeepGEMM's packed UE8M0 layout (see `ActScaleFormat.PACKED_UE8M0`):
        # `[rows, ceil(k / 512)]` int32, MN-major with TMA-aligned rows. The
        # scatter writes the real token rows; the padding rows stay
        # uninitialized, which is harmless - no consumer of packed scales
        # validates them, and their GEMM results are discarded. The source may
        # be either sub-layout (MN-major from the quant kernels, row-major
        # from DeepEP normal dispatch): the scatter copies by strides.
        packed_sf_k = activation_scale.shape[-1]
        aligned_mn = ceil_div(n_tokens_padded, 4) * 4
        blocked_activation_scale = torch.empty(
            packed_sf_k * aligned_mn,
            dtype=torch.int32,
            device=activation_scale.device,
        ).as_strided((n_tokens_padded, packed_sf_k), (1, aligned_mn))
    else:
        blocked_activation_scale = torch.empty(
            n_tokens_padded,
            *activation_scale.shape[1:],
            dtype=activation_scale.dtype,
            device=activation_scale.device,
        )
    block_to_expert_indices = torch.empty(
        n_tokens_padded, device=activation.device, dtype=torch.int32
    )
    token_comma_topk_to_block_x_item_indices = token_to_expert_indices.clone()
    ep_scatter(
        activation,
        activation_scale,
        token_to_expert_indices,
        n_tokens_per_expert_padded,
        expert_start_loc,
        blocked_activation,
        blocked_activation_scale,
        block_to_expert_indices,
        token_comma_topk_to_block_x_item_indices,
    )
    return (
        blocked_activation.view(n_blocks, block_size, *activation.shape[1:]),
        blocked_activation_scale.view(
            n_blocks, block_size, *activation_scale.shape[1:]
        ),
        token_comma_topk_to_block_x_item_indices,
        block_to_expert_indices.view(n_blocks, block_size),
    )


def batched_routed_activation_indexed_to_expert_block_permuted_triton(
    activation: torch.Tensor,
    token_to_expert_indices: torch.Tensor,
    *,
    block_size: int,
    num_experts: int,
    n_tokens_per_expert_padded: torch.Tensor,
    n_tokens_padded: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # See the scaled variant above for the `n_tokens_padded` contract.
    if n_tokens_padded is None:
        n_tokens_padded = _conservative_n_tokens_padded_upper_bound(
            token_to_expert_indices, num_experts=num_experts, block_size=block_size
        )
    assert n_tokens_padded % block_size == 0
    n_blocks = n_tokens_padded // block_size

    if n_blocks == 0:
        return (
            torch.empty(
                n_blocks,
                block_size,
                *activation.shape[1:],
                device=activation.device,
                dtype=activation.dtype,
            ),
            torch.empty(n_tokens_padded, device=activation.device, dtype=torch.int32),
            torch.empty(
                n_blocks, block_size, device=activation.device, dtype=torch.int32
            ),
        )

    expert_start_loc = torch.empty_like(n_tokens_per_expert_padded)
    blocked_activation = torch.empty(
        n_tokens_padded,
        *activation.shape[1:],
        dtype=activation.dtype,
        device=activation.device,
    )
    block_to_expert_indices = torch.empty(
        n_tokens_padded, device=activation.device, dtype=torch.int32
    )
    token_comma_topk_to_block_x_item_indices = torch.empty_like(token_to_expert_indices)
    ep_scatter(
        activation,
        None,  # no activation_scale
        token_to_expert_indices,
        n_tokens_per_expert_padded,
        expert_start_loc,
        blocked_activation,
        None,  # no blocked_activation_scale
        block_to_expert_indices,
        token_comma_topk_to_block_x_item_indices,
    )
    return (
        blocked_activation.view(n_blocks, block_size, *activation.shape[1:]),
        token_comma_topk_to_block_x_item_indices,
        block_to_expert_indices.view(n_blocks, block_size),
    )


@triton.jit
def batched_routed_activation_indexed_to_per_expert_dense_triton_kernel(
    activation_ptr,
    activation_scale_ptr,
    token_to_expert_indices_ptr,
    activation_per_expert_ptr,
    activation_scale_per_expert_ptr,
    n_tokens_per_expert_ptr,
    token_pos_in_expert_ptr,
    activation_stride0,
    activation_scale_stride0,
    token_to_expert_indices_stride0,
    activation_per_expert_stride0,
    activation_per_expert_stride1,
    activation_scale_per_expert_stride0,
    activation_scale_per_expert_stride1,
    token_pos_in_expert_stride0,
    bs,
    TOPK: tl.constexpr,
    TOPK_PADDED: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    HIDDEN_DIM: tl.constexpr,
    HIDDEN_DIM_PADDED: tl.constexpr,
    SCALE_DIM: tl.constexpr = None,
    SCALE_DIM_PADDED: tl.constexpr = None,
    BS_BLOCK: tl.constexpr = 256,
    HAS_SCALE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if pid < bs:
        # The first part contains bs * topk blocks, each processing one token in activation
        token_id = pid
        activation = tl.load(
            activation_ptr
            + token_id * activation_stride0
            + tl.arange(0, HIDDEN_DIM_PADDED),
            mask=tl.arange(0, HIDDEN_DIM_PADDED) < HIDDEN_DIM,
        )
        if HAS_SCALE:
            activation_scale = tl.load(
                activation_scale_ptr
                + token_id * activation_scale_stride0
                + tl.arange(0, SCALE_DIM_PADDED),
                mask=tl.arange(0, SCALE_DIM_PADDED) < SCALE_DIM,
            )
        for topk_id in tl.range(TOPK):
            expert_id = tl.load(
                token_to_expert_indices_ptr
                + token_id * token_to_expert_indices_stride0
                + topk_id
            )
            if expert_id >= 0 and expert_id < NUM_EXPERTS:
                # Count the number of selected expert before this one
                expert_indices_before_accum = tl.zeros(
                    (BS_BLOCK, TOPK_PADDED), dtype=tl.int32
                )
                for i in tl.range(0, token_id, BS_BLOCK):
                    expert_indices_before = tl.load(
                        token_to_expert_indices_ptr
                        + (i + tl.arange(0, BS_BLOCK))[:, None]
                        * token_to_expert_indices_stride0
                        + tl.arange(0, TOPK_PADDED)[None, :],
                        mask=(i + tl.arange(0, BS_BLOCK) < token_id)[:, None]
                        & (tl.arange(0, TOPK_PADDED) < TOPK)[None, :],
                        other=-1,
                    )
                    expert_indices_before_accum += expert_indices_before == expert_id
                offset_in_expert = tl.sum(expert_indices_before_accum)

                tl.store(
                    activation_per_expert_ptr
                    + expert_id * activation_per_expert_stride0
                    + offset_in_expert * activation_per_expert_stride1
                    + tl.arange(0, HIDDEN_DIM_PADDED),
                    activation,
                    mask=tl.arange(0, HIDDEN_DIM_PADDED) < HIDDEN_DIM,
                )
                if HAS_SCALE:
                    tl.store(
                        activation_scale_per_expert_ptr
                        + expert_id * activation_scale_per_expert_stride0
                        + offset_in_expert * activation_scale_per_expert_stride1
                        + tl.arange(0, SCALE_DIM_PADDED),
                        activation_scale,
                        mask=tl.arange(0, SCALE_DIM_PADDED) < SCALE_DIM,
                    )
                tl.store(
                    token_pos_in_expert_ptr
                    + token_id * token_pos_in_expert_stride0
                    + topk_id,
                    offset_in_expert,
                )
    else:
        # The second part contains NUM_EXPERTS blocks, each processing one element in n_tokens_per_expert
        expert_id = pid - bs

        # Count the number of selected expert
        expert_indices_accum = tl.zeros((BS_BLOCK, TOPK_PADDED), dtype=tl.int32)
        for i in tl.range(0, bs, BS_BLOCK):
            expert_indices = tl.load(
                token_to_expert_indices_ptr
                + (i + tl.arange(0, BS_BLOCK))[:, None]
                * token_to_expert_indices_stride0
                + tl.arange(0, TOPK_PADDED)[None, :],
                mask=(i + tl.arange(0, BS_BLOCK) < bs)[:, None]
                & (tl.arange(0, TOPK_PADDED) < TOPK)[None, :],
                other=-1,
            )
            expert_indices_accum += expert_indices == expert_id
        cnt = tl.sum(expert_indices_accum)

        tl.store(n_tokens_per_expert_ptr + expert_id, cnt)


def batched_routed_activation_indexed_to_per_expert_dense_triton(
    activation: torch.Tensor, token_to_expert_indices: torch.Tensor, *, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, hidden_dim = activation.shape
    _, topk = token_to_expert_indices.shape

    # NOTE: The second dimension of activation_per_expert must be no less than 64 to
    # work around a DeepGEMM bug: https://github.com/deepseek-ai/DeepGEMM/issues/268
    activation_per_expert = torch.empty(
        (num_experts, max(bs, 64), hidden_dim),
        dtype=activation.dtype,
        device=activation.device,
    )

    n_tokens_per_expert = torch.empty(
        num_experts, dtype=torch.int32, device=activation.device
    )
    token_pos_in_expert = torch.empty(
        (bs, topk), dtype=torch.int32, device=activation.device
    )

    grid = (bs + num_experts,)
    batched_routed_activation_indexed_to_per_expert_dense_triton_kernel[grid](
        activation,
        None,
        token_to_expert_indices,
        activation_per_expert,
        None,
        n_tokens_per_expert,
        token_pos_in_expert,
        activation_stride0=activation.stride(0),
        activation_scale_stride0=None,
        token_to_expert_indices_stride0=token_to_expert_indices.stride(0),
        activation_per_expert_stride0=activation_per_expert.stride(0),
        activation_per_expert_stride1=activation_per_expert.stride(1),
        activation_scale_per_expert_stride0=None,
        activation_scale_per_expert_stride1=None,
        token_pos_in_expert_stride0=token_pos_in_expert.stride(0),
        bs=bs,
        TOPK=topk,
        TOPK_PADDED=triton.next_power_of_2(topk),
        NUM_EXPERTS=num_experts,
        HIDDEN_DIM=hidden_dim,
        HIDDEN_DIM_PADDED=triton.next_power_of_2(hidden_dim),
    )

    return activation_per_expert, n_tokens_per_expert, token_pos_in_expert


def batched_routed_activation_indexed_to_per_expert_dense_with_scale_triton(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    token_to_expert_indices: torch.Tensor,
    *,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, hidden_dim = activation.shape
    _, scale_dim = activation_scale.shape
    _, topk = token_to_expert_indices.shape

    # NOTE: The second dimension of activation_per_expert must be no less than 64 to
    # work around a DeepGEMM bug: https://github.com/deepseek-ai/DeepGEMM/issues/268
    activation_per_expert = torch.empty(
        (num_experts, max(bs, 64), hidden_dim),
        dtype=activation.dtype,
        device=activation.device,
    )
    activation_scale_per_expert = torch.empty(
        (num_experts, max(bs, 64), scale_dim),
        dtype=activation_scale.dtype,
        device=activation.device,
    )

    n_tokens_per_expert = torch.empty(
        num_experts, dtype=torch.int32, device=activation.device
    )
    token_pos_in_expert = torch.empty(
        (bs, topk), dtype=torch.int32, device=activation.device
    )

    grid = (bs + num_experts,)
    batched_routed_activation_indexed_to_per_expert_dense_triton_kernel[grid](
        activation,
        activation_scale,
        token_to_expert_indices,
        activation_per_expert,
        activation_scale_per_expert,
        n_tokens_per_expert,
        token_pos_in_expert,
        activation_stride0=activation.stride(0),
        activation_scale_stride0=activation_scale.stride(0),
        token_to_expert_indices_stride0=token_to_expert_indices.stride(0),
        activation_per_expert_stride0=activation_per_expert.stride(0),
        activation_per_expert_stride1=activation_per_expert.stride(1),
        activation_scale_per_expert_stride0=activation_scale_per_expert.stride(0),
        activation_scale_per_expert_stride1=activation_scale_per_expert.stride(1),
        token_pos_in_expert_stride0=token_pos_in_expert.stride(0),
        bs=bs,
        TOPK=topk,
        TOPK_PADDED=triton.next_power_of_2(topk),
        NUM_EXPERTS=num_experts,
        HIDDEN_DIM=hidden_dim,
        HIDDEN_DIM_PADDED=triton.next_power_of_2(hidden_dim),
        SCALE_DIM=scale_dim,
        SCALE_DIM_PADDED=triton.next_power_of_2(scale_dim),
        HAS_SCALE=True,
    )

    return (
        activation_per_expert,
        activation_scale_per_expert,
        n_tokens_per_expert,
        token_pos_in_expert,
    )
