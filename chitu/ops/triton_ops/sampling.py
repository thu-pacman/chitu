# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from chitu.ops.triton_ops.utils import auto_retry_triton_compilation


@auto_retry_triton_compilation
def apply_frequency_penalty_triton(
    logits: torch.Tensor,
    indices: torch.Tensor,
    blocks: torch.Tensor,
    sizes: torch.Tensor,
    penalties: torch.Tensor,
):
    """
    使用Triton实现的频率惩罚函数
    参数:
        logits: (bs, VOCAB_SIZE) 的logits张量
        indices: (n,) 需要更新的行索引
        blocks: (n, BLOCK_SIZE) 已生成的token
        sizes: (n,) blocks中每行的有效长度
        penalties: (n,) 频率惩罚系数
    """
    assert logits.is_contiguous()
    assert indices.is_contiguous()
    assert blocks.stride(1) == 1
    assert penalties.is_contiguous()
    assert sizes.is_contiguous()
    vocab_size = logits.size(-1)
    grid = lambda meta: (meta["batch_size"], meta["num_threads"])
    batch_size = indices.shape[0]
    apply_frequency_penalty_kernel[grid](
        logits_ptr=logits,
        indices_ptr=indices,
        blocks_ptr=blocks,
        sizes_ptr=sizes,
        penalties_ptr=penalties,
        logits_row_stride=logits.stride(0),
        logits_col_stride=logits.stride(1),
        blocks_row_stride=blocks.stride(0),
        vocab_size=vocab_size,
        batch_size=batch_size,
        num_threads=256,
    )


@triton.jit
def apply_frequency_penalty_kernel(
    logits_ptr,
    indices_ptr,
    blocks_ptr,
    sizes_ptr,
    penalties_ptr,
    logits_row_stride: tl.constexpr,
    logits_col_stride: tl.constexpr,
    blocks_row_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    batch_size: tl.constexpr,  # Number of elements in indices/blocks/sizes/penalties
    num_threads: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    thread_id = tl.program_id(axis=1)

    logits_row = tl.load(indices_ptr + pid)
    row_start = logits_row * logits_row_stride
    size = tl.load(sizes_ptr + pid)
    penalty = tl.load(penalties_ptr + pid)

    for token_pos in range(thread_id, size, num_threads):
        token_id = tl.load(blocks_ptr + pid * blocks_row_stride + token_pos)
        logits_pos = row_start + token_id * logits_col_stride
        tl.atomic_add(
            logits_ptr + logits_pos, -penalty, (token_id >= 0) & (token_id < vocab_size)
        )


@triton.jit
def _mtp_acceptance_kernel(
    target_probs,
    target_ids,
    draft_probs,
    draft_ids,
    draft_tokens,
    exact_match,
    greedy,
    uniform,
    accepted,
    first_rejected,
    DEPTH: tl.constexpr,
    TARGET_K: tl.constexpr,
    DRAFT_K: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    depth = tl.arange(0, BLOCK_DEPTH)
    column = tl.arange(0, BLOCK_K)
    position = row * DEPTH + depth
    token = tl.load(draft_tokens + position, depth < DEPTH, other=-1)

    target_offset = position[:, None] * TARGET_K + column[None, :]
    draft_offset = position[:, None] * DRAFT_K + column[None, :]
    target_mask = (depth[:, None] < DEPTH) & (column[None, :] < TARGET_K)
    draft_mask = (depth[:, None] < DEPTH) & (column[None, :] < DRAFT_K)
    target_id = tl.load(target_ids + target_offset, target_mask, other=-1)
    draft_id = tl.load(draft_ids + draft_offset, draft_mask, other=-1)
    q = tl.load(target_probs + target_offset, target_mask, other=0)
    p = tl.load(draft_probs + draft_offset, draft_mask, other=0)
    q_mass = tl.sum(tl.where(target_id == token[:, None], q, 0.0), 1)
    p_mass = tl.sum(tl.where(draft_id == token[:, None], p, 0.0), 1)
    draw = tl.load(uniform + position, depth < DEPTH, other=0.0)
    match = tl.load(exact_match + position, depth < DEPTH, other=False)
    # Uniform draws are below one. Comparing directly also preserves NaN rejection.
    keep = tl.where(tl.load(greedy + row), match, draw < tl.div_rn(q_mass, p_mass))
    tl.store(accepted + position, keep, depth < DEPTH)
    tl.store(
        first_rejected + row, tl.min(tl.where((depth < DEPTH) & ~keep, depth, DEPTH), 0)
    )


@auto_retry_triton_compilation
def mtp_acceptance_triton(q, q_ids, p, p_ids, draft, exact, greedy, uniform):
    batch, depth = draft.shape
    target_k, draft_k = q.shape[-1], p.shape[-1]
    # These tensors originate from separate slices of the target and draft batches.
    assert q.shape == q_ids.shape == (batch * depth, target_k)
    assert p.shape == p_ids.shape == (batch, depth, draft_k)
    assert exact.shape == draft.shape and greedy.shape == (batch,)
    assert uniform.shape == draft.shape
    inputs = (q, q_ids, p, p_ids, draft, exact, greedy, uniform)
    assert all(value.device == q.device for value in inputs)
    accepted = torch.empty(uniform.shape, device=q.device, dtype=torch.bool)
    first_rejected = torch.empty(batch, device=q.device, dtype=torch.long)
    _mtp_acceptance_kernel[(batch,)](
        *(value.contiguous() for value in inputs),
        accepted,
        first_rejected,
        depth,
        target_k,
        draft_k,
        triton.next_power_of_2(depth),
        triton.next_power_of_2(max(target_k, draft_k)),
        num_warps=1,
    )
    return accepted, first_rejected


@triton.jit
def _mtp_resample_kernel(
    tokens,
    target_probs,
    target_ids,
    draft_probs,
    draft_ids,
    draft_tokens,
    first_rejected,
    greedy,
    residual_noise,
    fallback_noise,
    output,
    DEPTH: tl.constexpr,
    TARGET_K: tl.constexpr,
    DRAFT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DRAFT: tl.constexpr,
):
    row = tl.program_id(0)
    depth = tl.program_id(1)
    dst = row * (DEPTH + 1) + depth
    if depth == DEPTH:
        tl.store(output + dst, tl.load(tokens + dst))
    else:
        pos = row * DEPTH + depth
        rejected = tl.load(first_rejected + row)
        if depth < rejected:
            tl.store(output + dst, tl.load(draft_tokens + pos))
        elif (depth == rejected) & ~tl.load(greedy + row):
            k = tl.arange(0, BLOCK_K)
            j = tl.arange(0, BLOCK_DRAFT)
            qi = tl.load(target_ids + dst * TARGET_K + k, k < TARGET_K, other=-1)
            q = tl.load(target_probs + dst * TARGET_K + k, k < TARGET_K, other=0.0)
            pi = tl.load(draft_ids + pos * DRAFT_K + j, j < DRAFT_K, other=-1)
            p = tl.load(draft_probs + pos * DRAFT_K + j, j < DRAFT_K, other=0.0)
            p_at_target = tl.sum(
                tl.where(qi[:, None] == pi[None, :], p[None, :], 0.0), 1
            )
            residual = tl.maximum(0.0, q - p_at_target)
            rn = tl.load(residual_noise + pos * TARGET_K + k, k < TARGET_K, other=1.0)
            qn = tl.load(fallback_noise + pos * TARGET_K + k, k < TARGET_K, other=1.0)
            score = tl.where(
                tl.sum(residual, 0) > 0, tl.div_rn(residual, rn), tl.div_rn(q, qn)
            )
            winner = tl.argmax(tl.where(k < TARGET_K, score, -float("inf")), 0)
            tl.store(output + dst, tl.load(target_ids + dst * TARGET_K + winner))
        else:
            tl.store(output + dst, tl.load(tokens + dst))


@auto_retry_triton_compilation
def mtp_resample_triton(
    tokens, q, qi, p, pi, drafts, indices, greedy, residual_noise, fallback_noise
):
    batch, mtp = tokens.shape
    depth = mtp - 1
    target_k, draft_k = q.shape[-1], p.shape[-1]
    inputs = (tokens, q, qi, p, pi, drafts, indices, greedy)
    assert q.shape == qi.shape == (batch * mtp, target_k)
    assert p.shape == pi.shape == (batch, depth, draft_k)
    assert drafts.shape == (batch, depth) and indices.shape == greedy.shape == (batch,)
    assert all(value.device == q.device for value in inputs)
    out = torch.empty(tokens.shape, dtype=tokens.dtype, device=tokens.device)
    _mtp_resample_kernel[(batch, mtp)](
        *(value.contiguous() for value in inputs),
        residual_noise,
        fallback_noise,
        out,
        depth,
        target_k,
        draft_k,
        triton.next_power_of_2(target_k),
        triton.next_power_of_2(draft_k),
        num_warps=4,
    )
    return out
