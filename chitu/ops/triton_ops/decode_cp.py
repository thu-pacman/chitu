# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

# T: query rows, C: DCP ranks, H: heads per TP rank, K: selected tokens.
# W: local score width, B: requests, P: page-table width, S: tokens per page.


@triton.jit
def unpack_dcp_q_kernel(
    q_ptr,  # [C,T,H,DN+DP]
    nope_ptr,  # [T,C*H,DN]
    pe_ptr,  # [T,C*H,DP]
    C: tl.constexpr,
    num_query_rows,
    H: tl.constexpr,
    DN: tl.constexpr,
    DP: tl.constexpr,
    stride_c,  # T*H*(DN+DP) for contiguous input
    stride_t: tl.constexpr,
    stride_h: tl.constexpr,
    stride_d: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % (DN + DP)
    head_row = i // (DN + DP)  # flattened [T,C,Hl], the output order
    h = head_row % H
    c = head_row // H % C
    t = head_row // (C * H)
    value = tl.load(
        q_ptr + c * stride_c + t * stride_t + h * stride_h + d * stride_d,
        t < num_query_rows,
        other=0,
    )
    # Write both Q components directly, without a concatenated intermediate.
    tl.store(nope_ptr + head_row * DN + d, value, (t < num_query_rows) & (d < DN))
    tl.store(pe_ptr + head_row * DP + d - DN, value, (t < num_query_rows) & (d >= DN))


def unpack_dcp_q_triton(
    gathered,  # [C,T,H,DN+DP]
    nope_width,
):
    c, t, h, d = gathered.shape
    pe_width = d - nope_width
    nope = gathered.new_empty((t, c * h, nope_width))
    pe = gathered.new_empty((t, c * h, pe_width))
    if gathered.numel():
        unpack_dcp_q_kernel[(triton.cdiv(gathered.numel(), 1024),)](
            gathered,
            nope,
            pe,
            c,
            t,
            h,
            nope_width,
            pe_width,
            *gathered.stride(),
            BLOCK=1024,
            num_warps=4,
        )
    return nope, pe


@triton.jit
def pack_dcp_partials_kernel(
    o_ptr,  # BF16 [T,C*H,D]
    lse_ptr,  # FP32 [T,C*H]
    wire_ptr,  # BF16 [C,T,H,D+2], two words hold one FP32 LSE
    C: tl.constexpr,
    num_query_rows,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_d: tl.constexpr,
    stride_lse_t: tl.constexpr,
    stride_lse_h: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % D
    head_row = i // D  # flattened destination-major [C,T,Hl]
    h = head_row % H
    t = head_row // H % num_query_rows
    c = head_row // (num_query_rows * H)
    value = tl.load(
        o_ptr + t * stride_o_t + (c * H + h) * stride_o_h + d * stride_o_d,
        c < C,
        other=0,
    )
    wire_row = head_row * (D + 2)
    tl.store(wire_ptr + wire_row + d, value, c < C)
    # Exactly one lane per head stores the FP32 LSE as two raw 16-bit words.
    lse_mask = (c < C) & (d == 0)
    lse = tl.load(
        lse_ptr + t * stride_lse_t + (c * H + h) * stride_lse_h, lse_mask, other=0
    )
    lse_bits = lse.to(tl.uint32, bitcast=True)
    low = (lse_bits & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    high = (lse_bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(wire_ptr + wire_row + D, low, lse_mask)
    tl.store(wire_ptr + wire_row + D + 1, high, lse_mask)


def pack_dcp_partials_triton(
    partial_o,  # BF16 [T,C*H,D]
    partial_lse,  # FP32 [T,C*H]
    group_size,
):
    t, heads, d = partial_o.shape
    h = heads // group_size
    wire = partial_o.new_empty((group_size, t, h, d + 2))
    if partial_o.numel():
        pack_dcp_partials_kernel[(triton.cdiv(partial_o.numel(), 1024),)](
            partial_o,
            partial_lse,
            wire,
            group_size,
            t,
            h,
            d,
            *partial_o.stride(),
            *partial_lse.stride(),
            BLOCK=1024,
            num_warps=4,
        )
    return wire


@triton.jit
def build_dcp_local_metadata_kernel(
    scores,  # FP32 [T,W]
    selected,  # [T,K], local token indices
    lengths,  # [T], visible local token counts
    wire,  # INT32 [T,K,2], score bits and global token ID
    stride_scores_t: tl.constexpr,
    stride_scores_w: tl.constexpr,
    stride_selected_t: tl.constexpr,
    stride_selected_k: tl.constexpr,
    stride_lengths: tl.constexpr,
    K: tl.constexpr,
    num_elements,
    PAGE_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // K, i % K
    slot = tl.load(
        selected + row * stride_selected_t + col * stride_selected_k,
        i < num_elements,
        other=-1,
    ).to(tl.int64)
    length = tl.load(lengths + row * stride_lengths, i < num_elements, other=0)
    valid = (i < num_elements) & (slot >= 0) & (slot < length)
    score = tl.load(
        scores + row * stride_scores_t + slot * stride_scores_w,
        valid,
        other=-float("inf"),
    )
    valid &= score == score
    gid = (slot // PAGE_SIZE * SIZE + RANK) * PAGE_SIZE + slot % PAGE_SIZE
    bits = tl.where(valid, score.to(tl.int32, bitcast=True), -8388608)  # FP32 -inf.
    tl.store(wire + 2 * i, bits, i < num_elements)
    tl.store(wire + 2 * i + 1, tl.where(valid, gid, -1).to(tl.int32), i < num_elements)


def build_dcp_local_metadata_triton(
    scores,  # FP32 [T,W]
    selected,  # [T,K]
    lengths,  # [T]
    page_size,
    rank,
    group_size,
):
    wire = torch.empty((*selected.shape, 2), dtype=torch.int32, device=scores.device)
    if selected.numel():
        build_dcp_local_metadata_kernel[(triton.cdiv(selected.numel(), 256),)](
            scores,
            selected,
            lengths,
            wire,
            scores.stride(0),
            scores.stride(1),
            selected.stride(0),
            selected.stride(1),
            lengths.stride(0),
            selected.shape[1],
            selected.numel(),
            page_size,
            rank,
            group_size,
            256,
            num_warps=4,
        )
    return wire


@triton.jit
def _bitwise_or(a, b):
    return a | b


@triton.jit
def _bitwise_and(a, b):
    return a & b


@triton.jit
def _radix_select_threshold(keys, active, remaining_quota):
    # Select a byte-radix threshold over `keys` among `active` candidates such
    # that the largest `remaining_quota` keys satisfy `key >= threshold`.
    # `exact=1` means the threshold already selects exactly that many keys.
    # `exact=0` means the boundary bucket contains more equal keys and the
    # caller must break ties among `key == threshold`.
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    threshold = tl.full((), 0, tl.uint32)
    exact = tl.full((), 0, tl.int32)
    current_active = active
    active_bits_or = tl.reduce(
        tl.where(current_active, keys, 0), axis=0, combine_fn=_bitwise_or
    )
    active_bits_and = tl.reduce(
        tl.where(current_active, keys, 0xFFFFFFFF),
        axis=0,
        combine_fn=_bitwise_and,
    )
    for shift in tl.static_range(24, -1, -8):
        if exact == 0:
            byte_or = (active_bits_or >> shift) & 0xFF
            byte_and = (active_bits_and >> shift) & 0xFF
            if byte_or == byte_and:
                selected_digit = byte_or.to(tl.int32)
                prefix = (prefix << 8) | selected_digit.to(tl.uint32)
                if shift == 0:
                    threshold = prefix
            else:
                digits = ((keys >> shift) & 0xFF).to(tl.int32)
                # MACA Triton's histogram() does not accept a mask argument.
                # Inactive lanes are mapped to bin zero and subtracted after
                # counting.
                counts = tl.histogram(tl.where(current_active, digits, 0), 256)
                inactive_count = tl.sum((~current_active).to(tl.int32), axis=0)
                counts = counts - tl.where(bins == 0, inactive_count, 0)
                count_above_bin = tl.sum(counts, axis=0) - tl.cumsum(counts, axis=0)
                boundary_bin = (
                    (count_above_bin < remaining_quota)
                    & (count_above_bin + counts >= remaining_quota)
                    & (counts > 0)
                )
                selected_digit = tl.sum(tl.where(boundary_bin, bins, 0), axis=0)
                remaining_quota -= tl.sum(
                    tl.where(bins > selected_digit, counts, 0), axis=0
                )
                prefix = (prefix << 8) | selected_digit.to(tl.uint32)
                selected_bin_count = tl.sum(
                    tl.where(bins == selected_digit, counts, 0), axis=0
                )
                if selected_bin_count == remaining_quota:
                    threshold = prefix << shift
                    exact = 1
                if shift == 0:
                    threshold = prefix
                if shift > 0:
                    if exact == 0:
                        current_active = current_active & ((keys >> shift) == prefix)
                        active_bits_or = tl.reduce(
                            tl.where(current_active, keys, 0),
                            axis=0,
                            combine_fn=_bitwise_or,
                        )
                        active_bits_and = tl.reduce(
                            tl.where(current_active, keys, 0xFFFFFFFF),
                            axis=0,
                            combine_fn=_bitwise_and,
                        )
    return threshold, remaining_quota, exact


@triton.jit
def dcp_global_topk_kernel(
    metadata_ptr,  # INT64 [C,T,LOCAL_K], packed score bits (low) and ID (high)
    out_ptr,  # INT32 [T,K], selected global token IDs
    num_query_rows,
    C: tl.constexpr,
    LOCAL_K: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPACT_ROWS: tl.constexpr,
    COMPACT_COLS: tl.constexpr,
):
    query_row = tl.program_id(0)
    candidate_col = tl.arange(0, BLOCK)
    owner, local_slot = candidate_col // LOCAL_K, candidate_col % LOCAL_K
    metadata_offset = (owner * num_query_rows + query_row) * LOCAL_K + local_slot
    packed_metadata = tl.load(
        metadata_ptr + metadata_offset, candidate_col < C * LOCAL_K, other=-1
    )
    score_bits = packed_metadata.to(tl.int32)
    token_id_raw = (packed_metadata >> 32).to(tl.int32)
    # Unsigned sortable key: larger means a larger score. Canonicalize -0.0
    # to +0.0 so both zeros compare equally.
    unsigned_bits = score_bits.to(tl.uint32, bitcast=True)
    magnitude = unsigned_bits & 0x7FFFFFFF
    unsigned_bits = tl.where(
        magnitude == 0, tl.zeros_like(unsigned_bits), unsigned_bits
    )
    score_key = tl.where(
        (unsigned_bits & 0x80000000) != 0,
        ~unsigned_bits,
        unsigned_bits | 0x80000000,
    )
    valid = (
        (candidate_col < C * LOCAL_K) & (token_id_raw >= 0) & (magnitude <= 0x7F800000)
    )
    # Valid scores (including -inf) outrank invalid IDs and NaN scores.
    token_id = tl.where(valid, token_id_raw, -1)
    score_key = tl.where(valid, score_key, tl.zeros_like(score_key))

    score_threshold = tl.full((), 0, tl.uint32)
    remaining_quota = tl.full((), K, tl.int32)
    exact = tl.full((), 0, tl.int32)
    valid_count = tl.sum(valid.to(tl.int32), axis=0)
    if valid_count <= K:
        # score_threshold=0 selects every valid key, since valid keys are > 0.
        exact = 1
    else:
        score_threshold, remaining_quota, exact = _radix_select_threshold(
            score_key, valid, remaining_quota
        )

    tie_key = ~token_id.to(tl.uint32, bitcast=True)
    tie_threshold = tl.full((), 0, tl.uint32)
    if exact == 0:
        # Equal scores at the cutoff: prefer smaller global IDs, matching the
        # combined-key order of the torch reference. IDs are unique, so the
        # selected set is identical on every owner.
        score_tie_candidates = valid & (score_key == score_threshold)
        tie_threshold, remaining_quota, _ = _radix_select_threshold(
            tie_key, score_tie_candidates, remaining_quota
        )

    if exact == 0:
        selected = valid & (
            (score_key > score_threshold)
            | ((score_key == score_threshold) & (tie_key >= tie_threshold))
        )
    else:
        selected = valid & (score_key >= score_threshold)

    # Two-level prefix sum is faster than one 16K-element scan. Keep token_id
    # in its 1D layout and flatten the offsets back, avoiding two 64 KiB shared
    # scratch buffers from reshaping both 16K tensors.
    selected_tile = tl.reshape(selected.to(tl.int32), (COMPACT_ROWS, COMPACT_COLS))
    row_counts = tl.sum(selected_tile, axis=1)
    row_offsets = tl.cumsum(row_counts, axis=0) - row_counts
    local_offsets = tl.cumsum(selected_tile, axis=1) - 1
    flat_offsets = tl.reshape(local_offsets + row_offsets[:, None], (BLOCK,))
    flat_mask = tl.reshape(selected_tile > 0, (BLOCK,))
    tl.store(out_ptr + query_row * K + flat_offsets, token_id, mask=flat_mask)
    selected_count = tl.sum(row_counts, axis=0)
    padding_offsets = tl.arange(0, BLOCK_K)
    tl.store(
        out_ptr + query_row * K + padding_offsets,
        -1,
        mask=(padding_offsets < K) & (padding_offsets >= selected_count),
    )


def dcp_global_topk_triton(
    gathered_metadata,  # INT32 [C,T,LOCAL_K,2]
    k,
):
    if gathered_metadata.dtype != torch.int32 or gathered_metadata.shape[-1] != 2:
        raise ValueError("Decode-CP metadata must be int32 [C,T,K,2]")
    gathered_metadata = gathered_metadata.contiguous()
    c, rows, local_k, _ = gathered_metadata.shape
    ids = torch.empty((rows, k), dtype=torch.int32, device=gathered_metadata.device)
    if ids.numel():
        # Adjacent int32 (score_bits, token_id) pairs load as one int64 each.
        packed_metadata = gathered_metadata.view(torch.int64).reshape(c, rows, local_k)
        block = triton.next_power_of_2(c * local_k)
        compact_rows = min(128, block)
        dcp_global_topk_kernel[(rows,)](
            packed_metadata,
            ids,
            C=c,
            num_query_rows=rows,
            LOCAL_K=local_k,
            K=k,
            BLOCK=block,
            BLOCK_K=triton.next_power_of_2(k),
            COMPACT_ROWS=compact_rows,
            COMPACT_COLS=block // compact_rows,
            num_warps=16 if block >= 8192 else 8,
        )
    return ids


@triton.jit
def compact_dcp_indices_kernel(
    ids_ptr,  # INT32 [T,K], global token IDs
    page_ptr,  # INT32 [B,P], local physical page IDs
    seq_ptr,  # [T] | None, query row to request index
    out_ptr,  # INT32 [T,K], compact local physical token indices
    counts_ptr,  # INT32 [T], compact prefix lengths
    K: tl.constexpr,
    table_width: tl.constexpr,
    S: tl.constexpr,
    RANK: tl.constexpr,
    C: tl.constexpr,
    num_local_pages: tl.constexpr,
    stride_ids_t: tl.constexpr,
    stride_ids_k: tl.constexpr,
    stride_page_b: tl.constexpr,
    stride_page_p: tl.constexpr,
    stride_seq: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK_K)
    request = tl.load(seq_ptr + row * stride_seq) if HAS_SEQ else row
    gid = tl.load(ids_ptr + row * stride_ids_t + j * stride_ids_k, j < K, other=-1)
    sequence_page_index = gid // S
    group_index = sequence_page_index // C
    owner = sequence_page_index % C
    mine = (j < K) & (gid >= 0) & (owner == RANK) & (group_index < table_width)
    physical = tl.load(
        page_ptr
        + request.to(tl.int64) * stride_page_b
        + group_index.to(tl.int64) * stride_page_p,
        mask=mine,
        other=-1,
    )
    keep = mine & (physical >= 0) & (physical < num_local_pages)
    slot = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    count = tl.sum(keep.to(tl.int32), axis=0)
    # These stores target disjoint ranges: tail [count,K), compact [0,count).
    # Valid slots are unique, so no sink column, atomics or barrier is needed.
    tl.store(out_ptr + row * K + j, -1, mask=(j < K) & (j >= count))
    tl.store(out_ptr + row * K + slot, physical * S + gid % S, mask=keep)
    tl.store(counts_ptr + row, count)


def compact_dcp_indices_triton(
    global_ids,  # INT32 [T,K]
    page_table,  # INT32 [B,P]
    request_seq_ids,  # [T] | None
    block_size,
    rank,
    group_size,
    num_local_pages,
):
    """Map and compact [T,K] from [B,P], without copying the page table per query."""
    rows, k = global_ids.shape
    out = torch.empty((rows, k), dtype=torch.int32, device=global_ids.device)
    counts = (
        torch.zeros((rows,), dtype=torch.int32, device=global_ids.device)
        if k == 0
        else torch.empty((rows,), dtype=torch.int32, device=global_ids.device)
    )
    if rows and k:
        compact_dcp_indices_kernel[(rows,)](
            global_ids,
            page_table,
            request_seq_ids,
            out,
            counts,
            K=k,
            table_width=page_table.shape[1],
            S=block_size,
            RANK=rank,
            C=group_size,
            num_local_pages=num_local_pages,
            stride_ids_t=global_ids.stride(0),
            stride_ids_k=global_ids.stride(1),
            stride_page_b=page_table.stride(0),
            stride_page_p=page_table.stride(1),
            stride_seq=request_seq_ids.stride(0) if request_seq_ids is not None else 0,
            HAS_SEQ=request_seq_ids is not None,
            BLOCK_K=triton.next_power_of_2(k),
            num_warps=4,
        )
    return out, counts


@triton.jit
def merge_dcp_attention_partials_kernel(
    owner_wire_ptr,  # BF16 [C,R,D+2], R=T*Hl
    output_ptr,  # BF16 [R,D]
    num_rows,
    VALUE_WIDTH: tl.constexpr,
    OWNER_COUNT: tl.constexpr,
    BLOCK_OWNERS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    owners = tl.arange(0, BLOCK_OWNERS)
    owner_mask = owners < OWNER_COUNT

    wire_row = (owners * num_rows + row) * (VALUE_WIDTH + 2)
    low = (
        tl.load(
            owner_wire_ptr + wire_row + VALUE_WIDTH,
            mask=owner_mask,
            other=0,
        )
        .to(tl.uint16, bitcast=True)
        .to(tl.uint32)
    )
    high = (
        tl.load(
            owner_wire_ptr + wire_row + VALUE_WIDTH + 1,
            mask=owner_mask,
            other=0,
        )
        .to(tl.uint16, bitcast=True)
        .to(tl.uint32)
    )
    lse = (low | (high << 16)).to(tl.float32, bitcast=True)
    finite = owner_mask & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
    masked_lse = tl.where(finite, lse, -float("inf"))
    max_lse = tl.max(masked_lse, axis=0)
    has_any = tl.max(finite.to(tl.int32), axis=0) != 0
    safe_max = tl.where(has_any, max_lse, 0.0)
    weights = tl.where(finite, tl.exp(masked_lse - safe_max), 0.0)

    # One program merges one [T,Hl] row and a Dv tile. The LSE reduction,
    # output weighting and owner reduction stay in registers; no FP32
    # [C,T,Hl,Dv] temporary is materialized.
    values = tl.load(
        owner_wire_ptr + wire_row[:, None] + dims[None, :],
        mask=owner_mask[:, None] & (dims[None, :] < VALUE_WIDTH),
        other=0.0,
    ).to(tl.float32)
    values = tl.where(finite[:, None], values, 0.0)
    numerator = tl.sum(values * weights[:, None], axis=0)
    denominator = tl.sum(weights, axis=0)
    merged = tl.where(has_any, numerator / denominator, 0.0)
    tl.store(
        output_ptr + row * VALUE_WIDTH + dims,
        merged,
        mask=dims < VALUE_WIDTH,
    )


def merge_dcp_attention_partials_triton(
    owner_wire: torch.Tensor,  # BF16 [C,T,Hl,Dv+2]
) -> torch.Tensor:  # BF16 [T,Hl,Dv]
    """Decode the one-wire payload and fuse distributed-softmax merge."""

    if owner_wire.ndim != 4 or owner_wire.shape[-1] < 3:
        raise ValueError("owner_wire must have shape [C,T,H,D+2]")
    if owner_wire.dtype != torch.bfloat16 or not owner_wire.is_contiguous():
        raise ValueError("Decode-CP owner wire must be contiguous BF16")

    owner_count, query_rows, local_heads, wire_width = owner_wire.shape
    value_width = wire_width - 2
    output = owner_wire.new_empty((query_rows, local_heads, value_width))
    rows = query_rows * local_heads
    if rows == 0:
        return output

    block_owners = triton.next_power_of_2(owner_count)
    block_d = min(128, triton.next_power_of_2(value_width))
    grid = (rows, triton.cdiv(value_width, block_d))
    merge_dcp_attention_partials_kernel[grid](
        owner_wire,
        output,
        num_rows=rows,
        VALUE_WIDTH=value_width,
        OWNER_COUNT=owner_count,
        BLOCK_OWNERS=block_owners,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return output


@triton.jit
def dcp_exchange_partials_kernel(
    o_ptr,  # BF16 [T, C*H, D]
    lse_ptr,  # FP32 [T, C*H]
    out_ptr,  # BF16 [T, H, D]
    own_base,  # INT64, byte address of this rank's symmetric buffer
    peer_ptrs,  # INT64 [C], byte addresses of each rank's symmetric buffer
    seq_ptr,  # INT32 [ROWS_MAX]
    rows,  # T * H
    rank,  # rank in the DCP group
    D: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    VALUES_OFF: tl.constexpr,
    LSE_OFF: tl.constexpr,
    FLAGS_OFF: tl.constexpr,
    THREADS: tl.constexpr,
):
    """Fused all-to-all + LSE merge over a persistent grid.

    Every block handles the same row subset on all ranks. The grid is capped to
    the number of concurrently resident blocks, so all peer blocks for a row are
    resident and waiting for that row's flags cannot deadlock.

    A block first sends all rows in its subset and publishes their flags after a
    single system-scope fence. It then waits for the peers' flags row by row and
    merges its own buffer locally. The per-row epoch is kept in device memory and
    the buffer has two slots selected by epoch parity, so a rank can be one call
    ahead without overwriting data another rank is still merging. The merge is
    kept separate from merge_dcp_attention_partials_kernel because the fused path
    reads separate BF16 values and FP32 LSE fields from the symmetric buffer
    instead of unpacking the NCCL wire format.

    Dimensions: C is the DCP group size (sender count / peer count), H is the
    number of local heads per rank, D is the per-head value width, BLOCK_D is D
    rounded up to a power of two for the symmetric buffer rows, and rows is
    T * H. Values are packed as int64 words of four consecutive BF16 lanes.
    Source and output rows are tightly packed with D // 4 words per head row,
    while symmetric-buffer rows are padded to BLOCK_D // 4 words.
    """

    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    own_base = tl.multiple_of(own_base, 256)
    num_words: tl.constexpr = BLOCK_D // 4
    offs = tl.arange(0, num_words)
    word_mask = offs * 4 < D
    o64 = o_ptr.to(tl.pointer_type(tl.int64))
    out64 = out_ptr.to(tl.pointer_type(tl.int64))
    owners = tl.arange(0, C)

    # Phase 1: send all rows assigned to this block.
    row = pid
    while row < rows:
        # A Triton scalar load/store executes per thread; use one scalar atomic
        # so all threads observe the same per-row epoch.
        seq = tl.atomic_add(seq_ptr + row, 1, sem="acq_rel", scope="gpu") + 1
        slot = seq & 1
        t = row // H
        h = row % H
        send_base = (slot * ROWS_MAX + row) * C + rank
        for dest in tl.static_range(C):
            head = dest * H + h
            src_row = (t * (C * H) + head) * (D // 4)
            peer = tl.multiple_of(tl.load(peer_ptrs + dest), 256)
            lse = tl.load(lse_ptr + t * (C * H) + head)
            tl.store(
                (peer + LSE_OFF + 4 * send_base).to(tl.pointer_type(tl.float32)),
                lse,
            )
            vals = tl.load(o64 + src_row + offs, mask=word_mask, other=0)
            val_byte = VALUES_OFF + 8 * (send_base * num_words + offs)
            tl.store(
                (peer + val_byte).to(tl.pointer_type(tl.int64)),
                vals,
                mask=word_mask,
            )
        row += num_blocks

    # One system-scope fence covers all rows sent by this block. The barriers
    # order every thread's fence completion before the flag stores are issued.
    tl.debug_barrier()
    fence_tok = tl.arange(0, THREADS)
    tl.inline_asm_elementwise(
        "fence.acq_rel.sys; mov.u32 $0, $1;",
        "=r,r",
        [fence_tok],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()

    # Publish flags for all rows assigned to this block.
    row = pid
    while row < rows:
        # Reload the local epoch from L2: the send loop only kept it inside the
        # atomic broadcast and other threads must observe the same value.
        seq = tl.load(seq_ptr + row, cache_modifier=".cg")
        slot = seq & 1
        send_base = (slot * ROWS_MAX + row) * C + rank
        for dest in tl.static_range(C):
            peer = tl.multiple_of(tl.load(peer_ptrs + dest), 256)
            tl.store(
                (peer + FLAGS_OFF + 4 * send_base).to(tl.pointer_type(tl.int32)),
                seq,
            )
        row += num_blocks
    tl.debug_barrier()

    # Phase 2: wait for peers' flags row by row and merge locally.
    row = pid
    while row < rows:
        seq = tl.load(seq_ptr + row, cache_modifier=".cg")
        slot = seq & 1
        recv_base = (slot * ROWS_MAX + row) * C + owners
        fptr = (own_base + FLAGS_OFF + 4 * recv_base).to(tl.pointer_type(tl.int32))
        # Volatile loads bypass the L1 cache and poll the peer-written flags.
        seen = tl.load(fptr, volatile=True)
        pending = tl.sum((seen != seq).to(tl.int32), axis=0)
        while pending > 0:
            seen = tl.load(fptr, volatile=True)
            pending = tl.sum((seen != seq).to(tl.int32), axis=0)
        tl.debug_barrier()
        fence_tok = tl.arange(0, THREADS)
        tl.inline_asm_elementwise(
            "fence.acq_rel.sys; mov.u32 $0, $1;",
            "=r,r",
            [fence_tok],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

        row_base = (slot * ROWS_MAX + row) * C
        # First pass: max LSE over owners for numerically stable softmax.
        max_lse = -float("inf")
        has_any = False
        for owner in tl.static_range(C):
            lse = tl.load(
                (own_base + LSE_OFF + 4 * (row_base + owner)).to(
                    tl.pointer_type(tl.float32)
                ),
                cache_modifier=".cg",
            )
            finite = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            max_lse = tl.maximum(max_lse, tl.where(finite, lse, -float("inf")))
            has_any = has_any | finite
        safe_max = tl.where(has_any, max_lse, 0.0)
        acc0 = tl.zeros((num_words,), dtype=tl.float32)
        acc1 = tl.zeros((num_words,), dtype=tl.float32)
        acc2 = tl.zeros((num_words,), dtype=tl.float32)
        acc3 = tl.zeros((num_words,), dtype=tl.float32)
        denom = 0.0
        for owner in tl.static_range(C):
            lse = tl.load(
                (own_base + LSE_OFF + 4 * (row_base + owner)).to(
                    tl.pointer_type(tl.float32)
                ),
                cache_modifier=".cg",
            )
            finite = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            weight = tl.where(
                finite, tl.exp(tl.where(finite, lse, 0.0) - safe_max), 0.0
            )
            denom = denom + weight
            vaddr = own_base + VALUES_OFF + 8 * ((row_base + owner) * num_words + offs)
            packed_vals = tl.load(
                vaddr.to(tl.pointer_type(tl.int64)),
                mask=word_mask,
                other=0,
                cache_modifier=".cg",
            )
            # Extract the four little-endian BF16 lanes from each int64 word.
            u0 = (packed_vals & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            u1 = (
                ((packed_vals >> 16) & 0xFFFF)
                .to(tl.uint16)
                .to(tl.bfloat16, bitcast=True)
            )
            u2 = (
                ((packed_vals >> 32) & 0xFFFF)
                .to(tl.uint16)
                .to(tl.bfloat16, bitcast=True)
            )
            u3 = (
                ((packed_vals >> 48) & 0xFFFF)
                .to(tl.uint16)
                .to(tl.bfloat16, bitcast=True)
            )
            acc0 = acc0 + u0.to(tl.float32) * weight
            acc1 = acc1 + u1.to(tl.float32) * weight
            acc2 = acc2 + u2.to(tl.float32) * weight
            acc3 = acc3 + u3.to(tl.float32) * weight
        # Repack the four merged BF16 lanes for one int64 output store.
        m0 = (
            tl.where(has_any, acc0 / denom, 0.0)
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int64)
        )
        m1 = (
            tl.where(has_any, acc1 / denom, 0.0)
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int64)
        )
        m2 = (
            tl.where(has_any, acc2 / denom, 0.0)
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int64)
        )
        m3 = (
            tl.where(has_any, acc3 / denom, 0.0)
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int64)
        )
        packed = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        tl.store(out64 + row * (D // 4) + offs, packed, mask=word_mask)
        row += num_blocks
