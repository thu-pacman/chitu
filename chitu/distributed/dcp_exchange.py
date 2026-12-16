# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""CUDA-IPC all-to-all and LSE merge for DCP attention partials.

Each rank owns a CUDA-IPC-shared symmetric buffer. The fused implementation
runs one persistent kernel (`dcp_exchange_partials_kernel`) that dispatches this
rank's partial attention rows straight into the peer buffers, publishes per-row
flags, waits for all peers' flags, and merges locally. This replaces
`pack_dcp_partials` + NCCL `all_to_all_single` +
`merge_dcp_attention_partials`: no intermediate wire/recv tensor, no NCCL
kernel, and the merge reads only local memory.

`chitu.ops.decode_cp.dcp_exchange_and_combine_partials` prepares the buffer via
`prepare_dcp_fused_exchange`, then selects this path with a side-effect-free
`can_use_fused_dcp_exchange` predicate or falls back to the NCCL path.

The flag epoch is kept in device memory (`seq`), so the whole sequence is safe
inside CUDA graphs. Two slots alternate by epoch parity so a rank that advances
to the next send cannot overwrite data a peer is still merging.
"""

from logging import getLogger
from typing import Optional

import torch

from chitu.global_vars import get_global_args
from chitu.optdep import chitu_backend, triton

logger = getLogger(__name__)

_ALIGN = 256
_THREADS = 128
_dcp_exchange_partials_kernel = None


def _align_up(x: int, align: int = _ALIGN) -> int:
    return (x + align - 1) // align * align


def _balanced_grid(rows: int, capacity: int) -> int:
    """Pick a balanced grid no larger than the resident block capacity."""
    if rows <= capacity:
        return rows
    rounds = (rows + capacity - 1) // capacity
    return (rows + rounds - 1) // rounds


class _DcpExchangeState:
    """Symmetric buffer and epoch state bound to one DCP comm group.

    The exchanged partial tensor has shape
    [T, group_size * local_heads, head_dim], where group_size is the DCP group
    size, local_heads is the number of attention heads owned by each rank, and
    head_dim is the per-head value width (e.g. 512 for the MLA absorb path).
    Each of the T * local_heads rows is scattered to the peer that owns its
    head shard and merged locally.
    """

    def __init__(
        self,
        comm_group,
        *,
        local_heads: int,
        head_dim: int,
        max_tokens: int,
    ):
        group_size = comm_group.group_size
        self.group_size = group_size
        self.local_heads = local_heads
        self.head_dim = head_dim
        self.block_dim = 1 << (head_dim - 1).bit_length()
        self.max_tokens = max_tokens
        self.max_rows = max_tokens * local_heads

        # Persistent kernel blocks must all be resident: each block waits for
        # the peer block handling the same row subset, so if some blocks were
        # queued behind resident ones waiting on each other would deadlock. The
        # kernel uses 128 threads and a few dozen registers; use a quarter of
        # the SM's thread capacity to leave headroom for other streams and keep
        # the block count within the hardware's per-SM limit as well.
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        max_threads_per_sm = int(
            getattr(props, "max_threads_per_multi_processor", 1024)
        )
        blocks_per_sm = max(1, min(16, max_threads_per_sm // (_THREADS * 4)))
        self.max_grid_blocks = blocks_per_sm * int(props.multi_processor_count)

        # Per-slot layout: [row][sender][BLOCK_D] BF16 values,
        # [row][sender] FP32 LSE, and [row][sender] INT32 flags. Two slots
        # alternate by epoch parity.
        values_slot = self.max_rows * group_size * self.block_dim * 2
        lse_slot = self.max_rows * group_size * 4
        flags_slot = self.max_rows * group_size * 4
        self.values_off = 0
        self.lse_off = _align_up(values_slot * 2)
        self.flags_off = _align_up(self.lse_off + lse_slot * 2)
        total_bytes = _align_up(self.flags_off + flags_slot * 2)

        # Reuse the custom-allreduce IPC shared-buffer helpers. The same pattern
        # is used for the custom TP all-reduce buffers.
        from chitu.distributed.custom_ar_chitu import ChituCustomAllreduce

        ptrs = ChituCustomAllreduce.create_shared_buffer(
            total_bytes, group=comm_group.cpu_group
        )
        if len(ptrs) != group_size or any(p == 0 for p in ptrs):
            raise RuntimeError("failed to allocate DCP symmetric exchange buffer")

        self.own_base = int(ptrs[comm_group.rank_in_group])
        self.peer_ptrs = torch.tensor(
            ptrs, dtype=torch.int64, device=torch.device("cuda")
        )
        self.seq = torch.zeros(
            self.max_rows, dtype=torch.int32, device=torch.device("cuda")
        )
        logger.info(
            "DCP fused exchange enabled: group_size=%d local_heads=%d "
            "head_dim=%d max_tokens=%d buffer=%.1f MiB blocks=%d",
            group_size,
            local_heads,
            head_dim,
            max_tokens,
            total_bytes / (1024 * 1024),
            self.max_grid_blocks,
        )


def _max_decode_tokens() -> Optional[int]:
    try:
        args = get_global_args()
        return max(
            1,
            int(args.infer.max_batch_size) * max(int(args.infer.mtp_size), 1),
        )
    except Exception:
        # Global args may be unavailable in standalone/unit-test use.
        return None


def _get_state(
    comm_group, *, local_heads: int, head_dim: int
) -> Optional[_DcpExchangeState]:
    state = getattr(comm_group, "_dcp_fused_exchange_state", None)
    if state is False:
        return None
    if state is not None:
        return state
    if torch.cuda.is_current_stream_capturing():
        return None
    max_tokens = _max_decode_tokens()
    if max_tokens is None:
        comm_group._dcp_fused_exchange_state = False
        return None
    if not chitu_backend or not hasattr(
        chitu_backend, "allocate_shared_buffer_and_handle"
    ):
        comm_group._dcp_fused_exchange_state = False
        return None
    if not hasattr(comm_group, "cpu_group") or comm_group.cpu_group is None:
        return None
    try:
        state = _DcpExchangeState(
            comm_group,
            local_heads=local_heads,
            head_dim=head_dim,
            max_tokens=max_tokens,
        )
    except Exception as e:
        # create_shared_buffer agrees across ranks before failing, so every
        # rank disables the fused path together.
        logger.warning("DCP fused exchange disabled: %s", e)
        comm_group._dcp_fused_exchange_state = False
        return None
    comm_group._dcp_fused_exchange_state = state
    return state


def _get_dcp_exchange_kernel():
    # Imported lazily so importing this distributed module does not initialize
    # the Triton op package, which in turn imports this module through the op
    # dispatcher.
    global _dcp_exchange_partials_kernel
    if _dcp_exchange_partials_kernel is None:
        from chitu.ops.triton_ops.decode_cp import dcp_exchange_partials_kernel

        _dcp_exchange_partials_kernel = dcp_exchange_partials_kernel
    return _dcp_exchange_partials_kernel


def _validate_fused_inputs(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    comm_group,
) -> Optional[tuple[int, int, int, int]]:
    """Return (T, group_size, local_heads, head_dim) or None if unsupported."""
    if not triton or not partial_o.is_cuda or not partial_lse.is_cuda:
        return None
    if partial_o.device != partial_lse.device:
        return None
    group_size = comm_group.group_size
    if group_size <= 1 or (group_size & (group_size - 1)) != 0:
        return None
    if partial_o.dtype != torch.bfloat16 or partial_lse.dtype != torch.float32:
        return None
    if not partial_o.is_contiguous() or not partial_lse.is_contiguous():
        return None
    if partial_o.ndim != 3 or partial_lse.ndim != 2:
        return None
    T, heads, head_dim = partial_o.shape
    if partial_lse.shape != (T, heads):
        return None
    if T <= 0 or head_dim <= 0 or head_dim % 4 != 0 or heads % group_size != 0:
        return None
    return T, group_size, heads // group_size, head_dim


def _cached_state(comm_group) -> Optional[_DcpExchangeState]:
    state = getattr(comm_group, "_dcp_fused_exchange_state", None)
    return state if isinstance(state, _DcpExchangeState) else None


def prepare_dcp_fused_exchange(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    comm_group,
) -> None:
    """Initialize the symmetric exchange buffer on the first supported call.

    Buffer allocation is collective on ``comm_group.cpu_group``, so every DCP
    rank must call this together. Subsequent calls only check the cached state.
    """
    cached = getattr(comm_group, "_dcp_fused_exchange_state", None)
    if isinstance(cached, _DcpExchangeState) or cached is False:
        return
    dims = _validate_fused_inputs(partial_o, partial_lse, comm_group)
    if dims is None:
        return
    _, _, local_heads, head_dim = dims
    _get_state(comm_group, local_heads=local_heads, head_dim=head_dim)


def can_use_fused_dcp_exchange(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    comm_group,
) -> bool:
    """Side-effect-free check for dispatching a call to the fused implementation."""
    dims = _validate_fused_inputs(partial_o, partial_lse, comm_group)
    if dims is None:
        return False
    T, group_size, local_heads, head_dim = dims
    state = _cached_state(comm_group)
    if state is None:
        return False
    return (
        state.group_size == group_size
        and state.local_heads == local_heads
        and state.head_dim == head_dim
        and T <= state.max_tokens
    )


def dcp_fused_exchange(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    comm_group,
) -> torch.Tensor:
    """Run the fused CUDA-IPC exchange; inputs must pass can_use check."""
    dims = _validate_fused_inputs(partial_o, partial_lse, comm_group)
    state = _cached_state(comm_group)
    if dims is None or state is None:
        raise RuntimeError(
            "dcp_fused_exchange called without a prepared, supported exchange state"
        )
    T, group_size, local_heads, head_dim = dims
    if (
        state.group_size != group_size
        or state.local_heads != local_heads
        or state.head_dim != head_dim
        or T > state.max_tokens
    ):
        raise RuntimeError(
            "dcp_fused_exchange state does not match the current partial tensors"
        )

    out = partial_o.new_empty((T, local_heads, head_dim))
    rows = T * local_heads
    grid = (_balanced_grid(rows, state.max_grid_blocks),)
    kernel = _get_dcp_exchange_kernel()
    kernel[grid](
        partial_o,
        partial_lse,
        out,
        state.own_base,
        state.peer_ptrs,
        state.seq,
        rows,
        int(comm_group.rank_in_group),
        D=head_dim,
        H=local_heads,
        C=group_size,
        BLOCK_D=state.block_dim,
        ROWS_MAX=state.max_rows,
        VALUES_OFF=state.values_off,
        LSE_OFF=state.lse_off,
        FLAGS_OFF=state.flags_off,
        THREADS=_THREADS,
        num_warps=_THREADS // 32,
    )
    return out
