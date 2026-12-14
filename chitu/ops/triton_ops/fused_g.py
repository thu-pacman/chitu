# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def fused_g_kernel(
    a_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_ptr,
    d_inner: tl.constexpr,
    stride_a_batch: tl.constexpr,
    stride_g_batch: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused kernel for: g = -exp(A_log) * softplus(a + dt_bias)

    Args:
        a_ptr: pointer to input tensor a [batch_size, d_inner]
        A_log_ptr: pointer to A_log [d_inner]
        dt_bias_ptr: pointer to dt_bias [d_inner]
        g_ptr: pointer to output tensor g [batch_size, d_inner]
        d_inner: inner dimension
        stride_a_batch: row stride of `a`
        stride_g_batch: row stride of `g`
        BLOCK_SIZE: block size for parallel processing
    """
    pid = tl.program_id(0)

    # Calculate which batch and which elements this program handles
    blocks_per_row = tl.cdiv(d_inner, BLOCK_SIZE)
    batch_idx = pid // blocks_per_row
    block_start = (pid % blocks_per_row) * BLOCK_SIZE

    # Create offset for this block
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < d_inner

    # Load A_log and dt_bias (broadcasted across batch)
    A_log = tl.load(A_log_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    dt_bias = tl.load(dt_bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # Load a for current batch
    a_offset = batch_idx * stride_a_batch + offsets
    a = tl.load(a_ptr + a_offset, mask=mask, other=0.0).to(tl.float32)

    # Compute: -exp(A_log) * softplus(a + dt_bias)
    exp_A_log = tl.exp(A_log)

    a_plus_bias = a + dt_bias
    # Match `torch.nn.functional.softplus`'s threshold. For large inputs,
    # `float32(exp(x))` would overflow to `inf`.
    softplus_val = tl.where(
        a_plus_bias > 20.0,
        a_plus_bias,
        tl.log(1.0 + tl.exp(a_plus_bias)),
    )

    g = -exp_A_log * softplus_val

    # Store result
    g_offset = batch_idx * stride_g_batch + offsets
    tl.store(g_ptr + g_offset, g, mask=mask)


def fused_g_triton(a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """
    Triton implementation of: g = -exp(A_log) * softplus(a + dt_bias)

    Args:
        a: tensor of shape [batch_size, d_inner]
        A_log: tensor of shape [d_inner]
        dt_bias: tensor of shape [d_inner]

    Returns:
        g: tensor of shape [batch_size, d_inner]
    """
    if a.ndim != 2:
        raise ValueError(f"a must be 2D, but got shape {tuple(a.shape)}")
    if A_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError(
            f"A_log and dt_bias must be 1D, but got shapes "
            f"{tuple(A_log.shape)} and {tuple(dt_bias.shape)}"
        )

    batch_size, d_inner = a.shape
    if A_log.shape[0] != d_inner or dt_bias.shape[0] != d_inner:
        raise ValueError(
            f"A_log and dt_bias must have {d_inner} elements, but got "
            f"{A_log.shape[0]} and {dt_bias.shape[0]}"
        )

    if a.stride(-1) != 1:
        a = a.contiguous()
    A_log = A_log.contiguous()
    dt_bias = dt_bias.contiguous()

    g = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    if a.numel() == 0:
        return g

    BLOCK_SIZE = 128

    # Calculate grid size
    grid = lambda meta: (batch_size * triton.cdiv(d_inner, meta["BLOCK_SIZE"]),)

    fused_g_kernel[grid](
        a,
        A_log,
        dt_bias,
        g,
        d_inner,
        a.stride(0),
        g.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return g
