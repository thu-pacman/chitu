# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from chitu.ops.triton_ops.quant.blockfp8.convert import fast_round_scale


@triton.jit
def _quantize_activation(x, n, GROUP: tl.constexpr, FP4: tl.constexpr):
    offsets = tl.program_id(0) * 512 + tl.arange(0, 512)
    values = tl.load(x + offsets, offsets < n, other=0.0).to(tl.float32)
    values = tl.reshape(values, (512 // GROUP, GROUP))
    amax = tl.max(tl.abs(values), axis=1)
    if FP4:
        if GROUP == 16:
            # Compressed KV uses E4M3 scales. Indexer Q/K use E8M0.
            scale = (
                tl.div_rn(tl.maximum(amax, 6 * 2.0**-9), 6.0)
                .to(tl.float8e4nv)
                .to(tl.float32)
            )
        else:
            scale = fast_round_scale(tl.maximum(amax, 6 * 2.0**-126), 1.0 / 6.0)
        # Approximate division can move a tie by one ULP for E4M3 scales.
        a = tl.div_rn(tl.abs(values), scale[:, None])
        # E2M1 round-to-nearest-even, including ties at exponent boundaries.
        low = tl.where(
            a < 0.75, tl.where(a <= 0.25, 0.0, 0.5), tl.where(a <= 1.25, 1.0, 1.5)
        )
        high = tl.where(
            a < 3.5, tl.where(a <= 2.5, 2.0, 3.0), tl.where(a <= 5.0, 4.0, 6.0)
        )
        mag = tl.where(a < 1.75, low, high)
        quant = tl.where(values < 0.0, -mag, mag)
    else:
        scale = fast_round_scale(tl.maximum(amax, 1e-4), 1.0 / 448.0)
        quant = (values / scale[:, None]).to(tl.float8e4nv).to(tl.float32)
    tl.store(x + offsets, tl.reshape(quant * scale[:, None], (512,)), offsets < n)


def quantize_activation_(x: torch.Tensor, *, fp4: bool, group_size: int = 32):
    """Round-trip activations through the training format in place."""
    assert x.is_contiguous() and x.size(-1) % group_size == 0
    # Triton specializes these Python scalars as constexpr at launch.
    # pyrefly: ignore[bad-argument-type]
    _quantize_activation[(triton.cdiv(x.numel(), 512),)](x, x.numel(), group_size, fp4)


@triton.jit
def _engram_gate(
    x,
    kv,
    qw,
    kw,
    out,
    eps: tl.constexpr,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One reduction per (token, stream), independent of the verify batch.
    row = tl.program_id(0)
    token, stream = row // HC, row % HC
    col = tl.arange(0, BLOCK)
    mask = col < D
    h = tl.load(x + row * D + col, mask, 0.0).to(tl.float32)
    kv_row = kv + token * (HC + 1) * D + col
    key = tl.load(kv_row + stream * D, mask, 0.0).to(tl.float32)
    value = tl.load(kv_row + HC * D, mask, 0.0).to(tl.float32)
    wq = tl.load(qw + stream * D + col, mask, 0.0).to(tl.float32)
    wk = tl.load(kw + stream * D + col, mask, 0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, 0) / D + eps) * tl.rsqrt(
        tl.sum(key * key, 0) / D + eps
    )
    dot = tl.sum(h * (wq * wk) * key, 0) * rstd * (D**-0.5)
    mag = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    gate = tl.sigmoid(tl.where(dot < 0, -mag, mag))
    tl.store(out + row * D + col, h + gate * value, mask)


def engram_gate(x, kv, q_weight, k_weight, eps):
    n, hc, dim = x.shape
    out = torch.empty_like(x)
    _engram_gate[(n * hc,)](
        x,
        kv.contiguous(),
        q_weight,
        k_weight,
        out,
        eps,
        hc,
        dim,
        triton.next_power_of_2(dim),
    )
    return out
