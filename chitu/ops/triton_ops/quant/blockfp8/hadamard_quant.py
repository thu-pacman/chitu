# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""
Fused Hadamard transform and block-FP8 activation quantization (decode).

The DSA indexer used to spend four launches per full-indexer layer on turning the
RoPE'd Q and K into the (fp8, scale) pair ``fp8_paged_mqa_logits`` consumes::

    q_rot = fast_hadamard_transform(q_rot, scale=d**-0.5)   # kernel 1
    k_rot = fast_hadamard_transform(k_rot, scale=d**-0.5)   # kernel 2
    q_fp8, q_scale = blockfp8_act_quant(q_rot)              # kernel 3
    k_fp8, k_scale = blockfp8_act_quant(k_rot)              # kernel 4

``hadamard_blockfp8_act_quant`` does the Walsh-Hadamard transform and the
block-FP8 activation quantisation in one launch (two per layer instead of four),
and it does not depend on the optional ``fast_hadamard_transform`` extension,
which is missing from some images.

The transform is expressed as one ``tl.dot`` against the +-1 Sylvester matrix
(``H[i, j] = (-1) ** popcount(i & j)``, the same matrix ``scipy.linalg.hadamard``
builds and the same natural/Walsh order ``fast_hadamard_transform`` uses). At
``head_dim = 128`` that is a 128x128 tensor-core multiply of an exactly
representable +-1 operand, so the result matches an FP32 butterfly to within
FP32 accumulation order.

The epilogue also multiplies the emitted scale by ``scale_mul``. The indexer
never uses Q's activation scale to dequantize Q -- it folds it into the
``weights`` vector instead -- so pushing ``n_heads**-0.5 * softmax_scale`` into
this kernel's epilogue removes two more elementwise launches per layer.

Everything here is CUDA-graph capturable: static shapes, no host sync, no
data-dependent control flow.
"""

import functools

import torch
import triton
import triton.language as tl

from chitu.ops.triton_ops.utils import auto_retry_triton_compilation

# Largest transform width we build a matrix for. `index_head_dim` is 128 on every
# DSA model we run; above 256 the [D, D] operand stops fitting comfortably in
# registers/shared memory.
_MAX_HADAMARD_DIM = 256
# `tl.dot` requires all three dimensions to be at least 16.
_MIN_DOT_DIM = 16


@functools.lru_cache(maxsize=8)
def _hadamard_matrix(dim: int, dtype: torch.dtype, device: str) -> torch.Tensor:
    """The natural-order (Sylvester) Hadamard matrix, as +-1 in `dtype`.

    Built from bit parity instead of scipy so this kernel has no optional
    dependency. The matrix is symmetric, so `x @ H` and `F.linear(x, H)` agree.
    """
    idx = torch.arange(dim, device=device, dtype=torch.int64)
    conj = idx[:, None] & idx[None, :]
    parity = torch.zeros_like(conj)
    bits = max(1, dim.bit_length())
    for b in range(bits):
        parity = parity ^ ((conj >> b) & 1)
    return (1 - 2 * parity).to(dtype).contiguous()


# SPDX-SnippetBegin
# SPDX-License-Identifier: MIT
# SPDX-SnippetCopyrightText: 2023 DeepSeek
# SPDX-SnippetCopyrightText: 2026 Qingcheng.AI
# SDPX-SnippetName: Fast ue8m0 scale rounding
@triton.jit
def _fast_log2_ceil(x):
    bits_x = tl.cast(x, tl.uint32, bitcast=True)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    return tl.cast(exp_x - 127 + tl.where(man_bits != 0, 1, 0), tl.int32)


@triton.jit
def _fast_pow2(x):
    bits_x = (x + 127) << 23
    return tl.cast(bits_x, tl.float32, bitcast=True)


@triton.jit
def _fast_round_scale(amax, fp8_max_inv):
    return _fast_pow2(_fast_log2_ceil(amax * fp8_max_inv))


# SPDX-SnippetEnd


@triton.jit
def _hadamard_blockfp8_act_quant_kernel(
    x_ptr,
    h_ptr,
    y_ptr,
    s_ptr,
    m_rows,
    stride_x_outer,
    stride_x_inner,
    D: tl.constexpr,
    N_INNER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HADAMARD_SCALE: tl.constexpr,
    SCALE_MUL: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_IS_UE8M0: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < m_rows

    # `x` may be a column slice of a wider projection output, so its leading
    # dimensions are addressed separately instead of being flattened.
    x_off = (offs_m // N_INNER) * stride_x_outer + (offs_m % N_INNER) * stride_x_inner

    # The +-1 Sylvester matrix is a cached constant, so it is loaded before the
    # producer-written activation.
    h = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
    x = tl.load(
        x_ptr + x_off[:, None] + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    acc = tl.dot(x, h) * HADAMARD_SCALE

    amax = tl.maximum(tl.max(tl.abs(acc), axis=1), EPS)
    if SCALE_IS_UE8M0:
        s = _fast_round_scale(amax, 1.0 / 448.0)
    else:
        s = amax / 448.0

    y = acc / s[:, None]
    tl.store(
        y_ptr + offs_m[:, None] * D + offs_d[None, :],
        y.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    tl.store(s_ptr + offs_m, s * SCALE_MUL, mask=mask_m)


def hadamard_blockfp8_act_quant_supported(
    x: torch.Tensor, *, block_size: int = 128
) -> bool:
    """Whether :func:`hadamard_blockfp8_act_quant` can handle this input."""
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    dim = x.shape[-1]
    if dim != block_size:
        # One scale per transformed row keeps the epilogue a single reduction.
        return False
    if dim < _MIN_DOT_DIM or dim > _MAX_HADAMARD_DIM or (dim & (dim - 1)) != 0:
        return False
    if x.dim() not in (2, 3):
        return False
    # The last dimension must be dense; the leading ones may be strided (the
    # indexer's Q is a column slice of the merged `wq_b_indexer_q_b` output).
    if x.stride(-1) != 1:
        return False
    return True


@auto_retry_triton_compilation
def hadamard_blockfp8_act_quant(
    x: torch.Tensor,
    *,
    hadamard_scale: float,
    block_size: int = 128,
    scale_mul: float = 1.0,
    eps: float = 1e-4,
    round_scale_to_pow2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`blockfp8_act_quant(hadamard_transform(x, hadamard_scale))`, fused.

    Args:
        x: `[s, D]` or `[s, h, D]` BF16/FP16 activation with `D == block_size`, a
            power of two, and a dense last dimension. The leading dimensions may
            be strided (the indexer's Q is a column slice of the merged
            `wq_b_indexer_q_b` output).
        hadamard_scale: the transform's normalisation (`D**-0.5` for the DSA
            indexer, matching `Indexer._rotate_activation`).
        scale_mul: extra constant folded into the returned scale. The DSA indexer
            uses it to carry `n_heads**-0.5 * softmax_scale` for Q, which the
            index score multiplies into `weights` anyway.
        eps / round_scale_to_pow2: same meaning as `blockfp8_act_quant`.

    Returns:
        `(y, s)` with `y` FP8-e4m3 of `x`'s shape and `s` FP32 of shape
        `x.shape[:-1] + (1,)` -- exactly `blockfp8_act_quant`'s layout for a
        `D == block_size` input.
    """
    assert hadamard_blockfp8_act_quant_supported(x, block_size=block_size)
    dim = x.shape[-1]
    if x.dim() == 2:
        n_inner, stride_outer, stride_inner = 1, x.stride(0), 0
    else:
        n_inner, stride_outer, stride_inner = x.shape[1], x.stride(0), x.stride(1)
    m_rows = x.shape[0] * n_inner

    y = torch.empty(m_rows, dim, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(m_rows, dtype=torch.float32, device=x.device)

    if m_rows != 0:
        h = _hadamard_matrix(dim, x.dtype, x.device)
        block_m = max(_MIN_DOT_DIM, min(64, triton.next_power_of_2(m_rows)))
        grid = (triton.cdiv(m_rows, block_m),)
        _hadamard_blockfp8_act_quant_kernel[grid](
            x,
            h,
            y,
            s,
            m_rows,
            stride_outer,
            stride_inner,
            D=dim,
            N_INNER=n_inner,
            BLOCK_M=block_m,
            HADAMARD_SCALE=hadamard_scale,
            SCALE_MUL=scale_mul,
            EPS=eps,
            SCALE_IS_UE8M0=round_scale_to_pow2,
            num_warps=4,
            num_stages=2,
        )
    return y.view(x.shape), s.view(*x.shape[:-1], 1)
