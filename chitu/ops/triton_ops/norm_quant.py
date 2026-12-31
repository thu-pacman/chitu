# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm fused with block-FP8 activation quantization.

Every dense block-FP8 linear on the decode path is preceded by a standalone
`blockfp8_act_quant[_packed_ue8m0]_kernel` (~1.5-2 us at decode row counts, but
one extra graph node and one extra round trip through HBM) whose input is the
output of an RMSNorm. The norm already has the whole row in registers, so it can
emit the FP8 values and the scale itself:

    rms_norm -> [bf16] -> act_quant -> [fp8, scale] -> GEMM
      becomes
    rms_norm_fp8_quant -> [bf16 (optional), fp8, scale] -> GEMM

The BF16 normalized output is still written whenever a consumer needs it (the
MoE gate GEMM, the DeepEP dispatch, the indexer's `weights_proj`); when the FP8
GEMM is the only consumer (`q_a_layernorm` -> `wq_b_indexer_q_b`) the BF16 store
is skipped entirely.

Numerics: the quantization epilogue reads back exactly the BF16 value that is
(or would have been) stored as the normalized output, so the FP8 values and
scales are bit-identical to running `blockfp8_act_quant` on that output as a
separate kernel -- that is the invariant the unit tests pin down.

The normalization itself follows `rms_norm_kernel` with one deliberate change:
the sum of squares and the `x * inv_var` scaling are accumulated in FP32 rather
than in `compute_dtype`. The callers pass `compute_dtype=x.dtype` (BF16), and a
BF16 tree reduction over 6144 squares carries ~1% error whose exact value
depends on the reduction tree (i.e. on `num_warps`, which `rms_norm_kernel`
autotunes). FP32 accumulation is both deterministic and strictly more accurate,
and `inv_var` is a per-row *positive scalar*, so a change in it rescales a whole
row uniformly and cannot reorder anything downstream (MoE gate top-k included).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from chitu.ops.triton_ops.utils import (
    auto_retry_triton_compilation,
    to_triton_dtype,
)
from chitu.ops.triton_ops.norm import calculate_settings
from chitu.ops.triton_ops.quant.blockfp8.convert import (
    fast_round_scale,
    empty_deepgemm_packed_ue8m0_scale,
)
from chitu.quant_kwargs import BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE
from chitu.utils import ceil_div


@triton.jit
def rms_norm_fp8_quant_kernel(
    Y,  # bf16 normalized output (only written when WRITE_NORMED)
    X,
    W,
    Residual,
    Combined,  # bf16 x + residual (only written when HAS_RESIDUAL)
    Yq,  # fp8_e4m3 quantized normalized output
    S,  # fp32 block scales, [mn, sf_k] row-major (when not PACKED)
    S8,  # uint8 alias of the packed int32 UE8M0 scale buffer (when PACKED)
    stride_x: tl.constexpr,
    stride_r: tl.constexpr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    sf_k: tl.constexpr,
    packed_sf_k: tl.constexpr,
    aligned_mn: tl.constexpr,
    mn,
    compute_dtype: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    N_GROUPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    WRITE_NORMED: tl.constexpr,
    ROUND_SCALE_TO_POW2: tl.constexpr,
    PACKED: tl.constexpr,
    QUANT_EPS: tl.constexpr,
):
    """One program per row: RMSNorm the row, then block-quantize it.

    The row is held as ``[N_GROUPS, QUANT_BLOCK]`` so the per-k-block amax is a
    plain axis-1 reduction; ``N_GROUPS * QUANT_BLOCK`` is the next power of two
    at or above ``n_cols``, and groups beyond ``sf_k`` are masked off.

    Programs with ``row >= mn`` exist only when ``PACKED`` (the packed UE8M0
    scale tensor is TMA aligned to a multiple of 4 rows) and merely zero the
    alignment padding of the scale tensor, exactly as
    `blockfp8_act_quant_packed_ue8m0_kernel` does.
    """
    row = tl.program_id(0)
    g = tl.arange(0, N_GROUPS)
    if PACKED:
        # element (row, pk) of the int32 scale tensor lives at
        # `pk * aligned_mn + row`; byte `lane` of it is k-block `4 * pk + lane`.
        s8_offs = ((g // 4) * aligned_mn + row) * 4 + (g % 4)
        s8_store_mask = g < packed_sf_k * 4

    if row >= mn:
        # Padding row of the packed scale tensor: zero its exponent bytes.
        if PACKED:
            tl.store(S8 + s8_offs, (g * 0).to(tl.uint8), mask=s8_store_mask)
        return

    offs = g[:, None] * QUANT_BLOCK + tl.arange(0, QUANT_BLOCK)[None, :]
    mask = offs < n_cols

    # ---- RMSNorm (`rms_norm_kernel`, except that the sum of squares and the
    # `x * inv_var` scaling are accumulated in FP32 instead of `compute_dtype`;
    # `inv_var` is a per-row positive scalar, so this only makes the result more
    # accurate and cannot reorder anything downstream) ----
    x_row = tl.load(X + row * stride_x + offs, mask=mask, other=0)
    if HAS_RESIDUAL:
        r_row = tl.load(Residual + row * stride_r + offs, mask=mask, other=0)
        x_row += r_row
        tl.store(Combined + row * n_cols + offs, x_row, mask=mask)

    x_row = x_row.to(compute_dtype).to(tl.float32)
    w_row = tl.load(W + offs, mask=mask, other=0)

    sq = x_row * x_row
    row_var = tl.sum(tl.sum(sq, axis=1), axis=0) / n_cols
    inv_var = tl.math.rsqrt(row_var + eps)
    normed = (x_row * inv_var).to(w_row.dtype)  # Be consistent with impl="ref"
    # The unfused path stores `normed * W_row` into a tensor of X's dtype, so
    # apply that conversion here to quantize the exact same bits.
    output = (normed * w_row).to(X.dtype.element_ty)
    if WRITE_NORMED:
        tl.store(Y + row * n_cols + offs, output, mask=mask)

    # ---- block-FP8 quantization of the very same values ----
    xq = output.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(xq), axis=1), QUANT_EPS)
    if ROUND_SCALE_TO_POW2:
        s = fast_round_scale(amax, 1.0 / 448.0)
    else:
        s = amax / 448.0
    tl.store(
        Yq + row * n_cols + offs,
        (xq / s[:, None]).to(Yq.dtype.element_ty),
        mask=mask,
    )

    if PACKED:
        # UE8M0 = the FP32 exponent field of a power-of-two scale (the sign bit
        # is always 0 here, so an arithmetic shift yields the exponent directly)
        exponent = tl.cast(s, tl.int32, bitcast=True) >> 23
        exponent = tl.where(g < sf_k, exponent, 0)
        tl.store(S8 + s8_offs, exponent.to(tl.uint8), mask=s8_store_mask)
    else:
        tl.store(S + row * sf_k + g, s, mask=g < sf_k)


def rms_norm_fp8_quant_supported(
    x_shape,
    *,
    block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    packed_ue8m0: bool,
) -> bool:
    """Whether `rms_norm_fp8_quant_triton` can handle this shape."""
    if len(x_shape) != 2:
        return False
    n_cols = int(x_shape[-1])
    if n_cols <= 0 or n_cols % block_size != 0:
        return False
    try:
        BLOCK_SIZE, _ = calculate_settings(n_cols)
    except RuntimeError:
        return False
    n_groups = BLOCK_SIZE // block_size
    sf_k = n_cols // block_size
    if n_groups < 4 or n_groups & (n_groups - 1) != 0:
        return False
    if packed_ue8m0 and ceil_div(sf_k, 4) * 4 > n_groups:
        return False
    return True


@auto_retry_triton_compilation
def rms_norm_fp8_quant_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
    eps: float,
    compute_dtype: torch.dtype,
    block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    round_scale_to_pow2: bool = True,
    packed_ue8m0: bool = True,
    want_normed: bool = True,
    quant_eps: float = 1e-4,
):
    """RMSNorm (optionally with a residual add) fused with block-FP8 quant.

    Returns ``(combined, normed, y_fp8, y_scale)``. ``combined`` is None when no
    residual was given, ``normed`` is None when ``want_normed`` is False.
    """
    assert x.dim() == 2, "fused norm+quant handles 2D activations only"
    assert x.stride(-1) == 1, "fused norm+quant needs a row-contiguous input"
    assert weight.is_contiguous()
    if packed_ue8m0 and not round_scale_to_pow2:
        raise ValueError(
            "packed_ue8m0 scales require round_scale_to_pow2=True (UE8M0 stores "
            "only the exponent of the scale)"
        )

    mn, n_cols = x.shape
    assert n_cols % block_size == 0
    sf_k = n_cols // block_size
    packed_sf_k = ceil_div(sf_k, 4)

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    n_groups = BLOCK_SIZE // block_size
    assert n_groups >= 1 and (n_groups & (n_groups - 1)) == 0
    if packed_ue8m0:
        assert packed_sf_k * 4 <= n_groups, (
            f"hidden size {n_cols} is too small for the fused packed-UE8M0 store "
            f"({packed_sf_k * 4} > {n_groups})"
        )

    normed = (
        torch.empty(mn, n_cols, dtype=x.dtype, device=x.device) if want_normed else None
    )
    combined = (
        torch.empty(mn, n_cols, dtype=x.dtype, device=x.device)
        if residual is not None
        else None
    )
    y = torch.empty(mn, n_cols, dtype=torch.float8_e4m3fn, device=x.device)

    if packed_ue8m0:
        s, s8, aligned_mn = empty_deepgemm_packed_ue8m0_scale(mn, sf_k, device=x.device)
        s_fp32 = None
    else:
        s = s_fp32 = torch.empty(mn, sf_k, dtype=torch.float32, device=x.device)
        s8 = None
        aligned_mn = mn

    if mn == 0:
        return combined, normed, y, s

    if residual is not None:
        assert residual.shape == x.shape and residual.stride(-1) == 1

    rms_norm_fp8_quant_kernel[(aligned_mn,)](
        normed,
        x,
        weight,
        residual,
        combined,
        y,
        s_fp32,
        s8,
        stride_x=x.stride(0),
        stride_r=residual.stride(0) if residual is not None else 0,
        n_cols=n_cols,
        eps=eps,
        sf_k=sf_k,
        packed_sf_k=packed_sf_k,
        aligned_mn=aligned_mn,
        mn=mn,
        compute_dtype=to_triton_dtype(compute_dtype),
        QUANT_BLOCK=block_size,
        N_GROUPS=n_groups,
        HAS_RESIDUAL=residual is not None,
        WRITE_NORMED=want_normed,
        ROUND_SCALE_TO_POW2=round_scale_to_pow2,
        PACKED=packed_ue8m0,
        QUANT_EPS=quant_eps,
        num_warps=num_warps,
    )
    return combined, normed, y, s
