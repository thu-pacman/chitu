# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import struct
from typing import Optional
import functools
import operator

import torch
import triton
import triton.language as tl

from chitu.lazy import eval_lazy, single_dispatch_lazy_tensor
from chitu.ops.activation import silu_and_mul
from chitu.ops.hadamard import hadamard_transform
from chitu.ops.triton_ops.quant.blockfp8.hadamard_quant import (
    hadamard_blockfp8_act_quant,
    hadamard_blockfp8_act_quant_supported,
)
from chitu.ops.triton_ops.utils import (
    auto_retry_triton_compilation,
    SIGNED_INT32_0x87F00000,
)
from chitu.quant_kwargs import (
    BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
)
from chitu.utils import ceil_div


def empty_deepgemm_packed_ue8m0_scale(
    mn: int,
    sf_k: int,
    *,
    num_groups: Optional[int] = None,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate a scale buffer in DeepGEMM's packed UE8M0 sfa layout.

    Returns ``(scale_view, flat_uint8_view, aligned_mn)`` where ``scale_view``
    is the (strided) INT32 tensor to hand to DeepGEMM and ``flat_uint8_view``
    aliases the whole padded storage as bytes, which is what the Triton kernels
    write into.
    """
    packed_sf_k = ceil_div(sf_k, 4)
    aligned_mn = ceil_div(mn, 4) * 4
    n_groups = 1 if num_groups is None else num_groups
    buf = torch.empty(
        n_groups * packed_sf_k * aligned_mn, dtype=torch.int32, device=device
    )
    view = buf.as_strided(
        (n_groups, mn, packed_sf_k), (packed_sf_k * aligned_mn, 1, aligned_mn)
    )
    if num_groups is None:
        view = view.squeeze(0)
    return view, buf.view(torch.uint8), aligned_mn


@triton.jit
def quant_fp8_e4m3fn_per_tensor(x_ptr, y_ptr, s_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.load(s_ptr).to(tl.float32)
    y = x / s
    y = tl.maximum(tl.minimum(y, 448.0), -448.0)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m)


@single_dispatch_lazy_tensor
@auto_retry_triton_compilation
def fp8_e4m3fn_quant_per_tensor_triton(
    x: torch.Tensor,
    scale: torch.Tensor,
    *,
    BLOCK: int = 2048,
) -> torch.Tensor:
    """
    Args:
      x: tensor to be quantized (fp16/bf16/fp32).
      scale: float32 tensor with shape [1]. Defines the per-tensor scale `s`.

    Returns:
      y: tensor with dtype torch.float8_e4m3fn and same shape as x.
    """
    assert x.is_cuda
    assert scale.is_cuda and scale.dtype == torch.float32 and scale.numel() == 1
    x_flatten = x.contiguous().view(-1)
    n = x_flatten.numel()
    y = torch.empty(n, device=x.device, dtype=torch.float8_e4m3fn)
    quant_fp8_e4m3fn_per_tensor[(triton.cdiv(n, BLOCK),)](
        x_flatten, y, scale, n, BLOCK=BLOCK
    )
    return y.view_as(x)


@single_dispatch_lazy_tensor
@auto_retry_triton_compilation
def blockfp8_act_quant_triton(
    x: torch.Tensor,
    *,
    scale_block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    round_scale_to_pow2: bool = False,
    packed_ue8m0: bool = False,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantizes the input tensor `x` using block-wise quantization.

    Args:
        x (torch.Tensor): The input tensor to be quantized. Must be contiguous and its last
            dimension size must be divisible by the K-axis scale block size.
        scale_block_size (int, optional): The K-axis block size of the act scales.
            Defaults to 128.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - The quantized tensor with dtype `torch.float8_e4m3fn`.
            - A tensor of scaling factors with dtype `torch.float32`.
    """

    assert (
        x.shape[-1] % scale_block_size == 0
    ), f"Last dimension size must be divisible by the scale block size ({scale_block_size})"

    if packed_ue8m0:
        return _blockfp8_act_quant_packed_ue8m0_triton(
            x,
            block_size=scale_block_size,
            round_scale_to_pow2=round_scale_to_pow2,
            eps=eps,
        )

    y = torch.empty(*x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(
        *x.shape[:-1],
        x.shape[-1] // scale_block_size,
        dtype=torch.float32,
        device=x.device,
    )

    if x.numel() >= 2147483648:
        INDEX_DTYPE = tl.int64
    else:
        INDEX_DTYPE = tl.int32

    grid = lambda meta: (
        functools.reduce(operator.mul, x.shape[:-1], 1),
        triton.cdiv(x.shape[-1], meta["BLOCK_SIZE"]),
    )
    blockfp8_act_quant_kernel[grid](
        x,
        y,
        s,
        stride_x0=x.view(-1, x.shape[-1]).stride(0),
        stride_y0=y.view(-1, y.shape[-1]).stride(0),
        hidden_dim=x.shape[-1],
        BLOCK_SIZE=scale_block_size,
        SCALE_IS_UE8M0=round_scale_to_pow2,
        EPS=eps,
        INDEX_DTYPE=INDEX_DTYPE,
    )
    return y, s


@blockfp8_act_quant_triton.register
def _(
    x: silu_and_mul.lazy_tensor_type(),
    *,
    scale_block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    round_scale_to_pow2: bool = False,
    packed_ue8m0: bool = False,
    eps: float = 1e-4,
):
    from chitu.ops import silu_and_mul_and_blockfp8_act_quant

    return silu_and_mul_and_blockfp8_act_quant(
        x.kwargs["x"],
        expert_n_tokens=x.kwargs.get("expert_n_tokens"),
        swiglu_limit=x.kwargs.get("swiglu_limit"),
        swiglu_alpha=x.kwargs.get("swiglu_alpha"),
        swiglu_beta=x.kwargs.get("swiglu_beta"),
        scale_block_size=scale_block_size,
        round_scale_to_pow2=round_scale_to_pow2,
        packed_ue8m0=packed_ue8m0,
        eps=eps,
        impl="triton",
    )


@blockfp8_act_quant_triton.register
def _(
    x: hadamard_transform.lazy_tensor_type(),
    *,
    scale_block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    round_scale_to_pow2: bool = False,
    packed_ue8m0: bool = False,
    eps: float = 1e-4,
):
    raw = x.kwargs["x"]
    # The fused kernel reads the original rows and emits one FP32 scale per row.
    # A view of the transform can change the rows that quantization must process.
    if (
        x.kwargs["impl"] == "auto"
        and not packed_ue8m0
        and tuple(x.result_view_shape) == raw.shape
        and hadamard_blockfp8_act_quant_supported(raw, block_size=scale_block_size)
    ):
        return hadamard_blockfp8_act_quant(
            raw,
            hadamard_scale=x.kwargs["scale"],
            block_size=scale_block_size,
            round_scale_to_pow2=round_scale_to_pow2,
            eps=eps,
        )
    return blockfp8_act_quant_triton(
        eval_lazy(x),
        scale_block_size=scale_block_size,
        round_scale_to_pow2=round_scale_to_pow2,
        packed_ue8m0=packed_ue8m0,
        eps=eps,
    )


# SPDX-SnippetBegin
# SPDX-License-Identifier: MIT
# SPDX-SnippetCopyrightText: 2023 DeepSeek
# SPDX-SnippetCopyrightText: 2026 Qingcheng.AI
# SDPX—SnippetName: Fast ue8m0 scale rounding
#
# Translated to Triton by Qingcheng.AI, from TileLang implementation by DeepSeek
@triton.jit
def fast_log2_ceil(x):
    bits_x = tl.cast(x, tl.uint32, bitcast=True)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    return tl.cast(exp_x - 127 + tl.where(man_bits != 0, 1, 0), tl.int32)


@triton.jit
def fast_pow2(x):
    bits_x = (x + 127) << 23
    return tl.cast(bits_x, tl.float32, bitcast=True)


@triton.jit
def fast_round_scale(amax, fp8_max_inv):
    return fast_pow2(fast_log2_ceil(amax * fp8_max_inv))


# SPDX-SnippetEnd


@triton.jit
def blockfp8_act_quant_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    stride_x0,
    stride_y0,
    hidden_dim,
    BLOCK_SIZE: tl.constexpr,
    SCALE_IS_UE8M0: tl.constexpr,
    EPS: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
):
    """
    Quantizes the input tensor `x_ptr` and stores the result in `y_ptr` and the scaling factor in `s_ptr`.

    Args:
        x_ptr (triton.Pointer): Pointer to the input tensor.
        y_ptr (triton.Pointer): Pointer to the output tensor where quantized values will be stored.
        s_ptr (triton.Pointer): Pointer to the output tensor where scaling factors will be stored.
        BLOCK_SIZE (tl.constexpr): The size of the block to be processed by each program instance.

    Returns:
        None
    """

    row_id = tl.program_id(axis=0)
    block_id = tl.program_id(axis=1)

    x_offs = (
        tl.cast(row_id, INDEX_DTYPE) * stride_x0
        + tl.cast(block_id, INDEX_DTYPE) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )
    y_offs = (
        tl.cast(row_id, INDEX_DTYPE) * stride_y0
        + tl.cast(block_id, INDEX_DTYPE) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )
    s_offs = row_id * (hidden_dim // BLOCK_SIZE) + block_id

    x = tl.load(x_ptr + x_offs).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x)), EPS)
    if SCALE_IS_UE8M0:
        s = fast_round_scale(s, 1.0 / 448.0)
    else:
        s /= 448.0
    y = x / s
    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + y_offs, y)
    tl.store(s_ptr + s_offs, s)


@triton.jit
def blockfp8_act_quant_packed_ue8m0_kernel(
    x_ptr,
    y_ptr,
    s8_ptr,  # uint8 alias of the packed int32 scale buffer
    stride_xg,
    stride_xm,
    stride_yg,
    stride_ym,
    stride_sg,  # in int32 elements: packed_sf_k * aligned_mn
    stride_sk,  # in int32 elements: aligned_mn
    mn,
    sf_k,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
):
    """Block-quantize `x` and emit DeepGEMM's packed UE8M0 scale layout.

    One program handles the 4 consecutive k-blocks that share one packed int32
    scale element, for one row. Programs with ``row >= mn`` only zero the TMA
    alignment padding rows of the scale tensor.
    """
    row = tl.program_id(axis=0)
    pk = tl.program_id(axis=1)
    g = tl.program_id(axis=2)

    lanes = tl.arange(0, 4)
    s8_offs = (
        tl.cast(
            tl.cast(g, INDEX_DTYPE) * stride_sg
            + tl.cast(pk, INDEX_DTYPE) * stride_sk
            + tl.cast(row, INDEX_DTYPE),
            INDEX_DTYPE,
        )
        * 4
        + lanes
    )

    if row < mn:
        k_ids = pk * 4 + lanes
        valid = k_ids < sf_k
        blk_offs = (
            tl.cast(k_ids, INDEX_DTYPE)[:, None] * BLOCK_SIZE
            + tl.arange(0, BLOCK_SIZE)[None, :]
        )
        x_offs = (
            tl.cast(g, INDEX_DTYPE) * stride_xg
            + tl.cast(row, INDEX_DTYPE) * stride_xm
            + blk_offs
        )
        y_offs = (
            tl.cast(g, INDEX_DTYPE) * stride_yg
            + tl.cast(row, INDEX_DTYPE) * stride_ym
            + blk_offs
        )
        x = tl.load(x_ptr + x_offs, mask=valid[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), EPS)
        s = fast_round_scale(amax, 1.0 / 448.0)
        y = (x / s[:, None]).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + y_offs, y, mask=valid[:, None])
        # UE8M0 = the FP32 exponent field of a power-of-two scale (the sign bit
        # is always 0 here, so an arithmetic shift yields the exponent directly)
        exponent = tl.cast(s, tl.int32, bitcast=True) >> 23
        exponent = tl.where(valid, exponent, 0)
        tl.store(s8_ptr + s8_offs, exponent.to(tl.uint8))
    else:
        tl.store(s8_ptr + s8_offs, (lanes * 0).to(tl.uint8))


def _blockfp8_act_quant_packed_ue8m0_triton(
    x: torch.Tensor,
    *,
    block_size: int,
    round_scale_to_pow2: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not round_scale_to_pow2:
        raise ValueError(
            "packed_ue8m0 scales require round_scale_to_pow2=True (UE8M0 stores "
            "only the exponent of the scale)"
        )
    assert x.dim() in (2, 3), "packed UE8M0 scales support 2D or 3D activations"
    assert x.stride(-1) == 1, "Input tensor must be contiguous in the last dimension"

    num_groups = None if x.dim() == 2 else x.shape[0]
    mn, hidden_dim = x.shape[-2], x.shape[-1]
    sf_k = hidden_dim // block_size

    y = torch.empty(*x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    s, s8, aligned_mn = empty_deepgemm_packed_ue8m0_scale(
        mn, sf_k, num_groups=num_groups, device=x.device
    )
    packed_sf_k = ceil_div(sf_k, 4)

    if x.numel() >= 2147483648 or y.numel() >= 2147483648:
        INDEX_DTYPE = tl.int64
    else:
        INDEX_DTYPE = tl.int32

    grid = (aligned_mn, packed_sf_k, 1 if num_groups is None else num_groups)
    blockfp8_act_quant_packed_ue8m0_kernel[grid](
        x,
        y,
        s8,
        stride_xg=x.stride(0) if x.dim() == 3 else 0,
        stride_xm=x.stride(-2),
        stride_yg=y.stride(0) if y.dim() == 3 else 0,
        stride_ym=y.stride(-2),
        stride_sg=packed_sf_k * aligned_mn,
        stride_sk=aligned_mn,
        mn=mn,
        sf_k=sf_k,
        BLOCK_SIZE=block_size,
        EPS=eps,
        INDEX_DTYPE=INDEX_DTYPE,
    )
    return y, s


@auto_retry_triton_compilation
def silu_and_mul_and_blockfp8_act_quant_triton(
    x: torch.Tensor,
    *,
    expert_n_tokens: Optional[torch.Tensor] = None,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    scale_block_size: int = BLOCKFP8_DEFAULT_ACT_SCALE_BLOCK_SIZE,
    round_scale_to_pow2: bool = False,
    packed_ue8m0: bool = False,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (swiglu_alpha is None) != (swiglu_beta is None):
        raise ValueError("swiglu_alpha and swiglu_beta must be specified together")
    is_swiglu_oai = swiglu_alpha is not None
    if packed_ue8m0 and not round_scale_to_pow2:
        raise ValueError(
            "packed_ue8m0 scales require round_scale_to_pow2=True (UE8M0 stores "
            "only the exponent of the scale)"
        )

    if expert_n_tokens is not None:
        assert x.shape[-1] % (2 * scale_block_size) == 0
        output = torch.empty(
            *x.shape[:-1], x.shape[-1] // 2, dtype=torch.float8_e4m3fn, device=x.device
        )
        if packed_ue8m0:
            assert x.dim() == 3, "Masked SiLU+quant expects [E, M, 2 * N]"
            output_scale, output_scale_u8, aligned_mn = (
                empty_deepgemm_packed_ue8m0_scale(
                    x.shape[1],
                    x.shape[-1] // 2 // scale_block_size,
                    num_groups=x.shape[0],
                    device=x.device,
                )
            )
        else:
            output_scale = torch.empty(
                *x.shape[:-1],
                x.shape[-1] // 2 // scale_block_size,
                dtype=torch.float32,
                device=x.device,
            )
            output_scale_u8, aligned_mn = None, 0
        silu_and_mul_and_blockfp8_act_quant_with_expert_mask(
            x,
            output,
            output_scale,
            scale_block_size,
            expert_n_tokens,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            scale_ue8m0=round_scale_to_pow2,
            eps=eps,
            packed_output_scale_u8=output_scale_u8,
            packed_aligned_mn=aligned_mn,
        )
        return output, output_scale

    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert (
        x.size(-1) % (2 * scale_block_size) == 0
    ), f"Last dimension size must be divisible by the scale block size ({scale_block_size})"

    if packed_ue8m0:
        return _silu_and_mul_and_blockfp8_act_quant_packed_ue8m0_triton(
            x,
            block_size=scale_block_size,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            eps=eps,
        )

    y = torch.empty(
        *x.shape[:-1], x.shape[-1] // 2, dtype=torch.float8_e4m3fn, device=x.device
    )
    s = torch.empty(
        *x.shape[:-1],
        x.shape[-1] // (2 * scale_block_size),
        dtype=torch.float32,
        device=x.device,
    )

    if x.numel() >= 2147483648:
        INDEX_DTYPE = tl.int64
    else:
        INDEX_DTYPE = tl.int32

    grid = lambda meta: (triton.cdiv(y.numel(), meta["BLOCK_SIZE"]),)
    silu_and_mul_and_blockfp8_act_quant_kernel[grid](
        x,
        y,
        s,
        HIDDEN_DIM=y.size(-1),
        BLOCK_SIZE=scale_block_size,
        SCALE_IS_UE8M0=round_scale_to_pow2,
        EPS=eps,
        INDEX_DTYPE=INDEX_DTYPE,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None,
        SWIGLU_LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        HAS_SWIGLU_OAI=is_swiglu_oai,
        SWIGLU_ALPHA=float(swiglu_alpha) if is_swiglu_oai else 0.0,
        SWIGLU_BETA=float(swiglu_beta) if is_swiglu_oai else 0.0,
    )
    return y, s


@triton.jit
def silu_and_mul_and_blockfp8_act_quant_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SCALE_IS_UE8M0: tl.constexpr,
    EPS: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_SWIGLU_OAI: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_BETA: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    dim_id = pid // (HIDDEN_DIM // BLOCK_SIZE)
    blk_id_in_dim = pid % (HIDDEN_DIM // BLOCK_SIZE)
    x1_offs = (
        tl.cast(dim_id * 2, INDEX_DTYPE) * HIDDEN_DIM
        + tl.cast(blk_id_in_dim, INDEX_DTYPE) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )
    x2_offs = (
        tl.cast(dim_id * 2 + 1, INDEX_DTYPE) * HIDDEN_DIM
        + tl.cast(blk_id_in_dim, INDEX_DTYPE) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )
    y_offs = tl.cast(pid, INDEX_DTYPE) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x1 = tl.load(x_ptr + x1_offs).to(tl.float32)
    x2 = tl.load(x_ptr + x2_offs).to(tl.float32)

    x1_fp32 = x1.to(tl.float32)
    x2_fp32 = x2.to(tl.float32)
    if HAS_SWIGLU_LIMIT:
        x1_fp32 = tl.minimum(x1_fp32, SWIGLU_LIMIT)
        x2_fp32 = tl.minimum(tl.maximum(x2_fp32, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    if HAS_SWIGLU_OAI:
        sig = 1.0 / (1.0 + tl.exp(-SWIGLU_ALPHA * x1_fp32))
        x = (x1_fp32 * sig * (x2_fp32 + SWIGLU_BETA)).to(x1.dtype)
    else:
        silu_x1_fp32 = x1_fp32 / (1 + tl.exp(-1 * x1_fp32))
        silu_x1 = silu_x1_fp32.to(x1.dtype)
        x = silu_x1 * x2_fp32.to(x2.dtype)

    s = tl.maximum(tl.max(tl.abs(x)), EPS)
    if SCALE_IS_UE8M0:
        s = fast_round_scale(s, 1.0 / 448.0)
    else:
        s /= 448.0
    y = x / s
    y = y.to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + y_offs, y)
    tl.store(s_ptr + pid, s)


@triton.jit
def silu_and_mul_and_blockfp8_act_quant_packed_ue8m0_kernel(
    x_ptr,
    y_ptr,
    s8_ptr,  # uint8 alias of the packed int32 scale buffer
    mn,
    sf_k,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED_MN,
    EPS: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_SWIGLU_OAI: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_BETA: tl.constexpr,
):
    """Fused SiLU+mul+quant emitting DeepGEMM's packed UE8M0 scale layout."""
    row = tl.program_id(axis=0)
    pk = tl.program_id(axis=1)

    lanes = tl.arange(0, 4)
    s8_offs = (
        tl.cast(pk, INDEX_DTYPE) * ALIGNED_MN + tl.cast(row, INDEX_DTYPE)
    ) * 4 + lanes

    if row < mn:
        k_ids = pk * 4 + lanes
        valid = k_ids < sf_k
        blk_offs = (
            tl.cast(k_ids, INDEX_DTYPE)[:, None] * BLOCK_SIZE
            + tl.arange(0, BLOCK_SIZE)[None, :]
        )
        x1_offs = tl.cast(row, INDEX_DTYPE) * (2 * HIDDEN_DIM) + blk_offs
        x2_offs = x1_offs + HIDDEN_DIM
        y_offs = tl.cast(row, INDEX_DTYPE) * HIDDEN_DIM + blk_offs

        x1 = tl.load(x_ptr + x1_offs, mask=valid[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x2_offs, mask=valid[:, None], other=0.0).to(tl.float32)
        x1_fp32 = x1.to(tl.float32)
        x2_fp32 = x2.to(tl.float32)
        if HAS_SWIGLU_LIMIT:
            x1_fp32 = tl.minimum(x1_fp32, SWIGLU_LIMIT)
            x2_fp32 = tl.minimum(tl.maximum(x2_fp32, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        if HAS_SWIGLU_OAI:
            sig = 1.0 / (1.0 + tl.exp(-SWIGLU_ALPHA * x1_fp32))
            x = (x1_fp32 * sig * (x2_fp32 + SWIGLU_BETA)).to(x1.dtype)
        else:
            silu_x1_fp32 = x1_fp32 / (1 + tl.exp(-1 * x1_fp32))
            silu_x1 = silu_x1_fp32.to(x1.dtype)
            x = silu_x1 * x2_fp32.to(x2.dtype)

        amax = tl.maximum(tl.max(tl.abs(x), axis=1), EPS)
        s = fast_round_scale(amax, 1.0 / 448.0)
        y = (x / s[:, None]).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + y_offs, y, mask=valid[:, None])
        exponent = tl.cast(s, tl.int32, bitcast=True) >> 23
        exponent = tl.where(valid, exponent, 0)
        tl.store(s8_ptr + s8_offs, exponent.to(tl.uint8))
    else:
        tl.store(s8_ptr + s8_offs, (lanes * 0).to(tl.uint8))


def _silu_and_mul_and_blockfp8_act_quant_packed_ue8m0_triton(
    x: torch.Tensor,
    *,
    block_size: int,
    swiglu_limit: Optional[float],
    swiglu_alpha: Optional[float],
    swiglu_beta: Optional[float],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_swiglu_oai = swiglu_alpha is not None
    # The packed scale layout is defined over a 2D `[mn, k]` activation, so
    # collapse the leading dimensions (the caller feeds the result to a 2D GEMM).
    x2d = x.reshape(-1, x.shape[-1])
    mn = x2d.shape[0]
    hidden_dim = x2d.shape[-1] // 2
    sf_k = hidden_dim // block_size

    y = torch.empty(mn, hidden_dim, dtype=torch.float8_e4m3fn, device=x.device)
    s, s8, aligned_mn = empty_deepgemm_packed_ue8m0_scale(mn, sf_k, device=x.device)

    if x.numel() >= 2147483648:
        INDEX_DTYPE = tl.int64
    else:
        INDEX_DTYPE = tl.int32

    grid = (aligned_mn, ceil_div(sf_k, 4))
    silu_and_mul_and_blockfp8_act_quant_packed_ue8m0_kernel[grid](
        x2d,
        y,
        s8,
        mn=mn,
        sf_k=sf_k,
        HIDDEN_DIM=hidden_dim,
        BLOCK_SIZE=block_size,
        ALIGNED_MN=aligned_mn,
        EPS=eps,
        INDEX_DTYPE=INDEX_DTYPE,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None,
        SWIGLU_LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        HAS_SWIGLU_OAI=is_swiglu_oai,
        SWIGLU_ALPHA=float(swiglu_alpha) if is_swiglu_oai else 0.0,
        SWIGLU_BETA=float(swiglu_beta) if is_swiglu_oai else 0.0,
    )
    return y, s


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: 2025 ModelTC Team
# SPDX-SnippetCopyrightText: 2025 Qingcheng.AI
# SDPX—SnippetName: The Triton implementation of silu_and_mul_post_quant_kernel
#
# The Triton implementation of silu_and_mul_post_quant_kernel is originally from ModelTC
@triton.jit
def silu_and_mul_and_blockfp8_act_quant_with_expert_mask_kernel(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    output_scale_ptr,
    stride_output_scale_0,
    stride_output_scale_1,
    stride_output_scale_2,
    masked_m_ptr,
    size_n,
    fp8_max,
    fp8_min,
    ALIGNED_MN,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    PACKED_UE8M0: tl.constexpr,
    SF_K: tl.constexpr,
    EPS: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_SWIGLU_OAI: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_BETA: tl.constexpr,
):
    expert_id = tl.program_id(2)
    token_id = tl.program_id(1)
    hidden_dim_block_index = tl.program_id(0)

    block_num_per_expert = tl.num_programs(1)

    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    stride_input_0 = tl.cast(stride_input_0, dtype=tl.int64)
    stride_output_0 = tl.cast(stride_output_0, dtype=tl.int64)
    stride_input_1 = tl.cast(stride_input_1, dtype=tl.int64)
    stride_output_1 = tl.cast(stride_output_1, dtype=tl.int64)

    offs_in_d = hidden_dim_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    input_ptr_offs = input_ptr + expert_id * stride_input_0 + offs_in_d
    output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_in_d
    if PACKED_UE8M0:
        # `output_scale_ptr` aliases DeepGEMM's packed int32 scale buffer as
        # bytes; byte `k % 4` of int32 element `[expert, token, k // 4]`.
        output_scale_offs = (
            output_scale_ptr
            + (
                tl.cast(expert_id, tl.int64) * ((SF_K + 3) // 4) * ALIGNED_MN
                + tl.cast(hidden_dim_block_index // 4, tl.int64) * ALIGNED_MN
            )
            * 4
            + (hidden_dim_block_index % 4)
        )
    else:
        output_scale_offs = (
            output_scale_ptr
            + expert_id * stride_output_scale_0
            + hidden_dim_block_index * stride_output_scale_2
        )

    for token_index in tl.range(
        token_id, token_num_cur_expert, block_num_per_expert, num_stages=NUM_STAGE
    ):
        gate = tl.load(
            input_ptr_offs + token_index * stride_input_1,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            input_ptr_offs + token_index * stride_input_1 + size_n,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        if HAS_SWIGLU_LIMIT:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.minimum(tl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        if HAS_SWIGLU_OAI:
            sig = 1.0 / (1.0 + tl.exp(-SWIGLU_ALPHA * gate))
            gate_up = (gate * sig * (up + SWIGLU_BETA)).to(input_ptr.dtype.element_ty)
        else:
            gate = gate / (1 + tl.exp(-gate))
            gate = gate.to(input_ptr.dtype.element_ty)
            gate_up = up.to(input_ptr.dtype.element_ty) * gate
        _absmax = tl.maximum(tl.max(tl.abs(gate_up)), EPS)
        output_s = _absmax / fp8_max
        if SCALE_UE8M0:
            # TODO: Use fast_round_scale
            output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
        output_q = tl.clamp(gate_up / output_s, fp8_min, fp8_max).to(
            output_ptr.dtype.element_ty
        )
        tl.store(
            output_ptr_offs + token_index * stride_output_1,
            output_q,
            mask=offs_in_d < size_n,
        )
        if PACKED_UE8M0:
            exponent = tl.cast(output_s, tl.int32, bitcast=True) >> 23
            tl.store(
                output_scale_offs + token_index * 4,
                exponent.to(tl.uint8),
            )
            if SF_K % 4 != 0:
                # Zero the unused high bytes of the last packed int32
                if hidden_dim_block_index == SF_K - 1:
                    lanes = tl.arange(0, 4)
                    tl.store(
                        output_scale_offs + token_index * 4 - (SF_K % 4 - 1) + lanes,
                        (lanes * 0).to(tl.uint8),
                        mask=lanes >= SF_K % 4,
                    )
        else:
            tl.store(
                output_scale_offs + token_index * stride_output_scale_1,
                output_s,
            )


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: 2025 SGLang Team
# SPDX-SnippetCopyrightText: 2025 Qingcheng.AI
# SDPX—SnippetName: The Triton implementation of silu_and_mul_and_blockfp8_act_quant_with_expert_mask
#
# The Triton implementation of silu_and_mul_and_blockfp8_act_quant_with_expert_mask is originally from SGLang
# (https://github.com/sgl-project/sglang/blob/v0.4.8/python/sglang/srt/layers/moe/ep_moe/kernels.py),
# licensed under Apache 2.0.
def silu_and_mul_and_blockfp8_act_quant_with_expert_mask(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    quant_group_size: int,
    masked_m: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    scale_ue8m0: bool = False,
    eps: float = 1e-4,
    packed_output_scale_u8: Optional[torch.Tensor] = None,
    packed_aligned_mn: int = 0,
):
    """
    input shape [expert_num, token_num_padded, hidden_dim]
    output shape [expert_num, token_num_padded, hidden_dim // 2], dtype fp8
    output_scale [expert_num token_num_paddded, hidden_dim // 2 // 128] dtype float32
    quant_group_size  int,
    masked_m shape [expert_num],

    When ``packed_output_scale_u8`` is given, ``output_scale`` is DeepGEMM's
    packed UE8M0 int32 view and the kernel writes the exponent bytes through the
    uint8 alias instead (see ``empty_deepgemm_packed_ue8m0_scale``).
    """
    packed_ue8m0 = packed_output_scale_u8 is not None
    if packed_ue8m0 and not scale_ue8m0:
        raise ValueError("packed UE8M0 scales require scale_ue8m0=True")
    if (swiglu_alpha is None) != (swiglu_beta is None):
        raise ValueError("swiglu_alpha and swiglu_beta must be specified together")
    is_swiglu_oai = swiglu_alpha is not None

    assert input.is_contiguous()
    assert output.dtype == torch.float8_e4m3fn
    assert output.is_contiguous()
    assert len(input.shape) == 3
    assert input.shape[0] == masked_m.shape[0]
    assert input.shape[-1] % 2 == 0

    size_n = input.shape[-1] // 2
    assert size_n % quant_group_size == 0

    expert_num = len(masked_m)

    if expert_num < 4:
        BLOCK_NUM_PER_EXPERT = 64
    else:
        BLOCK_NUM_PER_EXPERT = 32

    BLOCK_N = quant_group_size
    num_warps = 1
    NUM_STAGES = 6
    hidden_dim_split_block_num = triton.cdiv(size_n, BLOCK_N)
    assert BLOCK_N % quant_group_size == 0

    grid = (
        hidden_dim_split_block_num,
        BLOCK_NUM_PER_EXPERT,
        expert_num,
    )

    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    fp8_min = -fp8_max

    silu_and_mul_and_blockfp8_act_quant_with_expert_mask_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        packed_output_scale_u8 if packed_ue8m0 else output_scale,
        *((0, 0, 0) if packed_ue8m0 else output_scale.stride()),
        masked_m,
        size_n,
        fp8_max,
        fp8_min,
        packed_aligned_mn,
        BLOCK_N=BLOCK_N,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
        SCALE_UE8M0=scale_ue8m0,
        PACKED_UE8M0=packed_ue8m0,
        SF_K=hidden_dim_split_block_num,
        EPS=eps,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None,
        SWIGLU_LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        HAS_SWIGLU_OAI=is_swiglu_oai,
        SWIGLU_ALPHA=float(swiglu_alpha) if is_swiglu_oai else 0.0,
        SWIGLU_BETA=float(swiglu_beta) if is_swiglu_oai else 0.0,
    )


# SPDX-SnippetEnd


@auto_retry_triton_compilation
def blockfp8_weight_dequant_triton(
    x: torch.Tensor,
    s: torch.Tensor,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor.

    Args:
        x (torch.Tensor): The quantized weight tensor of shape (M, N).
        s (torch.Tensor): The scale tensor.
        scale_block_shape (list, optional): Scale block shape ``[out_blk, in_blk]``.
            Defaults to ``[128, 128]``.

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `x`.

    Raises:
        AssertionError: If `x` or `s` are not contiguous or if their dimensions are not 2.
    """
    out_blk, in_blk = scale_block_shape
    assert out_blk == in_blk, "blockfp8_weight_dequant requires square scale blocks"
    block_size = out_blk
    assert x.is_contiguous() and s.is_contiguous(), "Input tensors must be contiguous"
    assert (
        s.dim() == x.dim()
    ), "Scale tensors must have the same number of dimensions with the weight tensor"
    # The payload storage (float8 dtype or raw uint8) is a platform compatibility
    # concern; this implementation only needs the float8 view of the bytes.
    if x.dtype == torch.uint8:
        x = x.view(torch.float8_e4m3fn)
    if x.dim() == 2:
        M, N = x.size()
        B = 1
    elif x.dim() == 3:
        B, M, N = x.size()
    else:
        assert False, "Weight tensor must have 2 or 3 dimensions"
    y = torch.empty_like(x, dtype=torch.get_default_dtype())
    grid = lambda meta: (
        B,
        triton.cdiv(M, meta["BLOCK_SIZE"]),
        triton.cdiv(N, meta["BLOCK_SIZE"]),
    )
    blockfp8_weight_dequant_kernel[grid](x, s, y, M, N, BLOCK_SIZE=block_size)
    return y


@auto_retry_triton_compilation
def blockfp8_weight_dequant_emulated_triton(
    x: torch.Tensor,
    s: torch.Tensor,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor.

    Args:
        x (torch.Tensor): The quantized weight tensor of shape (M, N).
        s (torch.Tensor): The scale tensor. For square blocks ``[M/B, N/B]``; for
            MXFP8 ``[1, 32]`` blocks ``[M, N // 32]``.
        scale_block_shape (list, optional): Scale block shape ``[out_blk, in_blk]``.
            Defaults to ``[128, 128]``.

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `x`.

    Raises:
        AssertionError: If `x` or `s` are not contiguous or if their dimensions are not 2.
    """
    _, in_blk = scale_block_shape
    block_size = in_blk
    assert x.is_contiguous() and s.is_contiguous(), "Input tensors must be contiguous"
    assert (
        s.dim() == x.dim()
    ), "Scale tensors must have the same number of dimensions with the weight tensor"
    if x.dim() == 2:
        M, N = x.size()
        B = 1
    elif x.dim() == 3:
        B, M, N = x.size()
    else:
        assert False, "Weight tensor must have 2 or 3 dimensions"

    x = x.view(dtype=torch.uint8)
    if hasattr(torch, "uint32"):
        bit_reordered_x = torch.empty_like(x, dtype=torch.uint32)
    elif hasattr(torch, "int32"):
        bit_reordered_x = torch.empty_like(x, dtype=torch.int32)
    else:
        raise ValueError(
            "The current PyTorch environment supports neither the uint32 type nor the int32 type."
        )

    grid = lambda meta: (triton.cdiv(B * M * N, meta["BLOCK_SIZE"]),)
    blockfp8_weight_dequant_emulated_kernel_step_1[grid](
        x, bit_reordered_x, B * M * N, BLOCK_SIZE=block_size
    )
    bit_reordered_x = bit_reordered_x.view(dtype=torch.float32)

    # Some of our platforms only has Triton with low versions, where these is no `tl.cast`
    # which is used for initializing a constant with a given type. Therefore, we need to
    # pass `fp8_to_fp32_scale` as a constant from outside.
    fp8_to_fp32_scale = struct.unpack(">f", bytes.fromhex("7b800000"))[0]
    group_n, group_k = scale_block_shape
    n_scale_k = ceil_div(N, group_k)
    scale_is_ue8m0 = s.dtype == torch.uint8
    y = torch.empty_like(x, dtype=torch.get_default_dtype())
    grid = lambda meta: (
        B,
        triton.cdiv(M, meta["BLOCK_SIZE"]),
        triton.cdiv(N, meta["BLOCK_SIZE"]),
    )
    blockfp8_weight_dequant_emulated_kernel_step_2[grid](
        bit_reordered_x,
        s,
        y,
        M,
        N,
        n_scale_k=n_scale_k,
        group_n=group_n,
        group_k=group_k,
        SCALE_IS_UE8M0=scale_is_ue8m0,
        BLOCK_SIZE=block_size,
        fp8_to_fp32_scale=fp8_to_fp32_scale,
    )
    return y


@triton.jit
def blockfp8_weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """
    Dequantizes weights using the provided scaling factors and stores the result.

    Args:
        x_ptr (tl.pointer): Pointer to the quantized weights.
        s_ptr (tl.pointer): Pointer to the scaling factors.
        y_ptr (tl.pointer): Pointer to the output buffer for dequantized weights.
        M (int): Number of rows in the weight matrix.
        N (int): Number of columns in the weight matrix.
        BLOCK_SIZE (tl.constexpr): Size of the block for tiling.

    Returns:
        None
    """
    pid_b = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)
    n = tl.cdiv(N, BLOCK_SIZE)
    m = tl.cdiv(M, BLOCK_SIZE)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    s = tl.load(s_ptr + pid_b * m * n + pid_m * n + pid_n)
    y = x * s
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def blockfp8_weight_dequant_emulated_kernel_step_1(
    x_ptr,  # fp8 as uint8
    y_ptr,  # fp32 as uint32
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.int8, bitcast=True).to(tl.int32)  # Do signed cast to copy the sign bit
    x = (x << 20) & SIGNED_INT32_0x87F00000
    y = x.to(tl.uint32, bitcast=True)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def blockfp8_weight_dequant_emulated_kernel_step_2(
    x_ptr,  # fp32
    s_ptr,  # fp32 or uint8
    y_ptr,  # bf16
    M,
    N,
    n_scale_k: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    SCALE_IS_UE8M0: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    fp8_to_fp32_scale: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask)
    if group_n == 1:
        s_offs = (
            pid_b * M * n_scale_k
            + offs_m[:, None] * n_scale_k
            + (offs_n[None, :] // group_k)
        )
        s_raw = tl.load(s_ptr + s_offs, mask=mask)
    else:
        n = tl.cdiv(N, BLOCK_SIZE)
        m = tl.cdiv(M, BLOCK_SIZE)
        s_raw = tl.load(s_ptr + pid_b * m * n + pid_m * n + pid_n)
    if SCALE_IS_UE8M0:
        s = (s_raw.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    else:
        s = s_raw.to(tl.float32)
    y = x * (s * fp8_to_fp32_scale)
    tl.store(y_ptr + offs, y, mask=mask)
