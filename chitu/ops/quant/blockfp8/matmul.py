# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch

from chitu.lazy import single_dispatch_lazy_tensor
from chitu.native_layout import DeepGemmScale
from chitu.device_type import is_enflame, is_nvidia
from chitu.optdep import ensure_gcu_c_ops
from chitu.global_vars import get_global_args
from chitu.scale_format import ActScaleFormat, classify_act_scale
from chitu.ops.utils import make_op_dispatcher
from chitu.quant_kwargs import BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE


from chitu.optdep import triton, torch_npu, cinfer_ascendc, deep_gemm, chitu_backend

has_marlin = bool(chitu_backend) and hasattr(chitu_backend, "gptq_marlin_gemm")

if triton:
    from chitu.ops.triton_ops import (
        blockfp8_gemm_triton,
        weight_only_blockfp8_gemm_triton,
    )
if has_marlin:
    from chitu_backend import gptq_marlin_gemm


@make_op_dispatcher
def blockfp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor | DeepGemmScale,
    b: torch.Tensor,
    b_s: torch.Tensor,
    *,
    round_scale_to_pow2: bool = False,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
    impl: str = "auto",
):
    raise NotImplementedError


@blockfp8_gemm.register_auto
def _auto_blockfp8_gemm(
    *,
    round_scale_to_pow2: bool = False,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
):
    if is_enflame():
        return "gcu"
    if (
        scale_block_shape == BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE
        and deep_gemm
        and torch.get_default_dtype() == torch.bfloat16
        and (
            torch.cuda.get_device_capability()[0] == 9
            or (torch.cuda.get_device_capability()[0] == 10 and round_scale_to_pow2)
        )
    ):
        return "deep_gemm"
    if triton:
        return "triton"
    raise NotImplementedError("No supported implementation found for blockfp8_gemm")


def blockfp8_act_scale_format(
    *,
    weight_round_scale_to_pow2: bool,
    act_round_scale_to_pow2: bool,
    scale_block_shape: Optional[list[int]] = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> ActScaleFormat:
    """The storage format every consumer in this module's blockfp8 chain accepts.

    Returns `ActScaleFormat.PACKED_UE8M0` iff the SM100 DeepGEMM selection's
    conditions hold (the same conditions `_auto_blockfp8_gemm` and the MoE
    experts selection guards check): SM100, power-of-two scales on both the
    weight and the act side, 128x128 scale blocks, a BF16 default dtype, and
    DeepGEMM present. Returns `ActScaleFormat.FLOAT32` otherwise - including
    every chain that routes to the Triton kernels, which read FP32 scales
    only, and `scale_block_shape is None` (no block-quantized weights).
    Producers that must commit to a scale representation before the
    consumer runs (the dispatch-fused quantization) call this once where both
    sides' kwargs are known and publish the result.
    """
    if (
        weight_round_scale_to_pow2
        and act_round_scale_to_pow2
        and scale_block_shape is not None
        and list(scale_block_shape) == list(BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE)
        and torch.get_default_dtype() == torch.bfloat16
        and bool(deep_gemm)
        # `is_nvidia()` first: on NPU/GCU the torch.cuda compat shims report
        # `is_available() == True` but `get_device_capability() is None`.
        and is_nvidia()
        and torch.cuda.get_device_capability()[0] == 10
    ):
        return ActScaleFormat.PACKED_UE8M0
    return ActScaleFormat.FLOAT32


@blockfp8_gemm.register("deep_gemm", available=bool(deep_gemm))
def blockfp8_gemm_deep_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor | DeepGemmScale,
    b: torch.Tensor,
    b_s: torch.Tensor,
    *,
    round_scale_to_pow2: bool = False,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
):
    if scale_block_shape != BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE:
        raise NotImplementedError("deep_gemm only supports 128x128 blockfp8 scales")
    if torch.cuda.get_device_capability()[0] == 10 and not round_scale_to_pow2:
        raise NotImplementedError(
            "deep_gemm does not support round_scale_to_pow2==False on sm_10x"
        )
    if torch.get_default_dtype() != torch.bfloat16:
        raise NotImplementedError(
            f"deep_gemm only supports bfloat16 activation output, but got {torch.get_default_dtype()}"
        )

    if isinstance(b_s, DeepGemmScale):
        b_s = b_s.layout_tensor

    # `a_s` may either be FP32 block scales (DeepGEMM converts them into the
    # packed UE8M0 layout itself, one extra kernel per GEMM) or already be in
    # that layout as an INT32 tensor, which DeepGEMM passes straight through.
    # See `blockfp8_act_scale_format`.
    if isinstance(a_s, torch.Tensor) and (
        classify_act_scale(a_s) is ActScaleFormat.PACKED_UE8M0
    ):
        assert (
            torch.cuda.get_device_capability()[0] == 10
        ), "Packed UE8M0 activation scales are only supported by DeepGEMM on sm_10x"

    c = a.new_empty(*a.shape[:-1], b.shape[0], dtype=torch.get_default_dtype())
    deep_gemm.fp8_gemm_nt((a, a_s), (b.view(torch.float8_e4m3fn), b_s), c)
    return c


blockfp8_gemm.register_candidate("triton")
if triton:
    blockfp8_gemm.register("triton")(blockfp8_gemm_triton)


@blockfp8_gemm.register("gcu", available=is_enflame())
@single_dispatch_lazy_tensor
def _gcu_blockfp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor | DeepGemmScale,
    b: torch.Tensor,
    b_s: torch.Tensor,
    *,
    round_scale_to_pow2: bool = False,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """Vendor block-FP8 GEMM over the already-quantized activation + scales."""
    assert not round_scale_to_pow2
    assert scale_block_shape == BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE
    ensure_gcu_c_ops()
    if isinstance(a_s, DeepGemmScale):
        raise NotImplementedError("GCU blockfp8 gemm: unsupported DeepGemmScale a_s")
    N = b.shape[0]
    a2 = a.reshape(-1, a.shape[-1]).contiguous()
    # Checkpoint FP8 payloads kept in uint8 params: reinterpret the same E4M3 bytes.
    b_for_gemm = b.view(torch.float8_e4m3fn) if b.dtype == torch.uint8 else b
    if isinstance(b_s, DeepGemmScale):
        b_s = b_s.layout_tensor
    c = torch.empty(
        a2.shape[:-1] + (N,),
        dtype=torch.get_default_dtype(),
        device=a.device,
    )
    torch.ops._C.linear_quant(
        c,
        a2,
        b_for_gemm,
        None,
        a_s,
        b_s.to(torch.float32),
        -1,
    )
    return c.reshape(*a.shape[:-1], N)


@make_op_dispatcher
def weight_only_blockfp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
    impl: str = "auto",
):
    """
    Perform a matrix multiplication with FP8 dynamically casted to BF16.

    Args:
        x (torch.Tensor): The first input matrix, must be contiguous.
        weight (torch.Tensor): The second input matrix, must be contiguous.
        scale (torch.Tensor): The scaling factor for the second input matrix, must be contiguous.

    Returns:
        torch.Tensor: The result of the matrix multiplication.
    """
    raise NotImplementedError


@weight_only_blockfp8_gemm.register_auto
def _auto_weight_only_blockfp8_gemm():
    if is_enflame():
        # Enflame GCU has no fused soft-FP8 GEMM kernel. Selecting the Triton
        # impl here would hang the Triton autotuner on the GCU synchronize
        # during `do_bench` (see the DSV4 warmup hang). Let the caller's
        # existing fallback engage: soft-fp8 weight dequant (torch) + linear.
        raise NotImplementedError(
            "weight_only_blockfp8_gemm is not implemented on Enflame; "
            "fall back to soft-fp8 dequant + torch linear"
        )
    if triton:
        return "triton"
    if torch_npu:
        return "npu"
    raise NotImplementedError("No supported implementation found")


weight_only_blockfp8_gemm.register_candidate("triton")
if triton:
    weight_only_blockfp8_gemm.register("triton")(weight_only_blockfp8_gemm_triton)


@weight_only_blockfp8_gemm.register("npu", available=bool(torch_npu))
@single_dispatch_lazy_tensor
def weight_only_blockfp8_gemm_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    if get_global_args().models.name in ["Qwen3-32B-FP8"]:
        # To adapt the operator, treat the dense model as a 1 expert.
        # scale need torch.float32
        scale = (
            scale.unsqueeze(0).to(dtype=torch.float32).transpose_(-1, -2).contiguous()
        )
        weight = weight.unsqueeze(0).transpose_(-1, -2).contiguous()
        # Due to 1 expert, the list of expert_tokens here should be all the lines of the input x.
        expert_tokens = torch.ones([1], device=x.device, dtype=torch.int64)
        expert_tokens.fill_(x.shape[0])
    else:
        raise NotImplementedError(
            f"The NPU soft-FP8 GEMM supports only the Qwen3-32B-FP8 dense-model "
            f"grouped layout, not model {get_global_args().models.name!r}."
        )
    scale_off = torch.zeros_like(scale, dtype=torch.float32, device=x.device)
    output = torch.empty(
        [x.shape[0], weight.shape[-1]], dtype=torch.bfloat16, device=x.device
    )
    flag = False
    if x.dim() == 3:
        # Squeeze dimension 1, not 0, otherwise it will affect cases where batch size is 1
        x = x.squeeze(1)
        flag = True
    if x.shape[0] <= 2:
        cinfer_ascendc.grouped_soft_gemv(
            x,
            weight,
            scale=scale,
            groupList=expert_tokens,
            output=output,
            computeType="fp8",
        )
    else:
        cinfer_ascendc.grouped_gemm(
            x,
            weight,
            antiquantOffsetOptional=scale_off,
            antiquantScaleOptional=scale,
            groupListOptional=expert_tokens,
            output=output,
            computeType="fp8",
        )
    if flag:
        output = output.unsqueeze(1)
    return output


def get_marlin_workspace(
    device: torch.device, max_blocks_per_sm: int = 1
) -> torch.Tensor:
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    return torch.zeros(
        num_sm * max_blocks_per_sm, dtype=torch.int, device=device, requires_grad=False
    )


@single_dispatch_lazy_tensor
def weight_only_blockfp8_gemm_marlin(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    assert has_marlin == True, "Current Device doesn't support marlin gemm"
    x_shape = x.shape
    x = x.reshape(-1, x_shape[-1]).contiguous()
    w = weight.layout_tensor
    s = scale.layout_tensor
    n, k = weight.plain_shape
    if x.shape[1] != k:
        raise ValueError(f"Input feature size {x.shape[1]} does not match weight K {k}")
    workspace = get_marlin_workspace(x.device)
    # torch.distributed.breakpoint()
    output = gptq_marlin_gemm(
        x,
        None,
        w,
        None,
        s,
        None,
        None,
        None,
        None,
        workspace,
        2814749767172868,
        x.shape[0],
        w.shape[1] // 4,
        x.shape[1],
        True,
        True,
        True,
        False,
        True,
    )
    output = output[:, : -(n % 128)] if n % 128 != 0 else output
    return output.reshape(*x_shape[:-1], output.shape[-1])
