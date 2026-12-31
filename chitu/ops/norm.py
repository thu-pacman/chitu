# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, Tuple
import functools
from logging import getLogger

import torch
import torch.nn.functional as F

from chitu.device_type import has_accelerator

from chitu.global_vars import get_global_args
from chitu.cpuinfer_singleton import get_cpu_infer
from chitu.custom_gguf import get_ggml_quant_type
from chitu.ops.utils import compatible_with_inplace, make_op_dispatcher

from chitu.optdep import triton

has_triton_impl = bool(triton) and has_accelerator()
if has_triton_impl:
    from chitu.ops.triton_ops import (
        rms_norm_triton,
        rms_norm_residual_triton,
        layer_norm_triton,
    )
from chitu.optdep import torch_npu, chitu_backend, cpuinfer, tbsgemm

logger = getLogger(__name__)


@make_op_dispatcher
def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
    impl: str = "auto",
):
    raise NotImplementedError


@layer_norm.register_auto
def _auto_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
):
    if has_triton_impl:
        return "triton"
    return "torch"


layer_norm.register_candidate("triton")
if has_triton_impl:
    layer_norm.register("triton")(layer_norm_triton)


@layer_norm.register("torch")
@compatible_with_inplace
def layer_norm_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
):
    dtype = x.dtype
    return F.layer_norm(
        x.to(compute_dtype),
        (weight.numel(),),
        weight.to(compute_dtype),
        bias.to(compute_dtype),
        eps,
    ).to(dtype)


@make_op_dispatcher
def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
    impl: str = "auto",
):
    raise NotImplementedError


@rms_norm.register_auto
def _auto_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
):
    if cpuinfer and get_global_args().infer.op_impl == "cpu":  # type: ignore
        return "cpu"
    if out is not None and chitu_backend:
        return "cuda"
    if tbsgemm and get_global_args().dtype == "float16" and eps == 1e-6:  # type: ignore
        return "muxi_w8a8_kernels"
    if torch_npu:
        return "torch_npu"
    if has_triton_impl:
        return "triton"
    if hasattr(F, "rms_norm"):
        return "torch"
    return "ref"


rms_norm.register_candidate("triton")
if has_triton_impl:
    rms_norm.register("triton")(rms_norm_triton)


@rms_norm.register("cpu", available=bool(cpuinfer))
@compatible_with_inplace
def rms_norm_cpu(
    x: torch.Tensor, weight: torch.Tensor, *, eps, compute_dtype: torch.dtype
):
    if x.device.type != "cpu":
        raise ValueError(
            f"rms_norm input tensor must be on CPU, got device: {x.device}"
        )
    if weight.device.type != "cpu":
        raise ValueError(
            f"rms_norm weight tensor must be on CPU, got device: {weight.device}"
        )

    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    hidden_size = x.shape[-1]
    batch_size = x.numel() // hidden_size
    output = torch.empty(x.shape, dtype=x.dtype, device="cpu").contiguous()

    config = cpuinfer.rmsnorm.RMSNormConfig(
        hidden_size,
        1024,  # Default max sequence length
        eps,
        weight.data_ptr(),
        get_ggml_quant_type(x),
        get_ggml_quant_type(weight),
        get_ggml_quant_type(output),
    )

    rms_norm = cpuinfer.rmsnorm.RMSNorm(config)

    cpu_infer = get_cpu_infer()
    cpu_infer.submit(rms_norm.forward(batch_size, x.data_ptr(), output.data_ptr()))
    cpu_infer.sync()

    return output


@rms_norm.register("cuda", available=bool(chitu_backend))
def rms_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
):
    if x.numel() == 0:
        return x
    # Currently, this kernel always raise to float32 to compute
    x_shape = x.shape
    x = x.view(-1, x.shape[-1])
    if out is not None:
        out = out.view(-1, out.shape[-1])
    out = chitu_backend.cuda_rms_norm(x, weight, eps=eps, out=out)
    return out.view(x_shape)


@rms_norm.register("muxi_w8a8_kernels", available=bool(tbsgemm))
@compatible_with_inplace
def rms_norm_muxi(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
):
    if x.numel() == 0:
        return x
    # Currently, this kernel always raise to float32 to compute
    assert eps == 1e-6
    assert x.dtype == torch.float16
    return tbsgemm.norm(x, weight)


@rms_norm.register("torch_npu", available=bool(torch_npu))
@compatible_with_inplace
def rms_norm_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
):
    dtype = x.dtype
    return torch_npu.npu_rms_norm(x.to(weight.dtype), weight, epsilon=eps)[0].to(dtype)


@rms_norm.register("torch")
@compatible_with_inplace
def rms_norm_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
):
    dtype = x.dtype
    return F.rms_norm(x.to(compute_dtype), (weight.numel(),), weight, eps).to(dtype)


@rms_norm.register("ref")
@compatible_with_inplace
def rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
):
    dtype = x.dtype
    x = x.to(compute_dtype)
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (y.to(weight.dtype) * weight).to(dtype)


@make_op_dispatcher
def rms_norm_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]: ...


@rms_norm_residual.register_auto
def _auto_rms_norm_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
) -> str:
    if has_triton_impl:
        return "triton"
    return "separated"


rms_norm_residual.register_candidate("triton")
if has_triton_impl:
    rms_norm_residual.register("triton")(rms_norm_residual_triton)


@rms_norm_residual.register("separated")
def rms_norm_residual_separated(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    combined = x + residual
    normed = rms_norm(
        combined, weight, eps=eps, compute_dtype=compute_dtype, impl="auto"
    )
    return combined, normed


@rms_norm_residual.register("ref")
def rms_norm_residual_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps,
    compute_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    combined = x + residual
    normed = rms_norm(
        combined, weight, eps=eps, compute_dtype=compute_dtype, impl="ref"
    )
    return combined, normed


# ---------------------------------------------------------------------------
# RMSNorm fused with block-FP8 activation quantization
#
# `rms_norm[_residual]` immediately followed by `blockfp8_act_quant` for the
# next dense GEMM is the most common two-kernel pair on the decode path. The
# fused kernel emits the FP8 values (and DeepGEMM's packed UE8M0 scales) from
# the registers that already hold the normalized row.
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _fused_norm_quant_impl_available() -> bool:
    if not has_triton_impl:
        return False
    try:
        import chitu.ops.triton_ops.norm_quant  # noqa: F401
    except Exception as e:  # pragma: no cover - platform dependent
        logger.warning(f"Fused RMSNorm+FP8-quant kernel unavailable: {e}")
        return False
    return True


def rms_norm_fp8_quant_available(
    x_shape,
    *,
    block_size: int,
    packed_ue8m0: bool,
) -> bool:
    """Whether `rms_norm_fp8_quant` can serve this shape (else keep two kernels)."""
    if not _fused_norm_quant_impl_available():
        return False
    from chitu.ops.triton_ops.norm_quant import rms_norm_fp8_quant_supported

    return rms_norm_fp8_quant_supported(
        x_shape, block_size=block_size, packed_ue8m0=packed_ue8m0
    )


def rms_norm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
    eps,
    compute_dtype: torch.dtype,
    block_size: int,
    round_scale_to_pow2: bool = True,
    packed_ue8m0: bool = True,
    want_normed: bool = True,
    quant_eps: float = 1e-4,
    impl: str = "auto",
):
    """RMSNorm (optionally with a residual add) that also emits FP8 + scales.

    Returns ``(combined, normed, x_fp8, x_scale)``; ``combined`` is None when
    ``residual`` is None and ``normed`` is None when ``want_normed`` is False.

    ``impl="separated"`` runs the unfused reference sequence and is what the
    unit tests compare against.
    """
    if impl == "auto":
        impl = (
            "triton"
            if rms_norm_fp8_quant_available(
                x.shape, block_size=block_size, packed_ue8m0=packed_ue8m0
            )
            else "separated"
        )

    if impl == "triton":
        from chitu.ops.triton_ops.norm_quant import rms_norm_fp8_quant_triton

        return rms_norm_fp8_quant_triton(
            x,
            weight,
            residual=residual,
            eps=eps,
            compute_dtype=compute_dtype,
            block_size=block_size,
            round_scale_to_pow2=round_scale_to_pow2,
            packed_ue8m0=packed_ue8m0,
            want_normed=want_normed,
            quant_eps=quant_eps,
        )

    if impl != "separated":
        raise ValueError(f"Unknown rms_norm_fp8_quant impl: {impl}")

    from chitu.ops.quant import blockfp8_act_quant

    if residual is None:
        combined = None
        normed = rms_norm(
            x, weight, eps=eps, compute_dtype=compute_dtype, impl="triton"
        )
    else:
        combined, normed = rms_norm_residual(
            x,
            residual,
            weight,
            eps=eps,
            compute_dtype=compute_dtype,
            impl="triton",
        )
    x_fp8, x_scale = blockfp8_act_quant(
        normed,
        scale_block_size=block_size,
        round_scale_to_pow2=round_scale_to_pow2,
        packed_ue8m0=packed_ue8m0,
        eps=quant_eps,
    )
    return combined, (normed if want_normed else None), x_fp8, x_scale
