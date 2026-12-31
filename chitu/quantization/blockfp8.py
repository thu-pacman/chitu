# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional
import functools
from typing_extensions import override
from logging import getLogger

import torch

from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.quantization.base import (
    QuantizedLinearBase,
    QuantizedMoeExpertsUnmerged,
    QuantizedMoeExpertsMerged,
    QuantizedAbsorbGemmBase,
)
from chitu.quantization.registry import QuantizationRegistry
from chitu.ops.quant import (
    linear,
    blockfp8_gemm,
    weight_only_blockfp8_gemm,
    blockfp8_weight_dequant,
    blockfp8_act_quant,
    blockfp8_einsum_shc_hdc_shd,
    weight_only_blockfp8_gemm_marlin,
)
from chitu.ops.utils import make_op_dispatcher
from chitu.lazy import single_dispatch_lazy_tensor
from chitu.ops.quant.blockfp8.matmul import blockfp8_act_scale_format
from chitu.device_type import (
    get_device_name,
    is_blackwell,
    is_muxi,
    is_nvidia,
    is_ascend_950,
)
from chitu.scale_format import ActScaleFormat, classify_act_scale
from chitu.utils import fp8_hw_instructions_allowed
from chitu.quant_kwargs import (
    BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
    resolve_quant_defaults,
    WEIGHT_KWARGS,
)
from chitu.blockfp8_shape import blockfp8_scale_dtype, blockfp8_scale_shape

from chitu.cuda_graph import is_warming_up_or_cuda_graph_capture
from chitu.native_layout import (
    NativeLayoutMixin,
    NativeLayoutTensor,
    MarlinNativeLayoutWeight,
    MarlinNativeLayoutScale,
    DeepGemmScale,
    Blockfp8WeightNPU950,
    E8M0ScaleNPU950,
)
from chitu.moe.batched_expert_result import (
    BatchedExpertResult,
    ConcatPermutedBatchedExpertResult,
    ConcatPermutedBatchedExpertResultMinimal,
)
from chitu.moe.batched_routed_activation import (
    BatchedRoutedActivation,
    ConcatPermutedBatchedRoutedActivation,
    ConcatPermutedBatchedRoutedActivationMinimal,
    IndexedBatchedRoutedActivation,
    IndexedBatchedRoutedActivationWithScale,
    IndexedBatchedRoutedActivationWithPaddedPerExpertCnt,
    IndexedBatchedRoutedActivationWithScaleAndPaddedPerExpertCnt,
    PerExpertDenseBatchedRoutedActivationMinimal,
)

from chitu.optdep import chitu_backend, triton, deep_gemm, torch_npu

has_marlin = bool(chitu_backend) and hasattr(chitu_backend, "gptq_marlin_gemm")

if triton:
    from chitu.moe.experts import fused_experts_fp8
if deep_gemm:
    from chitu.moe.experts import deepgemm_masked_fused_expert
    from chitu.moe.experts import deepgemm_contiguous_fused_expert

logger = getLogger(__name__)


# The blockfp8 family's act-scheme defaults. `scale_block_size` is left out:
# it is weight-relative (the act groups must match the weight's K block), so
# `_blockfp8_act_scale_block_size` derives it at runtime.
_BLOCKFP8_ACT_KWARGS_DEFAULTS = {"round_scale_to_pow2": False}


def _blockfp8_weight_storage_dtype() -> torch.dtype:
    """The FP8 payload storage the platform can hold.

    Platforms declared by `infer.raise_lower_bit_float_to` to lack FP8 support
    cannot hold float8 tensors, so they store the raw payload bytes as uint8.
    The kernels decode either storage, so it is a compatibility concern, not a
    dispatch input.
    """
    if not fp8_hw_instructions_allowed():
        return torch.uint8
    return torch.float8_e4m3fn


def _blockfp8_act_scale_aligned(
    weight_kwargs: Mapping[str, Any], act_kwargs: Mapping[str, Any]
) -> bool:
    """The K-axis alignment: the act's scale block size must equal the weight's
    K block (the GEMM kernels index both scale grids with the same K-group).

    An undeclared size defaults to the weight's, so only a declared mismatch
    rejects. This is an availability guard (`when=`): it marks the fallback
    step as having no available implementation, and the fallback chain
    relaxes the declared size through its fallback values - it is not a
    config-validity check.
    """
    scale_block_shape = weight_kwargs.get(
        "scale_block_shape", WEIGHT_KWARGS["blockfp8"]["scale_block_shape"]
    )
    act_scale_block_size = act_kwargs.get("scale_block_size", scale_block_shape[1])
    return act_scale_block_size == scale_block_shape[1]


def _blockfp8_act_scale_block_size(
    act_kwargs: Mapping[str, Any], weight_scale_block_shape: list
) -> int:
    """The K-axis block size of the blockfp8 act scales.

    It defaults to the weight's: the GEMM kernels index the act and weight
    scale grids with the same K-group, so the act's K-group must equal the
    weight's. A rule may declare the act scheme's K-group explicitly (e.g.
    MXFP8's per-token 32-wide groups); a declared K-group that differs from
    the weight's is a misconfiguration.
    """
    act_scale_block_size = act_kwargs.get(
        "scale_block_size", weight_scale_block_shape[1]
    )
    if act_scale_block_size != weight_scale_block_shape[1]:
        raise ValueError(
            f"act_kwargs scale_block_size {act_scale_block_size} differs from "
            f"the K-group the weight's scale blocks "
            f"{list(weight_scale_block_shape)} require "
            f"({weight_scale_block_shape[1]}): the blockfp8 GEMM kernels index "
            f"the act and weight scale grids with the same K-group."
        )
    return act_scale_block_size


class PreQuantizedBlockFp8Activation:
    """An FP8 activation plus its block scales, standing in for a BF16 one.

    the RMSNorm that produces a dense linear's input quantizes it in the
    same kernel and hands the pair to the linear through the linear's normal
    activation argument. Going through the argument (instead of an extra keyword)
    means the tensor-parallel wrappers in `chitu.tensor_parallel`, which only
    post-process the *output*, keep working untouched.

    `linear_blockfp8` unpacks it; anything else that receives one will fail
    loudly rather than silently treat it as a tensor.
    """

    __slots__ = ("data", "scale")

    def __init__(self, data: torch.Tensor, scale: torch.Tensor):
        assert data.dtype == torch.float8_e4m3fn
        self.data = data
        self.scale = scale

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    @property
    def device(self):
        return self.data.device

    def dim(self) -> int:
        return self.data.dim()

    def size(self, *args):
        return self.data.size(*args)


def linear_blockfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    x_scale: Optional[torch.Tensor] = None,
    weight_round_scale_to_pow2: bool,
    act_round_scale_to_pow2: bool,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
    act_scale_block_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Linear with blockfp8-quantized weights and activations (FP8 compute).

    Args:
        x (torch.Tensor): The input tensor, maybe in fp16, bf16 or fp8. If in fp8,
            `x_scale` should also be set.
        weight (torch.Tensor): The weight tensor, in fp8.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        x_scale: The scale of the input tensor, if the input tensor is quantized.
        weight_round_scale_to_pow2: The weight scales are powers of 2 (the weight
            format's variant). It does not necessarily mean the scale must be stored
            as a 8-bit integer. Implementations are free to pick a storage data
            type for it.
        act_round_scale_to_pow2: The activation scales are powers of 2 (the act
            scheme's variant).
        scale_block_shape: The weight scales' block shape `[out, in]`.
        act_scale_block_size: The K-axis block size of the act quantization's
            scales. Defaults to `scale_block_shape[1]`: the GEMM kernels index
            the act and weight scale grids with the same K-group, so the act's
            K-group must equal the weight's.

    Returns:
        torch.Tensor: The result of the linear transformation.
    """

    assert weight.element_size() == 1

    if isinstance(x, PreQuantizedBlockFp8Activation):
        # the producing RMSNorm already emitted the FP8 values and the
        # scales this GEMM wants.
        assert x_scale is None
        x, x_scale = x.data, x.scale

    x_shape = x.shape
    if x.dtype in {torch.float16, torch.bfloat16}:
        x = x.view(-1, x_shape[-1])
        # On SM100 the GEMM below goes to DeepGEMM, which wants the scales in
        # its packed UE8M0 layout. Emitting them from the quant kernel avoids
        # DeepGEMM's `transpose_and_pack_fp32_into_ue8m0` kernel per GEMM.
        packed_ue8m0 = (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=weight_round_scale_to_pow2,
                act_round_scale_to_pow2=act_round_scale_to_pow2,
                scale_block_shape=scale_block_shape,
            )
            is ActScaleFormat.PACKED_UE8M0
        )
        x, x_scale = blockfp8_act_quant(
            x,
            scale_block_size=(
                act_scale_block_size
                if act_scale_block_size is not None
                else scale_block_shape[1]
            ),
            round_scale_to_pow2=act_round_scale_to_pow2,
            packed_ue8m0=packed_ue8m0,
        )
    elif x.dtype == torch.float8_e4m3fn:
        assert x_scale is not None
        x = x.view(-1, x_shape[-1])
        if classify_act_scale(x_scale) is ActScaleFormat.PACKED_UE8M0:
            # Already in DeepGEMM's packed UE8M0 sfa layout (Step 2c: the
            # producing RMSNorm emitted it). It is MN-major and TMA padded,
            # so it is deliberately not contiguous and must not be reshaped;
            # it is already 2D `[rows, ceil(sf_k / 4)]`.
            assert x_scale.shape[0] == x.shape[0], (
                f"packed UE8M0 activation scale shape {tuple(x_scale.shape)} does "
                f"not match activation rows {x.shape[0]}"
            )
        else:
            x_scale = x_scale.view(-1, x_scale.shape[-1])
    else:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    assert weight_scale is not None
    y = blockfp8_gemm(
        x,
        x_scale,
        weight,
        weight_scale,
        round_scale_to_pow2=weight_round_scale_to_pow2,
        scale_block_shape=scale_block_shape,
    )
    if bias is not None:
        y = (y + bias).to(y.dtype)
    return y.view(x_shape[:-1] + y.shape[-1:])


def _cann_paired_mxfp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return an E8M0 activation scale in CANN's paired layout ``[rows, K/64, 2]``.

    CANN 9.1+ ``npu_dynamic_mx_quant`` returns the paired 3D layout for a 2D
    input. Older torch_npu/CANN versions return the unpaired 2D ``[rows, K/32]``
    layout, so reshape that form into pairs. The CANN matmul ops consume the
    paired layout. The reshape only changes the shape; the scale values and
    their K order are unchanged.
    """
    if scale.dim() == 2:
        return scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)
    return scale


@single_dispatch_lazy_tensor
def linear_blockfp8_npu950(
    x: torch.Tensor,
    weight: NativeLayoutTensor,
    weight_scale: NativeLayoutTensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dense MXFP8 W8A8 linear through CANN's ``npu_quant_matmul`` on 950.

    ``weight`` is a ``Blockfp8WeightNPU950`` ``[K, N]`` FP8 E4M3 layout and
    ``weight_scale`` is an ``E8M0ScaleNPU950`` ``[K/64, N, 2]`` E8M0 layout.
    The activation is quantized per token to FP8 with 32-wide E8M0 scales.
    """
    w = weight.layout_tensor
    s = weight_scale.layout_tensor
    x_shape = x.shape
    x2 = x.reshape(-1, x_shape[-1]).contiguous()
    xq, xs = torch_npu.npu_dynamic_mx_quant(x2, dst_type=torch.float8_e4m3fn)
    xs = _cann_paired_mxfp8_scale(xs)
    y = torch_npu.npu_quant_matmul(
        xq,
        w,
        s,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=xs,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    if bias is not None:
        y = y + bias
    return y.view(*x_shape[:-1], y.shape[-1])


def weight_only_linear_blockfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    scale_block_shape: list = BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """
    Linear with blockfp8-quantized weights and unquantized (weight-only) 16-bit
    activations.

    The FP8 payloads are decoded in software instead of running FP8 compute; the
    weight storage is the raw uint8 payload bytes on platforms without FP8 support
    (see `infer.raise_lower_bit_float_to`).
    """

    assert weight.element_size() == 1

    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    try:
        y = weight_only_blockfp8_gemm(
            x,
            weight,
            weight_scale,
            scale_block_shape=scale_block_shape,
        )
        if bias is not None:
            y += bias
        return y
    except NotImplementedError:
        logger.warning(
            f"Weight-only FP8 fused gemm not implemented for {get_device_name()}, falling back to dequant conversion"
        )
        # The uint8-storage dequant is guaranteed here: the weight-only path is
        # only used when `raise_lower_bit_float_to` declares the platform cannot
        # run FP8 compute, so `impl="auto"` resolves to a uint8-storage
        # implementation.
        weight_dequanted = blockfp8_weight_dequant(
            weight,
            weight_scale,
            scale_block_shape=scale_block_shape,
        )
        return linear(x, weight_dequanted, bias)


# The class routes the received act kwargs - it computes whichever act
# variant the fallback step carries - so one registration serves every
# variant of the blockfp8 act scheme.
@QuantizationRegistry.register_linear(
    "blockfp8",
    "blockfp8",
    when=lambda weight_kwargs, act_kwargs: (
        fp8_hw_instructions_allowed()
        and _blockfp8_act_scale_aligned(weight_kwargs, act_kwargs)
    ),
)
@resolve_quant_defaults(WEIGHT_KWARGS["blockfp8"], _BLOCKFP8_ACT_KWARGS_DEFAULTS)
class Blockfp8Linear(QuantizedLinearBase):
    """
    blockfp8 quantized linear layer: blockfp8 weights, blockfp8-quantized activations.
    """

    # FP8 payload storage of the `weight` parameter, following what the platform
    # can hold (see `_blockfp8_weight_storage_dtype`).
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        *,
        bias_dtype=None,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        """
        Linear layer with blockfp8 quantization

        Additional args of this inheritance:
            bias_dtype: Data type for bias. Only applied when `has_bias` is True.
            weight_kwargs: `scale_block_shape` sets the scale block shape
                ``[out_blk, in_blk]`` (default ``[128, 128]``); `round_scale_to_pow2`
                declares power-of-2 weight scales.
            act_kwargs: `round_scale_to_pow2` declares power-of-2 activation scales.
        """

        super().__init__(
            in_features,
            out_features,
            has_bias,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )

        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.weight_round_scale_to_pow2 = self.weight_kwargs["round_scale_to_pow2"]
        self.act_round_scale_to_pow2 = self.act_kwargs["round_scale_to_pow2"]
        self.scale_block_shape = self.weight_kwargs["scale_block_shape"]
        self.act_scale_block_size = _blockfp8_act_scale_block_size(
            self.act_kwargs, self.scale_block_shape
        )

        self.register_parameter(
            "weight",
            torch.nn.Parameter(
                torch.empty((out_features, in_features), dtype=dtype),
                requires_grad=False,
            ),
        )

        scale_rows, scale_cols = blockfp8_scale_shape(
            out_features,
            in_features,
            scale_block_shape=self.scale_block_shape,
        )
        self.register_parameter(
            "scale",
            torch.nn.Parameter(
                torch.empty(
                    scale_rows,
                    scale_cols,
                    dtype=blockfp8_scale_dtype(
                        self.weight_round_scale_to_pow2, self.scale_block_shape
                    ),
                ),
                requires_grad=False,
            ),
        )

        if has_bias:
            self.register_parameter(
                "bias",
                torch.nn.Parameter(
                    torch.empty(out_features, dtype=bias_dtype), requires_grad=False
                ),
            )
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.weight,
            self.scale,
            self.bias,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
        )


@QuantizationRegistry.register_linear(
    "blockfp8",
    "blockfp8",
    when=lambda weight_kwargs, act_kwargs: (
        is_ascend_950()
        and bool(torch_npu)
        and fp8_hw_instructions_allowed()
        and _blockfp8_act_scale_aligned(weight_kwargs, act_kwargs)
        and list(
            weight_kwargs.get(
                "scale_block_shape", WEIGHT_KWARGS["blockfp8"]["scale_block_shape"]
            )
        )
        == [1, 32]
        and weight_kwargs.get(
            "round_scale_to_pow2", WEIGHT_KWARGS["blockfp8"]["round_scale_to_pow2"]
        )
        and act_kwargs.get(
            "round_scale_to_pow2",
            _BLOCKFP8_ACT_KWARGS_DEFAULTS["round_scale_to_pow2"],
        )
    ),
    priority=2,
)
class Blockfp8LinearNPU950(NativeLayoutMixin, Blockfp8Linear):
    """Block-FP8 linear with the native MXFP8 layout on Ascend 950."""

    def init_native_layout(self):
        super().init_native_layout()
        if self.weight.dtype == torch.float8_e4m3fn:
            self.apply_native_layout(self.weight, Blockfp8WeightNPU950)
            self.apply_native_layout(self.scale, E8M0ScaleNPU950)

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp8_npu950(
            x,
            self.get_native_layout_weight(),
            self.get_native_layout_scale(),
            self.bias,
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_linear(
    "blockfp8", None, when=lambda weight_kwargs, act_kwargs: True
)
class Blockfp8LinearWeightOnly(Blockfp8Linear):
    """
    blockfp8 quantized linear layer with unquantized (weight-only) 16-bit
    activations.
    """

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return weight_only_linear_blockfp8(
            x,
            self.weight,
            self.scale,
            self.bias,
            scale_block_shape=self.scale_block_shape,
        )


@QuantizationRegistry.register_linear(
    "blockfp8",
    None,
    priority=1,
    when=lambda weight_kwargs, act_kwargs: (
        has_marlin
        and blockfp8_scale_dtype(
            weight_kwargs.get(
                "round_scale_to_pow2", WEIGHT_KWARGS["blockfp8"]["round_scale_to_pow2"]
            ),
            weight_kwargs.get(
                "scale_block_shape", WEIGHT_KWARGS["blockfp8"]["scale_block_shape"]
            ),
        )
        != torch.uint8
    ),
)
class Blockfp8LinearMarlinLayout(NativeLayoutMixin, Blockfp8LinearWeightOnly):
    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.weight, MarlinNativeLayoutWeight)
        self.apply_native_layout(self.scale, MarlinNativeLayoutScale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return weight_only_blockfp8_gemm_marlin(
            x,
            self.get_native_layout_weight(),
            self.get_native_layout_scale(),
        )


# DeepGEMM on SM100 requires UE8M0 scales on both the weight and the act side,
# so the FP32-scale act variant is served by the triton class there; SM90 serves
# both variants. The class routes the received act kwargs, so both variants go
# through this one registration and the SM100 act requirement lives in the
# guard (the act kwargs of the fallback step being tried).
@QuantizationRegistry.register_linear(
    "blockfp8",
    "blockfp8",
    when=lambda weight_kwargs, act_kwargs: fp8_hw_instructions_allowed()
    and _blockfp8_act_scale_aligned(weight_kwargs, act_kwargs)
    and weight_kwargs.get(
        "scale_block_shape", WEIGHT_KWARGS["blockfp8"]["scale_block_shape"]
    )
    == BLOCKFP8_DEFAULT_SCALE_BLOCK_SHAPE
    and bool(deep_gemm)
    and torch.get_default_dtype() == torch.bfloat16
    and (
        torch.cuda.get_device_capability()[0] == 9
        or (
            torch.cuda.get_device_capability()[0] == 10
            and weight_kwargs.get(
                "round_scale_to_pow2", WEIGHT_KWARGS["blockfp8"]["round_scale_to_pow2"]
            )
            and act_kwargs.get("round_scale_to_pow2")
        )
    ),
    priority=1,
)
class Blockfp8LinearDeepGemm(NativeLayoutMixin, Blockfp8Linear):
    def prequantized_activation_spec(self) -> Optional[dict]:
        """Recipe for a pre-quantized activation this linear accepts, or None.

        Applicable only when the activation scales are UE8M0 and DeepGEMM's
        packed UE8M0 layout is selected on the current platform.
        """
        if not fp8_hw_instructions_allowed():
            return None
        if (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
                act_round_scale_to_pow2=self.act_round_scale_to_pow2,
                scale_block_shape=self.scale_block_shape,
            )
            is not ActScaleFormat.PACKED_UE8M0
        ):
            return None
        return {
            "block_size": self.act_scale_block_size,
            "round_scale_to_pow2": True,
            "packed_ue8m0": True,
            "in_features": self.in_features,
        }

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.scale,
            DeepGemmScale,
            mn=self.out_features,
            k=self.in_features,
            disable_ue8m0_cast=not self.weight_round_scale_to_pow2,
        )

    @override
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.weight,
            self.get_native_layout_scale(),
            self.bias,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
            # TODO: Call deep_gemm implementation only. No dispatching
        )


def _finalize_fused_experts_sum_output(
    output, hidden_states, topk_weights: Optional[torch.Tensor], inplace: bool
):
    if hasattr(output, "weighted_sum"):
        if (
            inplace
            and isinstance(hidden_states, IndexedBatchedRoutedActivation)
            and hidden_states.activation.dtype == torch.get_default_dtype()
        ):
            out = hidden_states.activation
        else:
            out = None
        return output.weighted_sum(topk_weights, out=out)
    return output


@make_op_dispatcher
def fused_experts_no_sum_blockfp8_indexed(
    hidden_states,
    w1,
    w2,
    *,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_only: bool = False,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
): ...


fused_experts_no_sum_blockfp8_indexed.register_candidate("triton")
if triton:
    fused_experts_no_sum_blockfp8_indexed.register("triton")(fused_experts_fp8)


fused_experts_no_sum_blockfp8_indexed.register_candidate("deepgemm")
if deep_gemm:
    fused_experts_no_sum_blockfp8_indexed.register("deepgemm")(
        deepgemm_contiguous_fused_expert
    )


def _blockfp8_moe_950_forward(
    activation: torch.Tensor,
    w1: NativeLayoutTensor,
    w1_scale: NativeLayoutTensor,
    w2: NativeLayoutTensor,
    w2_scale: NativeLayoutTensor,
    counts: torch.Tensor,
    swiglu_limit: Optional[float],
) -> torch.Tensor:
    """MXFP8 W8A8 SwiGLU MoE through CANN 9's grouped matmul on Ascend 950.

    ``w1`` / ``w2`` are ``Blockfp8WeightNPU950`` ``[E, K, N]`` FP8 E4M3 layouts
    and ``w1_scale`` / ``w2_scale`` are ``E8M0ScaleNPU950``
    ``[E, K/64, N, 2]`` E8M0 layouts. The activation is dynamically quantized
    per token to FP8 with 32-wide E8M0 scales.
    """
    fp8 = torch.float8_e4m3fn
    e8m0 = torch_npu.float8_e8m0fnu
    w1 = w1.layout_tensor
    w1_scale = w1_scale.layout_tensor
    w2 = w2.layout_tensor
    w2_scale = w2_scale.layout_tensor
    counts = counts.to(torch.int64).contiguous()

    xq, xs = torch_npu.npu_dynamic_mx_quant(activation.contiguous(), dst_type=fp8)
    xs = _cann_paired_mxfp8_scale(xs)

    gate_up = torch_npu.npu_grouped_matmul(
        x=[xq],
        weight=[w1],
        scale=[w1_scale],
        per_token_scale=[xs.view(torch.float8_e8m0fnu)],
        split_item=2,
        group_type=0,
        group_list=counts,
        group_list_type=1,
        output_dtype=torch.bfloat16,
        scale_dtype=e8m0,
        per_token_scale_dtype=e8m0,
        x_dtype=fp8,
        weight_dtype=fp8,
    )[0]

    inter = gate_up.shape[-1] // 2
    gate = gate_up[..., :inter]
    up = gate_up[..., inter:]
    if swiglu_limit is not None:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
    act = torch.nn.functional.silu(gate) * up

    aq, ascale = torch_npu.npu_dynamic_mx_quant(act.contiguous(), dst_type=fp8)
    ascale = _cann_paired_mxfp8_scale(ascale)

    return torch_npu.npu_grouped_matmul(
        x=[aq],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[ascale.view(torch.float8_e8m0fnu)],
        split_item=2,
        group_type=0,
        group_list=counts,
        group_list_type=1,
        output_dtype=torch.bfloat16,
        scale_dtype=e8m0,
        per_token_scale_dtype=e8m0,
        x_dtype=fp8,
        weight_dtype=fp8,
    )[0]


@fused_experts_no_sum_blockfp8_indexed.register("npu", available=is_ascend_950())
def _fused_experts_no_sum_blockfp8_indexed_npu(
    hidden_states: IndexedBatchedRoutedActivation,
    w1: NativeLayoutTensor,
    w2: NativeLayoutTensor,
    *,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[NativeLayoutTensor] = None,
    w2_scale: Optional[NativeLayoutTensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_only: bool = False,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
):
    assert activation == "silu"
    assert not weight_only
    assert block_shape is not None and list(block_shape) == [1, 32]
    assert weight_round_scale_to_pow2 and act_round_scale_to_pow2
    assert w1_scale is not None and w2_scale is not None
    if swiglu_alpha != 1.0 or swiglu_beta != 0.0:
        raise NotImplementedError(
            "Custom swiglu_alpha/swiglu_beta are not supported on the 950 MXFP8 MoE"
        )
    n_local_experts = w1.plain_shape[0]
    concat = ConcatPermutedBatchedRoutedActivation.convert_from(
        hidden_states,
        n_experts=global_num_experts,
        experts_start_idx=experts_start_idx,
        experts_end_idx=experts_start_idx + n_local_experts,
    )
    out = _blockfp8_moe_950_forward(
        concat.concat_activation,
        w1,
        w1_scale,
        w2,
        w2_scale,
        concat.n_tokens_per_expert,
        swiglu_limit,
    )
    return ConcatPermutedBatchedExpertResult(
        concat_activation=out,
        token_comma_topk_to_concat_indices=concat.token_comma_topk_to_concat_indices,
    )


@make_op_dispatcher
def fused_experts_sum_blockfp8_indexed(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_only: bool = False,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
): ...


def _blockfp8_moe_deepgemm_supports(
    *,
    weight_only: bool = False,
    block_shape: Optional[list] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
) -> bool:
    """Whether the DeepGEMM fused-experts implementations can run the input.

    The requirements mirror the implementations' runtime checks, so the
    selection resolves an input violating one to Triton instead of selecting
    DeepGEMM and failing the runtime check. DeepGEMM runs FP8 compute only (no
    weight-only mode, FP8 instructions required), with 128x128 scale blocks, a
    bf16 default dtype, and UE8M0 (power-of-2) scales on both the weights and
    the activations on sm_10x.
    """
    if weight_only:
        return False
    if not fp8_hw_instructions_allowed():
        return False
    if block_shape is not None:
        block_n, block_k = int(block_shape[0]), int(block_shape[1])
        if block_n != block_k or block_n != 128:
            return False
    if torch.get_default_dtype() != torch.bfloat16:
        return False
    if (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 10
        and not (weight_round_scale_to_pow2 and act_round_scale_to_pow2)
    ):
        return False
    return True


@fused_experts_sum_blockfp8_indexed.register_auto
@fused_experts_no_sum_blockfp8_indexed.register_auto
def _auto_fused_experts_sum_blockfp8_indexed(
    *,
    weight_only: bool = False,
    activation: Optional[str] = None,
    block_shape: Optional[list] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
) -> str:
    """Select the fused-experts implementation."""
    if (
        is_ascend_950()
        and not weight_only
        and activation in (None, "silu")
        and block_shape is not None
        and list(block_shape) == [1, 32]
        and weight_round_scale_to_pow2
        and act_round_scale_to_pow2
        and fp8_hw_instructions_allowed()
        and bool(torch_npu)
    ):
        # 950DT grouped MXFP8 W8A8: per-token FP8 activation quant + E8M0
        # per-32-block weight scales, executed by CANN grouped matmul.
        return "npu"
    if not _blockfp8_moe_deepgemm_supports(
        weight_only=weight_only,
        block_shape=block_shape,
        weight_round_scale_to_pow2=weight_round_scale_to_pow2,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
    ):
        # Triton is the only other implementation, and it serves every input
        # class DeepGEMM rejects.
        if triton:
            return "triton"
        raise NotImplementedError(
            "No triton implementation for the blockfp8 MoE inputs DeepGEMM "
            "cannot run (weight-only, no FP8 instructions, non-128x128 scale "
            "blocks, non-bf16 output dtype, or non-pow2 scales on sm_10x)"
        )

    if not is_warming_up_or_cuda_graph_capture():
        # Prefill (no CUDA graph warmup/capture phase) prefers deepgemm contiguous
        if deep_gemm:
            return "deepgemm"
        elif triton:
            return "triton"
    else:
        # Decode (CUDA graph warmup/capture phase) prefers triton
        if triton:
            return "triton"
        elif deep_gemm:
            return "deepgemm"

    raise NotImplementedError("No available implementation for indexed blockfp8 MoE")


@fused_experts_sum_blockfp8_indexed.register("npu", available=is_ascend_950())
@fused_experts_sum_blockfp8_indexed.register("triton", available=bool(triton))
@fused_experts_sum_blockfp8_indexed.register("deepgemm", available=bool(deep_gemm))
def _fused_experts_sum_blockfp8_indexed_any(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_only: bool = False,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
    impl: str,
):
    output = fused_experts_no_sum_blockfp8_indexed(
        hidden_states,
        w1,
        w2,
        impl=impl,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
        act_scale_block_size=act_scale_block_size,
        weight_only=weight_only,
        weight_round_scale_to_pow2=weight_round_scale_to_pow2,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        global_num_experts=global_num_experts,
        experts_start_idx=experts_start_idx,
    )
    return _finalize_fused_experts_sum_output(
        output, hidden_states, topk_weights=topk_weights, inplace=inplace
    )


@make_op_dispatcher
def fused_experts_no_sum_blockfp8_per_expert_dense(
    hidden_states,
    w1,
    w2,
    *,
    impl: str = "auto",
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_no_sum_blockfp8_per_expert_dense.register_auto
def _auto_fused_experts_no_sum_blockfp8_per_expert_dense(
    *,
    block_shape: Optional[list] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
):
    if not _blockfp8_moe_deepgemm_supports(
        block_shape=block_shape,
        weight_round_scale_to_pow2=weight_round_scale_to_pow2,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
    ):
        # The per-expert-dense shape has no Triton implementation; the caller
        # catches this and serves the input via the per-expert path.
        raise NotImplementedError(
            "No implementation for the per-expert-dense blockfp8 MoE inputs "
            "DeepGEMM cannot run"
        )
    if deep_gemm:
        return "deepgemm"
    raise NotImplementedError


fused_experts_no_sum_blockfp8_per_expert_dense.register_candidate("deepgemm")
if deep_gemm:
    fused_experts_no_sum_blockfp8_per_expert_dense.register("deepgemm")(
        deepgemm_masked_fused_expert
    )


@make_op_dispatcher
def fused_experts_sum_blockfp8_per_expert_dense(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    impl: str = "auto",
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_sum_blockfp8_per_expert_dense.register_auto
def _auto_fused_experts_sum_blockfp8_per_expert_dense(
    *,
    block_shape: Optional[list] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
):
    return _auto_fused_experts_no_sum_blockfp8_per_expert_dense(
        block_shape=block_shape,
        weight_round_scale_to_pow2=weight_round_scale_to_pow2,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
    )


@fused_experts_sum_blockfp8_per_expert_dense.register(
    "deepgemm", available=bool(deep_gemm)
)
def _fused_experts_sum_blockfp8_per_expert_dense_deepgemm(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    act_scale_block_size: Optional[int] = None,
    weight_round_scale_to_pow2: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
    impl: str,
):
    output = fused_experts_no_sum_blockfp8_per_expert_dense(
        hidden_states,
        w1,
        w2,
        impl=impl,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
        act_scale_block_size=act_scale_block_size,
        weight_round_scale_to_pow2=weight_round_scale_to_pow2,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        experts_start_idx=experts_start_idx,
    )
    return _finalize_fused_experts_sum_output(
        output, hidden_states, topk_weights=topk_weights, inplace=inplace
    )


@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    "blockfp8",
    merge_gate_up=False,
    when=lambda weight_kwargs, act_kwargs: (
        fp8_hw_instructions_allowed()
        and _blockfp8_act_scale_aligned(weight_kwargs, act_kwargs)
    ),
)
@resolve_quant_defaults(WEIGHT_KWARGS["blockfp8"], _BLOCKFP8_ACT_KWARGS_DEFAULTS)
class Blockfp8MoeExpertsUnmerged(QuantizedMoeExpertsUnmerged):
    """
    blockfp8 quantized MoeExperts with unmerged gate and up projection:
    blockfp8 weights, blockfp8-quantized activations.
    """

    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    @property
    def act_quant_kwargs(self) -> dict[str, Any]:
        # See `Blockfp8MoeExpertsMerged.act_quant_kwargs`.
        return {
            "round_scale_to_pow2": self.act_round_scale_to_pow2,
            "scale_block_size": self.act_scale_block_size,
        }

    def __init__(
        self,
        dim: int,
        moe_inter_dim: int,
        global_n_experts: int,
        experts_start_idx: int,
        experts_end_idx: int,
        n_activated_experts: int,
        checkpoint_prefix: str | CheckpointPrefix,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            dim,
            moe_inter_dim,
            global_n_experts,
            experts_start_idx,
            experts_end_idx,
            n_activated_experts,
            checkpoint_prefix,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )

        self.weight_round_scale_to_pow2 = self.weight_kwargs["round_scale_to_pow2"]
        self.act_round_scale_to_pow2 = self.act_kwargs["round_scale_to_pow2"]
        self.scale_block_shape = self.weight_kwargs["scale_block_shape"]
        self.act_scale_block_size = _blockfp8_act_scale_block_size(
            self.act_kwargs, self.scale_block_shape
        )
        self.act_scale_format = blockfp8_act_scale_format(
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )
        scale_dtype = blockfp8_scale_dtype(
            self.weight_round_scale_to_pow2, self.scale_block_shape
        )
        gate_scale_rows, gate_scale_cols = blockfp8_scale_shape(
            moe_inter_dim,
            dim,
            scale_block_shape=self.scale_block_shape,
        )
        down_scale_rows, down_scale_cols = blockfp8_scale_shape(
            dim,
            moe_inter_dim,
            scale_block_shape=self.scale_block_shape,
        )

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.gate_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.up_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.gate_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_scale_rows,
                gate_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.up_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_scale_rows,
                gate_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, self.dim, moe_inter_dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_scale_rows,
                down_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )

    def _ith_expert_linear(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One expert's projection (gate / up / down) with this class's act scheme."""
        return linear_blockfp8(
            x,
            weight,
            scale,
            None,
            x_scale=x_scale,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
        )

    @override
    def forward_ith_expert_gate(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._ith_expert_linear(
            self.gate_proj_weight[i], self.gate_proj_scale[i], x, x_scale
        )

    @override
    def forward_ith_expert_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._ith_expert_linear(
            self.up_proj_weight[i], self.up_proj_scale[i], x, x_scale
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self._ith_expert_linear(
            self.down_proj_weight[i], self.down_proj_scale[i], x
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    None,
    merge_gate_up=False,
    when=lambda weight_kwargs, act_kwargs: True,
)
class Blockfp8MoeExpertsUnmergedWeightOnly(Blockfp8MoeExpertsUnmerged):
    """
    blockfp8 quantized MoeExperts with unmerged gate and up projection, with bf16
    activations (weight-only).
    """

    def _ith_expert_linear(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_scale is not None:
            raise ValueError("Weight-only FP8 does not support pre-quantized input")
        return weight_only_linear_blockfp8(
            x,
            weight,
            scale,
            None,
            scale_block_shape=self.scale_block_shape,
        )


@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    "blockfp8",
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: (
        fp8_hw_instructions_allowed()
        and _blockfp8_act_scale_aligned(weight_kwargs, act_kwargs)
    ),
)
@resolve_quant_defaults(WEIGHT_KWARGS["blockfp8"], _BLOCKFP8_ACT_KWARGS_DEFAULTS)
class Blockfp8MoeExpertsMerged(NativeLayoutMixin, QuantizedMoeExpertsMerged):
    """
    blockfp8 quantized MoeExperts with merged gate and up projection:
    blockfp8 weights, blockfp8-quantized activations.
    """

    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    @property
    def act_quant_kwargs(self) -> dict[str, Any]:
        """The parameters of the blockfp8 act quantization this class computes with.

        The dispatch fusion quantizes activations with exactly these parameters
        before communicating them. The scale block shape is the weight's: the
        act groups must match the weight's scale blocks for the GEMM to apply
        the scales pairwise.
        """
        return {
            "round_scale_to_pow2": self.act_round_scale_to_pow2,
            "scale_block_size": self.act_scale_block_size,
        }

    def __init__(
        self,
        dim: int,
        moe_inter_dim: int,
        global_n_experts: int,
        experts_start_idx: int,
        experts_end_idx: int,
        n_activated_experts: int,
        checkpoint_prefix: str | CheckpointPrefix,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            dim,
            moe_inter_dim,
            global_n_experts,
            experts_start_idx,
            experts_end_idx,
            n_activated_experts,
            checkpoint_prefix,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )

        self.weight_round_scale_to_pow2 = self.weight_kwargs["round_scale_to_pow2"]
        self.act_round_scale_to_pow2 = self.act_kwargs["round_scale_to_pow2"]
        self.scale_block_shape = self.weight_kwargs["scale_block_shape"]
        self.act_scale_block_size = _blockfp8_act_scale_block_size(
            self.act_kwargs, self.scale_block_shape
        )
        self.act_scale_format = blockfp8_act_scale_format(
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )
        scale_dtype = blockfp8_scale_dtype(
            self.weight_round_scale_to_pow2, self.scale_block_shape
        )
        gate_up_scale_rows, gate_up_scale_cols = blockfp8_scale_shape(
            moe_inter_dim * 2,
            dim,
            scale_block_shape=self.scale_block_shape,
        )
        down_scale_rows, down_scale_cols = blockfp8_scale_shape(
            dim,
            moe_inter_dim,
            scale_block_shape=self.scale_block_shape,
        )

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.gate_up_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim * 2, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_up_scale_rows,
                gate_up_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, self.dim, moe_inter_dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_scale_rows,
                down_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )

    def init_native_layout(self):
        super().init_native_layout()
        if (
            self.gate_up_proj_weight.dtype == torch.float8_e4m3fn
            and self.act_scale_format is ActScaleFormat.PACKED_UE8M0
        ):
            # Store the layout consumed by both DeepGEMM and Triton as the
            # parameter itself, so expert migration updates captured GEMMs too.
            for scale, weight in (
                (self.gate_up_proj_scale, self.gate_up_proj_weight),
                (self.down_proj_scale, self.down_proj_weight),
            ):
                self.apply_native_layout(
                    scale,
                    DeepGemmScale,
                    mn=weight.shape[1],
                    k=weight.shape[2],
                    num_groups=self.group_size,
                    disable_ue8m0_cast=False,
                )
        elif (
            is_ascend_950()
            and getattr(self, "act_type", None) == "blockfp8"
            and self.gate_up_proj_weight.dtype == torch.float8_e4m3fn
            and list(self.scale_block_shape) == [1, 32]
            and self.weight_round_scale_to_pow2
            and self.act_round_scale_to_pow2
        ):
            # Only the act-quantized blockfp8 module installs the CANN
            # grouped-MXFP8 layout. The weight-only subclass inherits this hook
            # but keeps plain weights. Both sides must use E8M0 (pow2) scales,
            # as the npu implementation requires.
            #
            # CANN 9 grouped MXFP8 wants [E, K, N] weights and
            # [E, K/64, N, 2] E8M0 scales.
            for scale, weight in (
                (self.gate_up_proj_scale, self.gate_up_proj_weight),
                (self.down_proj_scale, self.down_proj_weight),
            ):
                self.apply_native_layout(weight, Blockfp8WeightNPU950)
                self.apply_native_layout(scale, E8M0ScaleNPU950)

    @override
    @functools.singledispatchmethod
    def forward_no_sum(
        self, routed_x: BatchedRoutedActivation, impl: str = "auto"
    ) -> BatchedExpertResult:
        return super().forward_no_sum(routed_x, impl=impl)

    def _resolve_runtime_weights(self):
        """Weights (and the weight-only flag) the fused-experts ops consume.

        Returns `(gate_up_weight, gate_up_scale, down_weight, down_scale,
        fused_weight_only)`, or None when the fused-experts ops are unavailable and
        the per-expert fallback path must be used instead.
        """
        if is_ascend_950() and Blockfp8WeightNPU950.check_tensor(
            self.gate_up_proj_weight
        ):
            return (
                self.get_native_layout_gate_up_proj_weight(),
                self.get_native_layout_gate_up_proj_scale(),
                self.get_native_layout_down_proj_weight(),
                self.get_native_layout_down_proj_scale(),
                False,
            )
        if triton:
            # FP8 compute: the fused-experts ops consume the FP8 weights directly.
            return (
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                self.down_proj_weight,
                self.down_proj_scale,
                False,
            )
        return None

    @forward_no_sum.register
    def _(
        self, routed_x: IndexedBatchedRoutedActivation, impl: str = "auto"
    ) -> BatchedExpertResult:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward_no_sum(routed_x, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_no_sum_blockfp8_indexed(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            weight_only=fused_weight_only,
            global_num_experts=self.global_n_experts,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
            **self._moe_activation_kwargs(),
        )

    @forward_no_sum.register
    def _(
        self,
        routed_x: ConcatPermutedBatchedRoutedActivationMinimal,
        impl: str = "auto",
    ) -> BatchedExpertResult:
        if not Blockfp8WeightNPU950.check_tensor(self.gate_up_proj_weight):
            return super().forward_no_sum(routed_x, impl=impl)
        if (
            getattr(self, "swiglu_alpha", 1.0) != 1.0
            or getattr(self, "swiglu_beta", 0.0) != 0.0
        ):
            raise NotImplementedError(
                "Custom swiglu_alpha/swiglu_beta are not supported on the 950 MXFP8 MoE"
            )
        out = _blockfp8_moe_950_forward(
            routed_x.concat_activation,
            self.get_native_layout_gate_up_proj_weight(),
            self.get_native_layout_gate_up_proj_scale(),
            self.get_native_layout_down_proj_weight(),
            self.get_native_layout_down_proj_scale(),
            routed_x.n_tokens_per_expert,
            self.swiglu_limit,
        )
        return ConcatPermutedBatchedExpertResultMinimal(concat_activation=out)

    @forward_no_sum.register
    def _(
        self,
        routed_x: PerExpertDenseBatchedRoutedActivationMinimal,
        impl: str = "auto",
    ) -> BatchedExpertResult:
        if Blockfp8WeightNPU950.check_tensor(self.gate_up_proj_weight):
            raise NotImplementedError(
                "Per-expert-dense and iterative blockfp8 MoE paths are not supported "
                "with the Ascend 950 native MXFP8 weight layout. Use an "
                "IndexedBatchedRoutedActivation or "
                "ConcatPermutedBatchedRoutedActivationMinimal input instead."
            )
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward_no_sum(routed_x, impl=impl)
        requested_impl = impl
        try:
            # The selection depends on the input (the DeepGEMM requirements),
            # so the probe must carry this module's conditions - a defaults-only
            # probe would falsely refuse the inputs DeepGEMM can run.
            impl = fused_experts_no_sum_blockfp8_per_expert_dense.resolve_impl(
                impl=impl,
                block_shape=self.scale_block_shape,
                weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
                act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            )
        except NotImplementedError:
            if requested_impl != "auto":
                raise
            return super().forward_no_sum(routed_x, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_no_sum_blockfp8_per_expert_dense(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            activation="silu",
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )

    @override
    @functools.singledispatchmethod
    def forward(
        self,
        routed_x: BatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        return super().forward(routed_x, weights, inplace=inplace, impl=impl)

    @forward.register
    def _(
        self,
        routed_x: IndexedBatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_sum_blockfp8_indexed(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            topk_weights=weights,
            inplace=inplace,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            weight_only=fused_weight_only,
            global_num_experts=self.global_n_experts,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
            **self._moe_activation_kwargs(),
        )

    @forward.register
    def _(
        self,
        routed_x: PerExpertDenseBatchedRoutedActivationMinimal,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        requested_impl = impl
        try:
            # The selection depends on the input (the DeepGEMM requirements),
            # so the probe must carry this module's conditions - a defaults-only
            # probe would falsely refuse the inputs DeepGEMM can run.
            impl = fused_experts_sum_blockfp8_per_expert_dense.resolve_impl(
                impl=impl,
                block_shape=self.scale_block_shape,
                weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
                act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            )
        except NotImplementedError:
            if requested_impl != "auto":
                raise
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            _,
        ) = resolved
        return fused_experts_sum_blockfp8_per_expert_dense(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            topk_weights=weights,
            activation="silu",
            inplace=inplace,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.gate_up_proj_weight[i],
            self.gate_up_proj_scale[i],
            None,
            x_scale=x_scale,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.down_proj_weight[i],
            self.down_proj_scale[i],
            None,
            weight_round_scale_to_pow2=self.weight_round_scale_to_pow2,
            act_round_scale_to_pow2=self.act_round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            act_scale_block_size=self.act_scale_block_size,
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    None,
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: True,
)
class Blockfp8MoeExpertsMergedWeightOnly(Blockfp8MoeExpertsMerged):
    """
    blockfp8 quantized MoeExperts with merged gate and up projection, with bf16
    activations (weight-only).
    """

    def _resolve_runtime_weights(self):
        if not triton:
            return None
        if is_nvidia() or is_muxi():
            # The fused-experts ops decode the FP8 payload bits
            # in-kernel (weight-only GEMM).
            return (
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                self.down_proj_weight,
                self.down_proj_scale,
                True,
            )
        logger.warning(
            f"Weight-only FP8 fused gemm not implemented for {get_device_name()}, falling back to dequant conversion"
        )
        # The dequant implementation follows the auto selection; every
        # implementation decodes either payload storage.
        return (
            blockfp8_weight_dequant(
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                scale_block_shape=self.scale_block_shape,
            ),
            None,
            blockfp8_weight_dequant(
                self.down_proj_weight,
                self.down_proj_scale,
                scale_block_shape=self.scale_block_shape,
            ),
            None,
            False,
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if x_scale is not None:
            raise ValueError("Weight-only FP8 does not support pre-quantized input")
        return weight_only_linear_blockfp8(
            x,
            self.gate_up_proj_weight[i],
            self.gate_up_proj_scale[i],
            None,
            scale_block_shape=self.scale_block_shape,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return weight_only_linear_blockfp8(
            x,
            self.down_proj_weight[i],
            self.down_proj_scale[i],
            None,
            scale_block_shape=self.scale_block_shape,
        )


# Block-FP8 absorb GEMM does not quantize activations: it converts the weights
# to 16-bit and multiplies them with 16-bit activations. All implementations
# therefore register under ("blockfp8", None). Priority selects the fastest
# available path: Blackwell BF16 BMM > FP8 hardware weight conversion >
# software weight decoding.
@QuantizationRegistry.register_absorb_gemm(
    "blockfp8",
    None,
    when=lambda weight_kwargs, act_kwargs: fp8_hw_instructions_allowed(),
    priority=1,
)
@resolve_quant_defaults(WEIGHT_KWARGS["blockfp8"], _BLOCKFP8_ACT_KWARGS_DEFAULTS)
class Blockfp8AbsorbGemmEinsum(QuantizedAbsorbGemmBase):
    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        n_heads: int,
        in_features_per_head: int,
        out_features_per_head: int,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            n_heads,
            in_features_per_head,
            out_features_per_head,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype

        scale_block_shape = self.weight_kwargs["scale_block_shape"]
        self.scale_block_shape = scale_block_shape
        out_blk, in_blk = scale_block_shape
        if out_features_per_head % out_blk != 0:
            raise NotImplementedError(
                f"out_features_per_head({out_features_per_head}) must be a "
                f"multiple of scale_block_shape[0]({out_blk})"
            )
        if in_features_per_head % in_blk != 0:
            raise NotImplementedError(
                f"in_features_per_head({in_features_per_head}) must be a "
                f"multiple of scale_block_shape[1]({in_blk})"
            )
        self.act_scale_block_size = _blockfp8_act_scale_block_size(
            self.act_kwargs, scale_block_shape
        )
        group_n = scale_block_shape[0]
        group_k = self.act_scale_block_size

        self.weight = torch.nn.Parameter(
            torch.empty(
                n_heads, out_features_per_head, in_features_per_head, dtype=dtype
            ),
            requires_grad=False,
        )

        scale_rows, scale_cols = blockfp8_scale_shape(
            out_features_per_head,
            in_features_per_head,
            scale_block_shape=scale_block_shape,
        )
        self.scale = torch.nn.Parameter(
            torch.empty(
                n_heads,
                scale_rows,
                scale_cols,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.group_n = group_n
        self.group_k = group_k

    def forward(
        self,
        x: torch.Tensor,
        contiguous_output: bool = False,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # `out` is part of the shared absorb-GEMM contract. The block-FP8 einsum
        # kernel allocates its own output; this class does not advertise
        # `supports_strided_out`, so callers must not pass one here.
        assert out is None, (
            f"{type(self).__name__} does not support out=; "
            "callers must check supports_strided_out() first"
        )
        if x.dim() == 3:
            seq, n_head, n_hidden = x.shape
            bs = None
        else:
            bs, seq, n_head, n_hidden = x.shape
            x = x.view(bs * seq, n_head, n_hidden)

        y = self._einsum(x, contiguous_output)

        if bs is not None:
            y = y.view(bs, seq, y.shape[-2], y.shape[-1])
        return y

    def _einsum(self, x: torch.Tensor, contiguous_output: bool) -> torch.Tensor:
        return blockfp8_einsum_shc_hdc_shd(
            x,
            self.weight,
            self.scale,
            scale_block_shape=self.scale_block_shape,
            group_n=self.group_n,
            group_k=self.group_k,
            weight_only=False,
            contiguous_output=contiguous_output,
        )


@QuantizationRegistry.register_absorb_gemm(
    "blockfp8",
    None,
    when=lambda weight_kwargs, act_kwargs: (
        is_blackwell() and fp8_hw_instructions_allowed()
    ),
    priority=2,
)
@resolve_quant_defaults(WEIGHT_KWARGS["blockfp8"], _BLOCKFP8_ACT_KWARGS_DEFAULTS)
class Blockfp8AbsorbGemmBmm(QuantizedAbsorbGemmBase):
    """Block-FP8 absorb GEMM with a BF16 batched-GEMM fast path.

    The checkpoint stores block-FP8 weight and scale. `Model.preprocess_state_dict`
    dequantizes them into the module's BF16 `weight` before loading, so the
    module keeps only one BF16 weight. Forward uses cuBLAS `torch.bmm`.
    """

    def __init__(
        self,
        n_heads: int,
        in_features_per_head: int,
        out_features_per_head: int,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            n_heads,
            in_features_per_head,
            out_features_per_head,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )
        scale_block_shape = self.weight_kwargs["scale_block_shape"]
        self.scale_block_shape = scale_block_shape
        out_blk, in_blk = scale_block_shape
        if out_features_per_head % out_blk != 0:
            raise NotImplementedError(
                f"out_features_per_head({out_features_per_head}) must be a "
                f"multiple of scale_block_shape[0]({out_blk})"
            )
        if in_features_per_head % in_blk != 0:
            raise NotImplementedError(
                f"in_features_per_head({in_features_per_head}) must be a "
                f"multiple of scale_block_shape[1]({in_blk})"
            )
        # On Blackwell, the block-FP8 Triton einsum reads each 64x64 scale
        # block repeatedly and cannot saturate bandwidth; it measured 1.6x to
        # 8x slower than `torch.bmm`. Keep only the dequantized weight because
        # the BMM path does not need the original block-FP8 tensors.
        self.weight = torch.nn.Parameter(
            torch.empty(
                n_heads,
                out_features_per_head,
                in_features_per_head,
                dtype=torch.get_default_dtype(),
            ),
            requires_grad=False,
        )

    def try_convert_checkpoint_weight(
        self,
        state_dict: dict[str, Any],
        name: str,
        model_dtype: torch.dtype,
    ) -> bool:
        if not name.endswith("weight"):
            return False
        weight = state_dict[name]
        if weight.element_size() != 1:
            raise ValueError(
                f"Block-FP8 absorb checkpoint weight {name!r} must use "
                f"1-byte storage, got {weight.dtype}"
            )
        scale_name = name[: -len("weight")] + "scale"
        if scale_name not in state_dict:
            raise ValueError(
                f"Block-FP8 absorb checkpoint is missing {scale_name!r} for {name!r}"
            )
        scale = state_dict.pop(scale_name)
        impl = "auto" if weight.is_cuda else "torch_emulated"
        state_dict[name] = blockfp8_weight_dequant(
            weight,
            scale,
            scale_block_shape=self.scale_block_shape,
            impl=impl,
        ).to(model_dtype)
        return True

    def supports_strided_out(self) -> bool:
        """`forward(x, *, out=...)` 是否能直接写入 `out`，不做额外拷贝。"""
        return True

    def forward(
        self,
        x: torch.Tensor,
        contiguous_output: bool = False,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """计算 `einsum("shc,hdc->shd", x, weight)`。

        给出 `out` 时，它必须是 `[s, h, d]` 且最后一维连续的 tensor。它可以是
        更宽 buffer 的列切片；decode 路径用这种方式把 q_nope 直接写进 FlashMLA
        的 `[rows, h, 576]` query buffer。

        BMM 路径分配的默认输出是连续的；`contiguous_output` 仅为保持共享
        absorb GEMM 接口而保留。
        """
        assert x.dtype == self.weight.dtype
        assert x.device == self.weight.device
        assert x.stride(-1) == 1

        if x.dim() == 3:
            seq, n_head, n_hidden = x.shape
            bs = None
        else:
            bs, seq, n_head, n_hidden = x.shape
            x = x.view(bs * seq, n_head, n_hidden)
            if out is not None:
                out = out.view(bs * seq, out.shape[-2], out.shape[-1])

        if out is None:
            out = x.new_empty((x.shape[0], n_head, self.out_features_per_head))
        assert out.stride(-1) == 1
        # A: [h, s, c]（x 的视图），B: [h, c, d]（权重的视图），
        # C: [h, s, d]（`out` 的视图）。cuBLAS strided-batched 可以直接处理
        # head 和 token 交错的 stride，不需要拷贝。
        torch.bmm(
            x.transpose(0, 1),
            self.weight.transpose(1, 2),
            out=out.transpose(0, 1),
        )
        y = out

        if bs is not None:
            y = y.view(bs, seq, y.shape[-2], y.shape[-1])
        return y


# Fallback that decodes FP8 weights in software. It registers with the lowest
# priority so it serves only requests where no hardware path is available.
@QuantizationRegistry.register_absorb_gemm(
    "blockfp8",
    None,
    when=lambda weight_kwargs, act_kwargs: True,
    priority=0,
)
class Blockfp8AbsorbGemmWeightOnlyEinsum(Blockfp8AbsorbGemmEinsum):
    """
    blockfp8 quantized AbsorbGemm with unquantized (weight-only) 16-bit
    activations.
    """

    def _einsum(self, x: torch.Tensor, contiguous_output: bool) -> torch.Tensor:
        return blockfp8_einsum_shc_hdc_shd(
            x,
            self.weight,
            self.scale,
            scale_block_shape=self.scale_block_shape,
            group_n=self.group_n,
            group_k=self.group_k,
            weight_only=True,
            contiguous_output=contiguous_output,
        )
