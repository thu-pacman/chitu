# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional
from typing_extensions import override
from logging import getLogger

from chitu.lazy import eval_lazy
import torch

from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.quantization.base import (
    QuantizedLinearBase,
    QuantizedMoeExpertsUnmerged,
    QuantizedMoeExpertsMerged,
)
from chitu.quantization.registry import QuantizationRegistry
from chitu.ops.quant import (
    fp4_raise_to_fp8_blockfp4_gemm,
    weight_only_blockfp4_gemm,
    weight_only_blockfp4_single_scale_gemm,
    blockfp8_act_quant,
    blockfp4_gemm,
)
from chitu.device_type import get_device_name, is_muxi, is_nvidia, is_blackwell
from chitu.utils import (
    ceil_div,
    fp4_hw_instructions_allowed,
    fp8_hw_instructions_allowed,
    parse_dtype,
)
from chitu.global_vars import get_global_args
from chitu.quant_kwargs import ACT_KWARGS, resolve_quant_defaults, WEIGHT_KWARGS
from chitu.native_layout import (
    NativeLayoutMixin,
    BlackwellMXFP4MOEPadWeight,
    BlackwellMXFP4MOEScalePadToSwizzled,
    Blockfp4LinearPackedWeightPadToShape,
    Blockfp4LinearScalePadToSwizzled,
    Packed4BitWeightAlongK,
    Packed4BitWeightAlongKContig,
    Packed4BitWeightNPUNative,
    LinearScaleToSwizzled,
    nvfp4_moe_down_proj_n_padded,
)
from chitu.moe.batched_expert_result import BatchedExpertResult
from chitu.moe.batched_routed_activation import (
    BatchedRoutedActivation,
    IndexedBatchedRoutedActivation,
)
from chitu.ops.utils import make_op_dispatcher

from chitu.optdep import hard_fp4_kernels, triton, torch_npu

if torch_npu:
    from chitu.npu_utils import fused_experts_no_sum_npu
if triton:
    from chitu.moe.experts import fused_experts_blockfp4


logger = getLogger(__name__)


def linear_blockfp4(
    x: torch.Tensor,
    weight: Packed4BitWeightAlongK,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    x_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Quantized linear with blockfp4 weights and nvfp4-quantized activations (W4A4).

    The activations are quantized to fp4 inside the Blackwell GEMM, derived from
    the weight's block and global scales. The weight needs the k_stride=1
    swizzled layout.

    Args:
        x (torch.Tensor): The input tensor (fp16/bf16).
        weight (Packed4BitWeightAlongK): The weight tensor.
        weight_scale (torch.Tensor): The first-level scale tensor.
        weight_scale_2 (torch.Tensor): The second-level scale tensor.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        x_scale: Unsupported - the activation quantization happens inside the GEMM.

    Returns:
        torch.Tensor: The result of the linear transformation.
    """
    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    if x_scale is not None:
        raise ValueError(f"No x_scale is supported for {x.dtype=}")
    k_w = weight.layout_tensor.shape[-1] * 2
    k_x = x.shape[-1]
    if k_x < k_w:
        x = eval_lazy(x)
        x = torch.nn.functional.pad(x, (0, k_w - k_x), value=0).contiguous()
    elif k_x > k_w:
        raise AssertionError(
            f"activation K {k_x} exceeds weight K {k_w} (packed last dim "
            f"{weight.layout_tensor.shape[-1]})"
        )
    assert (
        x.shape[-1] == weight.layout_tensor.shape[-1] * 2
    ), f"{x.shape=}, {weight.layout_tensor.shape=}"
    y = blockfp4_gemm(
        x,
        weight.layout_tensor,
        weight_scale,
        weight_scale_2,
        alpha=None,
        out_dtype=torch.get_default_dtype(),
    )
    if bias is not None:
        y += bias
    return y


def blockfp8_act_linear_blockfp4(
    x: torch.Tensor,
    weight: Packed4BitWeightAlongK,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    scale_block_size: int,
    bias: Optional[torch.Tensor] = None,
    *,
    x_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Quantized linear with blockfp4 weights and blockfp8-quantized activations (W4A8).

    The activations are quantized to blockfp8 with `scale_block_size`-wide
    K-axis scale groups (or taken pre-quantized with `x_scale`), and the
    weights are decoded from fp4 to fp8 inside the GEMM.

    Args:
        x (torch.Tensor): The input tensor (fp16/bf16, or fp8 with `x_scale`).
        weight (Packed4BitWeightAlongK): The weight tensor.
        weight_scale (torch.Tensor): The first-level scale tensor.
        weight_scale_2 (torch.Tensor): The second-level scale tensor.
        scale_block_size (int): The K-axis block size of the act scales.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        x_scale: The scale of the input tensor, if the input tensor is quantized.

    Returns:
        torch.Tensor: The result of the linear transformation.
    """
    x_shape = x.shape
    if x.dtype in {torch.float16, torch.bfloat16}:
        x = x.view(-1, x_shape[-1])
        x, x_scale = blockfp8_act_quant(x, scale_block_size=scale_block_size)
    elif x.dtype == torch.float8_e4m3fn:
        assert x_scale is not None
        x = x.view(-1, x_shape[-1])
        x_scale = x_scale.view(-1, x_scale.shape[-1])
    else:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    assert weight_scale is not None
    y = fp4_raise_to_fp8_blockfp4_gemm(
        x,
        x_scale,
        weight,
        weight_scale,
        weight_scale_2,
        scale_block_size=scale_block_size,
    )
    if bias is not None:
        y = (y + bias).to(y.dtype)
    return y.view(x_shape[:-1] + y.shape[-1:])


def weight_only_linear_blockfp4(
    x: torch.Tensor,
    weight: Packed4BitWeightAlongK,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    x_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Quantized linear with blockfp4 weights and unquantized activations (W4A16).

    The weights are decoded from fp4 inside the GEMM; the activations stay in
    their 16-bit dtype.

    Args:
        x (torch.Tensor): The input tensor (fp16/bf16).
        weight (Packed4BitWeightAlongK): The weight tensor.
        weight_scale (torch.Tensor): The first-level scale tensor.
        weight_scale_2 (torch.Tensor): The second-level scale tensor.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        x_scale: Unsupported - the activations are not quantized.

    Returns:
        torch.Tensor: The result of the linear transformation.
    """
    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    if x_scale is not None:
        raise ValueError(f"No x_scale is supported for {x.dtype=}")
    if is_nvidia() or is_muxi():
        y = weight_only_blockfp4_gemm(x, weight, weight_scale, weight_scale_2)
        if bias is not None:
            y += bias
        return y
    else:
        raise NotImplementedError(
            f"Weight-only FP4 fused gemm not implemented for {get_device_name()}"
        )
        # FIXME: Use a dequant-then-compute approach


# The blockfp4 weight defaults: the union of the served types' entries (the
# classes serve both `blockfp4` and `blockfp4_merged`; the shared keys agree,
# and `merged_global_scale` is owned by `blockfp4_merged`). `block_shape_2`'s
# default is None (one second-level scale for the whole matrix), which the
# decorator leaves unfilled - the classes read it with `.get`.
_BLOCKFP4_WEIGHT_KWARGS_DEFAULTS = {
    **WEIGHT_KWARGS["blockfp4"],
    **WEIGHT_KWARGS["blockfp4_merged"],
}
# The blockfp4 chain's act-group default: the W4A8 GEMM's act group, owned by
# the blockfp4 act entry - not the registered act type's entry (the blockfp8
# act entry's `scale_block_size` is weight-relative).
_BLOCKFP4_ACT_KWARGS_DEFAULTS = {
    "scale_block_size": ACT_KWARGS["blockfp4"]["scale_block_size"]
}
# The W4A8 fused-experts selection's act defaults: the act scale rounding,
# owned by the registered act type's entry (blockfp8). The act group is left
# out: the fused kernel derives it from the weight's K block (the linear
# W4A8 GEMM, by contrast, reads the group from the act kwargs).
_W4A8_FUSED_EXPERTS_ACT_KWARGS_DEFAULTS = {
    "round_scale_to_pow2": ACT_KWARGS["blockfp8"]["round_scale_to_pow2"]
}


@resolve_quant_defaults(_BLOCKFP4_WEIGHT_KWARGS_DEFAULTS, _BLOCKFP4_ACT_KWARGS_DEFAULTS)
class Blockfp4LinearBase(NativeLayoutMixin, QuantizedLinearBase):
    """
    block 4-bit weight and activation quantized linear layer.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        has_bias: If set to True, the layer will have a bias.
        bias_dtype: The desired data type of the bias.
        weight_kwargs: `block_shape` is the block shape (in, out) of first-level
            scaling (default (16, 1)); `block_shape_2` is the block shape (in, out)
            of second-level scaling (default: the full weight tensor);
            `no_input_scale` drops the checkpoint's activation global scale.
        act_kwargs: `scale_block_size` is the K-axis block size of the act
            the W4A8 fallback of the blockfp4 chain.
    """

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
        super().__init__(
            in_features,
            out_features,
            has_bias,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )

        block_shape = self.weight_kwargs["block_shape"]
        block_shape_2 = self.weight_kwargs.get("block_shape_2")
        if block_shape_2 is None:
            block_shape_2 = (in_features, out_features)
        no_input_scale = self.weight_kwargs["no_input_scale"]

        self.act_scale_block_size = self.act_kwargs["scale_block_size"]

        self.weight = torch.nn.Parameter(
            torch.empty(
                (
                    out_features,
                    in_features,
                ),
            ),
            requires_grad=False,
        )

        block_in, block_out = block_shape
        self.block_shape = block_shape

        from chitu.models.registry import ModelType

        if (
            get_global_args().models.type == ModelType.HF_LLAMA
            and get_global_args().infer.npu_fusion_fp4
        ):
            dtype = torch.bfloat16
        else:
            dtype = torch.uint8

        self.register_parameter(
            "weight_scale",
            torch.nn.Parameter(
                torch.empty(
                    ceil_div(out_features, block_out),
                    ceil_div(in_features, block_in),
                    dtype=dtype,
                ),
                requires_grad=False,
            ),
        )

        block_2_in, block_2_out = block_shape_2
        assert out_features % block_2_out == 0, f"{out_features=}, {block_2_out=}"
        assert in_features % block_2_in == 0, f"{in_features=}, {block_2_in=}"
        if not no_input_scale:
            self.register_parameter(
                "input_scale",
                torch.nn.Parameter(
                    torch.empty(
                        out_features // block_2_out,
                        in_features // block_2_in,
                        dtype=torch.float32,
                    ),
                    requires_grad=False,
                ),
            )
        self.register_parameter(
            "weight_scale_2",
            torch.nn.Parameter(
                torch.empty(
                    out_features // block_2_out,
                    in_features // block_2_in,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            ),
        )

        if has_bias:
            self.register_parameter(
                "bias",
                torch.nn.Parameter(
                    torch.empty(out_features, dtype=bias_dtype),
                    requires_grad=False,
                ),
            )
        else:
            self.register_parameter("bias", None)

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.weight, Packed4BitWeightAlongKContig, state_dict_convert=False
        )


# Blackwell always takes the `Blockfp4LinearPackKStride1` class instead (see its
# registration).
@QuantizationRegistry.register_linear(
    "blockfp4",
    "blockfp8",
    when=lambda weight_kwargs, act_kwargs: is_nvidia()
    and fp8_hw_instructions_allowed(),
)
@QuantizationRegistry.register_linear(
    "blockfp4_merged",
    "blockfp8",
    when=lambda weight_kwargs, act_kwargs: is_nvidia()
    and fp8_hw_instructions_allowed(),
)
class Blockfp4LinearPackKStride64(Blockfp4LinearBase):
    """
    Blockfp4Linear with weight in Packed4BitWeightAlongK (k_stride=64) layout,
    with blockfp8-quantized activations (weights raised to fp8 in-GEMM).
    """

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.weight, Packed4BitWeightAlongK, k_stride=64)

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return blockfp8_act_linear_blockfp4(
            x,
            self.get_native_layout_weight(),
            self.weight_scale,
            self.weight_scale_2,
            scale_block_size=self.act_scale_block_size,
            bias=self.bias,
        )


# The no-activation-quantization selection of the blockfp4 chain: bf16 activations
# computed against software-decoded FP4 weights. The chain walk prefers the
# lower-precision-activation selections whenever their kernels are available, so
# this class serves the requests that fall through to the no-activation-
# quantization selection - including rules that explicitly request it on
# FP8-capable platforms.
@QuantizationRegistry.register_linear(
    "blockfp4", None, when=lambda weight_kwargs, act_kwargs: is_nvidia()
)
@QuantizationRegistry.register_linear(
    "blockfp4_merged", None, when=lambda weight_kwargs, act_kwargs: is_nvidia()
)
class Blockfp4LinearPackKStride64WeightOnly(Blockfp4LinearPackKStride64):
    """
    Blockfp4Linear with weight in Packed4BitWeightAlongK (k_stride=64) layout,
    with unquantized (weight-only) 16-bit activations.
    """

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return weight_only_linear_blockfp4(
            x,
            self.get_native_layout_weight(),
            self.weight_scale,
            self.weight_scale_2,
            bias=self.bias,
        )


# The class quantizes activations to nvfp4 inside the Blackwell GEMM (act_type
# `blockfp4`). The FP4 hardware instructions this needs are only allowed with
# `infer.raise_lower_bit_float_to=None`.
@QuantizationRegistry.register_linear(
    "blockfp4",
    "blockfp4",
    when=lambda weight_kwargs, act_kwargs: is_blackwell()
    and fp4_hw_instructions_allowed(),
    priority=1,
)
@QuantizationRegistry.register_linear(
    "blockfp4_merged",
    "blockfp4",
    when=lambda weight_kwargs, act_kwargs: is_blackwell()
    and fp4_hw_instructions_allowed(),
    priority=1,
)
class Blockfp4LinearPackKStride1(Blockfp4LinearBase):
    """
    Blockfp4Linear with weight in Packed4BitWeightAlongK (k_stride=1) layout.
    """

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.weight,
            Blockfp4LinearPackedWeightPadToShape,
            padded_shape=[
                self.weight.shape[0],
                ((self.weight.shape[1] * 2 + 255) // 256 * 256) // 2,
            ],
        )
        self.apply_native_layout(
            self.weight_scale,
            Blockfp4LinearScalePadToSwizzled,
            padded_shape=[
                self.weight_scale.shape[0],
                max(
                    (self.weight_scale.shape[1] + 7) // 8 * 8,
                    ceil_div(
                        ((self.weight.shape[1] * 2 + 255) // 256 * 256),
                        self.block_shape[0],
                    ),
                ),
            ],
        )

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp4(
            x,
            self.get_native_layout_weight(),
            self.weight_scale,
            self.weight_scale_2,
            bias=self.bias,
        )


@QuantizationRegistry.register_linear(
    "blockfp4", None, when=lambda weight_kwargs, act_kwargs: bool(torch_npu), priority=2
)
class Blockfp4LinearPackNPUNative(Blockfp4LinearBase):
    """
    Blockfp4Linear with weight in Packed4BitWeightNPUNative layout.
    """

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.weight, Packed4BitWeightNPUNative)

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        y = weight_only_blockfp4_single_scale_gemm(
            x, self.get_native_layout_weight(), self.weight_scale
        )
        if self.bias is not None:
            y += self.bias
        return y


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
def fused_experts_no_sum_blockfp4_indexed(
    hidden_states,
    w1,
    w2,
    *,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_scale_2: Optional[torch.Tensor] = None,
    w2_scale_2: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_no_sum_blockfp4_indexed.register_auto
def _auto_fused_experts_no_sum_blockfp4_indexed():
    if triton:
        return "triton"
    raise NotImplementedError


@fused_experts_no_sum_blockfp4_indexed.register("triton", available=bool(triton))
def _fused_experts_no_sum_blockfp4_indexed_triton(
    hidden_states,
    w1,
    w2,
    *,
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_scale_2: Optional[torch.Tensor] = None,
    w2_scale_2: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
):
    return fused_experts_blockfp4(
        hidden_states,
        w1=w1,
        w2=w2,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_scale2=w1_scale_2,
        w2_scale2=w2_scale_2,
        block_shape=block_shape,
        weight_only=weight_only,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        experts_start_idx=experts_start_idx,
    )


@make_op_dispatcher
def fused_experts_sum_blockfp4_indexed(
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
    w1_scale_2: Optional[torch.Tensor] = None,
    w2_scale_2: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_sum_blockfp4_indexed.register_auto
def _auto_fused_experts_sum_blockfp4_indexed():
    if triton:
        return "triton"
    raise NotImplementedError


@fused_experts_sum_blockfp4_indexed.register("triton", available=bool(triton))
def _fused_experts_sum_blockfp4_indexed_triton(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_scale_2: Optional[torch.Tensor] = None,
    w2_scale_2: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    act_round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
    impl: str,
):
    output = fused_experts_no_sum_blockfp4_indexed(
        hidden_states,
        w1,
        w2,
        impl=impl,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_scale_2=w1_scale_2,
        w2_scale_2=w2_scale_2,
        block_shape=block_shape,
        weight_only=weight_only,
        act_round_scale_to_pow2=act_round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        experts_start_idx=experts_start_idx,
    )
    return _finalize_fused_experts_sum_output(
        output, hidden_states, topk_weights=topk_weights, inplace=inplace
    )


@resolve_quant_defaults(_BLOCKFP4_WEIGHT_KWARGS_DEFAULTS, _BLOCKFP4_ACT_KWARGS_DEFAULTS)
class Blockfp4MoeExpertsUnmergedBase(NativeLayoutMixin, QuantizedMoeExpertsUnmerged):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightAlongK (k_stride=1) layout,
    and unmerged gate and up projection.
    """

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
        no_input_scale = self.weight_kwargs["no_input_scale"]

        quant_scale_stride = 16

        scale_in_features = ceil_div(dim, quant_scale_stride)
        self.gate_proj_weight = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim,
                dim,
            ),
            requires_grad=False,
        )
        self.gate_proj_weight_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim,
                scale_in_features,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.gate_proj_weight_scale_2 = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        if not no_input_scale:
            self.gate_proj_input_scale = torch.nn.Parameter(
                torch.empty(
                    self.group_size,
                    1,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
        self.up_proj_weight = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim,
                dim,
            ),
            requires_grad=False,
        )
        self.up_proj_weight_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim,
                scale_in_features,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.up_proj_weight_scale_2 = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        if not no_input_scale:
            self.up_proj_input_scale = torch.nn.Parameter(
                torch.empty(
                    self.group_size,
                    1,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
        down_proj_scale_in_features = ceil_div(moe_inter_dim, quant_scale_stride)
        down_proj_scale_out_features = dim
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                dim,
                moe_inter_dim,
            ),
            requires_grad=False,
        )
        self.down_proj_weight_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_proj_scale_out_features,
                down_proj_scale_in_features,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.down_proj_weight_scale_2 = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        if not no_input_scale:
            self.down_proj_input_scale = torch.nn.Parameter(
                torch.empty(
                    self.group_size,
                    1,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.gate_proj_weight,
            Packed4BitWeightAlongKContig,
            state_dict_convert=False,
        )
        self.apply_native_layout(
            self.up_proj_weight, Packed4BitWeightAlongKContig, state_dict_convert=False
        )
        self.apply_native_layout(
            self.down_proj_weight,
            Packed4BitWeightAlongKContig,
            state_dict_convert=False,
        )

    def _per_expert_linear(
        self,
        x: torch.Tensor,
        weight: Packed4BitWeightAlongK,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        *,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One expert's projection with blockfp8-quantized activations (W4A8).

        The act blocks are [128, 128], matching the fused-experts path.
        Weight-only subclasses override this with the unquantized-activation
        linear.
        """
        return blockfp8_act_linear_blockfp4(
            x, weight, weight_scale, weight_scale_2, 128, None, x_scale=x_scale
        )

    @override
    def forward_ith_expert_gate(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._per_expert_linear(
            x,
            self.get_native_layout_gate_proj_weight()[i],
            self.gate_proj_weight_scale[i],
            self.gate_proj_weight_scale_2[i],
            x_scale=x_scale,
        )

    @override
    def forward_ith_expert_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._per_expert_linear(
            x,
            self.get_native_layout_up_proj_weight()[i],
            self.up_proj_weight_scale[i],
            self.up_proj_weight_scale_2[i],
            x_scale=x_scale,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self._per_expert_linear(
            x,
            self.get_native_layout_down_proj_weight()[i],
            self.down_proj_weight_scale[i],
            self.down_proj_weight_scale_2[i],
        )


@resolve_quant_defaults(_BLOCKFP4_WEIGHT_KWARGS_DEFAULTS, _BLOCKFP4_ACT_KWARGS_DEFAULTS)
class Blockfp4MoeExpertsMergedBase(NativeLayoutMixin, QuantizedMoeExpertsMerged):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightAlongK (k_stride=1) layout,
    and merged gate and up projection.
    """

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
        no_input_scale = self.weight_kwargs["no_input_scale"]
        merged_global_scale = self.weight_kwargs["merged_global_scale"]

        quant_scale_stride = 16

        scale_in_features = ceil_div(dim, quant_scale_stride)
        self.gate_up_proj_weight = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim * 2,
                dim,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_weight_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                moe_inter_dim * 2,
                scale_in_features,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_weight_scale_2 = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1 if merged_global_scale else 2,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_input_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1 if merged_global_scale else 2,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        down_proj_scale_in_features = ceil_div(moe_inter_dim, quant_scale_stride)
        down_proj_scale_out_features = dim
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                dim,
                moe_inter_dim,
            ),
            requires_grad=False,
        )
        self.down_proj_weight_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_proj_scale_out_features,
                down_proj_scale_in_features,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.down_proj_weight_scale_2 = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                1,
                1,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        if not no_input_scale:
            self.down_proj_input_scale = torch.nn.Parameter(
                torch.empty(
                    self.group_size,
                    1,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.gate_up_proj_weight,
            Packed4BitWeightAlongKContig,
            state_dict_convert=False,
        )
        self.apply_native_layout(
            self.down_proj_weight,
            Packed4BitWeightAlongKContig,
            state_dict_convert=False,
        )

    def _per_expert_linear(
        self,
        x: torch.Tensor,
        weight: Packed4BitWeightAlongK,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        *,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One expert's projection with blockfp8-quantized activations (W4A8).

        The act blocks are [128, 128], matching the fused-experts path.
        Weight-only subclasses override this with the unquantized-activation
        linear.
        """
        return blockfp8_act_linear_blockfp4(
            x, weight, weight_scale, weight_scale_2, 128, None, x_scale=x_scale
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._per_expert_linear(
            x,
            self.get_native_layout_gate_up_proj_weight()[i],
            self.gate_up_proj_weight_scale[i],
            self.gate_up_proj_weight_scale_2[i],
            x_scale=x_scale,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self._per_expert_linear(
            x,
            self.get_native_layout_down_proj_weight()[i],
            self.down_proj_weight_scale[i],
            self.down_proj_weight_scale_2[i],
        )


@QuantizationRegistry.register_moe_experts(
    "blockfp4",
    "blockfp4",
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_blackwell()
    and bool(hard_fp4_kernels)
    and fp4_hw_instructions_allowed(),
    priority=1,
)
@QuantizationRegistry.register_moe_experts(
    "blockfp4_merged",
    "blockfp4",
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_blackwell()
    and bool(hard_fp4_kernels)
    and fp4_hw_instructions_allowed(),
    priority=1,
)
class Blockfp4MoeExpertsBlackwell(Blockfp4MoeExpertsMergedBase):

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.gate_up_proj_weight,
            BlackwellMXFP4MOEPadWeight,
            padded_shape=[
                self.gate_up_proj_weight.shape[0],
                (self.gate_up_proj_weight.shape[1] // 2 + 255) // 256 * 256 * 2,
                ((self.gate_up_proj_weight.shape[2] * 2 + 255) // 256 * 256) // 2,
            ],
        )
        self.apply_native_layout(
            self.down_proj_weight,
            BlackwellMXFP4MOEPadWeight,
            padded_shape=[
                self.down_proj_weight.shape[0],
                nvfp4_moe_down_proj_n_padded(
                    self.down_proj_weight.shape[1], self.down_proj_weight.shape[2]
                ),
                ((self.down_proj_weight.shape[2] * 2 + 255) // 256 * 256) // 2,
            ],
        )
        self.apply_native_layout(
            self.gate_up_proj_weight_scale,
            BlackwellMXFP4MOEScalePadToSwizzled,
            padded_shape=[
                self.gate_up_proj_weight_scale.shape[0],
                (self.gate_up_proj_weight_scale.shape[1] // 2 + 255) // 256 * 256 * 2,
                (self.gate_up_proj_weight_scale.shape[2] + 7) // 8 * 8,
            ],
        )
        self.apply_native_layout(
            self.down_proj_weight_scale,
            BlackwellMXFP4MOEScalePadToSwizzled,
            padded_shape=[
                self.down_proj_weight_scale.shape[0],
                nvfp4_moe_down_proj_n_padded(
                    self.down_proj_weight.shape[1], self.down_proj_weight.shape[2]
                ),
                ((self.down_proj_weight.shape[2] * 2 + 255) // 256 * 256) // 16,
            ],
        )

    @override
    def forward(
        self,
        routed_x: BatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        if self.swiglu_limit is not None:
            raise NotImplementedError(
                "swiglu_limit is not implemented for Chitu's Blackwell blockfp4 fused MoE wrapper"
            )
        x, indices = routed_x.activation, routed_x.token_to_expert_indices
        shape = x.size()
        x = eval_lazy(x)
        x = x.view(-1, self.dim)
        w1 = self.get_native_layout_gate_up_proj_weight().layout_tensor
        k1 = w1.shape[2] * 2
        if x.shape[1] < k1:
            x = torch.nn.functional.pad(x, (0, k1 - x.shape[1]), value=0).contiguous()
        elif x.shape[1] > k1:
            raise AssertionError(
                f"MoE activation K {x.shape[1]} exceeds padded gate_up K {k1}"
            )

        bs = x.size(0)
        use_decode_path = bs <= 128
        backend = (
            hard_fp4_kernels.fused_moe_decode.scaled_fp4_fused_moe_decode
            if use_decode_path
            else hard_fp4_kernels.cuda_nvfp4_fused_moe
        )
        w2 = self.get_native_layout_down_proj_weight().layout_tensor
        n2_pad = w2.size(1)
        # Fused decode and Cutlass paths both fill ``output[:, :N2]``. Inplace uses ``X`` as
        # ``output``; that buffer is only ``K1`` wide after ``x`` pad. If ``N2 > K1``, inplace
        # overflows (often surfaces as illegal access at the next NCCL sync).
        fused_out_rows = x.size(0)
        fused_safe_inplace = n2_pad <= k1
        y = x
        if not (inplace and fused_safe_inplace):
            y = torch.empty(
                (fused_out_rows, n2_pad),
                dtype=x.dtype,
                device=x.device,
            )
        backend(
            y,
            x,
            w1,
            self.gate_up_proj_weight_scale,
            self.gate_up_proj_weight_scale_2,
            w2,
            self.down_proj_weight_scale,
            self.down_proj_weight_scale_2,
            weights,
            indices,
        )

        if n2_pad != self.dim:
            y = y[..., : self.dim]
        return y.reshape(shape)


@QuantizationRegistry.register_moe_experts(
    "blockfp4",
    "blockfp8",
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_nvidia()
    and bool(triton)
    and fp8_hw_instructions_allowed(),
)
@QuantizationRegistry.register_moe_experts(
    "blockfp4_merged",
    "blockfp8",
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_nvidia()
    and bool(triton)
    and fp8_hw_instructions_allowed(),
)
# The re-declaration replaces the base's fill (see `resolve_quant_defaults`),
# so the weight defaults are re-declared for the base's reads; the act side
# swaps the base's act-group default for this selection's rounding default.
@resolve_quant_defaults(
    _BLOCKFP4_WEIGHT_KWARGS_DEFAULTS,
    _W4A8_FUSED_EXPERTS_ACT_KWARGS_DEFAULTS,
)
class Blockfp4MoeExpertsPackKStride64(Blockfp4MoeExpertsMergedBase):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightAlongK (k_stride=64) layout,
    with blockfp8-quantized activations (weights raised to fp8 in-GEMM).
    """

    # Whether the fused-experts kernels quantize activations to blockfp8 (False)
    # or compute on unquantized 16-bit activations (True).
    _weight_only = False

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.gate_up_proj_weight, Packed4BitWeightAlongK, k_stride=64
        )
        self.apply_native_layout(
            self.down_proj_weight, Packed4BitWeightAlongK, k_stride=64
        )

    @override
    def forward_no_sum(
        self, routed_x: BatchedRoutedActivation, impl: str = "auto"
    ) -> BatchedExpertResult:
        assert isinstance(routed_x, IndexedBatchedRoutedActivation)
        return fused_experts_no_sum_blockfp4_indexed(
            routed_x,
            w1=self.get_native_layout_gate_up_proj_weight().layout_tensor,
            w2=self.get_native_layout_down_proj_weight().layout_tensor,
            w1_scale=self.gate_up_proj_weight_scale,
            w2_scale=self.down_proj_weight_scale,
            w1_scale_2=self.gate_up_proj_weight_scale_2,
            w2_scale_2=self.down_proj_weight_scale_2,
            block_shape=[128, 128],
            weight_only=self._weight_only,
            act_round_scale_to_pow2=self.act_kwargs["round_scale_to_pow2"],
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )

    @override
    def forward(
        self,
        routed_x: BatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        assert isinstance(routed_x, IndexedBatchedRoutedActivation)
        return fused_experts_sum_blockfp4_indexed(
            routed_x,
            w1=self.get_native_layout_gate_up_proj_weight().layout_tensor,
            w2=self.get_native_layout_down_proj_weight().layout_tensor,
            topk_weights=weights,
            inplace=inplace,
            w1_scale=self.gate_up_proj_weight_scale,
            w2_scale=self.down_proj_weight_scale,
            w1_scale_2=self.gate_up_proj_weight_scale_2,
            w2_scale_2=self.down_proj_weight_scale_2,
            block_shape=[128, 128],
            weight_only=self._weight_only,
            act_round_scale_to_pow2=self.act_kwargs["round_scale_to_pow2"],
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )


# The no-activation-quantization selection of the blockfp4 chain: bf16 activations
# computed against software-decoded FP4 weights. The chain walk prefers the
# lower-precision-activation selections whenever their kernels are available, so
# this class serves the requests that fall through to the no-activation-
# quantization selection - including rules that explicitly request it on
# FP8-capable platforms.
@QuantizationRegistry.register_moe_experts(
    "blockfp4",
    None,
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_nvidia() and bool(triton),
)
@QuantizationRegistry.register_moe_experts(
    "blockfp4_merged",
    None,
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: is_nvidia() and bool(triton),
)
class Blockfp4MoeExpertsPackKStride64WeightOnly(Blockfp4MoeExpertsPackKStride64):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightAlongK (k_stride=64) layout,
    with unquantized (weight-only) 16-bit activations.
    """

    _weight_only = True

    def _per_expert_linear(
        self,
        x: torch.Tensor,
        weight: Packed4BitWeightAlongK,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        *,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return weight_only_linear_blockfp4(
            x, weight, weight_scale, weight_scale_2, None, x_scale=x_scale
        )


@QuantizationRegistry.register_moe_experts(
    "blockfp4",
    None,
    merge_gate_up=False,
    when=lambda weight_kwargs, act_kwargs: bool(torch_npu),
    priority=2,
)
class Blockfp4MoeExpertsUnmergedPackNPUNative(Blockfp4MoeExpertsUnmergedBase):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightNPUNative layout,
    with unmerged gate and up projection.
    """

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.gate_proj_weight, Packed4BitWeightNPUNative)
        self.apply_native_layout(self.up_proj_weight, Packed4BitWeightNPUNative)
        self.apply_native_layout(self.down_proj_weight, Packed4BitWeightNPUNative)

    @override
    def forward_ith_expert_gate(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        assert x_scale is None
        return weight_only_blockfp4_single_scale_gemm(
            x,
            self.get_native_layout_gate_proj_weight()[i],
            self.gate_proj_weight_scale[i],
        )

    @override
    def forward_ith_expert_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        assert x_scale is None
        return weight_only_blockfp4_single_scale_gemm(
            x,
            self.get_native_layout_up_proj_weight()[i],
            self.up_proj_weight_scale[i],
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return weight_only_blockfp4_single_scale_gemm(
            x,
            self.get_native_layout_down_proj_weight()[i],
            self.down_proj_weight_scale[i],
        )


@QuantizationRegistry.register_moe_experts(
    "blockfp4",
    None,
    merge_gate_up=True,
    when=lambda weight_kwargs, act_kwargs: bool(torch_npu),
    priority=2,
)
class Blockfp4MoeExpertsMergedPackNPUNative(Blockfp4MoeExpertsMergedBase):
    """
    blockfp4 quantized MoeExperts with weights in Packed4BitWeightNPUNative layout,
    with merged gate and up projection.
    """

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.gate_up_proj_weight, Packed4BitWeightNPUNative)
        self.apply_native_layout(self.down_proj_weight, Packed4BitWeightNPUNative)

    @override
    def forward_no_sum(
        self, routed_x: BatchedRoutedActivation, impl="auto"
    ) -> BatchedExpertResult:
        return fused_experts_no_sum_npu(
            routed_x,
            w1=self.gate_up_proj_weight,
            w2=self.down_proj_weight,
            w1_scale=self.gate_up_proj_weight_scale,
            w2_scale=self.down_proj_weight_scale,
            global_num_experts=self.global_n_experts,
            swiglu_limit=self.swiglu_limit,
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        assert x_scale is None
        return weight_only_blockfp4_single_scale_gemm(
            x,
            self.get_native_layout_gate_up_proj_weight()[i],
            self.gate_up_proj_weight_scale[i],
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return weight_only_blockfp4_single_scale_gemm(
            x,
            self.get_native_layout_down_proj_weight()[i],
            self.down_proj_weight_scale[i],
        )
